"""
The contact energy of an MSI class library (block 'contact_energy', setting
description_contact_energy, imcontactenergy):

    V(x) = sum over the pairs of A exp(-b d) - C / (d^6 + d0^6)

taken off the datapoints when they are described and added at the geometry.

The reference is a made-up potential of the twist-energy tests plus V. The
interpolation of its datapoints with the contact energy must be the
interpolation of the potential without V, plus V.

Tested: the pairs (at least four bonds apart, hydrogens on carbon only,
elements without numbers); V, its gradient and Hessian; the interpolation of
the rest; exactness at the datapoints in energy, gradient and Hessian; the
gradient against finite differences, also with the symmetric copies of a CH3
group; the QM data of the datapoints stay and the key changes with the switch;
the two-fold rotors; together with the twist energy; the block of the library;
the setting (default, off, refusals, generator, database record, reports). No
QM: energies, gradients and Hessians are made up.
"""

import json
import math

import numpy as np
import pytest

from veloxchem.errorhandler import VeloxChemError
from veloxchem.imclassassignment import assign_classes
from veloxchem.imclasslibrary import (MSIClassLibrary, content_sha256,
                                      library_problems)
from veloxchem.imcontactenergy import (FORM, SOURCE, UNIT, ContactEnergy,
                                       bond_distances, pair_key)
from veloxchem.imlibraryrowdescription import LibraryRowDescription
from veloxchem.interpolationdatapoint import InterpolationDatapoint
from veloxchem.outputstream import OutputStream
from veloxchem.veloxchemlib import bohr_in_angstrom, hartree_in_kcalpermol
import veloxchem.imlibraryworkflow as workflow
import veloxchem.imlibrarywiring as wiring

from test_im_class_library import ETHANOL_XYZ
from test_im_library_methyl_shift import ACETONE
from test_im_library_rotor_shift import _data, _plain
from test_im_library_twist_energy import (
    BUTADIENE, CURVE, _fluorostyrene, _guess, _known, _Lines, _made,
    _molecule_at, _start, _turned, _xyz)
from test_im_library_twist_energy import (  # noqa: F401 (fixtures)
    STYRENE_ATOMS, butadiene, styrene, wired)
from test_im_library_workflow import SETTINGS, _datapoint, _driver, _generator

KCAL = hartree_in_kcalpermol()
BOHR = bohr_in_angstrom()
PAIRS = {'C-C': {'A': 2028.0, 'b': 2.5, 'C': 1120.0, 'd0': 3.1},
         'C-H': {'A': 4754.0, 'b': 3.5, 'C': 160.0, 'd0': 2.6},
         'H-H': {'A': 618.0, 'b': 3.0, 'C': 130.0, 'd0': 2.0}}


def _block(**changes):
    return dict({'unit': UNIT, 'form': FORM, 'min_bonds': 4,
                 'bonded_to': {'H': ['C']}, 'two_fold_rotors': True,
                 'pairs': PAIRS, 'source': 'unit test'}, **changes)


def _library_data(block=None, twist=None):
    data = _data({'order': [], 'kinds': {}}, 'unit-test-contact-energy-v1')
    if block is not None:
        data['contact_energy'] = block
    if twist is not None:
        data['twist_energy'] = twist
    data['content_sha256'] = content_sha256(data)
    return data


def _library(block=None, twist=None):
    return MSIClassLibrary(_library_data(block, twist),
                           ostream=OutputStream(None))


def _contact(assignment, **changes):
    return ContactEnergy(_library(_block(**changes)), assignment)


def _description(assignment, contact_energy=True, block=None, **options):
    return LibraryRowDescription(
        _library(_block() if block is None else block), assignment,
        assignment.z_matrix, contact_energy=contact_energy, **options)


def _by_hand(contact, x):
    """V as the text says it, from distances in angstrom (hartree)."""

    out = 0.0
    for key, (i, j) in zip(contact.keys, contact.pairs):
        n = PAIRS[key]
        d = np.linalg.norm(x[i] - x[j]) * BOHR
        out += n['A'] * math.exp(-n['b'] * d) - n['C'] / (d**6 + n['d0']**6)
    return out / KCAL


def _numerical(function, x, h=1e-4):
    """d function/dx by central differences of the fourth order."""

    out = []
    for k in range(x.size):
        step = np.zeros(x.size)
        step[k] = h
        step = step.reshape(x.shape)
        out.append((8.0 * (function(x + step) - function(x - step)) -
                    function(x + 2 * step) + function(x - 2 * step)) /
                   (12.0 * h))
    return np.array(out)


@pytest.fixture(scope='module')
def ethanol():
    return _made(ETHANOL_XYZ)


@pytest.fixture(scope='module')
def acetone():
    return _made(ACETONE)


# ------------------------------------------------------------------ the energy

class TestThePairs:

    def test_at_least_four_bonds_apart(self, styrene, butadiene):
        for _, assignment in (styrene, butadiene):
            contact = _contact(assignment)
            bonds = assignment.z_matrix['bonds']
            apart = bond_distances(assignment.n_atoms, bonds)
            torsions = {tuple(sorted((d[0], d[3])))
                        for d in assignment.z_matrix['dihedrals']}
            angles = {tuple(sorted((a[0], a[2])))
                      for a in assignment.z_matrix['angles']}
            found = {tuple(int(a) for a in p) for p in contact.pairs}
            assert not found & (torsions | angles | set(map(tuple, bonds)))
            n = assignment.n_atoms
            assert found == {(i, j) for i in range(n) for j in range(i + 1, n)
                             if apart[i, j] >= 4}
            assert contact.keys == [pair_key(assignment.labels[i],
                                             assignment.labels[j])
                                    for i, j in contact.pairs]
            assert contact.left_out == {}

    def test_a_hydrogen_on_oxygen_gets_nothing(self, ethanol):
        _, assignment = ethanol
        contact = _contact(assignment)
        # the three CH3 hydrogens and the OH hydrogen are four bonds apart
        assert contact.n_pairs == 0
        assert contact.left_out == {'H-H(no C)': 3}
        every = _contact(assignment, bonded_to={})
        assert every.keys == ['H-H'] * 3 and every.left_out == {}

    def test_an_element_without_numbers(self):
        contact = _contact(_made(_fluorostyrene())[1])
        assert set(contact.keys) == {'C-C', 'C-H', 'H-H'}
        assert set(contact.left_out) == {'C-F', 'F-H'}
        assert contact.report()['pairs_without_numbers'] == contact.left_out

    def test_two_molecules_have_no_path(self):
        apart = bond_distances(4, [(0, 1), (2, 3)])
        assert apart[0, 1] == 1 and apart[0, 2] == apart[1, 3] == 4


class TestTheEnergy:

    def test_value_gradient_and_hessian(self, styrene):
        _, assignment = styrene
        contact = _contact(assignment)
        x = _start(assignment, 0.1)
        energy, gradient = contact.energy_gradient(x)
        assert energy == pytest.approx(_by_hand(contact, x), abs=1e-14)
        slope = _numerical(lambda y: contact.energy_gradient(y)[0], x)
        assert np.allclose(gradient.reshape(-1), slope, atol=1e-11)
        bend = _numerical(lambda y: contact.energy_gradient(y)[1].reshape(-1),
                          x)
        hessian = contact.hessian(x)
        assert np.allclose(hessian, bend, atol=1e-10)
        assert np.allclose(hessian, hessian.T, atol=1e-16)
        # no force on the whole molecule
        assert np.allclose(gradient.sum(axis=0), 0.0, atol=1e-16)

    def test_the_last_geometry_is_not_mixed_up(self, styrene):
        contact = _contact(styrene[1])
        x = _start(styrene[1])
        first = contact.energy_gradient(x)[0]
        y = x.copy()
        x[0] += 0.3
        assert contact.energy_gradient(x)[0] != first
        assert contact.energy_gradient(y)[0] == first

    def test_no_pairs(self, ethanol):
        contact = _contact(ethanol[1])
        x = _start(ethanol[1])
        energy, gradient = contact.energy_gradient(x)
        assert energy == 0.0 and not gradient.any()
        assert not contact.hessian(x).any()
        assert contact.shortest(x) == {}

    def test_shortest(self, styrene):
        contact = _contact(styrene[1])
        x = _start(styrene[1])
        shortest = contact.shortest(x)
        for key in PAIRS:
            assert shortest[key] == pytest.approx(min(
                np.linalg.norm(x[i] - x[j]) * BOHR
                for k, (i, j) in zip(contact.keys, contact.pairs) if k == key))


# ----------------------------------------------------------- the interpolation

def _with_contact(contact, known, x):
    energy, gradient, hessian = known
    v, slope = contact.energy_gradient(x)
    return (energy + v, gradient + slope.reshape(-1),
            hessian + contact.hessian(x))


def _points(made, angles, contact=None, curve='butadiene', noise=0.02,
            settings=SETTINGS):
    """Datapoints of the made-up potential at rotations of a start geometry,
    with the contact energy in them or not."""

    molecule, assignment = made
    out = []
    for number, angle in enumerate(angles):
        x = _turned(assignment, _start(assignment, seed=number + 3), angle)
        known = _known(assignment, x, [CURVE[curve]], noise=noise)
        if contact is not None:
            known = _with_contact(contact, known, x)
        point = _datapoint(assignment.z_matrix, molecule, x, *known, settings)
        point.point_label = f'point_{number + 1}'
        out.append(point)
    return out


ANGLES = [0.1, 0.9, 2.2]


@pytest.fixture(scope='module')
def files(tmp_path_factory, styrene, butadiene):
    """Library files with and without the block, and per molecule a database
    of the potential with V and one without."""

    folder = tmp_path_factory.mktemp('contact_energy')
    twist = _guess('butadiene', butadiene[1], 1.0)
    out = {}
    for name, block in (('with', _block()), ('without', None),
                        ('as_given', _block(two_fold_rotors=False))):
        out[name] = str(folder / f'{name}.json')
        with open(out[name], 'w') as f:
            f.write(json.dumps(_library_data(block, twist)))
    for name, made in (('styrene', styrene), ('butadiene', butadiene)):
        for kind, contact in (('total', _contact(made[1])), ('rest', None)):
            out[name, kind] = str(folder / f'{name}_{kind}.h5')
            for point in _points(made, ANGLES, contact, name):
                point.write_hdf5(out[name, kind], point.point_label)
    return out


def _computed(files, made, database, geometry, library='with', **options):
    settings = dict(SETTINGS, imforcefield_file=database)
    wiring.use_msi_library(settings, files[library], override=True, **options)
    driver = _driver(made[1].z_matrix, made[0], settings)
    driver.compute(geometry)
    return driver


def _at(made, angle, noise=0.04):
    x = _turned(made[1], _start(made[1]), angle)
    x = x + noise * np.random.default_rng(6).standard_normal(x.shape)
    return _molecule_at(made[0], x)


def _result(driver):
    coordinate = driver.impes_coordinate
    return float(coordinate.energy), np.array(coordinate.gradient)


molecules = pytest.mark.parametrize('name', ['styrene', 'butadiene'])


@pytest.mark.usefixtures('wired')
class TestTheInterpolation:

    @molecules
    @pytest.mark.parametrize('twist_energy', [False, True])
    def test_the_rest_plus_the_contact_energy(self, name, twist_energy, files,
                                              request):
        """Datapoints that hold V, with the contact energy, are datapoints
        without V plus V; without the setting they are not."""

        made = request.getfixturevalue(name)
        contact = _contact(made[1])
        for angle in (0.4, 1.7, 3.0):
            geometry = _at(made, angle)
            total = _computed(files, made, files[name, 'total'], geometry,
                              'as_given', twist_energy=twist_energy)
            rest = _computed(files, made, files[name, 'rest'], geometry,
                             'without', twist_energy=twist_energy)
            v, slope = contact.energy_gradient(
                geometry.get_coordinates_in_bohr())
            assert _result(total)[0] == pytest.approx(_result(rest)[0] + v,
                                                      abs=1e-10)
            assert np.allclose(_result(total)[1], _result(rest)[1] + slope,
                               atol=1e-9)
            off = _computed(files, made, files[name, 'total'], geometry,
                            'as_given', contact_energy=False,
                            twist_energy=twist_energy)
            assert abs(_result(off)[0] - _result(total)[0]) > 1e-6
            del total, rest, off

    @molecules
    @pytest.mark.parametrize('twist_energy', [False, True])
    def test_exact_at_the_datapoints(self, name, twist_energy, files, request):
        made = request.getfixturevalue(name)
        points = _points(made, ANGLES, _contact(made[1]), name)
        driver = _computed(files, made, files[name, 'total'], _at(made, 0.4),
                           twist_energy=twist_energy)
        for point in points:
            driver.compute(_molecule_at(made[0], point.cartesian_coordinates))
            energy, gradient = _result(driver)
            assert energy == pytest.approx(point.energy, abs=1e-11)
            slope = (np.asarray(point.gradient).reshape(-1) /
                     point.inv_sqrt_masses)
            assert np.allclose(gradient.reshape(-1), slope, atol=1e-8)
        del driver

    @molecules
    def test_the_hessian_of_the_model(self, name, request):
        """The second derivatives of T_i at its datapoint are those of the
        datapoint (one datapoint: the interpolation is T_i)."""

        made = request.getfixturevalue(name)
        molecule, assignment = made
        point, = _points(made, [0.6], _contact(assignment), name)
        driver = _driver(assignment.z_matrix, molecule, SETTINGS)
        desc = _description(assignment)
        driver.uses_row_description = lambda: True
        driver._get_row_description = lambda: desc
        driver.qm_data_points = [point]

        def gradient(x):
            driver.compute(_molecule_at(molecule, x))
            return _result(driver)[1].reshape(-1)

        found = _numerical(gradient, np.array(point.cartesian_coordinates),
                           1e-3)
        w = point.inv_sqrt_masses
        assert np.allclose(found, np.asarray(point.hessian) / w[:, None] /
                           w[None, :], atol=2e-6)
        del driver

    @molecules
    @pytest.mark.parametrize('twist_energy', [False, True])
    def test_the_gradient_by_finite_differences(self, name, twist_energy,
                                                files, request):
        made = request.getfixturevalue(name)
        geometry = _at(made, 1.3)
        driver = _computed(files, made, files[name, 'total'], geometry,
                           twist_energy=twist_energy)
        gradient = _result(driver)[1].reshape(-1)

        def energy(x):
            driver.compute(_molecule_at(made[0], x))
            return _result(driver)[0]

        x = geometry.get_coordinates_in_bohr()
        assert np.allclose(gradient, _numerical(energy, x, 1e-3), atol=1e-8)
        del driver

    def test_with_the_copies_of_a_methyl_group(self, acetone, tmp_path):
        """The copies relabel the hydrogens of a CH3 group, V does not
        change, and the gradient belongs to the atoms of the geometry."""

        molecule, assignment = acetone
        path = tmp_path / 'library.json'
        path.write_text(json.dumps(_library_data(_block())))
        contact = _contact(assignment)
        assert contact.n_pairs == 9  # the hydrogens of the two groups
        settings = dict(SETTINGS)
        wiring.use_msi_library(settings, str(path))
        settings['permutation_symmetry'] = 'methyl'
        driver = _driver(assignment.z_matrix, molecule, settings)
        rng = np.random.default_rng(4)
        x0 = _start(assignment)
        a = 0.05 * rng.standard_normal((x0.size, x0.size))
        driver.qm_data_points = [
            _datapoint(assignment.z_matrix, molecule, y, -1.0,
                       0.01 * rng.standard_normal(x0.size), a @ a.T, settings)
            for y in (x0, _turned(assignment, x0, 0.5))]
        x = _turned(assignment, x0, 0.9) + 0.03 * rng.standard_normal(x0.shape)

        def energy(y):
            driver.compute(_molecule_at(molecule, y))
            return _result(driver)[0]

        slope = _numerical(energy, x, 1e-3)
        value = energy(x)
        assert len(driver.permutations) == 9
        assert np.allclose(_result(driver)[1].reshape(-1), slope, atol=1e-8)
        # the hydrogens of one group by a turn of their labels
        carbon = next(a for a, t in enumerate(assignment.gaff_types)
                      if t == 'c3')
        h = [j if i == carbon else i for i, j in assignment.z_matrix['bonds']
             if carbon in (i, j) and
             assignment.labels[j if i == carbon else i] == 'H']
        y = x.copy()
        y[h] = x[h[1:] + h[:1]]
        assert energy(y) == pytest.approx(value, abs=1e-12)
        del driver


@pytest.mark.usefixtures('wired')
class TestTheDatapoints:

    def test_their_qm_data_stay(self, files, styrene, butadiene):
        made = butadiene
        before = _points(made, ANGLES, _contact(made[1]))
        driver = _computed(files, made, files['butadiene', 'total'],
                           _at(made, 0.4))
        for a, b in zip(before, driver.qm_data_points):
            assert a.energy == b.energy
            for name in ('gradient', 'hessian', 'internal_gradient',
                         'internal_hessian'):
                assert np.allclose(getattr(a, name), getattr(b, name),
                                   rtol=0.0, atol=1e-12)
            assert b.described_contact_energy == pytest.approx(_contact(
                made[1]).energy_gradient(b.cartesian_coordinates)[0])
        del driver

    def test_the_switch_describes_them_again(self, files, styrene):
        geometry = _at(styrene, 0.4)
        driver = _computed(files, styrene, files['styrene', 'total'], geometry)
        on = _result(driver)
        key = driver._get_row_description().key
        driver.update_settings({'description_contact_energy': False})
        driver.compute(geometry)
        assert driver._get_row_description().contact_energy is None
        assert driver._get_row_description().key != key
        assert all(p.described_contact_energy == 0.0
                   for p in driver.qm_data_points)
        never = _computed(files, styrene, files['styrene', 'total'], geometry,
                          contact_energy=False)
        assert _result(driver)[0] == _result(never)[0] != on[0]
        driver.update_settings({'description_contact_energy': True})
        driver.compute(geometry)
        assert _result(driver)[0] == on[0]
        assert np.array_equal(_result(driver)[1], on[1])
        del driver, never


# ------------------------------------------------------------------ the rotors

class TestTwoFoldRotors:

    def test_which_rotors(self, styrene, butadiene, ethanol, acetone):
        for (_, assignment), before, after in (
                (butadiene, [1], [2]), (styrene, [2], [2]),
                (ethanol, [3, 1], [3, 1]), (acetone, [3, 3], [3, 3])):
            plain = _description(assignment, False)
            desc = _description(assignment)
            assert [r.m for r in plain.rotors] == before
            assert [r.m for r in desc.rotors] == after
            assert [m for _, m in desc.groups] == after
            assert [r.m for r in _description(assignment, block=_block(
                two_fold_rotors=False)).rotors] == before
            assert [r.m for r in assignment.rotors] == before
            changed = [e['m_source'] == SOURCE for e in desc.rotor_entries]
            assert changed == [a != b for a, b in zip(before, after)]

    def test_an_end_with_another_element_stays(self):
        """2-fluorobutadiene: the numbers of the contact do not hold for F."""

        atoms = BUTADIENE.replace('H  0.233884  2.015951 2.356358',
                                  'F  0.262000  2.200000 2.600000')
        desc = _description(_made(atoms)[1])
        assert [r.m for r in desc.rotors] == [1]

    def test_a_periodicity_given_by_the_user_stays(self, butadiene):
        molecule, assignment = butadiene
        bond = tuple(assignment.rotors[0].bond)
        given = assign_classes(molecule, rotor_overrides={bond: 1})
        assert [r.m for r in _description(given).rotors] == [1]

    def test_half_a_turn_costs_only_the_contacts(self, butadiene):
        """A datapoint without a force along the rotor, turned by half a
        circle: with m = 2 the model gives the change of V, with m = 1 also
        twice the curvature."""

        molecule, assignment = butadiene
        contact = _contact(assignment)
        x = np.array(assignment.coordinates_bohr, dtype=float)
        curve = {2: -4.0}
        known = _known(assignment, x, [curve])
        point = _datapoint(assignment.z_matrix, molecule, x,
                           *_with_contact(contact, known, x), SETTINGS)
        y = _turned(assignment, x, math.pi)
        expected = (contact.energy_gradient(y)[0] -
                    contact.energy_gradient(x)[0]) * KCAL
        found = {}
        for two_fold in (True, False):
            desc = _description(assignment, block=_block(
                two_fold_rotors=two_fold))
            driver = _driver(assignment.z_matrix, molecule, SETTINGS)
            driver.uses_row_description = lambda: True
            driver._get_row_description = lambda desc=desc: desc
            point.described_key = None
            driver.qm_data_points = [point]
            driver.compute(_molecule_at(molecule, y))
            found[two_fold] = (_result(driver)[0] - point.energy) * KCAL
            del driver
        assert found[True] == pytest.approx(expected, abs=1e-3)
        # 1/2 (2 sin(tau/2))^2 V'' with V'' = 16 at tau = pi
        assert found[False] == pytest.approx(expected + 32.0, abs=0.5)


# ------------------------------------------------------------------- the block

class TestTheBlock:

    def test_validator(self):
        assert library_problems(_library_data(_block())) == []
        assert library_problems(_library_data()) == []
        without = _block()
        del without['source']
        assert library_problems(_library_data(without)) == []
        for changes, word in (
                ({'unit': 'hartree'}, 'unit'), ({'form': '12-6'}, 'form'),
                ({'min_bonds': 3}, 'min_bonds'),
                ({'min_bonds': True}, 'min_bonds'),
                ({'two_fold_rotors': 1}, 'two_fold_rotors'),
                ({'bonded_to': {'H': 'C'}}, 'bonded_to'),
                ({'bonded_to': []}, 'bonded_to'), ({'pairs': {}}, 'pairs'),
                ({'pairs': {'H-C': PAIRS['C-H']}}, 'H-C'),
                ({'pairs': {'CH': PAIRS['C-H']}}, 'CH'),
                ({'pairs': {'C-H': dict(PAIRS['C-H'], b=0.0)}}, 'b must'),
                ({'pairs': {'C-H': dict(PAIRS['C-H'], A=-1.0)}}, 'A must'),
                ({'pairs': {'C-H': dict(PAIRS['C-H'], C='1')}}, 'C must'),
                ({'pairs': {'C-H': {'A': 1.0}}}, 'missing'),
                ({'extra': 1}, 'unknown')):
            problems = library_problems(_library_data(_block(**changes)))
            assert problems and any(word in str(x) for x in problems), changes
        missing = _block()
        del missing['min_bonds']
        assert library_problems(_library_data(missing))
        assert library_problems(_library_data([1]))

    def test_it_is_part_of_the_content_hash(self):
        other = _block(pairs=dict(PAIRS, **{'H-H': dict(PAIRS['H-H'],
                                                        A=619.0)}))
        assert len({_library_data(b)['content_sha256']
                    for b in (None, _block(), other)}) == 3

    def test_a_library_without_it(self, styrene):
        with pytest.raises(VeloxChemError, match='contact_energy'):
            ContactEnergy(_library(), styrene[1])
        desc = LibraryRowDescription(_library(), styrene[1],
                                     styrene[1].z_matrix)
        assert desc.contact_energy is None
        assert not any('contact' in str(k) for k in desc.key)


# ----------------------------------------------------------------- the setting

@pytest.mark.usefixtures('wired')
class TestTheSetting:

    def test_on_with_the_block_and_nothing_without(self, files, butadiene):
        assert workflow.DEFAULTS['description_contact_energy'] is True
        geometry = _at(butadiene, 0.5)
        database = files['butadiene', 'total']
        on = _computed(files, butadiene, database, geometry)
        assert on._get_row_description().contact_energy is not None
        report = on._get_row_description().driver_report
        assert report['contact_energy']['pairs'] == {'C-H': 4, 'H-H': 8}
        assert report['rotor_groups'][0]['m'] == 2
        # off, and a library without the block, give the same bits
        off = _computed(files, butadiene, database, geometry,
                        contact_energy=False)
        old = _computed(files, butadiene, database, geometry, 'without')
        assert off._get_row_description().driver_report['contact_energy'] is None
        assert _result(off)[0] == _result(old)[0] != _result(on)[0]
        assert np.array_equal(_result(off)[1], _result(old)[1])
        assert old._get_row_description().key[2:] == \
            off._get_row_description().key[2:]
        del on, off, old

    def test_the_reports(self, files, butadiene):
        geometry = _at(butadiene, 0.5)
        for on in (True, False):
            driver = _computed(files, butadiene, files['butadiene', 'total'],
                               geometry, contact_energy=on)
            bond = '-'.join(str(a + 1) for a in
                            butadiene[1].rotors[0].bond)
            for report in (workflow.describe_driver(driver, print_report=False),
                           workflow.library_summary(
                               driver, print_report=False,
                               molecule=butadiene[0])['describe']):
                text = report['text']
                assert any(x.startswith('contact energy on, pairs: 4 C-H, 8 '
                                        'H-H') for x in text) is on
                assert any('two-fold' in x and bond in x for x in text) is on
                assert report['rotors'][0]['m'] == (2 if on else 1)
            summary = workflow.library_summary(driver, print_report=False)
            assert any(x.startswith('contact energy: ' + ('on' if on else
                                                          'off'))
                       for x in summary['text'])
            del driver
        library = MSIClassLibrary(files['with'], ostream=OutputStream(None))
        for on in (True, False):
            report = library.describe(butadiene[0], print_report=False,
                                      contact_energy=on)
            assert ('contact_energy' in report) is on

    def test_refusals(self, files):
        with pytest.raises(VeloxChemError, match='contact_energy'):
            wiring.use_msi_library(dict(SETTINGS), files['with'],
                                   contact_energy=1)

    def test_a_generator_and_its_settings(self, files, styrene, tmp_path,
                                          monkeypatch):
        monkeypatch.chdir(tmp_path)
        for on in (True, False):
            generator = _generator(monkeypatch)
            wiring.use_msi_library(generator, files['with'], contact_energy=on)
            assert generator.description_contact_energy is on
            assert generator._check_user_settings() == []
            generator.set_up_the_system(styrene[0])
            for settings in (
                    generator.states_interpolation_settings[0],
                    generator.sampling_states_interpolation_settings[0]):
                assert settings['description_contact_energy'] is on
            del generator

    def test_the_database_record(self, files, styrene, tmp_path):
        """Written if the library holds the block; reading the database with
        the other choice is a warning, and possible: it holds the QM data."""

        molecule, assignment = styrene
        for name, on, kept in (('with', True, True), ('with', False, False),
                               ('without', True, None)):
            settings = dict(SETTINGS)
            wiring.use_msi_library(settings, files[name], contact_energy=on)
            made, = _points(styrene, [0.1], _contact(assignment))
            point = InterpolationDatapoint(assignment.z_matrix)
            point.update_settings(settings)
            for key in ('cartesian_coordinates', 'inv_sqrt_masses', 'energy',
                        'gradient', 'hessian', 'confidence_radius'):
                setattr(point, key, getattr(made, key))
            point.transform_gradient_and_hessian()
            database = tmp_path / f'{name}_{on}.h5'
            point.write_hdf5(str(database), 'point_1')
            record = workflow.read_library_record(database)
            assert record.get('contact_energy') is kept

            lines = []
            other = InterpolationDatapoint(assignment.z_matrix)
            reader = dict(SETTINGS)
            wiring.use_msi_library(reader, files[name], contact_energy=not on)
            other.update_settings(reader)
            other.ostream = _Lines(lines)
            other.read_hdf5(str(database), 'point_1')
            assert any('contact_energy' in x for x in lines) is (
                kept is not None)
            assert other.energy == pytest.approx(made.energy, abs=1e-14)
            assert np.allclose(other.hessian, made.hessian, atol=1e-14)
            del point, other

    def test_the_comparison_with_and_without_the_twist_energy(self, files,
                                                              butadiene):
        """compute_without_twist_energy keeps the contact energy."""

        geometry = _at(butadiene, 0.8)
        database = files['butadiene', 'total']
        on = _computed(files, butadiene, database, geometry, twist_energy=True)
        off = _computed(files, butadiene, database, geometry)
        for _ in range(2):
            energy, gradient = workflow.compute_without_twist_energy(on,
                                                                     geometry)
            assert energy == _result(off)[0]
            assert np.array_equal(gradient, _result(off)[1])
        del on, off
