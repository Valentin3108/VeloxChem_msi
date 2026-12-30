"""
The twist-energy correction of an MSI class library
(description_twist_energy, imtwistenergy).

The reference is a made-up potential whose rotation energy is known,

    E(x) = V(phi) + 1/2 sum_r k_r (q_r - q_r(datapoint))^2,

with r over every row that does not turn with the rotor, and over the
deviations of the rotor's torsions from their mean. A rigid rotation changes
none of them, so along it the energy is V alone, the relaxed slope and
curvature of a datapoint are V' and V'', and the model with the right curve
has to give V at any twist.

Tested: the terms of V and their derivatives; equivalent substituents,
crowding and side; the relaxed slope, curvature and relaxation energy; the
exact rotation from one datapoint and the right starting guess, and from the
datapoints alone; exactness at the datapoint, the gradient against finite
differences, and that g, H and the key do not depend on the correction; two
rotors (mixed terms in place of two_rotor); a rotor it does not fit; the
library block (validator, lookup); the refit when the datapoints change; a
datapoint that is not relaxed; the misfit warning; the setting (default,
refusals, wiring, database record); and the log of a QM check. No QM:
energies, gradients and Hessians are made up.
"""

import copy
import json
import math

import numpy as np
import pytest

from veloxchem.errorhandler import VeloxChemError
from veloxchem.imclassassignment import assign_classes
from veloxchem.imclasslibrary import (MSIClassLibrary, content_sha256,
                                      library_problems, twist_context)
from veloxchem.imlibraryrowdescription import LibraryRowDescription
from veloxchem.imtwistenergy import (K_MAX, MISFIT_WARNING, RELAXATION_LIMIT,
                                     TwistEnergy, relaxed_jet, rotor_records,
                                     twist_energy_problems)
from veloxchem.interpolationdatapoint import InterpolationDatapoint
from veloxchem.molecule import Molecule
from veloxchem.outputstream import OutputStream
from veloxchem.veloxchemlib import hartree_in_kcalpermol
import veloxchem.imlibraryworkflow as workflow
import veloxchem.imlibrarywiring as wiring

from test_im_library_rotor_shift import (STYRENE_ATOMS, _data, _plain, _rotate)
from test_im_library_workflow import (SETTINGS, _datapoint, _driver,
                                      _generator, _inv_sqrt)

KCAL = hartree_in_kcalpermol()
BUTADIENE = """10

C -0.276219  1.939620 0.338235
C  0.136804  1.390296 1.476623
C  0.460681 -0.042718 1.556411
C  0.873707 -0.592040 2.694798
H -0.386106  1.348410 -0.562659
H -0.509356  2.995819 0.300789
H  0.233884  2.015951 2.356358
H  0.363604 -0.668372 0.676674
H  1.106851 -1.648237 2.732243
H  0.983591 -0.000830 3.595694
"""
HEXATRIENE = """14

C  1.573343 -0.368868  1.823331
C  0.374781 -0.600899  1.296056
C  0.224866 -1.391910  0.063890
C -0.979951 -1.622272 -0.461730
C -1.129866 -2.413283 -1.693896
C -2.328428 -2.645313 -2.221171
H  1.661286  0.215357  2.730113
H  2.473922 -0.754980  1.361746
H -0.501805 -0.196608  1.788912
H  1.109737 -1.791318 -0.420303
H -1.864823 -1.222863  0.022463
H -0.253280 -2.817574 -2.186751
H -3.229007 -2.259202 -1.759585
H -2.416372 -3.229538 -3.127952
"""
PROPENE = """9

C  -1.2813  0.1787  0.0000
C  -0.1343 -0.4977  0.0000
C   1.2278  0.1303  0.0000
H  -2.2392 -0.3322  0.0000
H  -1.3046  1.2664  0.0000
H  -0.1628 -1.5876  0.0000
H   1.1467  1.2224  0.0000
H   1.8078 -0.1756  0.8790
H   1.8078 -0.1756 -0.8790
"""
# the energy of the made-up rotations, a_k in kcal/mol
CURVE = {'styrene': {2: -1.6, 4: 0.5, 6: 0.1},
         'butadiene': {1: 1.5, 2: -2.6, 3: 0.7, 4: 0.3, 5: 0.1, 6: 0.05}}


def _xyz(atoms):
    return f'{len(atoms)}\n\n' + '\n'.join(
        f'{e} {x:.9f} {y:.9f} {z:.9f}' for e, x, y, z in atoms) + '\n'


def _read(text):
    molecule = Molecule.read_xyz_string(text)
    molecule.set_charge(0)
    molecule.set_multiplicity(1)
    return molecule


def _fluorostyrene():
    """Styrene with F for one ortho H (2-fluorostyrene)."""

    atoms = list(STYRENE_ATOMS)
    ring, h = np.array(atoms[3][1:]), np.array(atoms[11][1:])
    f = ring + (h - ring) / np.linalg.norm(h - ring) * 1.35
    atoms[11] = ('F', *f)
    return _xyz(atoms)


def _made(text):
    molecule = _read(text)
    return molecule, assign_classes(molecule)


@pytest.fixture(scope='module')
def styrene():
    return _made(_xyz(STYRENE_ATOMS))


@pytest.fixture(scope='module')
def butadiene():
    return _made(BUTADIENE)


@pytest.fixture(scope='module')
def hexatriene():
    return _made(HEXATRIENE)


@pytest.fixture
def one(request):
    """(name, molecule, assignment) of a molecule with one rotor."""

    return (request.param,) + request.getfixturevalue(request.param)


both = pytest.mark.parametrize('one', ['styrene', 'butadiene'], indirect=True)


def _context_of(assignment, terms, support=5):
    record = rotor_records(assignment)[0]
    return {twist_context(record['class'], record['crowding']):
            {'support': support, 'terms': terms}}


def _guess(name, assignment, width=0.01):
    """A library block that holds the curve of the made-up rotation (the odd
    terms belong to side +1)."""

    side = rotor_records(assignment)[0]['side']
    terms = {str(k): {'mean': a * (side if k % 2 else 1.0), 'width': width}
             for k, a in CURVE[name].items()}
    return {'unit': 'kcal/mol', 'contexts': _context_of(assignment, terms)}


def _library_data(block=None, two_rotor=None):
    """The library of test_im_library_rotor_shift without couplings (or with
    two_rotor), and the block."""

    couplings = {'order': [], 'kinds': {}}
    if two_rotor is not None:
        couplings = {'order': ['two_rotor'], 'kinds': {'two_rotor': {
            'status': 'constant', 'unseen': 0.0, 'two_rotor_fallback': 'cos',
            'contexts': {two_rotor: {
                'form': 'constant', 'constants': {'k': 0.004}, 'support': 2,
                'fit': {}}}}}}
    data = _data(couplings, 'unit-test-twist-energy-v1')
    if block is not None:
        data['twist_energy'] = block
    data['content_sha256'] = content_sha256(data)
    return data


def _library(block=None, two_rotor=None):
    return MSIClassLibrary(_library_data(block, two_rotor),
                           ostream=OutputStream(None))


def _description(assignment, block=None, twist_energy=True, two_rotor=None,
                 **options):
    return LibraryRowDescription(_library(block, two_rotor), assignment,
                                 assignment.z_matrix,
                                 twist_energy=twist_energy, **options)


def _series(terms, phi, n=0):
    """d^n/dphi^n of sum_k a_k cos(k phi), kcal/mol."""

    return sum(a * k**n * math.cos(k * phi + 0.5 * math.pi * n)
               for k, a in terms.items())


def _known(assignment, x, curves, mixed=None, noise=0.0, seed=1):
    """(energy, gradient, Hessian) in hartree and bohr of the made-up
    potential with its minimum over the other coordinates at x; curves: V per
    rotor; mixed: a in a cos(2 phi_1) cos(2 phi_2); noise: of the gradient."""

    p0, b, b2 = _plain(assignment.z_matrix, x, with_b2=True)
    records = rotor_records(assignment)
    n3 = b.shape[1]
    b2 = np.asarray(b2).reshape(len(b), n3, n3)
    turning = {r for record in records for r in record['rows']}
    hessian = np.zeros((n3, n3))
    for r in range(len(b)):
        if r not in turning:
            hessian += 0.3 * np.outer(b[r], b[r])
    phi, slopes, bends = [], [], []
    for record in records:
        rows = record['rows']
        slope = b[rows].mean(axis=0)
        off = p0[rows] - p0[record['reference_row']]
        phi.append(p0[record['reference_row']] +
                   ((off + 0.5 * np.pi) % np.pi - 0.5 * np.pi).mean())
        slopes.append(slope)
        bends.append(b2[rows].mean(axis=0))
        for r in rows:
            hessian += 0.05 * np.outer(b[r] - slope, b[r] - slope)
    n = len(records)
    v = sum(_series(c, f) for c, f in zip(curves, phi))
    dv = np.array([_series(c, f, 1) for c, f in zip(curves, phi)])
    ddv = np.diag([_series(c, f, 2) for c, f in zip(curves, phi)])
    if mixed is not None:
        (c1, c2), (s1, s2) = np.cos(2 * np.array(phi)), np.sin(2 *
                                                               np.array(phi))
        v += mixed * c1 * c2
        dv += -2.0 * mixed * np.array([s1 * c2, c1 * s2])
        ddv += 4.0 * mixed * np.array([[-c1 * c2, s1 * s2],
                                       [s1 * s2, -c1 * c2]])
    slopes = np.array(slopes)
    gradient = dv @ slopes / KCAL
    hessian += (slopes.T @ ddv @ slopes +
                sum(dv[i] * bends[i] for i in range(n))) / KCAL
    if noise:
        # a force on the other coordinates only
        weights = noise * np.random.default_rng(seed).standard_normal(len(b))
        weights[sorted(turning)] = 0.0
        gradient = gradient + weights @ b
        hessian += np.einsum('r,rij->ij', weights, b2)
    return v / KCAL, gradient, hessian


def _start(assignment, noise=0.02, seed=3):
    x = np.array(assignment.coordinates_bohr, dtype=float)
    return x + noise * np.random.default_rng(seed).standard_normal(x.shape)


def _turned(assignment, x, angle, rotor=0):
    bond = tuple(int(a) for a in assignment.rotors[rotor].bond)
    return _rotate(x, bond, angle, assignment.z_matrix['bonds'])


def _points(molecule, assignment, twists, curves, x=None, **options):
    """Datapoints (as VeloxChem builds them) at rigid rotations of x."""

    x = _start(assignment) if x is None else x
    out = []
    for number, angles in enumerate(twists):
        y = x
        for rotor, angle in enumerate(np.atleast_1d(angles)):
            y = _turned(assignment, y, float(angle), rotor)
        e, g, h = _known(assignment, y, curves, **options)
        point = _datapoint(assignment.z_matrix, molecule, y, e, g, h, SETTINGS)
        point.point_label = f'point_{number + 1}'
        out.append(point)
    return out


def _model(desc, assignment, x, known, y):
    """Energy (kcal/mol) and gradient at y of the model of a datapoint."""

    energy, gx, hx = known
    p0, b, b2 = _plain(assignment.z_matrix, x, with_b2=True)
    g, h = desc.internal_derivatives(p0, b, b2, gx, hx)
    p, by, _ = _plain(assignment.z_matrix, y)
    value, gradient, _ = desc.potential(energy, g, h, (), p, p0, by)
    return value * KCAL, gradient.reshape(-1)


def _molecule_at(molecule, x):
    out = Molecule(molecule.get_labels(), np.asarray(x), 'bohr')
    out.set_charge(0)
    out.set_multiplicity(1)
    return out


# ------------------------------------------------------------------ the rotors

class TestRotors:

    def test_equivalent_substituents_leave_the_even_terms(self, styrene,
                                                          butadiene):
        """The two ortho carbons of a phenyl group are equivalent: V repeats
        after 180 deg. The ends of butadiene are not."""

        for (_, assignment), even in ((styrene, True), (butadiene, False)):
            record, = rotor_records(assignment)
            assert record['even'] is even and record['crowding'] == 0
            twist = TwistEnergy(_library(), assignment)
            assert twist.terms == [('single', 0, k)
                                   for k in range(1, K_MAX + 1)
                                   if not (even and k % 2)]

    def test_an_ortho_substituent(self, styrene):
        """2-Fluorostyrene: crowding 1, and the ortho carbons are no longer
        equivalent."""

        _, assignment = _made(_fluorostyrene())
        record, = rotor_records(assignment)
        assert record['crowding'] == 1 and not record['even']
        assert record['class'] == rotor_records(styrene[1])[0]['class']

    def test_the_side_is_the_sign_of_the_odd_terms(self, butadiene):
        """cos(phi of the four carbons) = side cos(twist)."""

        molecule, assignment = butadiene
        record, = rotor_records(assignment)
        twist = TwistEnergy(_library(), assignment)
        chain = [i for i, x in enumerate(molecule.get_labels()) if x == 'C']
        for angle in (0.3, 1.2, 2.5):
            x = _turned(assignment, _start(assignment, 0.0), angle)
            p, _, _ = _plain(assignment.z_matrix, x)
            carbon = math.radians(_molecule_at(molecule, x).get_dihedral(
                [c + 1 for c in chain], 'degree'))
            assert abs(math.cos(carbon) - record['side'] *
                       math.cos(twist.twists(p)[0])) <= 1e-4

    @pytest.mark.parametrize('name', ['styrene', 'butadiene', 'hexatriene'])
    def test_the_derivatives_of_the_terms(self, name, request):
        _, assignment = request.getfixturevalue(name)
        twist = TwistEnergy(_library(), assignment)
        phi = np.array([0.7, -1.9])[:twist.n_rotors]
        eps = 1e-5
        for i in range(twist.n_rotors):
            step = eps * np.eye(twist.n_rotors)[i]
            for before in [()] + [(j,) for j in range(twist.n_rotors)]:
                numeric = (twist.design(phi + step, before) -
                           twist.design(phi - step, before)) / (2 * eps)
                assert np.abs(numeric - twist.design(phi, before +
                                                     (i,))).max() <= 1e-7

    def test_a_methyl_rotor(self):
        """Not applied: a warning, and the numbers of the description without
        it."""

        molecule, assignment = _made(PROPENE)
        assert 'more than two' in twist_energy_problems(assignment)[0]
        desc = _description(assignment)
        plain = _description(assignment, twist_energy=False)
        assert desc.twist_energy is None and desc.key == plain.key
        assert any(w.startswith('twist energy: not applied')
                   for w in desc.warnings)
        assert not any('twist energy' in w for w in plain.warnings)
        with pytest.raises(VeloxChemError, match='more than two'):
            TwistEnergy(_library(), assignment)


# ------------------------------------------------------------------ the data

class TestRelaxedJet:

    @both
    def test_slope_curvature_and_relaxation(self, one):
        """On the made-up potential V' and V''; a force on the other
        coordinates gives the energy above their minimum."""

        name, molecule, assignment = one
        twist = TwistEnergy(_library(), assignment)
        for angle in (0.0, 0.5, 1.4, 2.6):
            point, = _points(molecule, assignment, [angle], [CURVE[name]])
            phi, energy, slope, curvature, relaxation = twist.jet(point)
            v = [_series(CURVE[name], phi[0], n) for n in range(3)]
            assert abs(energy - v[0]) <= 1e-9
            assert abs(slope[0] - v[1]) <= 1e-7
            assert abs(curvature[0, 0] - v[2]) <= 1e-6
            assert relaxation <= 1e-9
        assert twist.jet(point) is twist.jet(point)

    def test_the_relaxation_energy(self):
        """Three free atoms with a diagonal Hessian and one 'twist' along a
        displacement without rigid motion: 1/2 sum g^2/h over the others."""

        rng = np.random.default_rng(2)
        x = rng.standard_normal((3, 3))
        centred = x - x.mean(axis=0)
        rigid = np.array([np.tile(e, 3) for e in np.eye(3)] +
                         [np.cross(e, centred).reshape(-1) for e in np.eye(3)])
        inner = np.linalg.svd(rigid)[2][6:]
        stiff, force = np.array([0.02, 0.3, 0.5]), np.array([0.01, 0.02, -0.03])
        found = relaxed_jet(x, force @ inner, (inner.T * stiff) @ inner,
                            inner[:1], np.zeros((1, 9, 9)))
        assert abs(found[0][0] - 0.01) <= 1e-12
        assert abs(found[1][0, 0] - 0.02) <= 1e-12
        assert abs(found[2] - 0.5 * (0.02**2 / 0.3 + 0.03**2 / 0.5)) <= 1e-12
        stiff[2] = -0.5
        found = relaxed_jet(x, force @ inner, (inner.T * stiff) @ inner,
                            inner[:1], np.zeros((1, 9, 9)))
        assert found[2] == math.inf


# ------------------------------------------------------------------ the model

class TestModel:

    @both
    @pytest.mark.parametrize('start', [0.05, 0.6, 1.5])
    def test_the_rotation_from_one_datapoint(self, one, start):
        """With the right starting guess one datapoint gives the energy of
        the whole rotation; without the correction it does not."""

        name, molecule, assignment = one
        desc = _description(assignment, _guess(name, assignment))
        plain = _description(assignment, twist_energy=False)
        x0 = _start(assignment)
        x = _turned(assignment, x0, start)
        point, = _points(molecule, assignment, [start], [CURVE[name]], x0)
        assert desc.twist_energy.records[0]['source'] == 'library'
        assert desc.twist_energy.update([point])
        # not 0: the weak prior of the offset of the energies (50 kcal/mol)
        assert desc.twist_energy.misfit <= 1e-4
        known = _known(assignment, x, [CURVE[name]])
        error, without = [], []
        for angle in np.radians(np.arange(-180.0, 180.0, 20.0)):
            y = _turned(assignment, x, angle)
            truth = _known(assignment, y, [CURVE[name]])[0] * KCAL
            error.append(_model(desc, assignment, x, known, y)[0] - truth)
            without.append(_model(plain, assignment, x, known, y)[0] - truth)
        assert np.abs(error).max() <= 1e-4
        assert np.abs(without).max() >= 0.3

    @both
    def test_the_rotation_from_the_datapoints_alone(self, one):
        """Without a value in the library four datapoints are enough here."""

        name, molecule, assignment = one
        desc = _description(assignment)
        twists = [0.0, 0.7, 1.5, 2.4]
        points = _points(molecule, assignment, twists, [CURVE[name]])
        desc.twist_energy.update(points)
        assert desc.twist_energy.records[0]['source'] == 'datapoints'
        assert desc.twist_energy.n_used == 4
        phi = np.linspace(-np.pi, np.pi, 73)
        off = np.array([desc.twist_energy.energy([f]) -
                        _series(CURVE[name], f) for f in phi])
        assert np.abs(off - off.mean()).max() <= 0.1

    @both
    def test_exact_at_the_datapoint_and_g_h_and_key_unchanged(self, one):
        name, molecule, assignment = one
        desc = _description(assignment, _guess(name, assignment, 1.0))
        plain = _description(assignment, _guess(name, assignment, 1.0),
                             twist_energy=False)
        assert desc.key == plain.key
        points = _points(molecule, assignment, [0.4, 1.3], [CURVE[name]],
                         noise=2e-3)
        desc.twist_energy.update(points)
        x = _turned(assignment, _start(assignment), 0.4)
        known = _known(assignment, x, [CURVE[name]], noise=2e-3)
        p0, b, b2 = _plain(assignment.z_matrix, x, with_b2=True)
        for a, c in zip(desc.internal_derivatives(p0, b, b2, *known[1:]),
                        plain.internal_derivatives(p0, b, b2, *known[1:])):
            assert np.array_equal(a, c)
        energy, gradient = _model(desc, assignment, x, known, x)
        assert abs(energy - known[0] * KCAL) <= 1e-10
        assert np.abs(gradient - known[1]).max() <= 1e-9
        # the Hessian, along a few random directions
        rng = np.random.default_rng(8)
        eps = 1e-4
        for _ in range(3):
            u = rng.standard_normal(x.size)
            u /= np.linalg.norm(u)
            step = eps * u.reshape(x.shape)
            numeric = (_model(desc, assignment, x, known, x + step)[1] -
                       _model(desc, assignment, x, known, x - step)[1]) / (
                           2 * eps)
            assert np.abs(numeric - known[2] @ u).max() <= 1e-5

    @pytest.mark.parametrize('name', ['styrene', 'butadiene', 'hexatriene'])
    def test_the_gradient_by_finite_differences(self, name, request):
        molecule, assignment = request.getfixturevalue(name)
        n = len(assignment.rotors)
        curves = [CURVE['butadiene']] * n
        desc = _description(assignment)
        points = _points(molecule, assignment,
                         [[0.2] * n, [1.1] * n, [2.2] * n], curves)
        desc.twist_energy.update(points)
        x = _turned(assignment, _start(assignment), 0.2)
        known = _known(assignment, x, curves)
        y = _turned(assignment, x, 1.0) + 0.05 * np.random.default_rng(
            4).standard_normal(x.shape)
        gradient = _model(desc, assignment, x, known, y)[1]
        rng = np.random.default_rng(9)
        eps = 1e-4
        for _ in range(4):
            u = rng.standard_normal(x.size)
            u /= np.linalg.norm(u)
            step = eps * u.reshape(x.shape)
            numeric = (_model(desc, assignment, x, known, y + step)[0] -
                       _model(desc, assignment, x, known, y - step)[0]) / (
                           2 * eps * KCAL)
            assert abs(numeric - gradient @ u) <= 1e-7


# ------------------------------------------------------------------ two rotors

class TestTwoRotors:

    @staticmethod
    def _two_rotor_context(assignment):
        a, b = (r['class'] for r in rotor_records(assignment))
        return f'two_rotor_cos:{a}|{b}'

    def test_the_mixed_terms_replace_two_rotor(self, hexatriene):
        _, assignment = hexatriene
        context = self._two_rotor_context(assignment)
        on = _description(assignment, two_rotor=context)
        off = _description(assignment, twist_energy=False, two_rotor=context)
        without = _description(assignment, twist_energy=False,
                               two_rotor=context, couplings_off=['two_rotor'])
        assert {t.kind for t in off.couplings.terms} == {'two_rotor'}
        assert on.couplings_off == ['two_rotor'] and on.couplings is None
        assert on.key == without.key != off.key
        mixed = [t for t in on.twist_energy.terms if t[0] != 'single']
        assert mixed == [(s, k, l) for s in ('cos', 'sin') for k in (1, 2)
                         for l in (1, 2)]

    def test_a_coupled_rotation(self, hexatriene):
        """Datapoints on a grid of both twists give a rotation energy with a
        term of both; one rotor turned, the other, and both."""

        molecule, assignment = hexatriene
        curves = [CURVE['butadiene'], {2: -2.0, 4: 0.3}]
        grid = np.linspace(0.0, 2.0 * np.pi, 5, endpoint=False)
        desc = _description(assignment)
        points = _points(molecule, assignment,
                         [(a, b) for a in grid for b in grid], curves,
                         mixed=0.1)
        desc.twist_energy.update(points)
        assert desc.twist_energy.misfit <= 1.0
        x = _start(assignment)
        known = _known(assignment, x, curves, mixed=0.1)
        for a, b in ((1.0, 0.0), (0.0, 1.7), (0.9, 2.3), (-2.0, 0.6)):
            y = _turned(assignment, _turned(assignment, x, a), b, 1)
            truth = _known(assignment, y, curves, mixed=0.1)[0] * KCAL
            assert abs(_model(desc, assignment, x, known, y)[0] -
                       truth) <= 0.1


# ------------------------------------------------------------------ the library

class TestTheBlock:

    def test_validator(self, styrene):
        _, assignment = styrene
        good = _library_data(_guess('styrene', assignment))
        assert library_problems(good) == []
        assert library_problems(_library_data()) == []

        def problems(change):
            data = copy.deepcopy(good)
            context, item = next(iter(
                data['twist_energy']['contexts'].items()))
            change(data['twist_energy'], context, item)
            data['content_sha256'] = content_sha256(data)
            return library_problems(data)

        def renamed(block, context, item, new):
            block['contexts'] = {new: item}

        changes = [
            lambda b, c, i: b.update(unit='kJ/mol'),
            lambda b, c, i: b.update(extra=1),
            lambda b, c, i: renamed(b, c, i, 'bond:ca-ce'),
            lambda b, c, i: renamed(b, c, i, 'angle:ca-ca-ce|crowding:0'),
            lambda b, c, i: i.update(support=0),
            lambda b, c, i: i['terms'].update({'0': {'mean': 1., 'width': 1.}}),
            lambda b, c, i: i['terms'].update({'2': {'mean': 1.0}}),
            lambda b, c, i: i['terms'].update({'2': {'mean': 1., 'width': 0.}}),
            lambda b, c, i: i['terms'].update({'2': {'width_no_side': 1.0}}),
            lambda b, c, i: i['terms'].update(
                {'2': {'mean': math.nan, 'width': 1.0}}),
        ]
        for number, change in enumerate(changes):
            found = problems(change)
            assert found and all('twist_energy' in str(x) for x in found), \
                number

    def test_the_block_is_part_of_the_content_hash(self, styrene):
        _, assignment = styrene
        with_block = _library_data(_guess('styrene', assignment))
        assert with_block['content_sha256'] != \
            _library_data()['content_sha256']

    def test_lookup(self, styrene):
        _, assignment = styrene
        library = _library(_guess('styrene', assignment))
        bond = rotor_records(assignment)[0]['class']
        assert library.lookup_twist_energy(bond, 0)['support'] == 5
        assert library.lookup_twist_energy(bond, 1) is None
        assert library.lookup_twist_energy('bond:c3-c3', 0) is None
        assert _library().lookup_twist_energy(bond, 0) is None

    def test_the_starting_guess(self, butadiene):
        """The library's mean with the sign of the side for odd k; an unknown
        side takes width_no_side; a term it does not hold 0 +- 4/k^2."""

        _, assignment = butadiene
        block = {'unit': 'kcal/mol', 'contexts': _context_of(assignment, {
            '1': {'mean': 1.5, 'width': 0.2, 'width_no_side': 1.7},
            '2': {'mean': -2.0, 'width': 0.3}})}
        library = _library(block)
        twist = TwistEnergy(library, assignment)
        for side in (1.0, -1.0, 0.0):
            twist.records[0]['side'] = side
            twist._set_prior(library)
            assert twist.prior_mean.tolist() == [1.5 * side, -2.0] + [0.0] * 4
            assert np.allclose(twist.prior_width, [
                0.2 if side else 1.7, 0.3, 4 / 9, 4 / 16, 4 / 25, 4 / 36])


# ------------------------------------------------------------------ the fit

class TestTheFit:

    def test_it_follows_the_datapoints(self, styrene):
        molecule, assignment = styrene
        twist = TwistEnergy(_library(), assignment)
        points = _points(molecule, assignment, [0.0, 0.8, 1.5],
                         [CURVE['styrene']])
        assert twist.update(points[:2])
        first = twist.coefficients.copy()
        assert not twist.update(list(points[:2]))
        assert twist.update(points) and twist.n_fits == 2
        assert not np.array_equal(first, twist.coefficients)
        again = TwistEnergy(_library(), assignment)
        again.update(points)
        assert np.array_equal(again.coefficients, twist.coefficients)
        assert twist.update(None) and twist.n_points == 0
        assert np.allclose(twist.coefficients, twist.prior_mean)

    def test_a_datapoint_that_is_not_relaxed_is_left_out(self, styrene):
        molecule, assignment = styrene
        good = _points(molecule, assignment, [0.0, 1.5], [CURVE['styrene']])
        hot, = _points(molecule, assignment, [0.7], [CURVE['styrene']],
                       noise=0.05)
        hot.point_label = 'hot'
        twist = TwistEnergy(_library(), assignment)
        assert twist.jet(hot)[4] > RELAXATION_LIMIT
        twist.update(good)
        curve = twist.coefficients.copy()
        twist.update(good + [hot])
        assert twist.left_out == ['hot'] and twist.n_used == 2
        assert np.array_equal(curve, twist.coefficients)
        assert any('hot' in w for w in twist.warnings())
        assert any('hot' in line for line in twist.text())
        json.dumps(twist.report())

    def test_the_misfit_warning(self, styrene):
        """Two datapoints at the same twist with different energies: no curve
        of the twist fits both."""

        molecule, assignment = styrene
        points = _points(molecule, assignment, [0.3, 0.3],
                         [CURVE['styrene']])
        twist = TwistEnergy(_library(), assignment)
        twist.update(points)
        assert twist.misfit <= 1.0 and twist.warnings() == []
        moved = copy.copy(points[1])
        moved.energy = moved.energy + 1.0 / KCAL
        moved.twist_jet = None
        twist.update([points[0], moved])
        assert twist.misfit > MISFIT_WARNING
        assert any('poorly' in w for w in twist.warnings())


# ------------------------------------------------------------------ the setting

@pytest.fixture
def wired():
    assert not wiring.is_switched_on()
    with wiring.msi_library_wiring():
        yield
    assert not wiring.is_switched_on()


@pytest.fixture(scope='module')
def files(tmp_path_factory, styrene, hexatriene):
    """A library file (no two_rotor contexts of ethanol: styrene's block and
    hexatriene's two_rotor) and a database without a record per molecule."""

    folder = tmp_path_factory.mktemp('twist_energy')
    context = TestTwoRotors._two_rotor_context(hexatriene[1])
    path = folder / 'library.json'
    path.write_text(json.dumps(_library_data(
        _guess('styrene', styrene[1], 1.0), context)))
    out = {'library': str(path)}
    for name, (molecule, assignment), twists, curves in (
            ('styrene', styrene, [0.1, 0.7, 1.5], [CURVE['styrene']]),
            ('hexatriene', hexatriene, [(0.1, 0.2), (1.2, 0.1), (0.3, 1.4)],
             [CURVE['butadiene']] * 2)):
        out[name] = str(folder / f'{name}.h5')
        for point in _points(molecule, assignment, twists, curves):
            point.write_hdf5(out[name], point.point_label)
    return out


def _computed(files, name, made, geometry, database=None, **options):
    settings = dict(SETTINGS, imforcefield_file=database or files[name])
    wiring.use_msi_library(settings, files['library'], **options)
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


@pytest.mark.usefixtures('wired')
class TestTheSetting:

    def test_off_by_default(self, files, styrene):
        assert workflow.DEFAULTS['description_twist_energy'] is False
        geometry = _at(styrene, 0.5)
        default = _computed(files, 'styrene', styrene, geometry)
        off = _computed(files, 'styrene', styrene, geometry,
                        twist_energy=False)
        on = _computed(files, 'styrene', styrene, geometry, twist_energy=True)
        assert default._get_row_description().twist_energy is None
        assert _result(default)[0] == _result(off)[0] != _result(on)[0]
        assert np.array_equal(_result(default)[1], _result(off)[1])
        assert default._get_row_description().key == \
            on._get_row_description().key
        del default, off, on

    def test_the_driver_fits_and_reports(self, files, styrene):
        driver = _computed(files, 'styrene', styrene, _at(styrene, 0.5),
                           twist_energy=True)
        desc = driver._get_row_description()
        assert desc.twist_energy.n_fits == 1 and desc.twist_energy.n_used == 3
        assert desc.driver_report['twist_energy']['n_datapoints'] == 3
        driver.compute(_at(styrene, 0.9))
        assert desc.twist_energy.n_fits == 1
        # a datapoint less: a new curve
        driver.qm_data_points = driver.qm_data_points[:2]
        driver.compute(_at(styrene, 0.9))
        assert desc.twist_energy.n_fits == 2 and desc.twist_energy.n_used == 2
        report = workflow.describe_driver(driver, print_report=False)
        assert 'twist energy: on' in report['text']
        del driver, desc

    def test_refusals(self, files, styrene):
        with pytest.raises(VeloxChemError, match='twist_energy'):
            wiring.use_msi_library(dict(SETTINGS), files['library'],
                                   twist_energy=1)
        driver = _driver(styrene[1].z_matrix, styrene[0], dict(
            SETTINGS, imforcefield_file=files['styrene']))
        with pytest.raises(VeloxChemError, match='needs a library'):
            driver.update_settings({'description_twist_energy': True})
            driver.compute(_at(styrene, 0.5))
        del driver

    def test_a_generator_and_its_settings(self, files, styrene, tmp_path,
                                          monkeypatch):
        monkeypatch.chdir(tmp_path)
        generator = _generator(monkeypatch)
        wiring.use_msi_library(generator, files['library'], twist_energy=True)
        assert generator.description_twist_energy is True
        assert generator._check_user_settings() == []
        generator.set_up_the_system(styrene[0])
        for settings in (generator.states_interpolation_settings[0],
                         generator.sampling_states_interpolation_settings[0]):
            assert settings['description_twist_energy'] is True
        summary = workflow.library_summary(generator, styrene[0],
                                           print_report=False)
        assert any('twist energy: on' in x for x in summary['text'])
        del generator

    def test_the_database_record(self, files, styrene, tmp_path):
        """Written only if on (a record made without it does not change);
        reading it under the other choice is a warning."""

        molecule, assignment = styrene
        for on in (True, False):
            settings = dict(SETTINGS)
            wiring.use_msi_library(settings, files['library'],
                                   twist_energy=on)
            point = InterpolationDatapoint(assignment.z_matrix)
            made, = _points(molecule, assignment, [0.1], [CURVE['styrene']])
            point.update_settings(settings)
            for name in ('cartesian_coordinates', 'inv_sqrt_masses', 'energy',
                         'gradient', 'hessian', 'confidence_radius'):
                setattr(point, name, getattr(made, name))
            point.transform_gradient_and_hessian()
            database = tmp_path / f'{on}.h5'
            point.write_hdf5(str(database), 'point_1')
            record = workflow.read_library_record(database)
            assert record.get('twist_energy') is (True if on else None)

            lines = []
            other = InterpolationDatapoint(assignment.z_matrix)
            reader = dict(SETTINGS)
            wiring.use_msi_library(reader, files['library'],
                                   twist_energy=not on)
            other.update_settings(reader)
            other.ostream = _Lines(lines)
            other.read_hdf5(str(database), 'point_1')
            assert any('twist_energy' in x for x in lines)
            del point, other


class _Lines:
    def __init__(self, lines):
        self.lines = lines

    def print_warning(self, text):
        self.lines.append(text)

    print_info = print_line = print_header = print_block = print_warning

    def print_blank(self):
        pass

    def flush(self):
        pass

    def get_state(self):
        return True


# ------------------------------------------------------------------ the QM check

@pytest.mark.usefixtures('wired')
class TestTheQMCheck:

    @pytest.mark.parametrize('name', ['styrene', 'hexatriene'])
    def test_the_log(self, name, files, request, tmp_path):
        """'without' is a driver with the option off (also for two rotors,
        where two_rotor acts again), and the running driver is not touched."""

        made = request.getfixturevalue(name)
        database = tmp_path / 'im_database.h5'
        database.write_bytes(open(files[name], 'rb').read())
        for number, angle in enumerate((0.5, 1.9)):
            geometry = _at(made, angle)
            on = _computed(files, name, made, geometry, str(database),
                           twist_energy=True)
            off = _computed(files, name, made, geometry, str(database))
            before = _result(on)
            points = list(on.qm_data_points)
            keys = [p.described_key for p in points]
            weights = dict(on.weights)
            energy, gradient = -0.01, np.full(before[1].shape, 1e-3)
            entry = workflow.twist_energy_check(on, geometry, energy, gradient)
            for part, result in (('with_correction', before),
                                 ('without_correction', _result(off))):
                assert abs(entry[part]['energy_error_kcal_per_mol'] -
                           (result[0] - energy) * KCAL) <= 1e-9
                rmsd = np.sqrt(np.mean((result[1] - gradient)**2))
                assert abs(
                    entry[part]['gradient_rmsd_kcal_per_mol_per_angstrom'] -
                    rmsd * KCAL / 0.529177210903) <= 1e-6
            assert entry['with_correction'] != entry['without_correction']
            after = _result(on)
            assert after[0] == before[0]
            assert np.array_equal(after[1], before[1])
            assert all(a is b for a, b in zip(points, on.qm_data_points))
            assert [p.described_key for p in points] == keys
            assert dict(on.weights) == weights
            assert on.description_twist_energy is True
            on.compute(geometry)
            assert _result(on)[0] == before[0]
            logged = workflow.twist_energy_check_file(
                database).read_text().splitlines()
            assert len(logged) == number + 1
            assert json.loads(logged[-1]) == entry
            del on, off

    def test_nothing_without_the_correction(self, files, styrene):
        geometry = _at(styrene, 0.5)
        driver = _computed(files, 'styrene', styrene, geometry)
        assert workflow.twist_energy_check(driver, geometry, 0.0,
                                           np.zeros((16, 3))) is None
        assert not workflow.twist_energy_check_file(files['styrene']).exists()
        del driver

    @pytest.mark.parametrize('on', [True, False])
    def test_the_check_of_a_construction(self, on, files, styrene, tmp_path,
                                         monkeypatch):
        """IMDatabasePointCollecter.point_correlation_check with a made-up QM
        result: the same decision, and the log only with the correction."""

        from veloxchem.imdatabasepointcollecter import IMDatabasePointCollecter

        monkeypatch.chdir(tmp_path)
        database = tmp_path / 'im_database.h5'
        database.write_bytes(open(files['styrene'], 'rb').read())
        geometry = _at(styrene, 0.5)
        driver = _computed(files, 'styrene', styrene, geometry, str(database),
                           twist_energy=on)
        energy, gradient = _result(driver)
        lines = []
        collecter = IMDatabasePointCollecter()
        collecter.ostream = driver.ostream = _Lines(lines)
        collecter.sampling_enabled = False
        collecter.roots_to_follow = [0]
        collecter.current_state = 0
        collecter.drivers = {'gs': (None, None)}
        collecter.basis_set_label = {'gs': 'def2-svp'}
        collecter.impes_drivers = {0: driver}
        collecter.energy_threshold = collecter.gradient_rmsd_thrsh = 1.0
        collecter.use_opt_confidence_radius = (False,)
        collecter.confidence_radius_optimized = True
        collecter.allowed_molecules = {0: {
            'molecules': [], 'im_energies': [], 'qm_energies': [],
            'qm_gradients': []}}
        collecter.last_added = 0
        collecter._compute_energy = lambda *a: ([energy + 1e-3], None, None)
        collecter._compute_gradient = lambda *a: [gradient + 1e-4]
        written = []
        collecter.write_qm_energy_determined_points_h5 = \
            lambda *a: written.append(a)
        collecter.point_correlation_check(geometry)
        assert collecter.add_a_point is False and len(written) == 1
        assert _result(driver)[0] == energy
        log = workflow.twist_energy_check_file(database)
        assert log.exists() is on
        assert any('Twist-energy correction' in str(x) for x in lines) is on
        if on:
            entry = json.loads(log.read_text())
            assert abs(entry['with_correction']['energy_error_kcal_per_mol'] +
                       1e-3 * KCAL) <= 1e-9
        del collecter, driver
