"""
The MSI class library in VeloxChem's own workflow (stages S5 and S5b,
imlibraryworkflow): the setting description_library through
InterpolationDriver, IMForceFieldGenerator and OpenMMIMDynamics; the refusal
of R's switches; the database's library record (written only with a library,
refused under another library unless overridden); compare_descriptions (zero
error at a datapoint that is not held out); the rows of the user's answer 2
(c) (the plain angle shape on R angle rows where R's floor would act); the
rotatable bonds and their source.

Stage S5b: the settings reach VeloxChem through the wiring of
imlibrarywiring (run-time wrappers, switched on by an explicit call). Every
test here runs with the wiring switched on (the fixture wired; the module's
databases are written inside msi_library_wiring) and switched off again
after it; the generator gets its library through the entry point
use_msi_library. The switch itself, the entry points, the study's class
patch and the drift check are tested in test_im_library_wiring.py.

Everything is built in this file: small molecules from xyz strings, a small
library and small databases written into pytest's temporary folders. No QM:
the partial charges come from Molecule.get_partial_charges, gradients and
Hessians are made up.
"""

import copy
import json
import math
from pathlib import Path

import h5py
import numpy as np
import pytest

from veloxchem.molecule import Molecule
from veloxchem.outputstream import OutputStream
from veloxchem.errorhandler import VeloxChemError
from veloxchem.interpolationdatapoint import InterpolationDatapoint
from veloxchem.interpolationdriver import InterpolationDriver
from veloxchem.imrowdescription import RowDescription
from veloxchem.imclassassignment import assign_classes
from veloxchem.imclasslibrary import (MSIClassLibrary, FAMILIES,
                                      content_sha256)
from veloxchem.imlibraryrowdescription import LibraryRowDescription
import veloxchem.imlibraryworkflow as workflow
import veloxchem.imlibrarywiring as wiring

ETHANOL_XYZ = """9

C   -0.661535066309   1.128097375722   1.298956571720
C    0.160830459103  -0.078956848612   0.840928833654
O   -0.545706317697  -1.293534712398   0.947688936392
H   -1.201152069039   1.577440238953   0.467697680596
H   -0.006154222315   1.890329398828   1.712599756591
H   -1.363731740381   0.823716932687   2.070509517949
H    1.028694858953  -0.210814780197   1.491718794709
H    0.521388572669   0.070466580703  -0.186332296889
H   -1.346953592312  -1.233309727019   0.415095469234
"""

SETTINGS = {'interpolation_type': 'shepard', 'weightfunction_type': 'cartesian',
            'exponent_p': 8, 'exponent_q': 4, 'confidence_radius': 0.5,
            'use_inverse_bond_length': True, 'use_eq_bond_length': False,
            'use_tc_weights': False, 'use_mass_weight': True}


def _molecule(xyz):
    molecule = Molecule.read_xyz_string(xyz)
    molecule.set_charge(0)
    molecule.set_multiplicity(1)
    return molecule


def _context(k, support=2):
    return {'form': 'constant', 'constants': {'k': float(k)},
            'support': support, 'fit': {}}


def _law(key, form, constants, entry_features=(), new_context_form=None):
    return {'key': key, 'form': form, 'constants': constants,
            'entry_features': list(entry_features), 'n_forms': 1,
            'new_context_form': new_context_form, 'fit': {}, 'pysr': None}


def _entry(family, constants, log_weight, base='one', support=5):
    return {'family': family, 'constants': constants,
            'log_weight': log_weight, 'weight_base': base,
            'support': support, 'fit': {}}


def _library_dict(library_id='unit-test-workflow-v1', ab=0.3):
    """A small library for ethanol (types c3, oh, hc, h1, ho) with couplings
    of every kind."""

    kinds = {
        'two_rotor': {'status': 'constant', 'unseen': 0.0,
                      'two_rotor_fallback': 'cos', 'contexts': {
                          'two_rotor_cos:bond:c3-c3|bond:c3-oh': _context(0.02),
                          'two_rotor_cos:bond:c3-oh|bond:c3-c3':
                              _context(-0.015)}},
        'rotor_bond': {'status': 'constant', 'unseen': 0.0, 'contexts': {
            'rotor_bond:bond:c3-c3': _context(-0.01),
            'rotor_bond:bond:c3-oh': _context(0.012)}},
        'rotor_angle': {'status': 'law', 'contexts': {
            'rotor_angle:bond:c3-c3|angle:c3-c3-oh':
                {'form': 'linear_abs_sin'}},
            'law': _law('law:rotor_angle', 'linear_abs_sin',
                        {'c1': 0.09, 'c2': -0.24},
                        new_context_form='linear_abs_sin')},
        'pair:ab': {'status': 'constant', 'unseen': 0.0, 'contexts': {
            'pair:ab:angle:c3-c3-oh|bond:c3-oh': _context(ab)}},
        'pair:bb': {'status': 'law', 'contexts': {
            'pair:bb:bond:c3-c3|bond:c3-oh': {'features': {'in_ring_a': 0.0}}},
            'law': _law('law:pair:bb', 'linear_in_ring_p0',
                        {'c1': 0.015, 'c2': -0.0135}, ['in_ring_a'],
                        'linear_in_ring_p0')},
    }
    library = {
        'schema': 'msi-class-library/1', 'library_id': library_id,
        'status': 'experimental',
        'description': 'a small library for the unit tests',
        'content_sha256': '',
        'typing': {'scheme': 'GAFF types, no QM', 'rows': 'z-matrix',
                   'class_keys': 'canonical'},
        'units': {'length': 'bohr', 'angle': 'radian', 'energy': 'hartree'},
        'key_scheme': 'gaff', 'fallback_chain': ['specific', 'R'],
        'provenance': {
            'study': 'unit test',
            'theta': {'file': 'none', 'sha256': '0' * 64, 'theta_id': 't',
                      'description_sha256': '1' * 64, 'schema_version': 1,
                      'arm': None, 'prior': None, 'parents_block': False,
                      'ties': False, 'key_scheme': 'gaff'},
            'fit_set': {'n_molecules': 1, 'reference': 'none'}},
        'families': {name: {k: FAMILIES[name][k]
                            for k in ('kind', 'constants', 'd')}
                     for name in FAMILIES},
        'classes': {
            'bond:c3-c3': _entry('bond_power', {'n': -1.7}, 0.3),
            'bond:c3-oh': _entry('bond_power', {'n': -1.2}, 0.1, 'inv_r0_sq'),
            'angle:c3-c3-oh': _entry('angle_mix', {'a': 0.4}, 0.2),
            'proper:hc-c3-c3-oh': _entry('proper_2sin', {}, -0.3)},
        'parents': {'source': None, 'groups': {}},
        'class_features': {'bond:c3-oh': {'in_ring': 0.0}},
        'rotors': {'family': 'rotor_qm',
                   'fallback': {'family': 'rotor_b1', 'threshold': 0.5},
                   'deviation': 'difference', 'unwrap': True,
                   'log_weight_new': 0.0, 'source_new': 'incumbent',
                   'periodicity': 'lcm', 'overrides_allowed': True},
        'members': {'rule': 'ordered_graph_stereo', 'molecules': {}},
        'couplings': {'order': ['two_rotor', 'rotor_bond', 'rotor_angle',
                                'pair:ab', 'pair:bb'], 'kinds': kinds},
        'guards': {'g7_bond_bohr': 0.3, 'g7_angle_deg': 20.0,
                   'g7_rotor_deg': 20.0,
                   'g7_mode': 'worst_case_once_per_molecule',
                   'g7_margin': 1e-6, 'inverse': 'the rank guard'},
        'support': {'trusted_min': 3},
    }
    library['content_sha256'] = content_sha256(library)
    return library


def _write_library(path, library):
    path.write_text(json.dumps(library, indent=1, sort_keys=True))
    return str(path)


def _symmetry(z_matrix, n_atoms):
    start = len(z_matrix['bonds']) + len(z_matrix['angles'])
    atoms = list(range(n_atoms))
    return [atoms, [], [], atoms, [], [], [], {}, [],
            [start, start + len(z_matrix['dihedrals'])]]


def _inv_sqrt(molecule):
    return 1.0 / np.sqrt(np.repeat(molecule.get_masses(), 3))


def _datapoint(z_matrix, molecule, coordinates, energy, gx, hx, settings):
    """A datapoint as IMForceFieldGenerator builds it (mass-weighted Cartesian
    gradient and Hessian, VeloxChem's internal g and H), from made-up data."""

    inv = _inv_sqrt(molecule)
    point = InterpolationDatapoint(z_matrix)
    point.update_settings(settings)
    point.cartesian_coordinates = np.array(coordinates, dtype=float)
    point.inv_sqrt_masses = inv
    point.energy = float(energy)
    point.gradient = (inv * gx).reshape(-1, 3)
    point.hessian = (inv[:, None] * hx) * inv[None, :]
    point.transform_gradient_and_hessian()
    point.confidence_radius = 0.5
    return point


def _write_database(path, z_matrix, molecule, settings, n=4, seed=3):
    """n made-up datapoints of the molecule (start geometry and small
    perturbations) written with write_hdf5."""

    rng = np.random.default_rng(seed)
    x0 = molecule.get_coordinates_in_bohr()
    n3 = x0.size
    labels = []
    for k in range(n):
        x = x0 + (0.0 if k == 0 else 0.08) * rng.standard_normal(x0.shape)
        a = rng.standard_normal((n3, n3))
        hx = 0.05 * (a @ a.T) / n3 + 0.3 * np.eye(n3)
        gx = 0.01 * rng.standard_normal(n3)
        point = _datapoint(z_matrix, molecule, x, -154.0 + 0.01 * k, gx, hx,
                           settings)
        label = f'point_{k + 1}'
        point.write_hdf5(str(path), label)
        labels.append(label)
    return labels


def _driver(z_matrix, molecule, settings):
    driver = InterpolationDriver(z_matrix)
    driver.ostream.mute()
    driver.update_settings(settings)
    driver.impes_coordinate.inv_sqrt_masses = _inv_sqrt(molecule)
    driver.symmetry_information = _symmetry(z_matrix, len(molecule.get_labels()))
    return driver


def _geometry(molecule, scale, seed):
    x = molecule.get_coordinates_in_bohr()
    x = x + scale * np.random.default_rng(seed).standard_normal(x.shape)
    out = Molecule(molecule.get_labels(), x, 'bohr')
    out.set_charge(0)
    out.set_multiplicity(1)
    return out


def _quiet(point_or_driver):
    point_or_driver.ostream = OutputStream(None)
    return point_or_driver


@pytest.fixture(scope='module')
def ethanol():
    return _molecule(ETHANOL_XYZ)


@pytest.fixture(scope='module')
def z_matrix(ethanol):
    return assign_classes(ethanol).z_matrix


@pytest.fixture(scope='module')
def files(tmp_path_factory, ethanol, z_matrix):
    folder = tmp_path_factory.mktemp('workflow')
    lib_a = _write_library(folder / 'lib_a.json', _library_dict())
    changed = _library_dict(ab=0.31)
    lib_b = _write_library(folder / 'lib_b.json', changed)
    plain_db = folder / 'plain.h5'
    labels = _write_database(plain_db, z_matrix, ethanol, SETTINGS)
    lib_db = folder / 'with_library.h5'
    with wiring.msi_library_wiring():
        _write_database(lib_db, z_matrix, ethanol,
                        dict(SETTINGS, description_library=lib_a))
    assert not wiring.is_switched_on()
    return {'folder': folder, 'lib_a': lib_a, 'lib_b': lib_b,
            'plain_db': str(plain_db), 'lib_db': str(lib_db),
            'labels': labels}


@pytest.fixture(autouse=True)
def wired():
    """The wiring switched on for each test, and off again after it. Since
    S5c switching off is refused while objects with a library are alive: a
    test must not leave any (the refusal fails its teardown); the wiring is
    then switched off with force, so that the next test starts clean."""

    assert not wiring.is_switched_on()
    with wiring.msi_library_wiring():
        try:
            yield
        finally:
            if wiring.is_switched_on():
                try:
                    wiring.switch_off()
                except VeloxChemError:
                    import warnings
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore', RuntimeWarning)
                        wiring.switch_off(force=True)
                    raise
    assert not wiring.is_switched_on()


class TestTheSetting:

    def test_the_driver_uses_the_library(self, ethanol, z_matrix, files):
        settings = dict(SETTINGS, imforcefield_file=files['plain_db'],
                        description_library=files['lib_a'])
        driver = _driver(z_matrix, ethanol, settings)
        assert driver.uses_row_description()
        geometry = _geometry(ethanol, 0.05, 11)
        driver.compute(geometry)
        desc = driver._get_row_description()
        assert isinstance(desc, LibraryRowDescription)
        lib = MSIClassLibrary(files['lib_a'], ostream=OutputStream(None))
        assert desc.key[0] == 'library' and desc.key[1] == lib.content_sha256
        assert desc.key[4].startswith('couplings:on:g7=scale')
        assert {p.described_key for p in driver.qm_data_points} == {desc.key}
        # built once: the same object at the next compute
        driver.compute(_geometry(ethanol, 0.05, 12))
        assert driver._get_row_description() is desc
        report = desc.driver_report
        assert report['rotatable_bonds_source'] == workflow.MM_RULE
        assert report['typing_geometry'] == 'the molecule of the first compute'
        # the same as the description activated on a driver instance, typed
        # at the geometry of the first compute
        activated = LibraryRowDescription.from_molecule(lib, geometry, z_matrix)
        assert activated.key == desc.key
        other = _driver(z_matrix, ethanol, dict(
            SETTINGS, imforcefield_file=files['plain_db']))
        other.uses_row_description = lambda: True
        other._get_row_description = lambda: activated
        driver.compute(geometry)
        other.compute(geometry)
        assert driver.impes_coordinate.energy == other.impes_coordinate.energy
        assert np.array_equal(driver.impes_coordinate.gradient,
                              other.impes_coordinate.gradient)

    def test_settings_g7_couplings_and_rotatable_bonds(self, ethanol, z_matrix,
                                                       files):
        settings = dict(SETTINGS, imforcefield_file=files['plain_db'],
                        description_library=files['lib_a'],
                        description_g7='record', description_couplings=False,
                        description_rotatable_bonds=[[0, 1]],
                        description_typing_xyz=ethanol.get_coordinates_in_bohr())
        driver = _driver(z_matrix, ethanol, settings)
        driver.compute(_geometry(ethanol, 0.05, 13))
        desc = driver._get_row_description()
        assert desc.key[4] == 'couplings:off' and desc.g7_mode == 'record'
        assert [list(r.bond) for r in desc.rotors] == [[0, 1]]
        assert desc.driver_report['rotatable_bonds'] == [[0, 1]]
        assert desc.driver_report['rotatable_bonds_source'].startswith(
            'setting')
        assert desc.driver_report['typing_geometry'] == ('setting '
                                                         'description_typing_xyz')
        with pytest.raises(VeloxChemError, match='typing_xyz'):
            driver.update_settings({'description_typing_xyz': [[0.0, 1.0]]})
        report = workflow.describe_driver(driver, print_report=False)
        assert report['rotatable_bonds']['source'].startswith('setting')
        assert any(line.startswith('rotatable bonds (1-based): 1-2;')
                   for line in report['text'])
        with pytest.raises(VeloxChemError, match='description_g7'):
            driver.update_settings({'description_g7': 'clip'})

    def test_no_library_nothing_new(self, ethanol, z_matrix, files):
        driver = _driver(z_matrix, ethanol, dict(
            SETTINGS, imforcefield_file=files['plain_db']))
        assert not driver.uses_row_description()
        assert not hasattr(driver, 'description_library')
        driver.compute(_geometry(ethanol, 0.05, 14))
        assert driver.row_description is None
        assert {p.described_key for p in driver.qm_data_points} == {None}
        with h5py.File(files['plain_db'], 'r') as h5f:
            assert workflow.RECORD_ATTR not in h5f.attrs
        point = InterpolationDatapoint(z_matrix)
        point.update_settings(SETTINGS)
        assert not hasattr(point, 'description_library')

    def test_r_switches_and_eq_bonds_are_refused(self, ethanol, z_matrix,
                                                  files):
        for extra in ({'bond_rule': True}, {'angle_rule': True},
                      {'exo_sat_lever': True}, {'bond_scale': 2.0},
                      {'rotor_form': 'b1'}):
            with pytest.raises(VeloxChemError, match="R's switches"):
                _driver(z_matrix, ethanol, dict(
                    SETTINGS, description_library=files['lib_a'], **extra))
        with pytest.raises(VeloxChemError, match='use_eq_bond_length'):
            _driver(z_matrix, ethanol, dict(
                SETTINGS, description_library=files['lib_a'],
                use_inverse_bond_length=False, use_eq_bond_length=True))
        with pytest.raises(VeloxChemError, match='does not exist'):
            _driver(z_matrix, ethanol, dict(
                SETTINGS, description_library=str(files['folder'] / 'no.json')))


class _NoQM:
    """A stand-in for the QM drivers of IMForceFieldGenerator: no compute
    method, so the generator cannot run QM with it."""

    def __init__(self, *args, **kwargs):
        pass


def _generator(monkeypatch):
    import veloxchem.imforcefieldgenerator as generator_module

    with monkeypatch.context() as patch:
        for name in ('XtbDriver', 'XtbGradientDriver', 'XtbHessianDriver'):
            patch.setattr(generator_module, name, _NoQM)
        generator = generator_module.IMForceFieldGenerator(_NoQM())
    generator.ostream.mute()
    generator.add_conformal_structures = False
    return generator


class TestThroughTheGeneratorAndTheDynamics:

    def test_the_generator_passes_the_setting(self, ethanol, files, tmp_path,
                                              monkeypatch):
        generator = _generator(monkeypatch)
        wiring.use_msi_library(generator, files['lib_a'], g7='record')
        monkeypatch.chdir(tmp_path)
        generator.set_up_the_system(ethanol, exclude_rot_bonds=[(2, 3)])
        settings = generator.states_interpolation_settings[0]
        lib_a = str(Path(files['lib_a']).resolve())
        assert settings['description_library'] == lib_a
        assert settings['description_g7'] == 'record'
        assert settings['description_rotatable_bonds'] == [[0, 1]]
        assert np.array_equal(settings['description_typing_xyz'],
                              ethanol.get_coordinates_in_bohr())
        json.dumps(settings)
        assert generator.all_rotatable_bonds == [(0, 1)]
        assert (generator.sampling_states_interpolation_settings[0][
            'description_library'] == lib_a)
        assert generator._check_user_settings() == []
        # a datapoint of the construction (as the generator builds it)
        z = generator.roots_z_matrix[0]
        point = InterpolationDatapoint(z)
        point.update_settings(settings)
        assert point.description_library == lib_a
        assert point.description_rotatable_bonds == [(0, 1)]

    def test_the_generator_refuses_r_switches_before_qm(self, ethanol, files,
                                                        tmp_path, monkeypatch):
        generator = _generator(monkeypatch)
        wiring.use_msi_library(generator, files['lib_a'])
        generator.bond_rule = True
        monkeypatch.chdir(tmp_path)
        with pytest.raises(VeloxChemError, match="R's switches"):
            generator.set_up_the_system(ethanol)
        # the entry point refuses it too, before anything is set
        other = _generator(monkeypatch)
        other.bond_rule = True
        with pytest.raises(VeloxChemError, match="R's switches"):
            wiring.use_msi_library(other, files['lib_a'])
        assert not hasattr(other, 'description_library')

    def test_the_generator_without_a_library(self, ethanol, tmp_path,
                                             monkeypatch):
        generator = _generator(monkeypatch)
        monkeypatch.chdir(tmp_path)
        generator.set_up_the_system(ethanol)
        settings = generator.states_interpolation_settings[0]
        assert not any(key.startswith('description_') for key in settings)

    def test_the_dynamics_passes_the_setting(self, ethanol, files):
        from veloxchem.openmmimdynamics import OpenMMIMDynamics

        settings = dict(SETTINGS, imforcefield_file=files['lib_db'],
                        description_library=files['lib_a'])
        dynamics = OpenMMIMDynamics()
        dynamics.ostream.mute()
        dynamics.use_symmetry = False
        dynamics.set_up_the_system(ethanol, {0: settings})
        # what run_immm does before the MD steps (driver, datapoints)
        dynamics.interpolation_settings = {0: settings}
        dynamics.roots_to_follow = [0]
        dynamics.qm_data_point_dict = {0: []}
        dynamics.qm_symmetry_datapoint_dict = {0: {}}
        dynamics.sorted_state_spec_im_labels = {0: []}
        driver = InterpolationDriver(dynamics.roots_z_matrix[0])
        driver.ostream.mute()
        driver.update_settings(settings)
        inv = _inv_sqrt(ethanol)
        driver.impes_coordinate.inv_sqrt_masses = inv
        driver.symmetry_information = dynamics.symmetry_information['gs']
        dynamics.im_drivers = {0: driver}
        dynamics._reload_interpolation_root_from_hdf5(0, inv)
        driver.compute(_geometry(ethanol, 0.05, 15))
        desc = driver._get_row_description()
        assert isinstance(desc, LibraryRowDescription)
        assert {p.described_key for p in driver.qm_data_points} == {desc.key}
        # a database of another library is refused: by the driver's
        # update_settings (S5c: the record is checked against the driver's
        # library before the update) and when the dynamics reads it
        other = dict(settings, description_library=files['lib_b'])
        driver_b = InterpolationDriver(dynamics.roots_z_matrix[0])
        driver_b.ostream.mute()
        with pytest.raises(VeloxChemError, match='refused'):
            driver_b.update_settings(other)
        driver_b.update_settings({k: v for k, v in other.items()
                                  if k != 'imforcefield_file'})
        driver_b.imforcefield_file = files['lib_db']    # set by hand: the read
        dynamics.interpolation_settings = {0: other}
        dynamics.im_drivers = {0: driver_b}
        with pytest.raises(VeloxChemError, match='refused'):
            dynamics._reload_interpolation_root_from_hdf5(0, inv)


class TestTheDatabaseKey:

    def test_the_record_is_written_with_a_library(self, files):
        record = workflow.read_library_record(files['lib_db'])
        lib = MSIClassLibrary(files['lib_a'], ostream=OutputStream(None))
        assert record['library_id'] == lib.library_id
        assert record['content_sha256'] == lib.content_sha256
        assert record['g7'] == 'scale' and record['couplings'] is True
        assert record['typing_xyz'] is None
        assert record['datapoints_before_record'] == 0
        assert workflow.read_library_record(files['plain_db']) is None

    def _read(self, z_matrix, database, label, **settings):
        point = _quiet(InterpolationDatapoint(z_matrix))
        point.update_settings(dict(SETTINGS, **settings))
        point.read_hdf5(database, label)
        return point

    def test_reading_under_another_library(self, z_matrix, files):
        label = files['labels'][0]
        self._read(z_matrix, files['lib_db'], label,
                   description_library=files['lib_a'])
        with pytest.raises(VeloxChemError, match='refused'):
            self._read(z_matrix, files['lib_db'], label,
                       description_library=files['lib_b'])
        self._read(z_matrix, files['lib_db'], label,
                   description_library=files['lib_b'],
                   description_library_override=True)
        # no library: allowed (a warning names the database's library)
        point = self._read(z_matrix, files['lib_db'], label)
        assert point.energy is not None
        # no record, a library set: allowed (a note)
        self._read(z_matrix, files['plain_db'], label,
                   description_library=files['lib_b'])

    def test_writing_under_another_library(self, ethanol, z_matrix, files,
                                           tmp_path):
        database = tmp_path / 'copy.h5'
        _write_database(database, z_matrix, ethanol,
                        dict(SETTINGS, description_library=files['lib_a']),
                        n=1)
        settings_b = dict(SETTINGS, description_library=files['lib_b'])
        point = _datapoint(z_matrix, ethanol, ethanol.get_coordinates_in_bohr(),
                           -154.0, np.zeros(27), np.eye(27), settings_b)
        _quiet(point)
        with pytest.raises(VeloxChemError, match='refused'):
            point.write_hdf5(str(database), 'point_2')
        with h5py.File(database, 'r') as h5f:
            assert not any(k.startswith('point_2_') for k in h5f.keys())
        point.update_settings({'description_library_override': True})
        point.write_hdf5(str(database), 'point_2')
        record = workflow.read_library_record(database)
        assert [o['library_id'] for o in record['other_libraries']] == [
            'unit-test-workflow-v1']
        assert record['other_libraries'][0]['content_sha256'] != record[
            'content_sha256']

    def test_the_record_gives_the_rotatable_bonds_and_typing_geometry(
            self, ethanol, z_matrix, files, tmp_path):
        database = tmp_path / 'typed.h5'
        typing = _geometry(ethanol, 0.02, 21).get_coordinates_in_bohr()
        _write_database(database, z_matrix, ethanol, dict(
            SETTINGS, description_library=files['lib_a'],
            description_rotatable_bonds=[[0, 1]], description_typing_xyz=typing),
            n=2)
        record = workflow.read_library_record(database)
        assert record['rotatable_bonds'] == [[0, 1]]
        assert np.array_equal(record['typing_xyz'], typing)
        driver = _driver(z_matrix, ethanol, dict(
            SETTINGS, imforcefield_file=str(database),
            description_library=files['lib_a']))
        driver.compute(_geometry(ethanol, 0.05, 22))
        report = driver._get_row_description().driver_report
        assert report['rotatable_bonds'] == [[0, 1]]
        assert report['rotatable_bonds_source'].startswith('library record')
        assert report['typing_geometry'].startswith('library record')

    def test_no_record_without_a_library(self, ethanol, z_matrix, tmp_path):
        database = tmp_path / 'plain.h5'
        _write_database(database, z_matrix, ethanol, SETTINGS, n=2)
        with h5py.File(database, 'r') as h5f:
            assert list(h5f.attrs.keys()) == []


class TestCompareDescriptions:

    def test_zero_at_datapoints_not_held_out(self, ethanol, files):
        frames = workflow.database_frames(files['lib_db'], ethanol, SETTINGS,
                                          leave_one_out=False)
        result = workflow.compare_descriptions(
            files['lib_db'], frames, ['native', 'R', files['lib_a']], ethanol,
            im_settings=SETTINGS, ostream=OutputStream(None))
        assert set(result['descriptions']) == {'native', 'R', files['lib_a']}
        g_scale = max(np.abs(f['gradient']).max() for f in frames)
        for label, entry in result['descriptions'].items():
            for frame in entry['frames']:
                assert abs(frame['energy_error_hartree']) < 1e-9
                assert (frame['force_rms_error_hartree_per_bohr'] <
                        1e-9 * g_scale)
        library = result['descriptions'][files['lib_a']]
        assert library['kind'] == 'library'
        assert library['rows_by_source']['R'] == len(library['rows_on_R'])
        assert result['library_record']['library_id'] == 'unit-test-workflow-v1'
        assert all(f['n_datapoints_used'] == 4 for f in result['frames'])

    def test_leave_one_out_is_not_zero(self, ethanol, files):
        frames = workflow.database_frames(files['lib_db'], ethanol, SETTINGS)
        assert [f['exclude'] for f in frames] == [[f['label']] for f in frames]
        result = workflow.compare_descriptions(
            files['lib_db'], frames[:2], ['native'], ethanol,
            im_settings=SETTINGS, ostream=OutputStream(None))
        entry = result['descriptions']['native']
        assert entry['force_rmse_hartree_per_bohr'] > 1e-6
        assert all(f['n_datapoints_used'] == 3 for f in result['frames'])


def _alkyne(bend_deg):
    """propyne with its H-C#C angle at 180 - bend_deg (the W0 geometry)."""

    atoms = [('C', 0.0, 0.0, 0.0), ('C', 1.203, 0.0, 0.0),
             ('C', 2.661, 0.0, 0.0), ('H', -1.062, 0.0005, 0.0),
             ('H', 3.044, 1.024, 0.0), ('H', 3.044, -0.512, 0.887),
             ('H', 3.044, -0.512, -0.887)]
    b = math.radians(bend_deg)
    atoms[3] = ('H', -1.062 * math.cos(b), 1.062 * math.sin(b), 0.0)
    xyz = f'{len(atoms)}\n\n' + '\n'.join(
        f'{e} {x:.9f} {y:.9f} {z:.9f}' for e, x, y, z in atoms) + '\n'
    return _molecule(xyz)


def _plain(z_matrix, coordinates):
    point = InterpolationDatapoint(z_matrix)
    point.use_inverse_bond_length = False
    point.use_eq_bond_length = False
    point.cartesian_coordinates = np.array(coordinates, dtype=float)
    point.define_internal_coordinates()
    point.calculate_b_matrix()
    point.calculate_b2_matrix()
    point.compute_internal_coordinates_values()
    return (np.array(point.internal_coordinates_values, dtype=float),
            np.array(point.b_matrix), point.b2_matrix)


class TestTheAnswerTwoRows:

    @pytest.mark.parametrize('bend', [5.0, 12.0])
    def test_plain_angle_shape_and_exactness(self, bend):
        molecule = _alkyne(bend)
        assignment = assign_classes(molecule)
        lib = MSIClassLibrary(_library_dict(), ostream=OutputStream(None))
        desc = LibraryRowDescription(lib, assignment, assignment.z_matrix)
        r = RowDescription(assignment.z_matrix, assignment.labels,
                           bond_rule=True, angle_rule=True, exo_sat_lever=True)
        native = RowDescription(assignment.z_matrix, assignment.labels)
        p0, b, b2 = _plain(assignment.z_matrix, assignment.coordinates_bohr)
        floor = desc.r_angle_floor_rows(p0)
        assert bool(floor) == (bend < 11.5)
        _, chain = desc.displacement(p0, p0)
        for row in floor:
            assert chain[row] == 1.0 and desc.curvature(p0)[row] == 0.0
            assert desc.weights(p0)[row] == r.weights(p0)[row]
        report = lib.resolve(assignment)
        assert len([w for w in report['warnings'] if 'plain angle shape' in w]) \
            == len(floor)
        rng = np.random.default_rng(7)
        n3 = b.shape[1]
        gx = 0.02 * rng.standard_normal(n3)
        a = rng.standard_normal((n3, n3))
        hx = 0.5 * (a + a.T)
        _, _, vt = np.linalg.svd(b)
        proj = vt[:n3 - 6].T @ vt[:n3 - 6]

        def error(d):
            g, h = d.internal_derivatives(p0, b, b2, gx, hx)
            pp, bm = d.plain_bonds(p0, b, d.n_bonds, False)
            _, grad, _ = d.potential(0.0, g, h, d.group_sums(g, h), pp, p0, bm)
            return (np.linalg.norm(proj @ (np.ravel(grad) - gx)) /
                    np.linalg.norm(proj @ gx))

        assert error(native) < 1e-12
        assert error(desc) < 1e-12
        if floor:
            assert error(r) > 1e-3


class TestTheS5dEntryPoints:
    """Stage S5d: the summary call, the record of the new options, and a
    description with couplings_off through the driver."""

    def test_the_summary_of_a_generator_a_driver_and_a_dict(
            self, ethanol, z_matrix, files, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        generator = _generator(monkeypatch)
        none = workflow.library_summary(generator, ethanol,
                                        print_report=False)
        assert none['settings']['description_library'] is None
        assert none['describe'] is None and 'no MSI class library' in \
            none['text'][1]
        wiring.use_msi_library(generator, files['lib_a'],
                               couplings_off=['two_rotor'])
        before = workflow.library_summary(generator, ethanol,
                                          print_report=False)
        assert before['settings']['description_couplings_off'] == [
            'two_rotor']
        assert 'assign_classes' in before['rows_from']
        assert before['describe']['molecule']['n_atoms'] == 9
        assert before['library']['library_id'] == 'unit-test-workflow-v1'
        assert any('two_rotor' in line for line in before['text'])
        generator.set_up_the_system(ethanol)
        after = workflow.library_summary(generator, ethanol,
                                         print_report=False)
        assert "generator's z-matrix" in after['rows_from']
        assert after['settings']['description_rotatable_bonds'] is not None
        assert after['describe']['rows'] == before['describe']['rows']
        settings = dict(SETTINGS, imforcefield_file=files['lib_db'])
        wiring.use_msi_library(settings, files['lib_a'])
        of_dict = workflow.library_summary(settings, ethanol,
                                           print_report=False)
        assert of_dict['library_record']['library_id'] == \
            'unit-test-workflow-v1'
        driver = _driver(z_matrix, ethanol, settings)
        of_driver = workflow.library_summary(driver, ethanol,
                                             print_report=False)
        assert of_driver['rows_from'] == "the driver's z-matrix"
        driver.compute(_geometry(ethanol, 0.05, 11))
        computed = workflow.library_summary(driver, ethanol,
                                            print_report=False)
        assert 'describe_msi_library' in computed['rows_from']
        assert computed['wiring']['objects_with_library'] >= 2
        del generator, driver

    def test_the_record_holds_the_new_options(self, ethanol, z_matrix,
                                              tmp_path):
        library = _write_library(tmp_path / 'lib.json', _library_dict())
        database = tmp_path / 'db.h5'
        settings = dict(SETTINGS)
        wiring.use_msi_library(settings, library, couplings_off=['pair:ab'],
                               fallback_chain=['specific', 'R'])
        labels = _write_database(database, z_matrix, ethanol, settings, n=2)
        record = workflow.read_library_record(database)
        assert record['couplings_off'] == ['pair:ab']
        assert record['fallback_chain'] == ['specific', 'R']

        class Lines:
            def __init__(self):
                self.lines = []

            def print_warning(self, text):
                self.lines.append(text)

            def print_info(self, text):
                pass

            def flush(self):
                pass

            def get_state(self):
                return True

        point = InterpolationDatapoint(z_matrix)
        point.update_settings(dict(SETTINGS, description_library=library))
        point.ostream = Lines()
        point.read_hdf5(str(database), labels[0])
        assert any('couplings_off' in t for t in point.ostream.lines)
        del point

    def test_couplings_off_through_the_driver(self, ethanol, z_matrix,
                                              files):
        geometry = _geometry(ethanol, 0.05, 11)
        keys, energies = [], []
        for off in (None, ['two_rotor'], ['pair:ab', 'pair:bb']):
            settings = dict(SETTINGS, imforcefield_file=files['plain_db'])
            wiring.use_msi_library(settings, files['lib_a'], couplings_off=off)
            driver = _driver(z_matrix, ethanol, settings)
            driver.compute(geometry)
            desc = driver._get_row_description()
            assert desc.driver_report['couplings_off'] == off
            kinds = {t.kind for t in desc.couplings.terms}
            if off == ['two_rotor']:
                assert 'two_rotor' not in kinds
            if off == ['pair:ab', 'pair:bb']:
                assert 'pair' not in kinds
            keys.append(desc.key)
            energies.append(float(driver.impes_coordinate.energy))
            del driver, desc
        assert len(set(keys)) == 3
        assert len(set(energies)) == 3


class TestTheS5ePoints:
    """Stage S5e (records/S5/verifier_S5d.md): the summary says whether its
    assignment is the target's own or a preview (L-d1); the summary,
    describe_msi_library and their tables mark the coupling kinds that are
    not applied (M-d2); the public driver report (L-d7); what the project
    hands out for the library path is a plain str that h5py writes (L-d3)."""

    def test_the_summary_preview_and_the_kinds_off(self, ethanol, files,
                                                   tmp_path, monkeypatch):
        import veloxchem as vlx

        monkeypatch.chdir(tmp_path)
        generator = _generator(monkeypatch)
        wiring.use_msi_library(generator, files['lib_a'],
                               couplings_off=['pair:ab'])
        before = workflow.library_summary(generator, ethanol,
                                          print_report=False)
        assert before['preview'] is True
        assert 'before set_up_the_system' in before['preview_differs_in']
        line = [x for x in before['text'] if x.startswith('assignment sha256')]
        assert len(line) == 1 and 'a preview' in line[0]
        assert before['assignment_sha256'] in line[0]
        applied = before['describe']['couplings_applied']
        assert applied['kinds_not_applied'] == ['pair:ab']
        n_ab = sum(1 for c in before['describe']['couplings']
                   if c['library_kind'] == 'pair:ab')
        assert n_ab > 0 and applied['n_applied'] == applied['n_entries'] - n_ab
        assert any('not applied (couplings_off)' in x for x in before['text'])
        generator.set_up_the_system(ethanol)
        after = workflow.library_summary(generator, ethanol,
                                         print_report=False)
        assert after['preview'] is False and after['preview_differs_in'] is None
        assert after['assignment_sha256'] != before['assignment_sha256']
        assert after['describe']['rows'] == before['describe']['rows']
        line = [x for x in after['text'] if x.startswith('assignment sha256')]
        assert len(line) == 1 and "IMForceFieldGenerator's own" in line[0]
        # the construction's: a driver with the generator's settings and rows
        root = generator.roots_to_follow[0]
        frozen = dict(generator.states_interpolation_settings[root])
        frozen['imforcefield_file'] = files['plain_db']
        driver = _driver(generator.roots_z_matrix[root], ethanol, frozen)
        driver.compute(_geometry(ethanol, 0.05, 11))
        report = vlx.msi_library_driver_report(driver)
        assert report['assignment_sha256'] == after['assignment_sha256']
        assert report['couplings_off'] == ['pair:ab']
        del generator, driver

    def test_the_driver_report_and_describe_mark_the_kinds_off(
            self, ethanol, z_matrix, files):
        import veloxchem as vlx

        settings = dict(SETTINGS, imforcefield_file=files['plain_db'])
        wiring.use_msi_library(settings, files['lib_a'],
                               couplings_off=['pair:ab'])
        driver = _driver(z_matrix, ethanol, settings)
        with pytest.raises(VeloxChemError, match='compute'):
            vlx.msi_library_driver_report(driver)
        driver.compute(_geometry(ethanol, 0.05, 11))
        report = vlx.msi_library_driver_report(driver)
        desc = driver._get_row_description()
        assert report['key'] == [str(k) for k in desc.key]
        assert report['couplings_off'] == ['pair:ab']
        assert report['n_coupling_terms'] == len(desc.couplings.terms)
        assert report['assignment_sha256'] == desc.assignment.sha256
        assert report['wiring_switched_on'] is True
        json.dumps(report)
        report['library_id'] = 'changed'                 # a copy
        assert desc.driver_report['library_id'] != 'changed'
        described = workflow.describe_driver(driver, print_report=False)
        applied = described['couplings_applied']
        assert applied['n_applied'] == len(desc.couplings.terms)
        assert applied['kinds_not_applied'] == ['pair:ab']
        tables = MSIClassLibrary.report_tables(described)
        assert sum(t['applied'] for t in tables['couplings']) == len(
            desc.couplings.terms)
        assert any(x.startswith('assignment sha256') for x in
                   described['text'])
        summary = workflow.library_summary(driver, ethanol, print_report=False)
        assert summary['preview'] is False
        assert summary['describe']['couplings_applied'] == applied
        plain = _driver(z_matrix, ethanol, dict(SETTINGS))
        with pytest.raises(VeloxChemError, match='no description_library'):
            vlx.msi_library_driver_report(plain)
        del driver, desc, plain

    def test_what_the_project_hands_out_is_a_plain_str(self, ethanol,
                                                       z_matrix, files,
                                                       tmp_path):
        import veloxchem as vlx

        settings = dict(SETTINGS, imforcefield_file=files['lib_db'])
        wiring.use_msi_library(settings, files['lib_a'])
        driver = _driver(z_matrix, ethanol, settings)
        driver.compute(_geometry(ethanol, 0.05, 11))
        assert type(driver.description_library) is wiring.LibraryPath
        values = {
            'summary': workflow.library_summary(
                driver, ethanol, print_report=False)['settings'][
                    'description_library'],
            'report': vlx.msi_library_driver_report(driver)['path'],
            'record': workflow.read_library_record(files['lib_db'])['path'],
            'describe': workflow.describe_driver(
                driver, print_report=False)['library']['path'],
            'str': str(driver.description_library),
            'settings_dict': settings['description_library']}
        with h5py.File(tmp_path / 'out.h5', 'w') as h5f:
            for name, value in values.items():
                assert type(value) is str, name
                h5f.attrs[name] = value
                h5f.create_dataset(name, data=value)
        with h5py.File(tmp_path / 'out.h5', 'r') as h5f:
            for name, value in values.items():
                assert h5f.attrs[name] == value
        # the attribute itself is refused by h5py: documented, write str(value)
        with h5py.File(tmp_path / 'refused.h5', 'w') as h5f:
            with pytest.raises(TypeError):
                h5f.attrs['x'] = driver.description_library
        assert 'str(value)' in wiring.LibraryPath.__doc__
        del driver
