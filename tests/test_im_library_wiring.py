"""
The switch of the MSI class library wiring (stage S5b, imlibrarywiring):
importing veloxchem switches nothing on; switch_on/switch_off install and
restore the original methods (identity); each entry point sets the library
and switches the wiring on in one step; with the wiring on and no library
set VeloxChem's outputs are bit-identical to those with the wiring off; the
study's class patch is refused at switch_on and wins if installed after it;
the drift check of the user's files; what stays silent with the wiring off
(the residual risk).

Stage S5c (the S5 Verifier's findings): the library kept through
update_settings and its record checked (H-1); the library value switches the
wiring on where it is unpickled, a spawned worker uses it (H-2); switching
off is refused while objects with a library are alive, forced it reports
them (H-3); writes without a library and mixed databases (L-1); warnings
keyed by file and case (L-2); a driver without a library on a generator's
database is refused (M-2).

Everything is built in this file and in test_im_library_workflow.py (small
molecules, a small library, made-up gradients and Hessians). No QM.
"""

import copy
import json
import multiprocessing
import os
import pickle
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from veloxchem.outputstream import OutputStream
from veloxchem.errorhandler import VeloxChemError
from veloxchem.interpolationdatapoint import InterpolationDatapoint
from veloxchem.interpolationdriver import InterpolationDriver
from veloxchem.imforcefieldgenerator import IMForceFieldGenerator
from veloxchem.imrowdescription import RowDescription
from veloxchem.imclassassignment import assign_classes
from veloxchem.imclasslibrary import MSIClassLibrary
from veloxchem.imlibraryrowdescription import LibraryRowDescription
import veloxchem.imlibraryworkflow as workflow
import veloxchem.imlibrarywiring as wiring

import test_im_library_workflow as base

CLASSES = {'InterpolationDriver': InterpolationDriver,
           'InterpolationDatapoint': InterpolationDatapoint,
           'IMForceFieldGenerator': IMForceFieldGenerator}
STATUS_AT_IMPORT = wiring.wiring_status()


def _originals():
    return {(c, n): CLASSES[c].__dict__[n] for _, c, n, _ in wiring.TARGETS}


ORIGINALS_AT_IMPORT = _originals()


@pytest.fixture(scope='module')
def ethanol():
    return base._molecule(base.ETHANOL_XYZ)


@pytest.fixture(scope='module')
def z_matrix(ethanol):
    return assign_classes(ethanol).z_matrix


@pytest.fixture(scope='module')
def files(tmp_path_factory, ethanol, z_matrix):
    folder = tmp_path_factory.mktemp('wiring')
    lib_a = base._write_library(folder / 'lib_a.json', base._library_dict())
    lib_b = base._write_library(folder / 'lib_b.json',
                                base._library_dict(ab=0.31))
    plain_db = folder / 'plain.h5'
    labels = base._write_database(plain_db, z_matrix, ethanol, base.SETTINGS)
    lib_db = folder / 'with_library.h5'
    with wiring.msi_library_wiring():
        base._write_database(lib_db, z_matrix, ethanol,
                             dict(base.SETTINGS, description_library=lib_a))
    return {'folder': folder, 'lib_a': lib_a, 'lib_b': lib_b,
            'plain_db': str(plain_db), 'lib_db': str(lib_db),
            'labels': labels}


@pytest.fixture(autouse=True)
def off_before_and_after():
    """Every test starts and ends with the wiring off and the original
    methods in place."""

    assert not wiring.is_switched_on()
    assert _originals() == ORIGINALS_AT_IMPORT
    yield
    if wiring.is_switched_on():
        wiring.switch_off(force=True)
        raise AssertionError('a test left the wiring switched on')
    assert _originals() == ORIGINALS_AT_IMPORT


def _resolved(path):
    return str(Path(path).resolve())


class TestTheSwitch:

    def test_importing_veloxchem_switches_nothing_on(self):
        assert STATUS_AT_IMPORT['on'] is False
        assert set(STATUS_AT_IMPORT['methods'].values()) == {'original'}
        # a fresh process: import veloxchem (which imports this module)
        code = ('import json, veloxchem, veloxchem.imlibrarywiring as w; '
                'print(json.dumps(w.wiring_status()))')
        result = subprocess.run([sys.executable, '-B', '-c', code],
                                capture_output=True, text=True,
                                env=dict(os.environ,
                                         PYTHONDONTWRITEBYTECODE='1'),
                                timeout=600)
        assert result.returncode == 0, result.stderr
        status = json.loads(result.stdout.strip().splitlines()[-1])
        assert status['on'] is False
        assert set(status['methods'].values()) == {'original'}
        assert len(status['methods']) == len(wiring.TARGETS) == 7

    def test_switch_on_and_off_restore_the_same_function_objects(self):
        originals = _originals()
        status = wiring.switch_on()
        assert status['on'] and set(status['methods'].values()) == {'wrapper'}
        for (c, n), original in originals.items():
            now = CLASSES[c].__dict__[n]
            assert now is not original
            assert now.__wrapped__ is original
            assert getattr(now, wiring.WRAPPER_FLAG) is True
        # a second switch_on changes nothing
        wrappers = _originals()
        wiring.switch_on()
        assert _originals() == wrappers
        status = wiring.switch_off()
        assert not status['on']
        for (c, n), original in originals.items():
            assert CLASSES[c].__dict__[n] is original
        wiring.switch_off()                       # off again: nothing happens
        assert _originals() == originals

    def test_the_context_manager(self):
        with wiring.msi_library_wiring() as status:
            assert status['on'] and wiring.is_switched_on()
            with wiring.msi_library_wiring():
                pass
            assert wiring.is_switched_on()        # the outer block keeps it on
        assert not wiring.is_switched_on()
        assert _originals() == ORIGINALS_AT_IMPORT
        # on before the block: still on after it
        wiring.switch_on()
        with wiring.msi_library_wiring():
            pass
        assert wiring.is_switched_on()
        wiring.switch_off()

    def test_switching_off_warns_about_objects_with_a_library(self, z_matrix,
                                                              ethanol, files):
        driver = base._driver(z_matrix, ethanol, base.SETTINGS)
        wiring.use_msi_library(driver, files['lib_a'])
        # S5c (H-3): refused while the driver has its library, nothing changes
        wrappers = _originals()
        with pytest.raises(VeloxChemError, match='force=True'):
            wiring.switch_off()
        assert wiring.is_switched_on() and _originals() == wrappers
        assert driver.uses_row_description()
        with pytest.warns(RuntimeWarning, match='ignores it'):
            wiring.switch_off(force=True)
        assert not driver.uses_row_description()   # the residual risk
        del driver


class TestTheEntryPoints:

    def test_msi_library_settings(self, files):
        settings = wiring.msi_library_settings(files['lib_a'], g7='record',
                                               rotatable_bonds=[(1, 0)])
        assert wiring.is_switched_on()
        assert set(settings) == set(workflow.LIBRARY_KEYS)
        assert settings['description_library'] == _resolved(files['lib_a'])
        assert settings['description_g7'] == 'record'
        assert settings['description_rotatable_bonds'] == [[0, 1]]
        assert settings['description_couplings'] is True
        json.dumps(settings)
        wiring.switch_off()

    def test_an_invalid_option_is_refused_before_switching_on(self, files,
                                                              z_matrix,
                                                              ethanol):
        driver = base._driver(z_matrix, ethanol, base.SETTINGS)
        with pytest.raises(VeloxChemError, match='description_g7'):
            wiring.use_msi_library(driver, files['lib_a'], g7='clip')
        with pytest.raises(VeloxChemError, match='does not exist'):
            wiring.msi_library_settings(files['folder'] / 'no.json')
        assert not wiring.is_switched_on()
        assert not hasattr(driver, 'description_library')

    def test_a_driver(self, ethanol, z_matrix, files):
        settings = dict(base.SETTINGS, imforcefield_file=files['plain_db'])
        driver = base._driver(z_matrix, ethanol, settings)
        assert not driver.uses_row_description()
        assert wiring.use_msi_library(driver, files['lib_a'],
                                      couplings=False) is driver
        assert wiring.is_switched_on() and driver.uses_row_description()
        # the dict the driver hands to the datapoints it reads
        assert driver.impes_dict['description_library'] == _resolved(
            files['lib_a'])
        assert driver.impes_dict['imforcefield_file'] == files['plain_db']
        assert driver.impes_coordinate.description_library == _resolved(
            files['lib_a'])
        driver.compute(base._geometry(ethanol, 0.05, 31))
        desc = driver._get_row_description()
        assert isinstance(desc, LibraryRowDescription)
        assert desc.key[4] == 'couplings:off'
        assert {p.described_key for p in driver.qm_data_points} == {desc.key}
        assert all(p.description_library == _resolved(files['lib_a'])
                   for p in driver.qm_data_points)
        # the same numbers as the settings dict through update_settings
        other = base._driver(z_matrix, ethanol, dict(
            settings, **wiring.msi_library_settings(files['lib_a'],
                                                    couplings=False)))
        geometry = base._geometry(ethanol, 0.05, 32)
        driver.compute(geometry)
        other.compute(geometry)
        assert driver.impes_coordinate.energy == other.impes_coordinate.energy
        assert np.array_equal(driver.impes_coordinate.gradient,
                              other.impes_coordinate.gradient)
        with pytest.warns(RuntimeWarning, match='ignores it'):
            wiring.switch_off(force=True)

    def test_a_driver_on_a_database_of_another_library(self, ethanol, z_matrix,
                                                       files):
        driver = base._driver(z_matrix, ethanol, dict(
            base.SETTINGS, imforcefield_file=files['lib_db']))
        with pytest.raises(VeloxChemError, match='refused'):
            wiring.use_msi_library(driver, files['lib_b'])
        assert not hasattr(driver, 'description_library')
        assert not wiring.is_switched_on()
        wiring.use_msi_library(driver, files['lib_b'], override=True)
        driver.compute(base._geometry(ethanol, 0.05, 33))
        assert isinstance(driver._get_row_description(), LibraryRowDescription)
        with pytest.warns(RuntimeWarning, match='ignores it'):
            wiring.switch_off(force=True)

    def test_a_datapoint_and_a_settings_dict(self, ethanol, z_matrix, files,
                                             tmp_path):
        point = base._datapoint(z_matrix, ethanol,
                                ethanol.get_coordinates_in_bohr(), -154.0,
                                np.zeros(27), np.eye(27), base.SETTINGS)
        wiring.use_msi_library(point, files['lib_a'])
        point.write_hdf5(str(tmp_path / 'one.h5'), 'point_1')
        record = workflow.read_library_record(tmp_path / 'one.h5')
        assert record['content_sha256'] == MSIClassLibrary(
            files['lib_a'], ostream=OutputStream(None)).content_sha256
        settings = dict(base.SETTINGS)
        assert wiring.use_msi_library(settings, files['lib_a']) is settings
        assert settings['description_library'] == _resolved(files['lib_a'])
        assert settings['use_mass_weight'] is True
        with pytest.raises(VeloxChemError, match='one root'):
            wiring.use_msi_library({0: dict(base.SETTINGS)}, files['lib_a'])
        with pytest.raises(VeloxChemError, match='must be an'):
            wiring.use_msi_library([], files['lib_a'])
        with pytest.raises(VeloxChemError, match="R's switches"):
            wiring.use_msi_library(dict(base.SETTINGS, bond_rule=True),
                                   files['lib_a'])
        with pytest.warns(RuntimeWarning, match='ignores it'):
            wiring.switch_off(force=True)

    def test_a_generator_through_attach(self, ethanol, files, tmp_path,
                                        monkeypatch):
        library = MSIClassLibrary(files['lib_a'], ostream=OutputStream(None))
        generator = base._generator(monkeypatch)
        assert library.attach(generator, g7='record') is generator
        assert wiring.is_switched_on()
        assert generator.description_library == _resolved(files['lib_a'])
        assert generator.description_g7 == 'record'
        assert not hasattr(generator, 'description_typing_xyz')
        monkeypatch.chdir(tmp_path)
        generator.set_up_the_system(ethanol, exclude_rot_bonds=[(2, 3)])
        for name in ('states_interpolation_settings',
                     'sampling_states_interpolation_settings'):
            settings = getattr(generator, name)[0]
            assert settings['description_library'] == _resolved(
                files['lib_a'])
            assert settings['description_rotatable_bonds'] == [[0, 1]]
            assert np.array_equal(settings['description_typing_xyz'],
                                  ethanol.get_coordinates_in_bohr())
        assert (generator.sampling_states_interpolation_settings[0][
            'imforcefield_file'] != generator.states_interpolation_settings[0][
                'imforcefield_file'])
        assert generator._check_user_settings() == []
        with pytest.raises(VeloxChemError, match='exclude_rot_bonds'):
            wiring.use_msi_library(generator, files['lib_a'],
                                   rotatable_bonds=[[0, 1]])
        # a library given as a dict can not be attached
        with pytest.raises(VeloxChemError, match='as a dict'):
            MSIClassLibrary(base._library_dict(),
                            ostream=OutputStream(None)).attach({})
        with pytest.warns(RuntimeWarning, match='ignores it'):
            wiring.switch_off(force=True)

    def test_a_generator_set_up_before_the_library(self, ethanol, files,
                                                   tmp_path, monkeypatch):
        generator = base._generator(monkeypatch)
        monkeypatch.chdir(tmp_path)
        generator.set_up_the_system(ethanol)
        assert 'description_library' not in generator.states_interpolation_settings[0]
        wiring.use_msi_library(generator, files['lib_a'])
        assert generator.states_interpolation_settings[0][
            'description_library'] == _resolved(files['lib_a'])
        assert generator._check_user_settings() == []
        with pytest.warns(RuntimeWarning, match='ignores it'):
            wiring.switch_off(force=True)

    def test_a_generator_with_a_library_set_by_hand(self, ethanol, files,
                                                    tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        # wiring off: the generator's own check reports the attribute
        generator = base._generator(monkeypatch)
        generator.description_library = files['lib_a']
        messages = generator._check_user_settings()
        assert any('"description_library" is not used' in m for m in messages)
        # wiring on: refused, the entry point is the way
        with wiring.msi_library_wiring():
            with pytest.raises(VeloxChemError, match='set by hand'):
                generator.set_up_the_system(ethanol)

    def test_compare_descriptions_switches_on_for_its_run(self, ethanol,
                                                          files):
        frames = workflow.database_frames(files['lib_db'], ethanol,
                                          base.SETTINGS, leave_one_out=False)
        result = workflow.compare_descriptions(
            files['lib_db'], frames[:1], ['native', files['lib_a']], ethanol,
            im_settings=base.SETTINGS, ostream=OutputStream(None))
        entry = result['descriptions'][files['lib_a']]
        assert entry['key'][0] == 'library'
        assert abs(entry['frames'][0]['energy_error_hartree']) < 1e-9
        assert not wiring.is_switched_on()


class TestNothingChangesWithoutALibrary:

    @staticmethod
    def _outputs(z_matrix, ethanol, database, switches):
        driver = base._driver(z_matrix, ethanol, dict(
            base.SETTINGS, imforcefield_file=database, **switches))
        energies, gradients = [], []
        for seed in (41, 42, 43):
            driver.compute(base._geometry(ethanol, 0.06, seed))
            energies.append(driver.impes_coordinate.energy)
            gradients.append(np.array(driver.impes_coordinate.gradient))
        return np.array(energies), np.array(gradients), driver

    @staticmethod
    def _datasets(path):
        with h5py.File(path, 'r') as h5f:
            return ({k: np.array(h5f[k]) for k in h5f.keys()},
                    sorted(h5f.attrs.keys()))

    def test_bit_identical_with_the_wiring_on(self, ethanol, z_matrix, files,
                                              tmp_path):
        r_switches = {'bond_rule': True, 'angle_rule': True,
                      'exo_sat_lever': True, 'rotor_form': 'b1'}
        off = {name: self._outputs(z_matrix, ethanol, files['plain_db'], s)
               for name, s in (('native', {}), ('R', r_switches))}
        base._write_database(tmp_path / 'off.h5', z_matrix, ethanol,
                             base.SETTINGS, n=2, seed=5)
        with wiring.msi_library_wiring():
            on = {name: self._outputs(z_matrix, ethanol, files['plain_db'], s)
                  for name, s in (('native', {}), ('R', r_switches))}
            base._write_database(tmp_path / 'on.h5', z_matrix, ethanol,
                                 base.SETTINGS, n=2, seed=5)
            assert not on['native'][2].uses_row_description()
            assert type(on['R'][2]._get_row_description()) is RowDescription
        for name in off:
            assert np.array_equal(off[name][0], on[name][0])
            assert np.array_equal(off[name][1], on[name][1])
            assert not hasattr(on[name][2], 'description_library')
        data_off, attrs_off = self._datasets(tmp_path / 'off.h5')
        data_on, attrs_on = self._datasets(tmp_path / 'on.h5')
        assert attrs_off == attrs_on == []
        assert sorted(data_off) == sorted(data_on)
        for key in data_off:
            assert np.array_equal(data_off[key], data_on[key])


def _study_like_patch(description):
    """The study's install_class_patch (msi_family/vlx_hooks.py): two
    lambdas at class level, made to look like the study's."""

    uses = lambda driver: True                      # noqa: E731
    get = lambda driver: description                # noqa: E731
    for func in (uses, get):
        func.__module__ = 'msi_family.vlx_hooks'
        func.__qualname__ = 'HookState.install_class_patch.<locals>.<lambda>'
    saved = {'uses_row_description': InterpolationDriver.uses_row_description,
             '_get_row_description': InterpolationDriver._get_row_description}
    InterpolationDriver.uses_row_description = uses
    InterpolationDriver._get_row_description = get
    return saved


def _restore(saved):
    for name, method in saved.items():
        setattr(InterpolationDriver, name, method)


class TestTheStudyPatch:

    def test_switching_on_is_refused_while_the_study_patch_is_installed(
            self, ethanol, z_matrix, files):
        native = RowDescription(z_matrix, ethanol.get_labels(), bond_rule=True)
        saved = _study_like_patch(native)
        try:
            patched = (InterpolationDriver.__dict__['uses_row_description'],
                       InterpolationDriver.__dict__['_get_row_description'])
            with pytest.raises(VeloxChemError, match="study's class patch"):
                wiring.switch_on()
            driver = base._driver(z_matrix, ethanol, base.SETTINGS)
            with pytest.raises(VeloxChemError, match="study's class patch"):
                wiring.use_msi_library(driver, files['lib_a'])
            assert not wiring.is_switched_on()
            assert not hasattr(driver, 'description_library')
            assert (InterpolationDriver.__dict__['uses_row_description'],
                    InterpolationDriver.__dict__['_get_row_description']) == \
                patched
        finally:
            _restore(saved)

    def test_a_study_patch_installed_later_wins_and_its_removal_restores(
            self, ethanol, z_matrix, files):
        settings = dict(base.SETTINGS, imforcefield_file=files['plain_db'])
        driver = base._driver(z_matrix, ethanol, settings)
        wiring.use_msi_library(driver, files['lib_a'])
        geometry = base._geometry(ethanol, 0.05, 51)
        driver.compute(geometry)
        library_energy = driver.impes_coordinate.energy
        native = RowDescription(z_matrix, ethanol.get_labels(), bond_rule=True)
        saved = _study_like_patch(native)
        try:
            assert all(getattr(m, wiring.WRAPPER_FLAG, False)
                       for m in saved.values())
            driver.compute(geometry)
            assert driver._get_row_description() is native
            assert {p.described_key for p in driver.qm_data_points} == {
                native.key}
            with pytest.raises(VeloxChemError, match='covers it'):
                wiring.switch_off()
            assert wiring.is_switched_on()
        finally:
            _restore(saved)
        driver.compute(geometry)
        assert isinstance(driver._get_row_description(), LibraryRowDescription)
        assert driver.impes_coordinate.energy == library_energy
        with pytest.warns(RuntimeWarning, match='ignores it'):
            wiring.switch_off(force=True)


def _copy_class(cls, **replace):
    namespace = {k: v for k, v in cls.__dict__.items()
                 if k not in ('__dict__', '__weakref__')}
    namespace.update(replace)
    return type(cls.__name__, (), namespace)


class TestTheDriftCheck:

    def test_the_current_code_has_not_drifted(self):
        assert wiring.check_drift() == []

    def test_a_renamed_parameter_is_found(self):
        def write_hdf5(self, filename, label):
            pass

        def read_hdf5(self, fname):
            pass

        fake = dict(CLASSES, InterpolationDatapoint=_copy_class(
            InterpolationDatapoint, write_hdf5=write_hdf5,
            read_hdf5=read_hdf5))
        problems = wiring.check_drift(fake)
        assert len(problems) == 2
        assert any(p.startswith('InterpolationDatapoint.write_hdf5') and
                   "'fname'" in p for p in problems)
        assert any(p.startswith('InterpolationDatapoint.read_hdf5')
                   for p in problems)

    def test_a_missing_method_or_line_is_found(self):
        fake_generator = _copy_class(IMForceFieldGenerator)
        del fake_generator.set_up_the_system
        problems = wiring.check_drift(dict(CLASSES,
                                           IMForceFieldGenerator=fake_generator))
        assert any('IMForceFieldGenerator.set_up_the_system is missing' in p
                   for p in problems)
        assert any('no source to check' in p or 'no longer contains' in p
                   for p in problems)

    def test_switching_on_is_refused_after_a_drift(self, monkeypatch):
        monkeypatch.setattr(wiring, 'SOURCE_FACTS', wiring.SOURCE_FACTS + (
            ('IMForceFieldGenerator', 'set_up_the_system',
             'self.a_line_that_is_not_there = 1'),))
        with pytest.raises(VeloxChemError, match='a_line_that_is_not_there'):
            wiring.switch_on()
        assert not wiring.is_switched_on()

    def test_a_clash_with_a_setting_of_veloxchem_is_found(self, monkeypatch):
        original = InterpolationDriver.__init__

        def init(self, *args, **kwargs):
            original(self, *args, **kwargs)
            self._input_keywords['im_settings']['description_g7'] = (
                'str', 'a setting of its own')

        fake = dict(CLASSES, InterpolationDriver=_copy_class(
            InterpolationDriver, __init__=init))
        problems = wiring.check_drift(fake)
        assert any('clash' in p and 'description_g7' in p for p in problems)


class TestWhatTheWiringRefusesOrIgnores:

    def test_an_unknown_library_key_is_refused(self, ethanol, z_matrix,
                                               files):
        with wiring.msi_library_wiring():
            with pytest.raises(VeloxChemError, match='unknown MSI class'):
                base._driver(z_matrix, ethanol, dict(
                    base.SETTINGS, description_libary=files['lib_a']))
            point = InterpolationDatapoint(z_matrix)
            with pytest.raises(VeloxChemError, match='unknown MSI class'):
                point.update_settings({'description_typing': None})

    def test_with_the_wiring_off_a_settings_dict_is_ignored(self, ethanol,
                                                            z_matrix, files):
        """The residual risk: VeloxChem's update_settings ignores keys it
        does not know, so a library in a settings dict does nothing while
        the wiring is off (and nothing says so)."""

        driver = base._driver(z_matrix, ethanol, dict(
            base.SETTINGS, imforcefield_file=files['lib_db'],
            description_library=files['lib_b']))
        assert not driver.uses_row_description()
        assert not hasattr(driver, 'description_library')
        driver.compute(base._geometry(ethanol, 0.05, 61))
        assert driver.row_description is None
        # the database was built with another library; nothing checked it
        record = workflow.read_library_record(files['lib_db'])
        assert record['library_id'] == 'unit-test-workflow-v1'
        assert record['content_sha256'] != MSIClassLibrary(
            files['lib_b'], ostream=OutputStream(None)).content_sha256

    def test_describe_driver_says_when_the_wiring_is_off(self, ethanol,
                                                         z_matrix, files):
        driver = base._driver(z_matrix, ethanol, dict(
            base.SETTINGS, imforcefield_file=files['plain_db']))
        wiring.use_msi_library(driver, files['lib_a'])
        driver.compute(base._geometry(ethanol, 0.05, 71))
        assert workflow.describe_driver(driver, print_report=False)[
            'wiring_switched_on'] is True
        with pytest.warns(RuntimeWarning):
            wiring.switch_off(force=True)
        report = workflow.describe_driver(driver, print_report=False)
        assert report['wiring_switched_on'] is False
        assert any('switched off' in w for w in report['warnings'])


# ------------------------------------------------------------------ stage S5c

class _Lines:
    """An output stream that keeps the lines it is given."""

    def __init__(self):
        self.lines = []

    def print_warning(self, line):
        self.lines.append(str(line))

    def print_info(self, line):
        self.lines.append(str(line))

    def print_blank(self):
        pass

    def flush(self):
        pass


def _worker_driver_library(settings, z_matrix):
    """In a spawned worker: a driver from the parent's settings dict."""

    import veloxchem.imlibrarywiring as worker_wiring
    from veloxchem.interpolationdriver import InterpolationDriver as Driver

    driver = Driver(z_matrix)
    driver.ostream.mute()
    driver.update_settings(settings)
    library = getattr(driver, 'description_library', None)
    return (worker_wiring.is_switched_on(),
            None if library is None else str(library),
            bool(driver.uses_row_description()))


class TestTheS5VerifierFindings:
    """Stage S5c: the S5 Verifier's findings (records/S5/verifier_S5.md,
    section 3): H-1, H-2, H-3 (S10), L-1, L-2, M-2."""

    def test_update_settings_after_the_entry_point_keeps_the_library(
            self, ethanol, z_matrix, files):
        # H-1: VeloxChem's rule, a setting absent from the dict keeps its
        # value; the library reaches every datapoint the driver reads
        driver = base._driver(z_matrix, ethanol, base.SETTINGS)
        wiring.use_msi_library(driver, files['lib_a'])
        driver.update_settings(dict(base.SETTINGS,
                                    imforcefield_file=files['lib_db']))
        assert driver.impes_dict['description_library'] == _resolved(
            files['lib_a'])
        assert driver.impes_dict['imforcefield_file'] == files['lib_db']
        driver.compute(base._geometry(ethanol, 0.05, 81))
        assert isinstance(driver._get_row_description(), LibraryRowDescription)
        assert {p.description_library for p in driver.qm_data_points} == {
            _resolved(files['lib_a'])}
        with pytest.warns(RuntimeWarning, match='ignores it'):
            wiring.switch_off(force=True)

    def test_update_settings_after_the_entry_point_checks_the_record(
            self, ethanol, z_matrix, files):
        # H-1: the record against the library the driver uses, before the
        # update (the driver stays as it was)
        driver = base._driver(z_matrix, ethanol, base.SETTINGS)
        wiring.use_msi_library(driver, files['lib_b'])
        before = driver.imforcefield_file
        with pytest.raises(VeloxChemError, match='refused'):
            driver.update_settings(dict(base.SETTINGS,
                                        imforcefield_file=files['lib_db']))
        assert driver.imforcefield_file == before
        assert driver.description_library == _resolved(files['lib_b'])
        with pytest.warns(RuntimeWarning, match='ignores it'):
            wiring.switch_off(force=True)

    def test_the_library_value_switches_the_wiring_on_where_unpickled(
            self, files):
        # H-2, and S5d (L-n1): in a settings dict the value is a plain str
        # (JSON, h5py) and its key a LibraryKey, which switches the wiring
        # on when the dict is unpickled in a process where the wiring is off;
        # on an object the value is a LibraryPath (the same hook)
        settings = wiring.msi_library_settings(files['lib_a'])
        value = settings['description_library']
        assert type(value) is str
        key = next(k for k in settings if k == 'description_library')
        assert isinstance(key, wiring.LibraryKey) and isinstance(key, str)
        assert json.loads(json.dumps(settings))['description_library'] == value
        assert copy.copy(key) is key and copy.deepcopy(key) is key
        data = pickle.dumps(settings)
        wiring.switch_off()
        copy.deepcopy(settings)
        assert not wiring.is_switched_on()          # copies switch nothing on
        restored = pickle.loads(data)
        assert wiring.is_switched_on()
        restored_key = next(k for k in restored if k == 'description_library')
        assert isinstance(restored_key, wiring.LibraryKey)
        assert 'same process' in wiring.wiring_status()['switched_on_by'][-1]
        point = InterpolationDatapoint()
        point.update_settings(restored)
        assert isinstance(point.description_library, wiring.LibraryPath)
        data = pickle.dumps(point.description_library)
        del point
        wiring.switch_off()
        assert isinstance(pickle.loads(data), wiring.LibraryPath)
        assert wiring.is_switched_on()
        wiring.switch_off()

    def test_a_spawned_worker_uses_the_library(self, files, z_matrix):
        # H-2 with multiprocessing's 'spawn' (the worker starts with the
        # wiring off and gets the settings dict pickled)
        settings = dict(base.SETTINGS,
                        **wiring.msi_library_settings(files['lib_a']))
        with multiprocessing.get_context('spawn').Pool(1) as pool:
            got = pool.apply(_worker_driver_library, (settings, z_matrix))
        assert got == (True, _resolved(files['lib_a']), True)
        wiring.switch_off()

    def test_switching_off_with_a_generator_is_refused_or_reported(
            self, files, monkeypatch):
        # H-3 (S10): refused unless forced; forced, the generator's own check
        # of unused settings names the library again
        generator = base._generator(monkeypatch)
        wiring.use_msi_library(generator, files['lib_a'])
        assert generator._check_user_settings() == []
        with pytest.raises(VeloxChemError, match='IMForceFieldGenerator'):
            wiring.switch_off()
        assert wiring.is_switched_on()
        with pytest.warns(RuntimeWarning, match='ignores it'):
            wiring.switch_off(force=True)
        messages = generator._check_user_settings()
        assert any('"description_library" is not used' in m for m in messages)

    def test_the_context_manager_leaves_the_wiring_on_with_live_objects(
            self, ethanol, z_matrix, files):
        # S5d (the user's answer A3, L-n3): a warning, no exception
        with pytest.warns(RuntimeWarning, match='stays on'):
            with wiring.msi_library_wiring():
                driver = base._driver(z_matrix, ethanol, base.SETTINGS)
                wiring.use_msi_library(driver, files['lib_a'])
        assert wiring.is_switched_on()
        assert driver.uses_row_description()
        del driver
        wiring.switch_off()                          # nothing alive now
        assert not wiring.is_switched_on()

    def test_an_exception_in_the_block_leaves_the_wiring_on_with_live_objects(
            self, ethanol, z_matrix, files):
        # S5e (L-d2): as a normal end (A3): on, a warning, the exception
        # propagates; never switched off with live objects
        with pytest.warns(RuntimeWarning, match='stays on'):
            with pytest.raises(KeyError):
                with wiring.msi_library_wiring():
                    driver = base._driver(z_matrix, ethanol, base.SETTINGS)
                    wiring.use_msi_library(driver, files['lib_a'])
                    raise KeyError('a typo in the block')
        assert wiring.is_switched_on()
        assert driver.uses_row_description()
        del driver
        wiring.switch_off()                          # nothing alive now
        assert not wiring.is_switched_on()
        # without live objects: off, the exception propagates, no warning
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            with pytest.raises(KeyError):
                with wiring.msi_library_wiring():
                    raise KeyError('nothing alive')
        assert not wiring.is_switched_on()
        # a block that switched the wiring off itself: nothing to do
        with wiring.msi_library_wiring():
            wiring.switch_off()
        assert not wiring.is_switched_on()

    def test_a_write_without_a_library_into_a_recorded_database(
            self, ethanol, z_matrix, files, tmp_path):
        # L-1: refused unless overridden; the override is counted
        database = tmp_path / 'recorded.h5'
        shutil.copyfile(files['lib_db'], database)
        before = workflow.read_library_record(database)
        point = base._datapoint(z_matrix, ethanol,
                                ethanol.get_coordinates_in_bohr(), -154.0,
                                np.zeros(27), np.eye(27), base.SETTINGS)
        point.ostream = _Lines()
        with wiring.msi_library_wiring():
            with pytest.raises(VeloxChemError, match='writes_without_library'):
                point.write_hdf5(str(database), 'point_9')
            assert workflow.read_library_record(database) == before
            with h5py.File(database, 'r') as h5f:
                assert not any(k.startswith('point_9_') for k in h5f)
            point.update_settings({'description_library_override': True})
            point.write_hdf5(str(database), 'point_9')
        record = workflow.read_library_record(database)
        assert record['writes_without_library']['n'] == 1
        assert workflow.mixed_of(record)['writes_without_library'] == 1
        assert any('writes_without_library' in x for x in point.ostream.lines)

    def test_a_mixed_database_is_reported(self, ethanol, z_matrix, files,
                                          tmp_path):
        # L-1: native datapoints, then one with a library
        database = tmp_path / 'mixed.h5'
        shutil.copyfile(files['plain_db'], database)
        n_plain = len(files['labels'])
        with wiring.msi_library_wiring():
            point = base._datapoint(z_matrix, ethanol,
                                    ethanol.get_coordinates_in_bohr(), -154.0,
                                    np.zeros(27), np.eye(27), base.SETTINGS)
            wiring.use_msi_library(point, files['lib_a'])
            point.ostream = _Lines()
            point.write_hdf5(str(database), f'point_{n_plain + 1}')
            del point
        record = workflow.read_library_record(database)
        assert record['datapoints_before_record'] == n_plain
        workflow._WARNED.clear()
        driver = base._driver(z_matrix, ethanol, dict(
            base.SETTINGS, imforcefield_file=str(database)))
        wiring.use_msi_library(driver, files['lib_a'])
        reader = InterpolationDatapoint(z_matrix)
        reader.update_settings(driver.impes_dict)
        reader.ostream = _Lines()
        reader.read_hdf5(str(database), files['labels'][0])
        assert any('mixed database' in x for x in reader.ostream.lines)
        driver.compute(base._geometry(ethanol, 0.05, 82))
        mixed = driver._get_row_description().driver_report['database_mixed']
        assert mixed['datapoints_before_record'] == n_plain
        report = workflow.describe_driver(driver, print_report=False)
        assert any('mixed' in w for w in report['warnings'])
        del reader
        with pytest.warns(RuntimeWarning, match='ignores it'):
            wiring.switch_off(force=True)

    def test_warnings_are_keyed_by_file_and_case(self, z_matrix, files):
        # L-2: a muted stream does not use up the warning; a later, different
        # case for the same file is printed
        workflow._WARNED.clear()
        label = files['labels'][0]
        with wiring.msi_library_wiring():
            muted = InterpolationDatapoint(z_matrix)
            muted.update_settings(dict(base.SETTINGS))
            muted.ostream = OutputStream(None)
            muted.read_hdf5(files['lib_db'], label)
            live = InterpolationDatapoint(z_matrix)
            live.update_settings(dict(base.SETTINGS))
            live.ostream = _Lines()
            live.read_hdf5(files['lib_db'], label)
            assert [x for x in live.ostream.lines
                    if 'unit-test-workflow-v1' in x]
            assert not [x for x in live.ostream.lines
                        if 'no library is set' in x]
            n_lines = len(live.ostream.lines)
            live.read_hdf5(files['lib_db'], files['labels'][1])
            assert len(live.ostream.lines) == n_lines     # the same case
            other = InterpolationDatapoint(z_matrix)
            other.update_settings(dict(base.SETTINGS))
            wiring.use_msi_library(other, files['lib_a'], g7='record')
            other.ostream = _Lines()
            other.read_hdf5(files['lib_db'], label)
            assert any('other settings' in x for x in other.ostream.lines)
            del other

    def test_a_driver_without_a_library_on_a_generator_database(
            self, ethanol, files, tmp_path, monkeypatch):
        # M-2: a construction path that drops the library keys is refused
        monkeypatch.chdir(tmp_path)
        generator = base._generator(monkeypatch)
        wiring.use_msi_library(generator, files['lib_a'])
        generator.set_up_the_system(ethanol)
        settings = generator.states_interpolation_settings[0]
        plain = {k: v for k, v in settings.items()
                 if not str(k).startswith('description_')}
        z = generator.roots_z_matrix[0]
        with pytest.raises(VeloxChemError, match='no library'):
            base._driver(z, ethanol, plain)
        allowed = base._driver(z, ethanol,
                               dict(plain, description_library_override=True))
        assert not allowed.uses_row_description()
        assert base._driver(z, ethanol, settings).uses_row_description()
        point = base._datapoint(z, ethanol, ethanol.get_coordinates_in_bohr(),
                                -154.0, np.zeros(27), np.eye(27), plain)
        with pytest.raises(VeloxChemError, match='no library'):
            point.write_hdf5(settings['imforcefield_file'], 'point_1')
        del allowed, point
        with pytest.warns(RuntimeWarning, match='ignores it'):
            wiring.switch_off(force=True)


def _stand_in_patch(self):
    """A foreign patch of InterpolationDriver.uses_row_description (a
    stand-in for the study's class patch)."""

    return False


def _foreign_patch_initializer():
    from veloxchem.interpolationdriver import InterpolationDriver as Driver

    Driver.uses_row_description = _stand_in_patch


class TestTheS5dPoints:
    """Stage S5d: the user's answers A1 to A4 (records/decisions.md,
    2026-11-26 17:55 UTC) and the user-control entry points."""

    def test_compare_and_frames_on_a_live_generator_database(
            self, ethanol, files, tmp_path, monkeypatch):
        # A1 (N-1): read only, with their own override; a native driver on
        # that database is still refused
        monkeypatch.chdir(tmp_path)
        database = tmp_path / 'gen.h5'
        shutil.copyfile(files['plain_db'], database)
        generator = base._generator(monkeypatch)
        wiring.use_msi_library(generator, files['lib_a'])
        generator.set_up_the_system(ethanol,
                                    imforcefieldfiles={0: str(database)})
        assert wiring.generator_database(str(database)) is not None
        frames = workflow.database_frames(str(database), ethanol,
                                          im_settings=base.SETTINGS)
        assert len(frames) == len(files['labels'])
        result = workflow.compare_descriptions(
            str(database), frames, ['native', files['lib_a']], ethanol,
            im_settings=base.SETTINGS, print_report=False)
        assert set(result['descriptions']) == {'native', files['lib_a']}
        assert not generator.description_library_override
        settings = generator.states_interpolation_settings[0]
        assert not settings['description_library_override']
        plain = {k: v for k, v in settings.items()
                 if not str(k).startswith('description_')}
        with pytest.raises(VeloxChemError, match='no library'):
            base._driver(generator.roots_z_matrix[0], ethanol, plain)
        with pytest.warns(RuntimeWarning, match='ignores it'):
            wiring.switch_off(force=True)

    def test_the_library_value_is_written_by_h5py(self, files, tmp_path):
        # A4 (L-n1)
        settings = wiring.msi_library_settings(files['lib_a'])
        with h5py.File(tmp_path / 'provenance.h5', 'w') as h5f:
            for key in ('description_library', 'description_g7',
                        'description_couplings'):
                h5f.attrs[key] = settings[key]
            h5f.create_dataset('library', data=settings['description_library'])
        with h5py.File(tmp_path / 'provenance.h5', 'r') as h5f:
            assert h5f.attrs['description_library'] == _resolved(
                files['lib_a'])
            assert h5f['library'][()].decode() == _resolved(files['lib_a'])
        wiring.switch_off()

    def test_the_unpickling_reason_says_what_happened(self, files):
        # A4 (L-n2): the same process, or another one (its pid)
        settings = wiring.msi_library_settings(files['lib_a'])
        data = pickle.dumps(settings)
        wiring.switch_off()
        pickle.loads(data)
        reason = wiring.wiring_status()['switched_on_by'][-1]
        assert 'same process' in reason and 'another process' not in reason
        wiring.switch_off()
        assert 'another process, ' in wiring._unpickled_reason(os.getpid() + 1)
        assert 'not recorded' in wiring._unpickled_reason(None)

    def test_a_forced_switch_off_is_named_at_set_up(self, ethanol, files,
                                                    tmp_path, monkeypatch):
        # A4 (L-n4)
        monkeypatch.chdir(tmp_path)
        generator = base._generator(monkeypatch)
        wiring.use_msi_library(generator, files['lib_a'])
        with pytest.warns(RuntimeWarning, match='ignores it'):
            wiring.switch_off(force=True)
        driver = InterpolationDriver()
        driver.ostream.mute()
        wiring.use_msi_library(driver, files['lib_a'])
        with pytest.raises(VeloxChemError, match='force=True') as error:
            generator.set_up_the_system(ethanol)
        assert 'set by hand' not in str(error.value)
        wiring.use_msi_library(generator, files['lib_a'])
        generator.set_up_the_system(ethanol)
        assert generator.states_interpolation_settings[0][
            'description_library'] == _resolved(files['lib_a'])
        del driver
        with pytest.warns(RuntimeWarning, match='ignores it'):
            wiring.switch_off(force=True)

    def test_a_refused_switch_on_at_unpickling_installs_refusal_shims(
            self, files, z_matrix, monkeypatch):
        # A4 (N-2): no exception while unpickling; the first use of the
        # library setting raises the refusal; other settings pass
        settings = dict(base.SETTINGS,
                        **wiring.msi_library_settings(files['lib_a']))
        data = pickle.dumps(settings)
        wiring.switch_off()
        refused_before = list(wiring._STATE['refused'])
        with monkeypatch.context() as patch:
            patch.setattr(InterpolationDriver, 'uses_row_description',
                          _stand_in_patch)
            restored = pickle.loads(data)
            assert not wiring.is_switched_on()
            status = wiring.wiring_status()
            assert status['refused_switch_on'][len(refused_before):]
            assert status['methods']['InterpolationDriver.update_settings'] \
                .startswith('refusal shim over ')
            driver = InterpolationDriver(z_matrix)
            driver.ostream.mute()
            with pytest.raises(VeloxChemError, match='could not be switched'):
                driver.update_settings(restored)
            driver.update_settings(base.SETTINGS)          # passes
            with pytest.raises(VeloxChemError, match='can not be switched on'):
                wiring.switch_on()
        # the foreign patch gone: switching on removes the shims
        wiring.switch_on()
        wiring.switch_off()
        assert _originals() == ORIGINALS_AT_IMPORT
        wiring._STATE['refused'][:] = refused_before

    def test_a_pool_worker_with_a_foreign_patch_raises_in_the_parent(
            self, files, z_matrix):
        # A4 (N-2) with multiprocessing.Pool ('spawn'): before S5d the pool
        # waited for ever
        settings = dict(base.SETTINGS,
                        **wiring.msi_library_settings(files['lib_a']))
        context = multiprocessing.get_context('spawn')
        with context.Pool(1, initializer=_foreign_patch_initializer) as pool:
            with pytest.raises(VeloxChemError, match='can not be switched on'):
                pool.starmap_async(_worker_driver_library,
                                   [(settings, z_matrix)]).get(timeout=120)
        wiring.switch_off()

    def test_the_status_counts_objects_with_a_library(self, files, z_matrix):
        point = InterpolationDatapoint(z_matrix)
        wiring.use_msi_library(point, files['lib_a'])
        status = wiring.msi_library_status()
        assert status['on'] and status['objects_with_library'] >= 1
        assert status['objects_with_library_by_class'][
            'InterpolationDatapoint'] >= 1
        del point
        assert wiring.msi_library_status()['objects_with_library'] == 0
        wiring.switch_off()

    def test_the_new_options_reach_a_generator_and_its_settings(
            self, ethanol, files, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        generator = base._generator(monkeypatch)
        wiring.use_msi_library(generator, files['lib_a'],
                               couplings_off=['two_rotor'],
                               fallback_chain=['specific', 'R'])
        assert generator.description_couplings_off == ['two_rotor']
        assert generator._check_user_settings() == []
        generator.set_up_the_system(ethanol)
        settings = generator.states_interpolation_settings[0]
        assert settings['description_couplings_off'] == ['two_rotor']
        assert settings['description_fallback_chain'] == ['specific', 'R']
        sampling = generator.sampling_states_interpolation_settings[0]
        assert sampling['description_couplings_off'] == ['two_rotor']
        with pytest.raises(VeloxChemError, match='couplings_off'):
            wiring.use_msi_library(InterpolationDatapoint(), files['lib_a'],
                                   couplings_off=['torsion_torsion'])
        with pytest.raises(VeloxChemError, match='fallback_chain'):
            wiring.use_msi_library(InterpolationDatapoint(), files['lib_a'],
                                   fallback_chain=['specific', 'parent', 'R'])
        with pytest.warns(RuntimeWarning, match='ignores it'):
            wiring.switch_off(force=True)
