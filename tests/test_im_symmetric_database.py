"""
Symmetry for every datapoint (stage S12, imseedsymmetry): the relabellings
of G by the interpolation driver's permutation sum (relabel='sum'), the
stored mirror images (sigma = diag(-1, 1, 1)) of the seed and dynamics
datapoints, the improper row map of the diagnosis, the radius tie, the
collector's add_point wrapper, the restart, the refusals and the defaults
falling through. Stage S12b (the S12 Verifier's findings): the refusal of
the sum on a database with stored relabelled images (H1), the mirrors
written on a restart (M2), the mirror-equivariant radius tie (M1), a mirror
left out only as a copy of its own datapoint (M3), the tie with mirror=True
and dynamics=False (L4).

Everything is built in this file and in test_im_seed_symmetry.py (MM
geometries, made-up or analytic gradients and Hessians). No QM: the
generator's QM drivers are stand-ins without a compute method, the
collector's QM methods are an analytic pair potential.
"""

import json
import os
import subprocess
import sys
import types
from pathlib import Path

import h5py
import numpy as np
import pytest

from veloxchem.molecule import Molecule
from veloxchem.outputstream import OutputStream
from veloxchem.errorhandler import VeloxChemError
from veloxchem.interpolationdatapoint import InterpolationDatapoint
from veloxchem.interpolationdriver import InterpolationDriver
from veloxchem.imforcefieldgenerator import IMForceFieldGenerator
from veloxchem.imdatabasepointcollecter import IMDatabasePointCollecter
import veloxchem.imseedsymmetry as ss
import veloxchem.imlibrarywiring as wiring

import test_im_library_workflow as base
import test_im_seed_symmetry as s8

GENERATOR_ORIGINALS = {name: IMForceFieldGenerator.__dict__[name] for name, _ in ss.TARGETS}
DB_ORIGINALS = {f'{c}.{m}': ss._db_class(mod, c).__dict__[m]
                for _, mod, c, m, _ in ss.DB_TARGETS}
SIGMA = np.array([-1.0, 1.0, 1.0])


@pytest.fixture(autouse=True)
def restored():
    """Every test starts and ends with the original methods of the generator,
    the driver and the collector."""

    assert not wiring.is_switched_on()
    yield
    ss.uninstall()
    ss._DYNAMICS_LOGS.clear()
    for name, original in GENERATOR_ORIGINALS.items():
        assert IMForceFieldGenerator.__dict__[name] is original
    for key, original in DB_ORIGINALS.items():
        cls_name, name = key.split('.')
        cls = InterpolationDriver if cls_name == 'InterpolationDriver' else IMDatabasePointCollecter
        assert cls.__dict__[name] is original
    if wiring.is_switched_on():
        import gc
        gc.collect()
        wiring.switch_off(force=True)
        raise AssertionError('a test left the library wiring on')


# ---------------------------------------------------------------------------- helpers

def _set_up(monkeypatch, tmp_path, xyz=s8.TRIVINYLBENZENE, tc=False):
    monkeypatch.chdir(tmp_path)
    molecule = s8._molecule(xyz)
    generator = s8._generator(monkeypatch)
    generator.use_tc_weights = tc
    generator.set_up_the_system(molecule)
    return molecule, generator


def _moved(molecule, scale, seed):
    return base._geometry(molecule, scale, seed)


def _relabelled(molecule, perm=None, mirror=False):
    x = np.asarray(molecule.get_coordinates_in_bohr(), dtype=float)
    if perm is not None:
        x = x[np.asarray(perm, dtype=int)]
    if mirror:
        x = x * SIGMA
    out = Molecule(molecule.get_labels(), x, 'bohr')
    out.set_charge(0)
    out.set_multiplicity(1)
    return out


def _important(generator, kinds=('bonds', 'dihedrals', 'impropers')):
    """Important coordinates of every section that is asked for (0-based
    z-matrix rows; the impropers make the tc gate see an improper)."""

    z = generator.roots_z_matrix[0]
    out = {'bonds': [], 'angles': [], 'dihedrals': [], 'impropers': []}
    for section in kinds:
        out[section] = [tuple(int(a) for a in z[section][0])]
    return out


def _write(generator, molecule, settings, seed, label=None, important=None):
    point = s8._made_up_datapoint(generator, molecule, seed=seed)
    if important is not None:
        point.imp_int_coordinates = important
    return point, generator._write_interpolation_datapoint(point, 0, settings, label)


def _driver(generator, molecule, settings):
    database = settings[0]['imforcefield_file']
    driver = generator._load_interpolation_driver(molecule, 0, settings, database)
    driver.ostream = OutputStream(None)
    return driver


def _eval(driver, molecule):
    driver.compute(molecule)
    return float(driver.impes_coordinate.energy), np.array(driver.impes_coordinate.gradient)


def _with_key(generator, perms):
    out = {0: dict(generator.states_interpolation_settings[0])}
    out[0][ss.PERMUTATIONS_KEY] = [list(map(int, p)) for p in perms]
    return out


def _assert_invariant(driver, molecule, perms, mirror=False, rel=1e-10):
    e0, g0 = _eval(driver, molecule)
    worst_e, worst_g = 0.0, 0.0
    for mirrored in ((False, True) if mirror else (False,)):
        for perm in perms:
            e, g = _eval(driver, _relabelled(molecule, perm, mirrored))
            # E(y') = E(y); grad E(y') = grad E(y)[perm] (then sigma)
            expected = g0[np.asarray(perm, dtype=int)]
            if mirrored:
                expected = expected * SIGMA
            worst_e = max(worst_e, abs(e - e0))
            worst_g = max(worst_g, float(np.max(np.abs(g - expected))))
    assert worst_e <= rel * abs(e0), worst_e
    assert worst_g <= rel * float(np.max(np.abs(g0))), worst_g
    return worst_e, worst_g


def _labels(path):
    return s8._labels(path)


# ---------------------------------------------------------------------------- the sum

class TestTheSum:

    @pytest.mark.parametrize('xyz, n', [(s8.TRIVINYLBENZENE, 6), (s8.STYRENE, 2)])
    def test_the_sum_is_invariant_and_covariant(self, monkeypatch, tmp_path, xyz, n):
        molecule, generator = _set_up(monkeypatch, tmp_path, xyz)
        perms = s8._group(molecule)
        assert len(perms) == n and ss.check_group(perms, molecule.get_labels()) == []
        settings = _with_key(generator, perms)
        for k, seed in enumerate((11, 12, 13)):
            _write(generator, _moved(molecule, 0.05 * k, seed), settings, seed)
        ss.use_symmetric_interpolation()
        driver = _driver(generator, molecule, settings)
        _assert_invariant(driver, _moved(molecule, 0.1, 21), perms)
        # every datapoint enters once per relabelling, the identity first
        assert driver.term_datapoint_indices == list(range(3)) * n
        assert driver.term_permutations[0] is None

    def test_without_the_key_bit_identical(self, monkeypatch, tmp_path):
        molecule, generator = _set_up(monkeypatch, tmp_path)
        settings = generator.states_interpolation_settings
        for k, seed in enumerate((11, 12)):
            _write(generator, _moved(molecule, 0.05 * k, seed), settings, seed)
        y = _moved(molecule, 0.1, 21)
        e_before, g_before = _eval(_driver(generator, molecule, settings), y)
        ss.use_symmetric_interpolation()
        assert set(ss.status()['interpolation']['methods'].values()) == {'wrapper', 'original'}
        driver = _driver(generator, molecule, settings)
        e_after, g_after = _eval(driver, y)
        assert e_after == e_before and np.array_equal(g_after, g_before)
        assert driver._get_permutations() == [None]

    def test_the_refusals(self, monkeypatch, tmp_path):
        molecule, generator = _set_up(monkeypatch, tmp_path, s8.STYRENE)
        with pytest.raises(VeloxChemError, match='count every relabelled copy twice'):
            ss.use_symmetric_seed(generator, relabel='sum', images=True)
        with pytest.raises(VeloxChemError, match="mirror=True needs relabel='sum'"):
            ss.use_symmetric_seed(generator, mirror=True)
        with pytest.raises(VeloxChemError, match="dynamics=True needs relabel='sum'"):
            ss.use_symmetric_seed(generator, dynamics=True)
        with pytest.raises(VeloxChemError, match='relabel must be one of'):
            ss.use_symmetric_seed(generator, relabel='both')
        with pytest.raises(VeloxChemError, match='mirror_duplicate_angstrom'):
            ss.use_symmetric_database(generator, mirror_duplicate_angstrom=0)
        with pytest.raises(VeloxChemError, match='unknown option'):
            ss.use_symmetric_database(generator, mirrors=True)
        generator.sampling_settings = {'enabled': True}
        with pytest.raises(VeloxChemError, match='sampling pre-screen'):
            ss.use_symmetric_database(generator)
        generator.sampling_settings = {'enabled': False}
        generator.states_interpolation_settings[0]['permutation_symmetry'] = 'ring'
        with pytest.raises(VeloxChemError, match='sum the same copies twice'):
            ss.use_symmetric_database(generator)
        assert ss._settings_of(generator) is None
        # in the driver: the key together with permutation_symmetry
        generator.states_interpolation_settings[0]['permutation_symmetry'] = 'none'
        perms = s8._group(molecule)
        settings = _with_key(generator, perms)
        _write(generator, molecule, settings, 11)
        ss.use_symmetric_interpolation()
        bad = {0: dict(settings[0], permutation_symmetry='ring')}
        with pytest.raises(VeloxChemError, match='sum the same copies twice'):
            _eval(_driver(generator, molecule, bad), molecule)
        # a key that is not a group (no identity first)
        not_group = {0: dict(settings[0])}
        not_group[0][ss.PERMUTATIONS_KEY] = [list(map(int, perms[1]))]
        with pytest.raises(VeloxChemError, match='not an element-preserving group'):
            _eval(_driver(generator, molecule, not_group), molecule)

    def test_the_group_check(self):
        labels = ['C', 'C', 'H', 'H']
        assert ss.check_group([(0, 1, 2, 3), (1, 0, 3, 2)], labels) == []
        assert 'the identity is not the first member' in ss.check_group(
            [(1, 0, 3, 2), (0, 1, 2, 3)], labels)
        assert ss.check_group([(0, 1, 2, 3), (2, 1, 0, 3)], labels)[0].startswith(
            'member 1 maps atoms of other elements')
        assert ss.check_group([(0, 1, 2, 3), (0, 1, 3, 2), (1, 0, 2, 3)], labels) == [
            'not closed under composition']
        assert ss.check_group([(0, 1, 2), (0, 1, 2)], labels)[0].startswith('member 0 is not')


# ---------------------------------------------------------------------------- the mirror

class TestTheMirror:

    def test_the_mirror_model_is_an_exact_copy(self, monkeypatch, tmp_path):
        """T_m(sigma y) = T_s(y) and grad T_m(sigma y) = sigma grad T_s(y),
        with tc weights and important bonds, dihedrals and impropers."""

        molecule, generator = _set_up(monkeypatch, tmp_path, tc=True)
        settings = generator.states_interpolation_settings
        source = s8._made_up_datapoint(generator, molecule, seed=5)
        source.imp_int_coordinates = _important(generator)
        mirror = ss.mirror_datapoint(source, settings[0])
        assert np.array_equal(mirror.cartesian_coordinates, source.cartesian_coordinates * SIGMA)
        assert np.array_equal(mirror.gradient, source.gradient * SIGMA)
        d = np.tile(SIGMA, len(molecule.get_labels()))
        assert np.array_equal(mirror.hessian, d[:, None] * source.hessian * d[None, :])
        assert mirror.energy == source.energy
        assert mirror.imp_int_coordinates == source.imp_int_coordinates
        assert mirror.imp_int_coordinates is not source.imp_int_coordinates
        assert mirror.confidence_radius == source.confidence_radius
        generator._write_interpolation_datapoint(source, 0, settings, 'point_1')
        generator._write_interpolation_datapoint(mirror, 0, settings, 'point_1_symmetry_m')
        drivers = {}
        for label in ('point_1', 'point_1_symmetry_m'):
            driver = _driver(generator, molecule, settings)
            driver.qm_data_points = [p for p in driver.qm_data_points
                                     if str(p.point_label).startswith(label + '_rinv')]
            assert len(driver.qm_data_points) == 1
            drivers[label] = driver
        for seed in (31, 32, 33):
            y = _moved(molecule, 0.15, seed)
            e_s, g_s = _eval(drivers['point_1'], y)
            e_m, g_m = _eval(drivers['point_1_symmetry_m'], _relabelled(y, mirror=True))
            assert abs(e_m - e_s) <= 1e-12 * abs(e_s)
            assert np.max(np.abs(g_m - g_s * SIGMA)) <= 1e-10 * np.max(np.abs(g_s))

    def test_a_database_with_mirrors_and_the_sum_is_invariant(self, monkeypatch, tmp_path):
        """Invariance under G x {1, sigma}: the sum covers G, the stored
        mirrors (with their source's radius) cover sigma; tc weights with
        important impropers."""

        molecule, generator = _set_up(monkeypatch, tmp_path, tc=True)
        perms = s8._group(molecule)
        settings = _with_key(generator, perms)
        for k, seed in enumerate((11, 12)):
            point = s8._made_up_datapoint(generator, _moved(molecule, 0.08 * k, seed), seed=seed)
            point.imp_int_coordinates = _important(generator)
            point.confidence_radius = 0.4 + 0.2 * k         # the mirror takes it over
            label = generator._write_interpolation_datapoint(point, 0, settings)
            generator._write_interpolation_datapoint(
                ss.mirror_datapoint(point, settings[0]), 0, settings, ss.mirror_label(label))
        ss.use_symmetric_interpolation()
        driver = _driver(generator, molecule, settings)
        assert len(driver.qm_data_points) == 4
        for p in driver.qm_data_points:
            assert p.imp_int_coordinates['impropers']
        _assert_invariant(driver, _moved(molecule, 0.12, 41), perms, mirror=True)

    def test_the_duplicate_rule(self, monkeypatch, tmp_path):
        # the MMFF styrene of these tests is planar (in a tilted plane): its
        # mirror image is itself after a proper rotation
        styrene = s8._molecule(s8.STYRENE)
        x = np.asarray(styrene.get_coordinates_in_angstrom(), dtype=float)
        match = ss.mirror_duplicate(x, s8._group(styrene), 0.01)
        assert match['equal_to'] == 'itself' and match['rmsd'] < 1e-3
        flat = x.copy()
        flat[:, 2] = 0.0
        assert ss.mirror_duplicate(flat, s8._group(styrene), 0.01)['rmsd'] < 1e-10
        # 1,3,5-trivinylbenzene's MMFF conformer is not planar
        molecule = s8._molecule(s8.TRIVINYLBENZENE)
        perms = s8._group(molecule)
        x = np.asarray(molecule.get_coordinates_in_angstrom(), dtype=float)
        assert ss.mirror_duplicate(x, perms, 0.01) is None
        # another datapoint that is a relabelled mirror image of x
        inverse = ss.inverse_permutation(perms[1])
        twin = (x * SIGMA)[np.asarray(inverse)]
        match = ss.mirror_duplicate(x, perms, 0.01, [('point_7', twin)])
        assert match['equal_to'] == 'point_7' and match['rmsd'] < 1e-10
        assert match['permutation_index'] == 1


# ---------------------------------------------------------------------------- the row map

class TestTheRowMap:

    def test_impropers_map_by_centre_and_set(self, monkeypatch, tmp_path):
        molecule, generator = _set_up(monkeypatch, tmp_path)
        z = generator.roots_z_matrix[0]
        conn = molecule.get_connectivity_matrix()
        # VeloxChem's impropers have their centre first
        assert all(all(conn[imp[0], a] for a in imp[1:]) for imp in z['impropers'])
        coords, kinds = InterpolationDriver()._flatten_internal_coordinates(z)
        perms = s8._group(molecule)
        for perm in perms[1:]:
            perm = np.asarray(perm)
            assert InterpolationDriver._permuted_rows(perm, coords, kinds) is None
            rows = ss.improper_tolerant_rows(perm, coords, kinds)
            assert rows is not None and sorted(rows) == list(range(len(coords)))
            for r, (coord, kind) in enumerate(zip(coords, kinds)):
                mapped = tuple(int(perm[a]) for a in coord)
                target = coords[rows[r]]
                assert kinds[rows[r]] == kind
                if kind == 'improper':
                    assert target[0] == mapped[0] and set(target[1:]) == set(mapped[1:])
                else:
                    assert target in (mapped, mapped[::-1])
        assert np.array_equal(ss.improper_tolerant_rows(np.asarray(perms[0]), coords, kinds),
                              np.arange(len(coords)))

    def test_the_diagnosis_uses_the_row_map_with_the_key_only(self, monkeypatch, tmp_path):
        molecule, generator = _set_up(monkeypatch, tmp_path)
        perms = s8._group(molecule)
        settings = _with_key(generator, perms)
        for k, seed in enumerate((11, 12)):
            _write(generator, _moved(molecule, 0.05 * k, seed), settings, seed)
        ss.use_symmetric_interpolation()
        driver = _driver(generator, molecule, settings)
        y = _moved(molecule, 0.1, 21)
        driver.compute(y)
        entries = [(driver.qm_data_points[i], w, p) for i, w, p in
                   zip(driver.term_datapoint_indices, driver.normalized_weights_array,
                       driver.term_permutations)]
        assert sum(1 for e in entries if e[2] is not None) == 2 * (len(perms) - 1)
        qm_gradient = 0.01 * np.random.default_rng(3).standard_normal((len(y.get_labels()), 3))
        driver.determine_important_internal_coordinates(
            qm_gradient, y, generator.roots_z_matrix[0], entries)
        stats = driver.__dict__['_symmetric_row_map']
        assert stats['calls'] == 2 * (len(perms) - 1)
        assert stats['improper_map'] == stats['calls'] and stats['unmapped'] == 0
        assert stats['improper_rows_remapped'] > 0
        assert '_permuted_rows' not in driver.__dict__
        # a driver without the key: the original diagnosis, no row map
        plain = _driver(generator, molecule, generator.states_interpolation_settings)
        plain.compute(y)
        plain.determine_important_internal_coordinates(
            qm_gradient, y, generator.roots_z_matrix[0],
            [(plain.qm_data_points[i], w, p) for i, w, p in
             zip(plain.term_datapoint_indices, plain.normalized_weights_array,
                 plain.term_permutations)])
        assert '_symmetric_row_map' not in plain.__dict__


# ---------------------------------------------------------------------------- the seed stage

class TestTheSeedStage:

    def test_the_keys_and_the_mirror_of_a_seed_datapoint(self, monkeypatch, tmp_path):
        molecule, generator = _set_up(monkeypatch, tmp_path)
        ss.use_symmetric_database(generator)
        assert generator.symmetric_seed == ss.DATABASE_DEFAULTS
        generator.seed_structures = {0: {None: []}}
        state = ss._start_seed_stage(generator, molecule)
        state['active'] = True
        settings = generator.states_interpolation_settings
        perms = settings[0][ss.PERMUTATIONS_KEY]
        assert len(perms) == 6 and perms[0] == list(range(24))
        assert generator.sampling_states_interpolation_settings[0][ss.PERMUTATIONS_KEY] == perms
        config = settings[0][ss.DYNAMICS_KEY]
        assert config['mirror'] is True and config['tie_radii'] is True
        assert config['mirror_duplicate_angstrom'] == 0.01
        assert Path(config['log_file']).name == ss.LOG_NAME
        point, label = _write(generator, molecule, settings, 5,
                              important=_important(generator))
        assert label == 'point_1'
        database = settings[0]['imforcefield_file']
        assert _labels(database) == ['point_1', 'point_1_symmetry_m']
        assert _labels(Path(database).with_name('im_database_0_org.h5')) == \
            ['point_1', 'point_1_symmetry_m']
        stored = InterpolationDatapoint(generator.roots_z_matrix[0])
        stored.update_settings(settings[0])
        stored.read_hdf5(database, 'point_1_symmetry_m')
        x_m, g_m, h_m = ss.mirrored_cartesian(point.cartesian_coordinates, point.gradient,
                                              point.hessian)
        assert np.array_equal(stored.cartesian_coordinates, x_m)
        assert np.array_equal(stored.gradient, g_m) and np.array_equal(stored.hessian, h_m)
        assert {k: [tuple(c) for c in v] for k, v in stored.imp_int_coordinates.items()} == \
            {k: [tuple(c) for c in v] for k, v in point.imp_int_coordinates.items()}
        # no stored G image; the count leaves the mirror out
        assert generator.determine_datapoint_density(settings) == {0: 1}
        log = json.loads(Path(state['log_file']).read_text())
        assert log['relabel'] == 'sum' and log['mirror'] is True
        assert log['mirrors'][0]['label'] == 'point_1_symmetry_m'
        assert log['mirrors'][0]['important_coordinates']['impropers'] == 1
        assert log['datapoints'] == []
        # a second datapoint that is the relabelled mirror image of the first:
        # S12b (M3) its mirror is written anyway (a near-duplicate of point_1
        # under G, logged); leaving it out would break the closure under sigma
        twin = _relabelled(molecule, perms[2], mirror=True)
        _write(generator, twin, settings, 6)
        assert _labels(database) == ['point_1', 'point_1_symmetry_m', 'point_2',
                                     'point_2_symmetry_m']
        entry = json.loads(Path(state['log_file']).read_text())['mirrors'][-1]
        assert entry['left_out'] is False and entry['label'] == 'point_2_symmetry_m'
        assert entry['near_duplicate_of']['label'] == 'point_1'
        assert entry['near_duplicate_of']['rmsd_angstrom'] < 1e-6
        # the dynamics key: exactly S12's (dynamics=True)
        assert settings[0][ss.DYNAMICS_KEY] == {
            'mirror': True, 'mirror_duplicate_angstrom': 0.01, 'tie_radii': True,
            'log_file': state['log_file']}

    def test_the_mirror_enters_the_driver_of_the_growth(self, monkeypatch, tmp_path):
        """The real _grow_path with an analytic potential instead of QM: each
        accepted growth point is followed by its mirror in the in-memory
        driver, which sums over G."""

        molecule, generator = _set_up(monkeypatch, tmp_path, s8.STYRENE)
        ss.use_symmetric_database(generator)
        z = generator.roots_z_matrix[0]['dihedrals']
        key = tuple(a + 1 for a in next(d for d in z if {d[1], d[2]} == {1, 2}))
        generator.seed_structures = {0: {key: []}}
        state = ss._start_seed_stage(generator, molecule)
        state['active'] = True
        settings = generator.states_interpolation_settings
        labels = molecule.get_labels()
        inv = 1.0 / np.sqrt(np.repeat(molecule.get_masses(), 3))

        def qm(mol):
            x = mol.get_coordinates_in_bohr()
            e, g = s8._pair_energy_gradient(labels, x)
            return e, g, s8._pair_hessian(labels, x)

        e0, g0, h0 = qm(molecule)
        minimum = generator._build_interpolation_datapoint(
            molecule, generator.roots_z_matrix[0], settings[0], [], e0, g0, h0, inv)
        generator.eq_bond_length = None
        generator._write_interpolation_datapoint(minimum, 0, settings, 'point_1')
        driver = generator._load_interpolation_driver(molecule, 0, settings,
                                                      settings[0]['imforcefield_file'])
        driver.ostream = OutputStream(None)
        # the planar minimum's mirror is itself: left out
        assert len(driver.qm_data_points) == 1
        assert state['log']['mirrors'][0]['equal_to'] == 'itself'
        a = molecule.get_dihedral_in_degrees(key)
        candidates = []
        for k, angle in enumerate((a + 40.0, a + 80.0, a + 120.0)):
            mol = generator._copy_molecule(molecule)
            mol.set_dihedral_in_degrees(key, angle, verbose=False)
            e, g, _ = qm(mol)
            candidates.append({'half': 'A', 'target': angle % 360.0, 'angle': angle % 360.0,
                               'energy': e, 'molecule': mol, 'index': k, 'E_qm': e,
                               'G_qm': g.reshape(-1), 'basis': None})
        generator._compute_hessian = lambda drv, mol, basis: [qm(mol)[2]]
        generator._network_counters = {'optimizations': 0, 'single_points': 0, 'hessians': 0}
        minima = [{'index': 0, 'molecule': molecule, 'label': 'point_1', 'energy': e0}]
        path = {'A': 0, 'B': 0, 'bond': 0, 'arc': 0, 'orphan': False, 'index': 0}
        path_log = {'dihedral': list(key)}
        seed_settings = dict(generator._validate_seed_network_settings(),
                             e_thrsh_kcal_per_atom=1e-6, g_rmsd_thrsh=1e-6)
        generator._grow_path(path, candidates, driver, minima, [], {'gs': 'x'},
                             seed_settings, path_log)
        accepted = [it['label'] for it in path_log['iterations'] if it['accepted']]
        assert accepted, path_log
        assert len(driver._get_permutations()) == 2
        in_memory = [str(p.point_label) for p in driver.qm_data_points]
        for label in accepted:
            assert in_memory.index(ss.mirror_label(label)) == in_memory.index(label) + 1
        assert _labels(settings[0]['imforcefield_file']) == sorted(
            ['point_1'] + accepted + [ss.mirror_label(x) for x in accepted])
        assert state['drivers'] == []
        # the generator's own next label skips the mirrors
        assert generator.determine_datapoint_density(settings) == {0: 1 + len(accepted)}

    def test_the_restart_writes_the_keys_before_the_dynamics(self, monkeypatch, tmp_path):
        molecule, generator = _set_up(monkeypatch, tmp_path)
        settings = generator.states_interpolation_settings
        _write(generator, molecule, settings, 5)           # an existing database
        ss.use_symmetric_database(generator)
        assert ss.PERMUTATIONS_KEY not in settings[0]
        assert generator.determine_datapoint_density(settings) == {0: 1}
        assert len(settings[0][ss.PERMUTATIONS_KEY]) == 6
        assert settings[0][ss.DYNAMICS_KEY]['mirror'] is True
        log = json.loads((tmp_path / ss.LOG_NAME).read_text())
        assert log['restarts'][0]['group_n'] == 6
        assert ss.symmetric_interpolation_settings(tmp_path / ss.LOG_NAME) == {
            ss.PERMUTATIONS_KEY: settings[0][ss.PERMUTATIONS_KEY]}
        # S12b (M2): the missing mirror written before the dynamics
        assert _labels(settings[0]['imforcefield_file']) == ['point_1', 'point_1_symmetry_m']
        assert log['restarts'][0]['mirrors_backfilled'] == {
            'n_written': 1, 'n_left_out': 0, 'labels': ['point_1_symmetry_m']}
        assert log['mirrors'][0]['stage'] == 'restart'

    def test_the_restart_writes_the_missing_mirrors(self, monkeypatch, tmp_path):
        """The Verifier's restart_plain as a test (S12b, M2): a database of
        two computed points without mirrors, restarted with
        use_symmetric_database: both mirrors are written before the dynamics,
        exact, and the database read with the keys is invariant under
        G x {1, sigma} (S12: 1.9e-3 Hartree off under sigma)."""

        molecule, generator = _set_up(monkeypatch, tmp_path, tc=True)
        settings = generator.states_interpolation_settings
        sources = {}
        for k, seed in enumerate((11, 12)):
            point, label = _write(generator, _moved(molecule, 0.08 * k, seed), settings, seed,
                                  important=_important(generator))
            sources[label] = point
        database = settings[0]['imforcefield_file']
        assert _labels(database) == ['point_1', 'point_2']
        ss.use_symmetric_database(generator)
        assert generator.determine_datapoint_density(settings) == {0: 2}
        assert _labels(database) == ['point_1', 'point_1_symmetry_m', 'point_2',
                                     'point_2_symmetry_m']
        for label, point in sources.items():
            stored = InterpolationDatapoint(generator.roots_z_matrix[0])
            stored.update_settings(settings[0])
            stored.read_hdf5(database, ss.mirror_label(label))
            x_m, g_m, h_m = ss.mirrored_cartesian(point.cartesian_coordinates, point.gradient,
                                                  point.hessian)
            assert np.array_equal(stored.cartesian_coordinates, x_m)
            assert np.array_equal(stored.gradient, g_m) and np.array_equal(stored.hessian, h_m)
            assert float(stored.energy) == float(point.energy)
            assert float(stored.confidence_radius) == float(point.confidence_radius)
            assert {k: [tuple(c) for c in v] for k, v in stored.imp_int_coordinates.items()} == \
                {k: [tuple(c) for c in v] for k, v in point.imp_int_coordinates.items()}
        log = json.loads((tmp_path / ss.LOG_NAME).read_text())
        assert [(m['stage'], m['source'], m['label']) for m in log['mirrors']] == [
            ('restart', 'point_1', 'point_1_symmetry_m'), ('restart', 'point_2', 'point_2_symmetry_m')]
        # a second restart finds every mirror: nothing more is written
        settings[0].pop(ss.PERMUTATIONS_KEY)
        settings[0].pop(ss.DYNAMICS_KEY)
        generator.determine_datapoint_density(settings)
        log = json.loads((tmp_path / ss.LOG_NAME).read_text())
        assert log['restarts'][1]['mirrors_backfilled']['n_written'] == 0
        assert len(log['mirrors']) == 2
        ss.use_symmetric_interpolation()
        driver = _driver(generator, molecule, settings)
        perms = settings[0][ss.PERMUTATIONS_KEY]
        _assert_invariant(driver, _moved(molecule, 0.12, 41), perms, mirror=True)

    def test_a_restarted_mirror_equals_the_seed_stage_mirror(self, monkeypatch, tmp_path):
        """S12b (M2): the mirror written on a restart (the source read back from
        the database) equals the one the seed stage writes, dataset by
        dataset; a planar datapoint's mirror is left out as itself."""

        seed_dir, restart_dir = tmp_path / 'seed', tmp_path / 'restart'
        seed_dir.mkdir()
        restart_dir.mkdir()
        molecule, generator = _set_up(monkeypatch, seed_dir, tc=True)
        ss.use_symmetric_database(generator)
        generator.seed_structures = {0: {None: []}}
        state = ss._start_seed_stage(generator, molecule)
        state['active'] = True
        settings = generator.states_interpolation_settings
        _write(generator, _moved(molecule, 0.05, 17), settings, 17, important=_important(generator))
        state['active'] = False
        built = seed_dir / 'im_database_0.h5'
        assert _labels(built) == ['point_1', 'point_1_symmetry_m']
        # the same database without the mirror and without a log
        with h5py.File(built, 'r') as src, h5py.File(restart_dir / 'im_database_0.h5', 'w') as dst:
            for key in src.keys():
                if '_symmetry_m' not in key:
                    src.copy(key, dst)
        molecule2, generator2 = _set_up(monkeypatch, restart_dir, tc=True)
        ss.use_symmetric_database(generator2)
        generator2.determine_datapoint_density(generator2.states_interpolation_settings)
        with h5py.File(built, 'r') as a, h5py.File(restart_dir / 'im_database_0.h5', 'r') as b:
            keys = sorted(k for k in a.keys() if '_symmetry_m' in k)
            assert keys and keys == sorted(k for k in b.keys() if '_symmetry_m' in k)
            for key in keys:
                assert a[key].dtype == b[key].dtype and a[key].shape == b[key].shape, key
                assert np.array_equal(np.asarray(a[key][()]), np.asarray(b[key][()])), key
                assert dict(a[key].attrs) == dict(b[key].attrs), key
        # a planar datapoint (styrene's MMFF geometry is planar): left out as itself
        planar_dir = tmp_path / 'planar'
        planar_dir.mkdir()
        styrene, generator3 = _set_up(monkeypatch, planar_dir, s8.STYRENE)
        settings3 = generator3.states_interpolation_settings
        _write(generator3, styrene, settings3, 5)
        ss.use_symmetric_database(generator3)
        generator3.determine_datapoint_density(settings3)
        assert _labels(settings3[0]['imforcefield_file']) == ['point_1']
        entry = json.loads((planar_dir / ss.LOG_NAME).read_text())['mirrors'][0]
        assert entry['left_out'] is True and entry['equal_to'] == 'itself'
        assert entry['stage'] == 'restart'

    def test_the_sum_is_refused_on_a_database_with_stored_images(self, monkeypatch, tmp_path):
        """The Verifier's restart_images as a test (S12b, H1): a database built
        with S8's stored images (use_symmetric_seed's defaults), restarted with
        use_symmetric_database: refused at the density count, before the
        collector (S12 accepted it: 12 datapoints x 6 relabellings)."""

        molecule, generator = _set_up(monkeypatch, tmp_path)
        ss.use_symmetric_seed(generator)                    # S8: images=True
        generator.seed_structures = {0: {None: []}}
        state = ss._start_seed_stage(generator, molecule)
        state['active'] = True
        settings = generator.states_interpolation_settings
        _write(generator, molecule, settings, 5)
        state['active'] = False
        database = settings[0]['imforcefield_file']
        labels = _labels(database)
        assert len(labels) == 6 and ss.relabelled_image_labels(labels) == labels[1:]
        molecule2 = s8._molecule(s8.TRIVINYLBENZENE)
        generator2 = s8._generator(monkeypatch)
        generator2.set_up_the_system(molecule2)
        ss.use_symmetric_database(generator2)
        with pytest.raises(VeloxChemError, match='count every relabelled copy twice'):
            generator2.determine_datapoint_density(generator2.states_interpolation_settings)
        assert ss.PERMUTATIONS_KEY not in generator2.states_interpolation_settings[0]
        assert _labels(database) == labels                  # nothing written
        # a database without stored images whose log says images: true
        log_file = Path(database).parent / ss.LOG_NAME
        with h5py.File(database, 'a') as h5f:
            for key in list(h5f.keys()):
                if ss.relabelled_image_labels([key.split('_rinv')[0]]):
                    del h5f[key]
        assert _labels(database) == ['point_1']
        assert json.loads(log_file.read_text())['settings']['images'] is True
        with pytest.raises(VeloxChemError, match='says images: true'):
            generator2.determine_datapoint_density(generator2.states_interpolation_settings)
        assert ss.PERMUTATIONS_KEY not in generator2.states_interpolation_settings[0]

    def test_a_restart_on_an_s8_log_without_images_sets_the_reader(self, monkeypatch, tmp_path):
        """S12b (H1, the reader): an S8 log without images and without a group
        gets relabel 'sum' and G on a restart, so that
        symmetric_interpolation_settings reads it (S12 left it unreadable)."""

        molecule, generator = _set_up(monkeypatch, tmp_path)
        ss.use_symmetric_seed(generator, images=False)
        generator.seed_structures = {0: {None: []}}
        state = ss._start_seed_stage(generator, molecule)
        state['active'] = True
        settings = generator.states_interpolation_settings
        _write(generator, molecule, settings, 5)
        state['active'] = False
        log_file = tmp_path / ss.LOG_NAME
        assert json.loads(log_file.read_text())['group'] is None
        with pytest.raises(VeloxChemError, match="relabel 'images'"):
            ss.symmetric_interpolation_settings(log_file)
        generator2 = s8._generator(monkeypatch)
        generator2.set_up_the_system(s8._molecule(s8.TRIVINYLBENZENE))
        ss.use_symmetric_database(generator2)
        settings2 = generator2.states_interpolation_settings
        assert generator2.determine_datapoint_density(settings2) == {0: 1}
        log = json.loads(log_file.read_text())
        assert log['relabel'] == 'sum' and log['restarts'][0]['log_relabel_before'] is None
        assert ss.symmetric_interpolation_settings(log_file) == {
            ss.PERMUTATIONS_KEY: settings2[0][ss.PERMUTATIONS_KEY]}
        assert _labels(settings2[0]['imforcefield_file']) == ['point_1', 'point_1_symmetry_m']

    def test_mirror_without_dynamics_keeps_the_radius_tie(self, monkeypatch, tmp_path):
        """S12b (L4): mirror=True, dynamics=False: the dynamics key for the
        radius tie only (no mirror of the dynamics' points); without mirror
        and dynamics no key."""

        molecule, generator = _set_up(monkeypatch, tmp_path)
        ss.use_symmetric_database(generator, dynamics=False)
        generator.seed_structures = {0: {None: []}}
        state = ss._start_seed_stage(generator, molecule)
        settings = generator.states_interpolation_settings
        assert settings[0][ss.DYNAMICS_KEY] == {
            'mirror': False, 'mirror_duplicate_angstrom': 0.01, 'tie_radii': True,
            'log_file': state['log_file']}
        state['active'] = True
        _write(generator, molecule, settings, 5)
        state['active'] = False
        collector = _collector(generator, molecule, settings, monkeypatch)
        collector.add_point([(_moved(molecule, 0.1, 51), None, [0],
                              {'bonds': [], 'angles': [], 'dihedrals': [], 'impropers': []})])
        labels = collector.sorted_state_spec_im_labels[0]
        assert labels[:2] == ['point_1', 'point_1_symmetry_m'] and len(labels) == 3
        assert not ss.is_image_label(labels[2])             # no mirror of the new point
        assert _labels(settings[0]['imforcefield_file']) == sorted(labels)
        tied = ss._tie_radii(collector, [0.3, 0.5, 0.5], collector.qm_data_point_dict[0],
                             settings[0][ss.DYNAMICS_KEY], [0.5, 0.5, 0.5])
        assert np.array_equal(tied, [0.3, 0.3, 0.5])
        other = s8._generator(monkeypatch)
        other.set_up_the_system(molecule)
        ss.use_symmetric_database(other, mirror=False, dynamics=False)
        other.seed_structures = {0: {None: []}}
        ss._start_seed_stage(other, molecule)
        assert ss.DYNAMICS_KEY not in other.states_interpolation_settings[0]
        assert ss.PERMUTATIONS_KEY in other.states_interpolation_settings[0]


# ---------------------------------------------------------------------------- the collector

def _collector(generator, molecule, settings, monkeypatch):
    """An IMDatabasePointCollecter with the attributes add_point reads, its
    QM methods the analytic pair potential, the database loaded as run_qmmm
    does (_reload_interpolation_root_from_hdf5)."""

    labels = molecule.get_labels()
    collector = IMDatabasePointCollecter(ostream=OutputStream(None))
    collector.drivers = {'gs': ('energy', 'gradient', 'hessian')}
    collector.use_mass_weight = True
    collector.root_z_matrix = generator.roots_z_matrix
    collector.interpolation_settings = settings
    collector.use_opt_confidence_radius = [True, 'multi_grad', 0.5, 0.2]
    collector.sampling_enabled = False
    collector.density_around_data_point = {0: 1}
    collector.allowed_molecules = {0: {'molecules': [], 'qm_energies': [], 'qm_gradients': [],
                                       'im_energies': []}}
    collector.last_added = 0
    collector.current_state = 0
    collector.roots_to_follow = [0]
    collector.simulation = types.SimpleNamespace(saveState=lambda name: None)
    collector.qm_data_point_dict = {0: []}
    collector.sorted_state_spec_im_labels = {0: []}
    inv = 1.0 / np.sqrt(np.repeat(molecule.get_masses(), 3))
    driver = InterpolationDriver(generator.roots_z_matrix[0], ostream=OutputStream(None))
    driver.update_settings(settings[0])
    driver.impes_coordinate.inv_sqrt_masses = inv
    driver.symmetry_information = generator.symmetry_information['gs']
    collector.impes_drivers = {0: driver}
    collector._reload_interpolation_root_from_hdf5(0, inv)
    collector._compute_energy = lambda drv, mol, basis=None: (
        [s8._pair_energy_gradient(labels, mol.get_coordinates_in_bohr())[0]], None, None)
    collector._compute_gradient = lambda drv, mol, basis=None, scf=None, rsp=None: [
        s8._pair_energy_gradient(labels, mol.get_coordinates_in_bohr())[1]]
    collector._compute_hessian = lambda drv, mol, basis=None: [
        s8._pair_hessian(labels, mol.get_coordinates_in_bohr())]
    collector.write_qm_energy_determined_points_h5 = lambda *args, **kwargs: None
    return collector


class TestTheCollector:

    def _seeded(self, monkeypatch, tmp_path, option=True):
        molecule, generator = _set_up(monkeypatch, tmp_path)
        if option:
            ss.use_symmetric_database(generator)
            generator.seed_structures = {0: {None: []}}
            state = ss._start_seed_stage(generator, molecule)
            state['active'] = True
        settings = generator.states_interpolation_settings
        _write(generator, molecule, settings, 5)
        if option:
            state['active'] = False
        return molecule, generator, settings

    def test_add_point_writes_and_inserts_the_mirror_before_the_new_point(
            self, monkeypatch, tmp_path):
        molecule, generator, settings = self._seeded(monkeypatch, tmp_path)
        collector = _collector(generator, molecule, settings, monkeypatch)
        assert collector.sorted_state_spec_im_labels[0] == ['point_1', 'point_1_symmetry_m']
        new = _moved(molecule, 0.1, 51)
        important = {'bonds': [], 'angles': [], 'dihedrals': [],
                     'impropers': [tuple(generator.roots_z_matrix[0]['impropers'][0])]}
        collector.add_point([(new, None, [0], important)])
        labels = collector.sorted_state_spec_im_labels[0]
        points = collector.qm_data_point_dict[0]
        assert labels == ['point_1', 'point_1_symmetry_m', 'point_3_symmetry_m', 'point_3']
        assert len(points) == 4 and collector.impes_drivers[0].qm_data_points is points
        assert collector.impes_drivers[0].labels is labels
        assert all(str(p.point_label) == p._full_point_label(lab) for p, lab in zip(points, labels))
        source, mirror = points[3], points[2]
        assert np.array_equal(mirror.cartesian_coordinates, source.cartesian_coordinates * SIGMA)
        assert mirror.imp_int_coordinates == source.imp_int_coordinates
        assert mirror.confidence_radius == source.confidence_radius
        database = settings[0]['imforcefield_file']
        assert _labels(database) == sorted(labels)
        assert collector.density_around_data_point[0] == 2
        assert generator.determine_datapoint_density(settings) == {0: 2}
        # a new point that is the relabelled mirror image of point_3 (the
        # Verifier's C4c: point_7 = sigma point_5[G1]): S12b (M3) its mirror is
        # written and logged as a near-duplicate of point_3, the point itself
        # stays last, and the database stays closed under sigma
        perms = s8._group(molecule)
        twin = _relabelled(new, perms[1], mirror=True)
        collector.add_point([(twin, None, [0], important)])
        labels = collector.sorted_state_spec_im_labels[0]
        assert labels[-2:] == ['point_5_symmetry_m', 'point_5']
        log = json.loads(Path(settings[0][ss.DYNAMICS_KEY]['log_file']).read_text())
        mirrors = log[ss.DYNAMICS_LOG_KEY]['mirrors']
        assert [m['label'] for m in mirrors] == ['point_3_symmetry_m', 'point_5_symmetry_m']
        assert mirrors[1]['left_out'] is False
        assert mirrors[1]['near_duplicate_of']['label'] == 'point_3'
        assert mirrors[1]['near_duplicate_of']['rmsd_angstrom'] < 1e-6
        assert log[ss.DYNAMICS_LOG_KEY]['n_points_added'] == 2
        assert _labels(database) == sorted(labels)
        ss.use_symmetric_interpolation()
        driver = _driver(generator, molecule, settings)
        assert len(driver.qm_data_points) == 6
        for y in (_moved(new, 0.06, 52), _moved(twin, 0.06, 53)):
            _assert_invariant(driver, y, perms, mirror=True)
        assert log['mirrors'][0]['label'] == 'point_1_symmetry_m'      # the seed part kept
        assert log['dynamics'] is True and log['mirror'] is True        # the options kept

    def test_add_point_without_the_key_is_the_original(self, monkeypatch, tmp_path):
        other = s8._generator(monkeypatch)
        ss.use_symmetric_database(other)                    # installs every wrapper
        molecule, generator, settings = self._seeded(monkeypatch, tmp_path, option=False)
        collector = _collector(generator, molecule, settings, monkeypatch)
        collector.add_point([(_moved(molecule, 0.1, 51), None, [0],
                              {'bonds': [], 'angles': [], 'dihedrals': [], 'impropers': []})])
        assert collector.sorted_state_spec_im_labels[0] == ['point_1', 'point_2']
        assert _labels(settings[0]['imforcefield_file']) == ['point_1', 'point_2']

    def test_the_radius_tie(self, monkeypatch, tmp_path):
        molecule, generator, settings = self._seeded(monkeypatch, tmp_path)
        collector = _collector(generator, molecule, settings, monkeypatch)
        collector.add_point([(_moved(molecule, 0.1, 51), None, [0],
                              {'bonds': [], 'angles': [], 'dihedrals': [], 'impropers': []})])
        points = collector.qm_data_point_dict[0]
        assert collector.sorted_state_spec_im_labels[0] == [
            'point_1', 'point_1_symmetry_m', 'point_3_symmetry_m', 'point_3']
        config = settings[0][ss.DYNAMICS_KEY]
        log = ss._DYNAMICS_LOGS
        start = [0.5, 0.5, 0.5, 0.5]
        # S12b (M1): the fit moved the sources only -> both take the source's
        fitted = np.array([0.3, 0.5, 0.5, 0.9])
        tied = ss._tie_radii(collector, fitted, points, config, start)
        assert np.array_equal(tied, [0.3, 0.3, 0.9, 0.9])
        assert np.array_equal(fitted, [0.3, 0.5, 0.5, 0.9])      # the input is not changed
        record = log[config['log_file']]['radius_ties'][-1]
        assert record['n_ties'] == 2 and record['n_changed'] == 2
        assert record['labels_parallel_checked'] is True
        assert abs(record['max_abs_change'] - 0.4) < 1e-12
        assert record['fit_moved'] == {'both': 0, 'source_only': 2, 'image_only': 0, 'neither': 0}
        assert record['rule'] == {'one': 2, 'mean': 0, 'neither': 0}
        assert [g['source'] for g in record['groups']] == ['point_1', 'point_3']
        assert record['groups'][0] == {
            'source': 'point_1', 'members': ['point_1', 'point_1_symmetry_m'],
            'moved': ['point_1'], 'rule': 'one', 'radius_before': [0.5, 0.5],
            'radius_fitted': [0.3, 0.5], 'radius': [0.3, 0.3]}
        # the reflected fit (the mirrors moved): the same radii (the Verifier's
        # C4b; S12 reset them to the unmoved sources' 0.5)
        mirrored = np.array([0.5, 0.3, 0.9, 0.5])
        assert np.array_equal(ss._tie_radii(collector, mirrored, points, config, start), tied)
        record = log[config['log_file']]['radius_ties'][-1]
        assert record['fit_moved'] == {'both': 0, 'source_only': 0, 'image_only': 2, 'neither': 0}
        # both moved -> the mean; neither -> each keeps its radius
        both = np.array([0.3, 0.7, 0.4, 0.9])
        assert np.allclose(ss._tie_radii(collector, both, points, config, start),
                           [0.5, 0.5, 0.65, 0.65], rtol=0, atol=1e-15)
        assert log[config['log_file']]['radius_ties'][-1]['rule'] == {
            'one': 0, 'mean': 2, 'neither': 0}
        assert np.array_equal(ss._tie_radii(collector, both, points, config, both), both)
        record = log[config['log_file']]['radius_ties'][-1]
        assert record['rule'] == {'one': 0, 'mean': 0, 'neither': 2}
        assert record['n_changed'] == 0
        assert all(g['unequal_unmoved'] for g in record['groups'])
        # a list that is not the collector's: the labels from point_label
        copies = list(points)
        tied = ss._tie_radii(collector, fitted, copies, config, start)
        assert np.array_equal(tied, [0.3, 0.3, 0.9, 0.9])
        record = log[config['log_file']]['radius_ties'][-1]
        assert record['labels_parallel_checked'] is False and record['missing_source'] == []
        # an image without its source keeps its own radius (logged)
        tied = ss._tie_radii(collector, both[1:], points[1:], config, both[1:])
        assert np.array_equal(tied, [0.7, 0.4, 0.9])
        tied = ss._tie_radii(collector, fitted[1:], points[1:], config, start[1:])
        assert np.array_equal(tied, [0.5, 0.9, 0.9])
        record = log[config['log_file']]['radius_ties'][-1]
        assert record['missing_source'] == ['point_1_symmetry_m']

    def test_the_tie_groups_every_image_by_its_source(self, monkeypatch, tmp_path):
        """S12b (M1): a source with stored G images (S8's <label>_symmetry_<j>)
        and its mirror is one group: the fit moved one member -> all take its
        radius; two -> all take their mean."""

        molecule, generator, settings = self._seeded(monkeypatch, tmp_path)
        collector = _collector(generator, molecule, settings, monkeypatch)
        config = settings[0][ss.DYNAMICS_KEY]
        names = ['point_1', 'point_1_symmetry_1', 'point_1_symmetry_2', 'point_1_symmetry_m',
                 'point_2']
        points = []
        for k, name in enumerate(names):
            point = s8._made_up_datapoint(generator, _moved(molecule, 0.05, 60 + k), seed=60 + k)
            point.point_label = point._full_point_label(name)
            points.append(point)
        start = [0.5] * 5
        tied = ss._tie_radii(collector, [0.5, 0.5, 0.8, 0.5, 0.2], points, config, start)
        assert np.array_equal(tied, [0.8, 0.8, 0.8, 0.8, 0.2])
        tied = ss._tie_radii(collector, [0.5, 0.4, 0.8, 0.5, 0.2], points, config, start)
        assert np.allclose(tied, [0.6, 0.6, 0.6, 0.6, 0.2], rtol=0, atol=1e-15)
        record = ss._DYNAMICS_LOGS[config['log_file']]['radius_ties'][-1]
        assert record['n_ties'] == 3 and record['rule'] == {'one': 0, 'mean': 1, 'neither': 0}
        assert record['groups'][0]['moved'] == ['point_1_symmetry_1', 'point_1_symmetry_2']

    def test_the_tie_through_the_real_fit_is_mirror_equivariant(self, monkeypatch, tmp_path):
        """The Verifier's C4b as a test: VeloxChem's own radius fit
        (determine_trust_radius_gradient, wrapped) with the references near
        two computed datapoints (run A) and with the same references reflected
        (run B). S12 discarded run B's fit (the mirrors moved, the tie reset
        them to the sources' radii); S12b ends both runs with the same radii."""

        results = {}
        for side in ('source', 'mirror'):
            folder = tmp_path / side
            folder.mkdir()
            molecule, generator = _set_up(monkeypatch, folder)
            ss.use_symmetric_database(generator)
            generator.seed_structures = {0: {None: []}}
            state = ss._start_seed_stage(generator, molecule)
            state['active'] = True
            settings = generator.states_interpolation_settings
            labels = molecule.get_labels()
            inv = 1.0 / np.sqrt(np.repeat(molecule.get_masses(), 3))
            x0 = molecule.get_coordinates_in_bohr()
            geometries = [x0, x0 + 0.08 * np.random.default_rng(71).standard_normal(x0.shape),
                          x0 + 0.3 * np.random.default_rng(72).standard_normal(x0.shape)]
            for x in geometries:
                mol = Molecule(labels, x, 'bohr')
                e, g = s8._pair_energy_gradient(labels, x)
                point = generator._build_interpolation_datapoint(
                    mol, generator.roots_z_matrix[0], settings[0], [], e, g,
                    s8._pair_hessian(labels, x), inv)
                point.confidence_radius = 0.5
                generator._write_interpolation_datapoint(point, 0, settings)
            state['active'] = False
            collector = _collector(generator, molecule, settings, monkeypatch)
            collector.trust_radius_fit_cache = False
            collector.inv_sqrt_masses = inv
            driver = collector.impes_drivers[0]
            sign = ss.SIGMA if side == 'mirror' else np.ones(3)
            references, qm_e, qm_g, im_e = [], [], [], []
            for k in range(14):
                rng = np.random.default_rng(300 + k)
                y = (0.5 * (geometries[0] + geometries[1]) +
                     0.1 / np.sqrt(3) / 0.529177210903 * rng.standard_normal(x0.shape)) * sign
                mol = Molecule(labels, y, 'bohr')
                driver.compute(mol)
                e, g = s8._pair_energy_gradient(labels, y)
                references.append(mol)
                qm_e.append(e)
                qm_g.append(g.reshape(-1, 3))
                im_e.append(float(driver.impes_coordinate.energy))
            np.random.seed(5)                    # basinhopping draws from numpy's global state
            radii = collector.determine_trust_radius_gradient(
                references, qm_e, qm_g, im_e, collector.qm_data_point_dict[0], settings[0],
                generator.symmetry_information['gs'], generator.roots_z_matrix[0],
                exponent_p_q=(driver.exponent_p, driver.exponent_q))
            record = ss._DYNAMICS_LOGS[settings[0][ss.DYNAMICS_KEY]['log_file']]['radius_ties'][-1]
            results[side] = (dict(zip(collector.sorted_state_spec_im_labels[0],
                                      np.asarray(radii, dtype=float))), record)
            ss._DYNAMICS_LOGS.clear()
        radii_a, record_a = results['source']
        radii_b, record_b = results['mirror']
        assert record_a['fit_moved']['source_only'] >= 1 and record_a['fit_moved']['image_only'] == 0
        assert record_b['fit_moved']['image_only'] >= 1 and record_b['fit_moved']['source_only'] == 0
        moved = [g['source'] for g in record_a['groups'] if g['moved']]
        assert moved and any(radii_a[s] != 0.5 for s in moved)
        for label, radius in radii_a.items():
            assert radii_a[ss.source_label(label)] == radius          # tied
            assert abs(radii_b[label] - radius) <= 1e-6, (label, radius, radii_b[label])


# ---------------------------------------------------------------------------- the defaults

class TestTheDefaults:

    def test_importing_changes_nothing(self):
        code = ('import json, veloxchem, veloxchem.imseedsymmetry as s; '
                'print(json.dumps(s.status()))')
        result = subprocess.run([sys.executable, '-B', '-c', code], capture_output=True,
                                text=True, timeout=600,
                                env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
        assert result.returncode == 0, result.stderr
        status = json.loads(result.stdout.strip().splitlines()[-1])
        assert set(status['interpolation']['methods'].values()) == {'original'}
        assert status['interpolation']['installed'] == {'driver': False, 'collector': False}

    def test_the_entry_points_and_the_drift(self):
        import veloxchem as vlx
        assert vlx.use_symmetric_database is ss.use_symmetric_database
        assert vlx.use_symmetric_interpolation is ss.use_symmetric_interpolation
        assert vlx.symmetric_interpolation_settings is ss.symmetric_interpolation_settings
        assert ss.check_db_drift() == []

    def test_the_s8_defaults_stay(self, monkeypatch, tmp_path):
        molecule, generator = _set_up(monkeypatch, tmp_path)
        ss.use_symmetric_seed(generator)
        assert generator.symmetric_seed == ss.DEFAULTS
        assert ss.status()['interpolation']['installed'] == {'driver': False,
                                                             'collector': False}
        generator.seed_structures = {0: {None: []}}
        state = ss._start_seed_stage(generator, molecule)
        assert ss.PERMUTATIONS_KEY not in generator.states_interpolation_settings[0]
        assert 'mirrors' not in state['log'] and state['mirror'] is False

    def test_a_generator_without_the_setting_falls_through(self, monkeypatch, tmp_path):
        other = s8._generator(monkeypatch)
        ss.use_symmetric_database(other)
        assert set(ss.status(other)['methods'].values()) == {'wrapper'}
        assert set(ss.status()['interpolation']['methods'].values()) == {'wrapper'}
        molecule, generator = _set_up(monkeypatch, tmp_path)
        settings = generator.states_interpolation_settings
        _write(generator, molecule, settings, 5)
        assert _labels(settings[0]['imforcefield_file']) == ['point_1']
        assert ss.PERMUTATIONS_KEY not in settings[0]
        assert generator.determine_datapoint_density(settings) == {0: 1}
        assert generator._check_user_settings() == []
        assert other._check_user_settings() == []

    def test_the_log_helper(self, monkeypatch, tmp_path):
        molecule, generator = _set_up(monkeypatch, tmp_path, s8.STYRENE)
        ss.use_symmetric_seed(generator)
        generator.seed_structures = {0: {None: []}}
        state = ss._start_seed_stage(generator, molecule)
        with pytest.raises(VeloxChemError, match="relabel 'images'"):
            ss.symmetric_interpolation_settings(state['log_file'])


# ---------------------------------------------------------------------------- with the library

class TestWithTheLibrary:

    @pytest.mark.parametrize('order', ['library_first', 'symmetric_first'])
    def test_invariance_with_the_library(self, monkeypatch, tmp_path, order):
        """Ethanol (G: the three methyl turns) with the MSI library wiring and
        use_symmetric_database in either order: a seed datapoint and its
        mirror, the library description, invariance under G x {1, sigma}."""

        library = base._write_library(tmp_path / 'lib.json', base._library_dict())
        ethanol = base._molecule(base.ETHANOL_XYZ)
        folder = tmp_path / 'run'
        folder.mkdir()
        monkeypatch.chdir(folder)
        with wiring.msi_library_wiring():
            generator = s8._generator(monkeypatch)
            generator.use_tc_weights = True
            if order == 'symmetric_first':
                ss.use_symmetric_database(generator)
            wiring.use_msi_library(generator, library)
            if order == 'library_first':
                ss.use_symmetric_database(generator)
            assert wiring.check_drift() == [] and ss.check_db_drift() == []
            generator.set_up_the_system(ethanol)
            assert generator._check_user_settings() == []
            generator.seed_structures = {0: {None: []}}
            state = ss._start_seed_stage(generator, ethanol)
            state['active'] = True
            settings = generator.states_interpolation_settings
            perms = settings[0][ss.PERMUTATIONS_KEY]
            assert len(perms) == 3
            _write(generator, ethanol, settings, 5,
                   important=_important(generator, ('bonds', 'dihedrals')))
            _write(generator, _moved(ethanol, 0.08, 6), settings, 6,
                   important=_important(generator, ('angles', 'dihedrals')))
            state['active'] = False
            database = settings[0]['imforcefield_file']
            assert _labels(database) == ['point_1', 'point_1_symmetry_m', 'point_2',
                                         'point_2_symmetry_m']
            driver = _driver(generator, ethanol, settings)
            assert driver.uses_row_description()
            _assert_invariant(driver, _moved(ethanol, 0.1, 7), perms, mirror=True)
            del driver, generator
            import gc
            gc.collect()
        assert not wiring.is_switched_on()
