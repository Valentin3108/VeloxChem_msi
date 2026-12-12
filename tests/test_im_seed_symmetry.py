"""
The symmetry-aware conformer-network seed stage (stage S8, imseedsymmetry):
the group G of feasible automorphisms, the image permutation of the gradient
and Hessian, the label scheme, the scanned dihedrals of part 1, the unique
range of part 2 (decision and scan specification), the images of part 3
written and counted, the wrappers falling through without the call, the
coexistence with the MSI library wiring, and that importing changes nothing.

Everything is built in this file (MM geometries of RDKit ETKDG + MMFF94,
made-up or analytic gradients and Hessians). No QM: the generator's QM
drivers are stand-ins without a compute method.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from veloxchem.molecule import Molecule
from veloxchem.outputstream import OutputStream
from veloxchem.errorhandler import VeloxChemError
from veloxchem.mmforcefieldgenerator import MMForceFieldGenerator
from veloxchem.interpolationdatapoint import InterpolationDatapoint
from veloxchem.interpolationdriver import InterpolationDriver
from veloxchem.imforcefieldgenerator import IMForceFieldGenerator
import veloxchem.imseedsymmetry as ss
import veloxchem.imlibrarywiring as wiring
import veloxchem.imlibraryworkflow as workflow

import test_im_library_workflow as base

ORIGINALS_AT_IMPORT = {name: IMForceFieldGenerator.__dict__[name]
                       for name, _ in ss.TARGETS}
STATUS_AT_IMPORT = ss.status()

STYRENE = """16
styrene C=Cc1ccccc1 RDKit ETKDG seed 1 + MMFF94
C      2.63340510     1.07495686    -0.43625443
C      1.92525065     0.05224292     0.06118382
C      0.45766532    -0.08429222     0.06465481
C     -0.41128178     0.87521463    -0.47244778
C     -1.79726571     0.68761564    -0.43877104
C     -2.33461058    -0.46254406     0.13266376
C     -1.48699992    -1.42614152     0.67090149
C     -0.10213710    -1.23750158     0.63663085
H      3.71798843     1.06239204    -0.38005268
H      2.18301296     1.94104889    -0.90564798
H      2.47631762    -0.77089601     0.51292439
H     -0.03076044     1.78505571    -0.92653401
H     -2.45527314     1.44302921    -0.86043345
H     -3.41129142    -0.60707500     0.15818409
H     -1.90059351    -2.32607477     1.11829530
H      0.53657351    -2.00703073     1.06470287
"""

O_DIVINYLBENZENE = """20
o-divinylbenzene C=Cc1ccccc1C=C RDKit ETKDG seed 1 + MMFF94
C      2.33606408    -1.96681427     0.04212170
C      1.16969226    -1.50930177    -0.43122488
C      0.66493464    -0.14513400    -0.19124248
C      1.51735006     0.95071469    -0.41544896
C      1.06725400     2.25970914    -0.23751630
C     -0.24354106     2.49319767     0.16243758
C     -1.10682850     1.41803884     0.37803158
C     -0.67397783     0.09296467     0.19206571
C     -1.60697161    -1.01383078     0.47108322
C     -2.86177025    -1.06656776     0.00579041
H      2.99490044    -1.35416005     0.64932412
H      2.64985856    -2.98571494    -0.16146588
H      0.52633882    -2.16291984    -1.01554027
H      2.54232533     0.79083438    -0.74300126
H      1.74101268     3.09413216    -0.41327498
H     -0.59635845     3.51062463     0.30894731
H     -2.12408745     1.62243007     0.70488489
H     -1.21791982    -1.82754083     1.07858570
H     -3.27930365    -0.28690712    -0.62341523
H     -3.49897223    -1.91375491     0.23885804
"""

P_DIVINYLBENZENE = """20
p-divinylbenzene C=Cc1ccc(C=C)cc1 RDKit ETKDG seed 1 + MMFF94
C     -3.79684040    -0.46259277    -0.69239433
C     -2.87223063     0.36315462    -0.18436390
C     -1.41487076     0.14776199    -0.16523787
C     -0.79128619    -0.98652035    -0.69406344
C      0.60262421    -1.13120427    -0.64416622
C      1.41487119    -0.14776456    -0.06488078
C      2.87223347    -0.36315424    -0.04576186
C      3.79684108     0.46259043     0.46227737
C      0.79128553     0.98651948     0.46394155
C     -0.60262485     1.13120353     0.41404541
H     -3.55947227    -1.41057510    -1.15966812
H     -4.84819835    -0.19353850    -0.64762407
H     -3.21776797     1.29320714     0.26401354
H     -1.36919915    -1.78161790    -1.15537611
H      1.04311363    -2.03103569    -1.06851906
H      3.21777239    -1.29320202    -0.49414858
H      3.55946535     1.41056867     0.92955439
H      4.84820126     0.19354228     0.41751653
H      1.36919750     1.78161994     0.92525013
H     -1.04311501     2.03103731     0.83839338
"""

TRIVINYLBENZENE = """24
1,3,5-trivinylbenzene C=Cc1cc(C=C)cc(C=C)c1 RDKit ETKDG seed 1 + MMFF94
C      3.70295261     0.22896898    -0.66669031
C      2.67367358    -0.59030126    -0.91775475
C      1.29820515    -0.36542843    -0.45133633
C      0.50761165    -1.47464619    -0.12175596
C     -0.82511224    -1.32020600     0.28267080
C     -1.59747008    -2.51603903     0.64743679
C     -2.90913973    -2.66928059     0.42458016
C     -1.35843444    -0.02769926     0.37543095
C     -0.58846172     1.09810747     0.05203535
C     -1.21338845     2.42659358     0.12417591
C     -0.57223242     3.54956530     0.47281021
C      0.73201310     0.91469416    -0.38081905
H      4.69545880    -0.00822292    -1.03721286
H      3.59788822     1.13646387    -0.08128891
H      2.84566349    -1.50123554    -1.48687349
H      0.93488774    -2.47372034    -0.18539414
H     -1.03866944    -3.32607539     1.11107356
H     -3.41060733    -3.58762417     0.71419825
H     -3.51259599    -1.90853172    -0.05946654
H     -2.38152380     0.10855974     0.71904479
H     -2.27551846     2.47107496    -0.10645586
H      0.47889304     3.56296453     0.74138171
H     -1.10479441     4.49474220     0.51317249
H      1.32070113     1.77727608    -0.68296279
"""

DIVINYLNAPHTHALENE = """26
2,6-divinylnaphthalene C=Cc1ccc2cc(C=C)ccc2c1 RDKit ETKDG seed 1 + MMFF94
C      4.81439697     0.76124383    -1.11421849
C      3.95773433     0.24216077    -0.22451498
C      2.48621061     0.24669786    -0.31146455
C      1.77702101     0.81531144    -1.37399816
C      0.37773139     0.78793899    -1.39959056
C     -0.35128687     0.19031851    -0.36174913
C     -1.75941789     0.15583874    -0.37494732
C     -2.48853301    -0.44176852     0.66288316
C     -3.96097174    -0.50364269     0.69559109
C     -4.80512394    -0.01813187    -0.22448273
C     -1.77728794    -1.01096294     1.72658147
C     -0.37910130    -0.98509129     1.75477437
C      0.34786290    -0.38725072     0.71640773
C      1.75502448    -0.35153484     0.72736865
H      4.50287541     1.25748512    -2.02528627
H      5.88442476     0.69596320    -0.93928154
H      4.37724587    -0.23574503     0.65927564
H      2.29213567     1.29082330    -2.20319281
H     -0.13830268     1.24090322    -2.24338432
H     -2.27950560     0.60683463    -1.21538729
H     -4.39296721    -0.99841380     1.56405524
H     -4.48184460     0.49081387    -1.12430454
H     -5.87727985    -0.12594953    -0.08758586
H     -2.30304345    -1.48504274     2.55268695
H      0.13668944    -1.43802107     2.59850342
H      2.28531323    -0.80077845     1.56526081
"""

SETTINGS = dict(base.SETTINGS)
STYRENE_VINYL_BOND = (1, 2)            # 0-based: the vinyl CH to the ring


def _molecule(xyz):
    molecule = Molecule.read_xyz_string(xyz)
    molecule.set_charge(0)
    molecule.set_multiplicity(1)
    return molecule


def _rotatable(molecule):
    """The MM rotatable bonds (0-based), as set_up_the_system takes them."""

    ff = MMForceFieldGenerator()
    ff.ostream.mute()
    ff.partial_charges = molecule.get_partial_charges(molecule.get_charge())
    ff.create_topology(molecule)
    return [tuple(sorted((i - 1, j - 1))) for i, j in ff.rotatable_bonds]


def _group(molecule, tolerance=0.15):
    return ss.feasible_automorphisms(
        molecule.get_labels(), molecule.get_coordinates_in_angstrom(),
        ss.bonds_of(molecule.get_connectivity_matrix()), _rotatable(molecule),
        tolerance)


def _pair_parameters(labels):
    """Element-pair constants of a made-up pair potential (invariant under
    any element-preserving permutation)."""

    k = {('C', 'C'): 0.30, ('C', 'H'): 0.25, ('H', 'H'): 0.05}
    r0 = {('C', 'C'): 2.9, ('C', 'H'): 2.4, ('H', 'H'): 3.5}
    n = len(labels)
    kk, rr = np.zeros((n, n)), np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            key = tuple(sorted((labels[i], labels[j])))
            kk[i, j], rr[i, j] = k[key], r0[key]
    return kk, rr


def _pair_energy_gradient(labels, x):
    """E = sum_{i<j} k_ij (r_ij - r0_ij)^2 / r_ij (bohr, hartree) and its
    Cartesian gradient."""

    x = np.asarray(x, dtype=float).reshape(-1, 3)
    kk, rr = _pair_parameters(labels)
    n = len(x)
    energy, grad = 0.0, np.zeros_like(x)
    for i in range(n):
        for j in range(i + 1, n):
            d = x[i] - x[j]
            r = np.linalg.norm(d)
            f = kk[i, j] * (r - rr[i, j]) ** 2 / r
            df = kk[i, j] * (1.0 - rr[i, j] ** 2 / r ** 2)
            energy += f
            grad[i] += df * d / r
            grad[j] -= df * d / r
    return energy, grad


def _pair_hessian(labels, x, h=1e-4):
    x = np.asarray(x, dtype=float).reshape(-1)
    n3 = x.size
    hess = np.zeros((n3, n3))
    for a in range(n3):
        xp, xm = x.copy(), x.copy()
        xp[a] += h
        xm[a] -= h
        gp = _pair_energy_gradient(labels, xp)[1].reshape(-1)
        gm = _pair_energy_gradient(labels, xm)[1].reshape(-1)
        hess[a] = (gp - gm) / (2.0 * h)
    return 0.5 * (hess + hess.T)


class _NoQM:
    """A stand-in QM driver: no compute method."""

    def __init__(self, *args, **kwargs):
        pass


def _generator(monkeypatch, conformers=False):
    import veloxchem.imforcefieldgenerator as generator_module

    with monkeypatch.context() as patch:
        for name in ('XtbDriver', 'XtbGradientDriver', 'XtbHessianDriver'):
            patch.setattr(generator_module, name, _NoQM)
        generator = generator_module.IMForceFieldGenerator(_NoQM())
    generator.ostream = OutputStream(None)
    generator.add_conformal_structures = conformers
    generator.seed_conformer_network = True
    generator.seed_duplicate_rmsd_thrsh = 0.05
    for name, value in SETTINGS.items():
        if hasattr(generator, name):
            setattr(generator, name, value)
    return generator


def _made_up_datapoint(generator, molecule, constraints=(), seed=5):
    """A datapoint as the generator builds it (_build_interpolation_datapoint)
    from made-up QM data."""

    rng = np.random.default_rng(seed)
    n3 = 3 * len(molecule.get_labels())
    a = rng.standard_normal((n3, n3))
    hessian = 0.05 * (a @ a.T) / n3 + 0.3 * np.eye(n3)
    gradient = 0.01 * rng.standard_normal((n3 // 3, 3))
    settings = generator.states_interpolation_settings[0]
    inv = 1.0 / np.sqrt(np.repeat(molecule.get_masses(), 3))
    return generator._build_interpolation_datapoint(
        molecule, generator.roots_z_matrix[0], settings, list(constraints),
        -300.0, gradient, hessian, inv if settings['use_mass_weight'] else None)


def _labels(path):
    with h5py.File(path, 'r') as h5f:
        return sorted(k[:-len('_rinv_dihedral_energy')] for k in h5f.keys()
                      if k.endswith('_rinv_dihedral_energy'))


@pytest.fixture(autouse=True)
def restored():
    """Every test starts and ends with the original methods (the wrappers
    are installed by use_symmetric_seed and taken out here)."""

    assert not wiring.is_switched_on()
    yield
    if ss._STATE['installed']:
        ss.uninstall()
    for name, original in ORIGINALS_AT_IMPORT.items():
        assert IMForceFieldGenerator.__dict__[name] is original
    if wiring.is_switched_on():
        import gc
        import warnings
        gc.collect()
        try:
            wiring.switch_off()
        except VeloxChemError:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                wiring.switch_off(force=True)
            raise AssertionError('a test left objects with a library alive')


# ---------------------------------------------------------------------------- import

class TestImport:

    def test_importing_changes_nothing(self):
        assert STATUS_AT_IMPORT['installed'] is False
        assert set(STATUS_AT_IMPORT['methods'].values()) == {'original'}
        code = ('import json, veloxchem, veloxchem.imseedsymmetry as s; '
                'from veloxchem.imforcefieldgenerator import '
                'IMForceFieldGenerator as G; '
                'print(json.dumps([s.status(), [getattr(G.__dict__[n], '
                '"__module__", "") for n, _ in s.TARGETS]]))')
        result = subprocess.run([sys.executable, '-B', '-c', code],
                                capture_output=True, text=True, timeout=600,
                                env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
        assert result.returncode == 0, result.stderr
        status, modules = json.loads(result.stdout.strip().splitlines()[-1])
        assert status['installed'] is False
        assert set(status['methods'].values()) == {'original'}
        assert set(modules) == {'veloxchem.imforcefieldgenerator'}

    def test_the_entry_points_are_exported(self):
        import veloxchem as vlx
        assert vlx.use_symmetric_seed is ss.use_symmetric_seed
        assert vlx.symmetric_seed_status is ss.status

    def test_nothing_drifted_in_the_generator(self):
        assert ss.check_drift() == []


# ---------------------------------------------------------------------------- G

class TestTheGroup:

    @pytest.mark.parametrize('xyz, expected', [
        (STYRENE, 2), (O_DIVINYLBENZENE, 2), (TRIVINYLBENZENE, 6),
        (DIVINYLNAPHTHALENE, 2), (P_DIVINYLBENZENE, 4)])
    def test_the_group_sizes(self, xyz, expected):
        group = _group(_molecule(xyz))
        assert len(group) == expected
        assert group[0] == tuple(range(len(group[0])))
        # a group: closed under composition and inverse
        members = set(group)
        for p in group:
            assert tuple(ss.inverse_permutation(p)) in members
            for q in group:
                assert tuple(np.asarray(p)[np.asarray(q)]) in members

    def test_p_divinylbenzene_is_the_ring_d2_group(self):
        # the planar ring's D2 symmetry: the identity, the flip about the
        # long axis (both arms kept), the swap of the arms with and without
        # that flip; the vinyl fragments map onto each other unchanged
        molecule = _molecule(P_DIVINYLBENZENE)
        group = _group(molecule)
        arm_1, arm_2 = {0, 1, 10, 11, 12}, {6, 7, 15, 16, 17}
        fixes_arms = [p for p in group if all(p[a] == a for a in arm_1 | arm_2)]
        swaps_arms = [p for p in group if {p[a] for a in arm_1} == arm_2]
        assert len(fixes_arms) == 2 and len(swaps_arms) == 2

    def test_the_terminal_ch2_swap_is_not_feasible(self):
        molecule = _molecule(STYRENE)
        # with any geometry accepted the graph has 4 automorphisms (the ring
        # flip and the swap of the two H of =CH2); the swap needs a rotation
        # about C=C, so the vinyl fragment does not map by a proper rotation
        assert len(_group(molecule, tolerance=100.0)) == 4
        group = _group(molecule)
        assert len(group) == 2
        assert all(p[9] == 9 and p[8] == 8 for p in group)

    def test_more_than_max_images_is_refused(self):
        molecule = _molecule(TRIVINYLBENZENE)
        with pytest.raises(ValueError, match='more than 3 feasible'):
            ss.feasible_automorphisms(
                molecule.get_labels(), molecule.get_coordinates_in_angstrom(),
                ss.bonds_of(molecule.get_connectivity_matrix()),
                _rotatable(molecule), 0.15, max_count=3)


# ---------------------------------------------------------------------------- images

class TestTheImageArrays:

    def test_the_permutation_of_gradient_and_hessian(self):
        molecule = _molecule(STYRENE)
        labels = molecule.get_labels()
        x = molecule.get_coordinates_in_bohr()
        perm = _group(molecule)[1]
        energy, grad = _pair_energy_gradient(labels, x)
        hess = _pair_hessian(labels, x)
        x_img, g_img, h_img = ss.permuted_cartesian(perm, x, grad, hess)
        # the explicit definition: atom a of the image is atom perm[a]
        for a in range(len(perm)):
            assert np.array_equal(x_img[a], x[perm[a]])
            assert np.array_equal(g_img[a], grad[perm[a]])
            for b in range(len(perm)):
                assert np.array_equal(h_img[3 * a:3 * a + 3, 3 * b:3 * b + 3],
                                      hess[3 * perm[a]:3 * perm[a] + 3,
                                           3 * perm[b]:3 * perm[b] + 3])
        # the physics: the permutation-invariant potential at the image has
        # the same energy and exactly the permuted gradient and Hessian
        energy_img, grad_at_img = _pair_energy_gradient(labels, x_img)
        assert abs(energy_img - energy) < 1e-12
        assert np.abs(grad_at_img - g_img).max() < 1e-12
        assert np.abs(_pair_hessian(labels, x_img) - h_img).max() < 1e-8
        # mass weighting commutes with the permutation (same elements)
        inv = 1.0 / np.sqrt(np.repeat(molecule.get_masses(), 3))
        _, gw_img, hw_img = ss.permuted_cartesian(
            perm, x, inv.reshape(-1, 3) * grad, (inv[:, None] * hess) * inv[None, :])
        assert np.array_equal(gw_img, inv.reshape(-1, 3) * g_img)
        assert np.allclose(hw_img, (inv[:, None] * h_img) * inv[None, :], rtol=0, atol=0)

    def test_the_label_scheme(self):
        assert ss.image_label('point_3', 4) == 'point_3_symmetry_4'
        assert ss.is_image_label('point_3_symmetry_4')
        assert not ss.is_image_label('point_3')
        assert int('point_3_symmetry_4'.split('_')[1]) == 3

    def test_images_equal_after_alignment_are_left_out(self):
        molecule = _molecule(TRIVINYLBENZENE)
        group = _group(molecule)
        x = molecule.get_coordinates_in_angstrom()
        kept, dropped = ss.distinct_images(x, group, 0.15)
        assert len(kept) + len(dropped) == len(group) - 1
        # a structure that is exactly C3-symmetric under the cyclic
        # relabelling p (sym[p[b]] = R sym[b]): the two cyclic images are rigid
        # rotations of it, hence the same datapoint, and are left out
        t = 2.0 * np.pi / 3.0
        rot = np.array([[np.cos(t), -np.sin(t), 0.0], [np.sin(t), np.cos(t), 0.0],
                        [0.0, 0.0, 1.0]])
        cyclic = [q for q in group if ss.permutation_order(q) == 3]
        assert len(cyclic) == 2
        p = np.asarray(cyclic[0])
        centre = x[[2, 3, 4, 7, 8, 11]].mean(axis=0)
        sym = np.zeros_like(x)
        done = set()
        for a in range(len(x)):
            if a in done:
                continue
            v = x[a] - centre
            sym[a], sym[p[a]], sym[p[p[a]]] = v, rot @ v, rot @ rot @ v
            done |= {a, int(p[a]), int(p[p[a]])}
        assert np.abs(sym[p] - sym @ rot.T).max() < 1e-12
        kept, dropped = ss.distinct_images(sym, group, 0.01)
        assert {i for i, name, _ in dropped if name == 'original'} == {
            group.index(c) for c in cyclic}

    def test_a_constraint_is_mapped_to_the_atoms_that_carry_it(self):
        molecule = _molecule(STYRENE)
        x = molecule.get_coordinates_in_bohr()
        perm = _group(molecule)[1]
        dihedral = (3, 2, 1, 0)
        mapped = ss.mapped_constraint(dihedral, perm)
        x_img = x[np.asarray(perm)]
        for a, b in zip(dihedral, mapped):
            assert np.array_equal(x_img[b], x[a])


# ---------------------------------------------------------------------------- part 1

class TestPartOne:

    def test_the_keys_for_trivinylbenzene(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        molecule = _molecule(TRIVINYLBENZENE)
        generator = _generator(monkeypatch, conformers=True)
        generator.set_up_the_system(molecule)
        # ConformerGenerator leaves out the three symmetric vinyl bonds
        assert list(generator.seed_structures[0].keys()) == [None]
        assert len(generator.seed_conformers) == 1
        ss.use_symmetric_seed(generator)
        state = ss._start_seed_stage(generator, molecule)
        keys = [k for k in generator.seed_structures[0] if k is not None]
        assert len(keys) == 3
        z = generator.roots_z_matrix[0]['dihedrals']
        bonds = {frozenset((k[1] - 1, k[2] - 1)) for k in keys}
        assert bonds == {frozenset(b) for b in generator.all_rotatable_bonds}
        for key in keys:
            assert generator._zmat_oriented(key, z) == key
            assert all(molecule.get_labels()[a - 1] == 'C' for a in key)
        assert [e['dihedral'] for e in state['log']['bonds_added']] == [list(k) for k in keys]
        assert len(state['perms']) == 6
        log = json.loads(Path(state['log_file']).read_text())
        assert log['group']['n'] == 6 and len(log['bonds_added']) == 3

    def test_no_key_for_a_bond_that_has_one(self):
        molecule = _molecule(O_DIVINYLBENZENE)
        bonds = ss.bonds_of(molecule.get_connectivity_matrix())
        z = [(0, 1, 2, 3), (1, 2, 3, 4), (10, 0, 1, 2), (7, 8, 9, 18)]
        added, skipped = ss.seed_dihedral_keys(
            molecule.get_labels(), bonds, z, [(1, 2), (7, 8)], [(1, 2, 3, 4)])
        assert added == [] and skipped == [{'bond': [8, 9], 'reason':
                                            'no proper dihedral of the z-matrix '
                                            'around the bond'}]
        added, _ = ss.seed_dihedral_keys(molecule.get_labels(), bonds,
                                         z + [(6, 7, 8, 9)], [(7, 8)], [])
        assert added == [{'bond': [8, 9], 'dihedral': [7, 8, 9, 10]}]


# ---------------------------------------------------------------------------- part 2

def _planar_styrene():
    molecule = _molecule(STYRENE)
    molecule.set_dihedral_in_degrees((1, 2, 3, 4), 180.0, verbose=False)
    return molecule


class TestPartTwo:

    def test_the_decision_for_planar_styrene(self):
        molecule = _planar_styrene()
        group = _group(molecule)
        decision = ss.unique_range_decision(
            molecule.get_coordinates_in_angstrom(), group,
            ss.bonds_of(molecule.get_connectivity_matrix()), (1, 2, 3, 4), 0.5)
        assert decision['exact'] and decision['m'] == 2
        assert decision['permutation_index'] == 1
        # the ring side is rotated, the vinyl side fixed
        assert set(decision['rotated_side']) == {3, 4, 5, 6, 7, 8, 12, 13, 14, 15, 16}
        assert decision['rmsd_angstrom'] < 0.5

    def test_the_spec_of_planar_styrene(self):
        spec = ss.unique_range_spec(180.0, 15.0, 2)
        assert spec['length'] == 180.0 and spec['step'] == 15.0
        assert spec['A'] == {'start': 195.0, 'end': 345.0, 'n': 11}
        assert spec['B']['n'] == 0
        targets = np.linspace(spec['A']['start'], spec['A']['end'], spec['A']['n'])
        assert np.allclose(targets % 360.0, np.arange(195.0, 346.0, 15.0))
        # neither A (180) nor P(A) (180 + 180) is a scan point
        assert not np.any(np.isclose(targets % 360.0, 0.0))
        assert not np.any(np.isclose(targets % 360.0, 180.0))
        assert ss.unique_range_spec(10.0, 15.0, 3)['A']['n'] == 7

    def test_trivinylbenzene_needs_the_other_vinyls_as_mirror_images(self):
        molecule = _molecule(TRIVINYLBENZENE)
        group = _group(molecule)
        bonds = ss.bonds_of(molecule.get_connectivity_matrix())
        x = molecule.get_coordinates_in_angstrom()
        # vinyl 1: the other two vinyls point to different sides of the
        # common ring CH (atom 8), vinyl 3: both to the same side of atom 4
        d_58 = molecule.get_dihedral_in_degrees((8, 5, 6, 7))
        d_98 = molecule.get_dihedral_in_degrees((8, 9, 10, 11))
        assert abs(((d_58 - d_98 + 180.0) % 360.0) - 180.0) > 90.0
        first = ss.unique_range_decision(x, group, bonds, (1, 2, 3, 4), 0.5)
        assert not first['exact'] and first['best_rmsd_angstrom'] > 1.0
        third = ss.unique_range_decision(x, group, bonds, (11, 10, 9, 8), 0.5)
        assert third['exact'] and third['m'] == 2

    def test_no_unique_range_without_a_side_fixing_automorphism(self):
        molecule = _molecule(O_DIVINYLBENZENE)
        decision = ss.unique_range_decision(
            molecule.get_coordinates_in_angstrom(), _group(molecule),
            ss.bonds_of(molecule.get_connectivity_matrix()), (1, 2, 3, 4), 0.5)
        assert not decision['exact'] and decision['n_candidates'] == 0

    def test_the_wrapper_scans_the_unique_range(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        molecule = _planar_styrene()
        generator = _generator(monkeypatch)
        generator.set_up_the_system(molecule)
        ss.use_symmetric_seed(generator)
        key = (1, 2, 3, 4)
        z = generator.roots_z_matrix[0]['dihedrals']
        if generator._zmat_oriented(key, z) is None:
            key = tuple(k + 1 for k in next(d for d in z if {d[1], d[2]} == {1, 2}))
        generator.seed_structures = {0: {key: []}}
        state = ss._start_seed_stage(generator, molecule)
        state['active'] = True
        calls = []

        def fake_optimize(start, constraints, states_basis, transition=False):
            scan = [c for c in constraints if isinstance(c, str) and c.startswith('scan')][0]
            parts = scan.split()
            targets = np.linspace(float(parts[6]), float(parts[7]), int(parts[8]))
            calls.append(scan)
            geoms = []
            for t in targets:
                m = generator._copy_molecule(start)
                m.set_dihedral_in_degrees(key, float(t), verbose=False)
                geoms.append(m.get_xyz_string())
            return {'scan_geometries': geoms, 'scan_energies': [-1.0] * len(geoms)}

        generator._network_optimize = fake_optimize
        generator._network_counters = {'optimizations': 0, 'single_points': 0, 'hessians': 0}
        a = molecule.get_dihedral_in_degrees(key) % 360.0
        minima = [{'index': 0, 'molecule': molecule, 'angles': [a], 'energy': -1.0,
                   'node': True, 'label': 'point_1'}]
        network = {'bonds': [{'key': key, 'states': [{'centre': a, 'members': [0],
                                                       'spread': 0.0}],
                              'arcs': [(0, 0)]}], 'state_of': {0: [0]}}
        path = {'bond': 0, 'arc': 0, 'A': 0, 'B': 0, 'orphan': False,
                'direction': 1, 'index': 0}
        path_log = {}
        settings = generator._validate_seed_network_settings()
        candidates = generator._relaxed_path_scan(path, network, minima, {'gs': 'x'},
                                                  settings, path_log)
        assert '_path_scan_spec' not in generator.__dict__
        assert path_log['spec']['length'] == 180.0
        assert path_log['spec']['A']['n'] == 11 and path_log['spec']['B']['n'] == 0
        assert path_log['spec']['unique_range']['m'] == 2
        assert len(calls) == 1 and len(candidates) == 11, path_log["violations"]
        assert state['log']['paths'][0]['exact'] is True
        # without the setting: the full circle (two halves of 12 points)
        generator.symmetric_seed = None
        path_log = {}
        calls.clear()
        candidates = generator._relaxed_path_scan(path, network, minima, {'gs': 'x'},
                                                  settings, path_log)
        assert path_log['spec']['length'] == 360.0
        assert path_log['spec']['A']['n'] == 12 and path_log['spec']['B']['n'] == 12
        assert len(calls) == 2

    def test_unique_range_is_off_without_images(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        molecule = _planar_styrene()
        generator = _generator(monkeypatch)
        generator.set_up_the_system(molecule)
        ss.use_symmetric_seed(generator, images=False)
        state = ss._start_seed_stage(generator, molecule)
        assert state['unique_range'] is False and state['perms'] is None
        assert any('unique_range needs images' in w for w in state['log']['warnings'])


# ---------------------------------------------------------------------------- part 3

class TestPartThree:

    def _set_up(self, monkeypatch, tmp_path, xyz=STYRENE):
        monkeypatch.chdir(tmp_path)
        molecule = _molecule(xyz)
        generator = _generator(monkeypatch)
        generator.set_up_the_system(molecule)
        return molecule, generator

    def test_images_are_written_and_not_counted(self, monkeypatch, tmp_path):
        molecule, generator = self._set_up(monkeypatch, tmp_path)
        ss.use_symmetric_seed(generator)
        z = generator.roots_z_matrix[0]['dihedrals']
        key = tuple(a + 1 for a in next(d for d in z if {d[1], d[2]} == {1, 2}))
        generator.seed_structures = {0: {key: []}}
        state = ss._start_seed_stage(generator, molecule)
        state['active'] = True
        settings = generator.states_interpolation_settings
        point = _made_up_datapoint(generator, molecule, constraints=[key])
        label = generator._write_interpolation_datapoint(point, 0, settings)
        assert label == 'point_1'
        database = settings[0]['imforcefield_file']
        assert _labels(database) == ['point_1', 'point_1_symmetry_1']
        assert _labels(Path(database).with_name('im_database_0_org.h5')) == \
            ['point_1', 'point_1_symmetry_1']
        image = InterpolationDatapoint(generator.roots_z_matrix[0])
        image.update_settings(settings[0])
        image.read_hdf5(database, 'point_1_symmetry_1')
        perm = state['perms'][1]
        x_img, g_img, h_img = ss.permuted_cartesian(perm, point.cartesian_coordinates,
                                                    point.gradient, point.hessian)
        assert float(image.energy) == float(point.energy)
        assert np.array_equal(image.cartesian_coordinates, x_img)
        assert np.array_equal(image.gradient, g_img)
        assert np.array_equal(image.hessian, h_img)
        # the important coordinate (the scanned dihedral) maps onto the
        # dihedral over the other ortho carbon: kept if a z-matrix row
        mapped = tuple(a + 1 for a in ss.mapped_constraint([k - 1 for k in key], perm))
        record = state['log']['datapoints'][0]['images'][0]
        if generator._zmat_oriented(mapped, z) is None:
            assert record['constraints_dropped'] and not record['constraints_1based']
        else:
            assert record['constraints_1based'] == [list(generator._zmat_oriented(mapped, z))]
        # the generator's own count leaves the images out: the next label
        # (a second point with the vinyl turned by 40 deg)
        turned = generator._copy_molecule(molecule)
        turned.set_dihedral_in_degrees(key, molecule.get_dihedral_in_degrees(key) + 40.0,
                                       verbose=False)
        nxt = generator._write_interpolation_datapoint(
            _made_up_datapoint(generator, turned, seed=6), 0, settings)
        assert nxt == 'point_2'
        assert generator.determine_datapoint_density(settings) == {0: 2}
        assert len(_labels(database)) == 4
        log = json.loads(Path(state['log_file']).read_text())
        assert [d['label'] for d in log['datapoints']] == ['point_1', 'point_2']

    def test_an_image_equal_to_a_datapoint_in_the_database_is_left_out(self, monkeypatch,
                                                                       tmp_path):
        molecule, generator = self._set_up(monkeypatch, tmp_path)
        ss.use_symmetric_seed(generator)
        generator.seed_structures = {0: {None: []}}
        state = ss._start_seed_stage(generator, molecule)
        state['active'] = True
        settings = generator.states_interpolation_settings
        generator._write_interpolation_datapoint(_made_up_datapoint(generator, molecule), 0,
                                                 settings)
        # a second computed point at the image's geometry (as a symmetry-
        # equivalent minimum that the seed stage keeps as its own)
        perm = np.asarray(state['perms'][1])
        twin = Molecule(molecule.get_labels(), molecule.get_coordinates_in_bohr()[perm], 'bohr')
        twin.set_charge(0)
        twin.set_multiplicity(1)
        label = generator._write_interpolation_datapoint(
            _made_up_datapoint(generator, twin, seed=8), 0, settings)
        assert label == 'point_2'
        assert _labels(settings[0]['imforcefield_file']) == ['point_1', 'point_1_symmetry_1',
                                                             'point_2']
        entry = state['log']['datapoints'][-1]
        assert entry['images'] == []
        assert entry['dropped'][0]['equal_to'] == 'point_1'
        assert entry['dropped'][0]['rmsd_angstrom'] < 1e-6

    def test_no_images_outside_the_seed_stage(self, monkeypatch, tmp_path):
        molecule, generator = self._set_up(monkeypatch, tmp_path)
        ss.use_symmetric_seed(generator)
        settings = generator.states_interpolation_settings
        # not active (the dynamics stage, or before the seed stage)
        generator._write_interpolation_datapoint(
            _made_up_datapoint(generator, molecule), 0, settings)
        assert _labels(settings[0]['imforcefield_file']) == ['point_1']

    def test_images_enter_the_driver_of_the_growth(self, monkeypatch, tmp_path):
        """An accepted growth point (IMForceFieldGenerator._grow_path, with an
        analytic permutation-invariant potential instead of QM) is written
        with its image, and the image enters the in-memory driver."""

        molecule, generator = self._set_up(monkeypatch, tmp_path)
        ss.use_symmetric_seed(generator)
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
            e, g = _pair_energy_gradient(labels, x)
            return e, g, _pair_hessian(labels, x)

        e0, g0, h0 = qm(molecule)
        minimum = generator._build_interpolation_datapoint(
            molecule, generator.roots_z_matrix[0], settings[0], [], e0, g0, h0, inv)
        generator.eq_bond_length = None
        generator._write_interpolation_datapoint(minimum, 0, settings, 'point_1')
        driver = generator._load_interpolation_driver(molecule, 0, settings,
                                                      settings[0]['imforcefield_file'])
        assert len(driver.qm_data_points) == 2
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
        in_memory = [str(p.point_label) for p in driver.qm_data_points]
        for label in accepted:
            assert label in in_memory
            assert ss.image_label(label, 1) in in_memory
            assert in_memory.index(ss.image_label(label, 1)) == in_memory.index(label) + 1
        on_file = _labels(settings[0]['imforcefield_file'])
        assert on_file == sorted(['point_1', 'point_1_symmetry_1'] + accepted +
                                 [ss.image_label(x, 1) for x in accepted])
        assert state['drivers'] == []

    def test_the_seed_stage_refuses_a_large_group_before_any_qm(self, monkeypatch, tmp_path):
        molecule, generator = self._set_up(monkeypatch, tmp_path, TRIVINYLBENZENE)
        ss.use_symmetric_seed(generator, max_images=3)
        with pytest.raises(VeloxChemError, match='more than 4 feasible'):
            generator._seed_conformer_network(molecule, {'gs': 'def2-svp'})
        assert not Path(generator.states_interpolation_settings[0]['imforcefield_file']).exists()

    def test_permutation_symmetry_is_warned(self, monkeypatch, tmp_path):
        molecule, generator = self._set_up(monkeypatch, tmp_path)
        ss.use_symmetric_seed(generator)
        generator.states_interpolation_settings[0]['permutation_symmetry'] = 'ring'
        generator.seed_structures = {0: {None: []}}
        state = ss._start_seed_stage(generator, molecule)
        assert any('count the same images twice' in w for w in state['log']['warnings'])


# ---------------------------------------------------------------------------- the wrappers

class TestTheWrappers:

    def test_install_and_uninstall_restore_the_function_objects(self, monkeypatch):
        generator = _generator(monkeypatch)
        status = ss.status()
        assert not status['installed']
        ss.use_symmetric_seed(generator)
        status = ss.status(generator)
        assert status['installed'] and set(status['methods'].values()) == {'wrapper'}
        for name, original in ORIGINALS_AT_IMPORT.items():
            assert IMForceFieldGenerator.__dict__[name].__wrapped__ is original
        assert status['generator']['settings'] == dict(ss.DEFAULTS)
        ss.uninstall()
        for name, original in ORIGINALS_AT_IMPORT.items():
            assert IMForceFieldGenerator.__dict__[name] is original

    def test_the_wrappers_fall_through_without_the_call(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        molecule = _molecule(STYRENE)
        other = _generator(monkeypatch)
        ss.use_symmetric_seed(other)              # installs the wrappers
        generator = _generator(monkeypatch)
        generator.set_up_the_system(molecule)
        assert ss._settings_of(generator) is None
        settings = generator.states_interpolation_settings
        generator._write_interpolation_datapoint(_made_up_datapoint(generator, molecule), 0,
                                                 settings)
        assert _labels(settings[0]['imforcefield_file']) == ['point_1']
        # an image label written by hand is counted by the original count
        image = _made_up_datapoint(generator, molecule, seed=7)
        image.write_hdf5(settings[0]['imforcefield_file'], 'point_1_symmetry_1')
        assert generator.determine_datapoint_density(settings) == {0: 2}
        assert ORIGINALS_AT_IMPORT['determine_datapoint_density'](generator, settings) == {0: 2}
        assert generator._check_user_settings() == []

    def test_the_settings_are_checked_and_registered(self, monkeypatch):
        generator = _generator(monkeypatch)
        with pytest.raises(VeloxChemError, match='tolerance_angstrom'):
            ss.use_symmetric_seed(generator, tolerance_angstrom=0)
        with pytest.raises(VeloxChemError, match='max_images'):
            ss.use_symmetric_seed(generator, max_images=0)
        with pytest.raises(VeloxChemError, match='images must be True or False'):
            ss.use_symmetric_seed(generator, images='yes')
        assert ss._settings_of(generator) is None
        with pytest.raises(VeloxChemError, match='IMForceFieldGenerator'):
            ss.use_symmetric_seed(InterpolationDriver())
        ss.use_symmetric_seed(generator, tolerance_angstrom=0.2)
        assert generator.symmetric_seed['tolerance_angstrom'] == 0.2
        assert {'symmetric_seed', '_symmetric_seed_state'} <= generator._known_attributes
        assert generator._check_user_settings() == []


# ---------------------------------------------------------------------------- with the library

class TestWithTheLibrary:

    @pytest.fixture
    def library(self, tmp_path):
        return base._write_library(tmp_path / 'lib.json', base._library_dict())

    @staticmethod
    def _run(monkeypatch, folder, library, ethanol, symmetric, order='library_first'):
        """Set up a generator for ethanol with the library (and the symmetric
        seed), write one made-up seed datapoint (with its images), and return
        the library summary, the report of a driver on the database after a
        compute, and the database."""

        folder.mkdir()
        monkeypatch.chdir(folder)
        generator = _generator(monkeypatch)
        if symmetric and order == 'symmetric_first':
            ss.use_symmetric_seed(generator)
        wiring.use_msi_library(generator, library)
        if symmetric and order == 'library_first':
            ss.use_symmetric_seed(generator)
        assert wiring.check_drift() == []
        assert set(wiring.wiring_status()['methods'].values()) == {'wrapper'}
        generator.set_up_the_system(ethanol)
        assert generator._check_user_settings() == []
        summary = json.loads(json.dumps(workflow.library_summary(
            generator, ethanol, print_report=False), default=str))
        settings = generator.states_interpolation_settings
        if symmetric:
            generator.seed_structures = {0: {None: []}}
            state = ss._start_seed_stage(generator, ethanol)
            state['active'] = True
            assert len(state['perms']) == 3                 # the methyl rotations
        generator._write_interpolation_datapoint(
            _made_up_datapoint(generator, ethanol), 0, settings)
        database = str(folder / settings[0]['imforcefield_file'])
        driver = generator._load_interpolation_driver(ethanol, 0, settings, database)
        driver.ostream.mute()
        driver.compute(base._geometry(ethanol, 0.03, 4))
        report = json.loads(json.dumps(workflow.driver_report(driver), default=str))
        im_settings = {k: v for k, v in settings[0].items()
                       if not str(k).startswith('description_')}
        del driver, generator
        import gc
        gc.collect()
        return summary, report, database, im_settings

    @pytest.mark.parametrize('order', ['library_first', 'symmetric_first'])
    def test_both_on_the_same_generator(self, monkeypatch, tmp_path, library, order):
        ethanol = base._molecule(base.ETHANOL_XYZ)
        with wiring.msi_library_wiring():
            expected = self._run(monkeypatch, tmp_path / 'reference', library, ethanol,
                                 symmetric=False)
            got = self._run(monkeypatch, tmp_path / 'symmetric', library, ethanol,
                            symmetric=True, order=order)
            assert ss.check_drift() == []
            assert set(ss.status()['methods'].values()) == {'wrapper'}
            # the library summary and the driver report are unchanged
            assert got[0] == expected[0]
            assert got[1] == expected[1]
            database = got[2]
            assert _labels(expected[2]) == ['point_1']
            assert _labels(database) == ['point_1', 'point_1_symmetry_1',
                                         'point_1_symmetry_2']
            record = workflow.read_library_record(database)
            assert record is not None and record.get('writes_without_library', 0) == 0
            assert record['datapoints_before_record'] == 0
            # every description reproduces every datapoint, images included
            frames = workflow.database_frames(database, ethanol, got[3],
                                              leave_one_out=False)
            result = workflow.compare_descriptions(database, frames,
                                                   ['native', 'R', library], ethanol,
                                                   im_settings=got[3],
                                                   print_report=False)
            for item in result['descriptions'].values():
                assert max(abs(f['energy_error_hartree']) for f in item['frames']) < 1e-10
                assert max(f['force_max_abs_error_hartree_per_bohr']
                           for f in item['frames']) < 1e-9
        assert not wiring.is_switched_on()
