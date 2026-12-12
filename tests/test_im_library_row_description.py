"""
The row description of an MSI class library
(imlibraryrowdescription.LibraryRowDescription): the closed-form shapes
(zero value and unit slope at the datapoint, curvature and slope by finite
differences), the per-row weights and rotor groups from a library, the
exactness of energy and gradient at a datapoint for any weights, L(cS) = L(S),
the Taylor model's gradient by finite differences (the collective rotor terms
included) and the InterpolationDriver with the description.

Everything is built in this file: small molecules from xyz strings and a
small library written here (no files are read). No QM: the partial charges
come from Molecule.get_partial_charges, gradients and Hessians are made up.
"""

import copy
import math

import numpy as np
import pytest

from veloxchem.molecule import Molecule
from veloxchem.outputstream import OutputStream
from veloxchem.errorhandler import VeloxChemError
from veloxchem.interpolationdatapoint import InterpolationDatapoint
from veloxchem.interpolationdriver import InterpolationDriver
from veloxchem.imclassassignment import assign_classes, rdkit_available
from veloxchem.imclasslibrary import (MSIClassLibrary, FAMILIES,
                                      content_sha256, r_row_entries)
from veloxchem.imlibraryrowdescription import (
    LibraryRowDescription, ROW_FAMILIES, row_value_slope, row_curvature,
    rotor_value_slope, rotor_curvature)

STYRENE_ATOMS = [
    ('C', -2.764523, -0.745266, -0.287501),
    ('C', -1.901234, 0.271005, -0.157899),
    ('C', -0.436154, 0.171973, -0.030642),
    ('C', 0.261315, -1.043649, -0.029473),
    ('C', 1.654518, -1.071945, 0.094883),
    ('C', 2.370715, 0.115309, 0.219925),
    ('C', 1.694889, 1.331829, 0.220758),
    ('C', 0.302620, 1.358775, 0.096411),
    ('H', -3.828715, -0.545906, -0.373450),
    ('H', -2.463263, -1.785402, -0.313176),
    ('H', -2.308486, 1.280577, -0.143362),
    ('H', -0.261447, -1.990451, -0.124807),
    ('H', 2.177966, -2.024533, 0.093707),
    ('H', 3.452806, 0.091983, 0.316448),
    ('H', 2.248534, 2.261944, 0.318043),
    ('H', -0.199542, 2.323758, 0.100136),
]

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

FAMILY_CASES = [
    ('bond_power', {'n': -1.0}, 2.6), ('bond_power', {'n': -2.3}, 2.05),
    ('bond_power', {'n': 0.7}, 2.8), ('angle_mix', {'a': 0.0}, 2.09),
    ('angle_mix', {'a': 1.0}, 1.91), ('angle_mix', {'a': 0.37}, 2.2),
    ('proper_2sin', {}, 3.05), ('proper_2sin', {}, -0.4),
    ('improper_2tan', {}, 0.02), ('improper_2tan', {}, -0.3),
]


def _molecule(xyz):
    molecule = Molecule.read_xyz_string(xyz)
    molecule.set_charge(0)
    molecule.set_multiplicity(1)
    return molecule


def _styrene():
    lines = [str(len(STYRENE_ATOMS)), '']
    lines += [f'{e} {x:.6f} {y:.6f} {z:.6f}' for e, x, y, z in STYRENE_ATOMS]
    return _molecule('\n'.join(lines) + '\n')


def _library(rotors=None, members=None, classes=None):
    """A small library of the format msi-class-library/1, written here."""

    def entry(family, constants, log_weight, base='one', support=5):
        return {'family': family, 'constants': constants,
                'log_weight': log_weight, 'weight_base': base,
                'support': support, 'fit': {}}

    library = {
        'schema': 'msi-class-library/1',
        'library_id': 'unit-test-rows-v1',
        'status': 'experimental',
        'description': 'a small library for the unit tests',
        'content_sha256': '',
        'typing': {'scheme': 'GAFF types, no QM', 'rows': 'z-matrix',
                   'class_keys': 'canonical'},
        'units': {'length': 'bohr', 'angle': 'radian', 'energy': 'hartree'},
        'key_scheme': 'gaff',
        'fallback_chain': ['specific', 'R'],
        'provenance': {
            'study': 'unit test',
            'theta': {'file': 'none', 'sha256': '0' * 64, 'theta_id': 't',
                      'description_sha256': '1' * 64, 'schema_version': 1,
                      'arm': None, 'prior': None, 'parents_block': False,
                      'ties': False, 'key_scheme': 'gaff'},
            'fit_set': {'n_molecules': 1, 'reference': 'none'},
        },
        'families': {name: {k: FAMILIES[name][k]
                            for k in ('kind', 'constants', 'd')}
                     for name in FAMILIES},
        'classes': classes or {
            'bond:ca-ca': entry('bond_power', {'n': -2.0}, 0.7, 'one'),
            'bond:ca-ce': entry('bond_power', {'n': -1.5}, 0.2, 'inv_r0_sq'),
            'bond:ca-ha': entry('bond_power', {'n': -1.2}, 0.1, 'inv_r0_sq'),
            'angle:ca-ca-ca': entry('angle_mix', {'a': 0.2}, 0.3),
            'angle:ca-ca-ha': entry('angle_mix', {'a': 0.8}, -0.2),
            'proper:ca-ca-ca-ca': entry('proper_2sin', {}, -0.5),
            'proper:c2-ce-ca-ca': entry('proper_2sin', {}, 0.4),
            'improper:ca;ca,ca,ha': entry('improper_2tan', {}, 0.6),
        },
        'parents': {'source': None, 'groups': {}},
        'class_features': {},
        'rotors': rotors or {
            'family': 'rotor_qm',
            'fallback': {'family': 'rotor_b1', 'threshold': 0.5},
            'deviation': 'difference', 'unwrap': True,
            'log_weight_new': 0.0, 'source_new': 'incumbent',
            'periodicity': 'lcm', 'overrides_allowed': True},
        'members': members or {'rule': 'ordered_graph_stereo',
                               'molecules': {}},
        'couplings': {'order': [], 'kinds': {}},
        'guards': {'g7_bond_bohr': 0.3, 'g7_angle_deg': 20.0,
                   'g7_rotor_deg': 20.0,
                   'g7_mode': 'worst_case_once_per_molecule',
                   'g7_margin': 1e-6, 'inverse': 'the rank guard'},
        'support': {'trusted_min': 3},
    }
    library['content_sha256'] = content_sha256(library)
    return MSIClassLibrary(library, ostream=OutputStream(None))


def _plain(z_matrix, coordinates, with_b2=False):
    """Plain values (bonds in bohr), B (and B2) at coordinates (bohr)."""

    point = InterpolationDatapoint(z_matrix)
    point.use_inverse_bond_length = False
    point.use_eq_bond_length = False
    point.cartesian_coordinates = np.array(coordinates, dtype=float).reshape(
        -1, 3)
    point.define_internal_coordinates()
    point.calculate_b_matrix()
    if with_b2:
        point.calculate_b2_matrix()
    point.compute_internal_coordinates_values()
    return (np.array(point.internal_coordinates_values, dtype=float),
            np.array(point.b_matrix), point.b2_matrix if with_b2 else None)


def _rigid_basis(coordinates, sqrt_masses=None):
    """An orthonormal basis of the rigid motions (translations, rotations)
    in the (mass-weighted) Cartesian coordinates."""

    x = np.asarray(coordinates, dtype=float).reshape(-1, 3)
    n = len(x)
    s = np.ones(3 * n) if sqrt_masses is None else np.asarray(sqrt_masses)
    vectors = []
    for k in range(3):
        t = np.zeros((n, 3))
        t[:, k] = 1.0
        vectors.append(s * t.reshape(-1))
        axis = np.zeros(3)
        axis[k] = 1.0
        vectors.append(s * np.cross(axis, x - x.mean(axis=0)).reshape(-1))
    q, r = np.linalg.qr(np.array(vectors).T)
    return q[:, np.abs(np.diag(r)) > 1e-10]


@pytest.fixture(scope='module')
def styrene():
    return assign_classes(_styrene())


@pytest.fixture(scope='module')
def ethanol():
    return assign_classes(_molecule(ETHANOL_XYZ))


def _description(assignment, library=None, **kwargs):
    library = library or _library()
    return LibraryRowDescription(library, assignment, assignment.z_matrix,
                                 **kwargs)


class TestShapes:

    @pytest.mark.parametrize('family, constants, p0', FAMILY_CASES)
    def test_zero_value_and_unit_slope_at_p0(self, family, constants, p0):
        d, slope = row_value_slope(family, np.zeros(1), np.array([p0]),
                                   {k: np.array([v])
                                    for k, v in constants.items()})
        assert d[0] == 0.0
        assert abs(slope[0] - 1.0) < 1e-15

    @pytest.mark.parametrize('family, constants, p0', FAMILY_CASES)
    def test_curvature_and_slope_by_finite_differences(self, family,
                                                       constants, p0):
        c = {k: np.array([v]) for k, v in constants.items()}

        def value(delta):
            return row_value_slope(family, np.array([delta]), np.array([p0]),
                                   c)[0][0]

        h = 1e-4
        kappa = row_curvature(family, np.array([p0]), c)[0]
        fd = (value(h) - 2.0 * value(0.0) + value(-h)) / h**2
        assert abs(fd - kappa) < 1e-6 * max(1.0, abs(kappa))
        for delta in (0.13, -0.21):
            slope = row_value_slope(family, np.array([delta]), np.array([p0]),
                                    c)[1][0]
            fd = (value(delta + h) - value(delta - h)) / (2.0 * h)
            assert abs(fd - slope) < 1e-7 * max(1.0, abs(slope))

    @pytest.mark.parametrize('family', ('rotor_qm', 'rotor_b1'))
    @pytest.mark.parametrize('m', (1, 2, 3))
    @pytest.mark.parametrize('phi0', (-2.4, -0.76, 0.4, 1.1, 2.7))
    def test_rotor_forms(self, family, m, phi0):
        f0, s0 = rotor_value_slope(family, 0.0, phi0, m)
        assert f0 == 0.0 and abs(s0 - 1.0) < 1e-14
        h = 1e-4

        def value(dtau):
            return rotor_value_slope(family, dtau, phi0, m)[0]

        kappa = rotor_curvature(family, phi0, m)
        fd = (value(h) - 2.0 * value(0.0) + value(-h)) / h**2
        assert abs(fd - kappa) < 1e-6 * max(1.0, abs(kappa))
        if family == 'rotor_qm':
            assert abs(kappa - m / math.tan(m * phi0)) < 1e-12 * max(
                1.0, abs(kappa))
        for dtau in (0.3, -1.1):
            fd = (value(dtau + h) - value(dtau - h)) / (2.0 * h)
            assert abs(fd - rotor_value_slope(family, dtau, phi0, m)[1]) < 1e-7

    def test_proper_and_improper_shapes_wrap(self):
        d, _ = row_value_slope('proper_2sin', np.array([0.1]),
                               np.array([3.1]), {})
        assert abs(d[0] - 2.0 * math.sin(0.05)) < 1e-15


class TestDescription:

    def test_per_row_entries_come_from_the_library(self, styrene):
        lib = _library()
        desc = _description(styrene, lib)
        report = lib.resolve(styrene)
        # stage S4: the key names the inverse method and the couplings (this
        # library holds none)
        assert desc.key == ('library', lib.content_sha256, styrene.sha256,
                            'inverse:qr', 'couplings:none')
        assert desc.n_rows == styrene.n_rows == len(desc.cls)
        assert list(desc.cls) == [r.class_key for r in styrene.rows]
        r_entries = r_row_entries(styrene)
        for r, row in enumerate(report['rows']):
            assert desc.family[r] == row['family']
            assert desc.sources[r] == row['source']
            if row['source'] == 'R':
                assert row['family'] == r_entries[r]['family']
            expected = row['log_weight'] + sum(
                rot['log_weight'] for rot in report['rotors']
                if r in rot['rows'])
            assert desc.log_weight[r] == pytest.approx(expected, abs=1e-15)
        assert {'specific', 'R'} <= set(desc.sources)
        # the rotor group of styrene: the vinyl-phenyl bond, m = 2
        assert [(list(r), m) for r, m in desc.groups] == [
            (list(g.rows), g.m) for g in styrene.rotors]
        assert desc.couplings_applied is False

    def test_weights_curvature_and_rotor_rows(self, styrene):
        desc = _description(styrene)
        p0, _, _ = _plain(styrene.z_matrix, styrene.coordinates_bohr)
        w = desc.weights(p0)
        base = np.where(desc.inv_r0_sq, 1.0 / p0**2, 1.0)
        assert np.allclose(w, np.exp(desc.log_weight) * base, rtol=1e-15,
                           atol=0.0)
        k = desc.curvature(p0)
        assert np.all(k[desc.in_rotor] == 0.0)
        for r in range(desc.n_rows):
            if desc.in_rotor[r]:
                continue
            if desc.family[r] == 'bond_power':
                assert k[r] == pytest.approx((desc.n[r] - 1.0) / p0[r])
            elif desc.family[r] == 'angle_mix':
                assert k[r] == pytest.approx(desc.a[r] / math.tan(p0[r]))
            else:
                assert k[r] == 0.0
        d, chain = desc.displacement(p0, p0)
        assert np.all(d == 0.0) and np.all(np.abs(chain - 1.0) < 1e-15)
        assert np.all(desc.full_displacement(p0, p0) == 0.0)
        # styrene's anchor is planar: |sin 2 phi0| < 0.5, the fall-back form
        assert desc.rotor_forms(p0) == ['rotor_b1']
        assert list(desc.rotor_curvature(p0)) == [0.0]

    def test_the_rotor_form_switches_at_the_threshold(self, styrene):
        desc = _description(styrene)
        rotor = desc.rotors[0]
        p0, _, _ = _plain(styrene.z_matrix, styrene.coordinates_bohr)
        for phi0, form in ((0.1, 'rotor_b1'), (0.6, 'rotor_qm'),
                           (math.pi / 2 - 0.1, 'rotor_b1'), (1.0, 'rotor_qm')):
            q = p0.copy()
            q[rotor.reference_row] = phi0
            assert desc.rotor_forms(q) == [form]
            kappa = desc.rotor_curvature(q)[0]
            assert kappa == (0.0 if form == 'rotor_b1' else
                             pytest.approx(2.0 / math.tan(2.0 * phi0)))

    def test_refusals(self, styrene, ethanol):
        lib = _library()
        with pytest.raises(VeloxChemError, match='not made on the rows'):
            LibraryRowDescription(lib, styrene, ethanol.z_matrix)
        with pytest.raises(VeloxChemError, match='z-matrix of the database'):
            LibraryRowDescription(lib, styrene, None)
        with pytest.raises(VeloxChemError, match='atom labels'):
            LibraryRowDescription(lib, styrene, styrene.z_matrix,
                                  labels=['C'] * styrene.n_atoms)
        with pytest.raises(VeloxChemError, match='inverse_method'):
            LibraryRowDescription(lib, styrene, styrene.z_matrix,
                                  inverse_method='lu')
        classes = copy.deepcopy(lib.data['classes'])
        classes['bond:ca-ca']['constants']['n'] = 0.0
        with pytest.raises(VeloxChemError, match='exponent n'):
            _description(styrene, _library(classes=classes))
        with pytest.raises(VeloxChemError, match='z-matrix'):
            LibraryRowDescription.from_molecule(lib, _styrene(), None)

    def test_from_molecule_with_the_driver_rows(self, styrene):
        lib = _library()
        desc = LibraryRowDescription.from_molecule(
            lib, _styrene(), styrene.z_matrix, rotatable_bonds=[])
        assert desc.rotors == [] and not desc.in_rotor.any()
        full = LibraryRowDescription.from_molecule(lib, _styrene(),
                                                   styrene.z_matrix)
        given = assign_classes(_styrene(), z_matrix=styrene.z_matrix)
        assert given.settings['z_matrix_is_default'] is True
        assert full.key == ('library', lib.content_sha256, given.sha256,
                            'inverse:qr', 'couplings:none')
        assert desc.key != full.key

    def test_r_angle_guard_rows(self, styrene):
        desc = _description(styrene)
        p0, _, _ = _plain(styrene.z_matrix, styrene.coordinates_bohr)
        assert desc.r_angle_guard_rows(p0) == []
        assert desc.r_angle_floor_rows(p0) == []
        # stage S4 (S3 Verifier M-1): the guard lists library classes only;
        # a row on the R link gets R's floor (r_angle_floor_rows)
        rows = [r for r in range(desc.n_rows) if desc.family[r] == 'angle_mix'
                and desc.a[r] != 0.0 and desc.sources[r] != 'R']
        r_rows = [r for r in range(desc.n_rows) if desc.family[r] ==
                  'angle_mix' and desc.a[r] != 0.0 and desc.sources[r] == 'R']
        assert rows and r_rows
        q = p0.copy()
        q[rows[0]] = math.pi - 0.05
        q[r_rows[0]] = math.pi - 0.05
        assert desc.r_angle_guard_rows(q) == [rows[0]]
        assert desc.r_angle_floor_rows(q) == [r_rows[0]]


def _random_derivatives(n3, seed):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n3, n3))
    return rng.standard_normal(n3), a + a.T


class TestExactness:

    @pytest.mark.parametrize('seed', (1, 2, 3))
    def test_energy_and_gradient_are_exact_for_any_weights(self, styrene,
                                                           seed):
        desc = _description(styrene)
        rng = np.random.default_rng(100 + seed)
        desc.log_weight = rng.uniform(-2.0, 2.0, desc.n_rows)
        x = np.array(styrene.coordinates_bohr) + 0.05 * rng.standard_normal(
            (styrene.n_atoms, 3))
        p0, b, b2 = _plain(styrene.z_matrix, x, with_b2=True)
        gx, hx = _random_derivatives(b.shape[1], seed)
        g, h = desc.internal_derivatives(p0, b, b2, gx, hx)
        inverse, rank, _ = desc.inverse(p0, b)
        assert rank == 3 * styrene.n_atoms - 6
        projector = inverse @ b
        k = desc.curvature_matrix(p0, b, b2, g)
        norm = np.linalg.norm
        # revised G2: P^T g_x and P^T (H_x - K) P + K
        assert norm(b.T @ g - projector.T @ gx) < 1e-10 * norm(gx)
        assert norm(b.T @ h @ b + k - (projector.T @ (hx - k) @ projector + k)
                    ) < 1e-10 * norm(hx)
        energy, gradient, _ = desc.potential(-1.25, g, h,
                                             desc.group_sums(g, h), p0, p0, b)
        assert energy == -1.25
        assert norm(gradient - b.T @ g) < 1e-12 * norm(b.T @ g)
        # P is the orthogonal projector onto the internal motions: a gradient
        # without rigid-body part is reproduced exactly, for any weights
        rigid = _rigid_basis(x)
        clean = gx - rigid @ (rigid.T @ gx)
        g_clean, _ = desc.internal_derivatives(p0, b, b2, clean, hx)
        assert norm(b.T @ g_clean - clean) < 1e-10 * norm(clean)

    def test_l_of_cs_equals_l_of_s(self, styrene):
        desc = _description(styrene)
        scaled = _description(styrene)
        scaled.log_weight = desc.log_weight + math.log(7.3)
        p0, b, b2 = _plain(styrene.z_matrix, styrene.coordinates_bohr,
                           with_b2=True)
        for method in ('qr', 'svd'):
            l1, _, _ = desc.inverse(p0, b, method)
            l2, _, _ = scaled.inverse(p0, b, method)
            assert np.linalg.norm(l1 - l2) < 1e-12 * np.linalg.norm(l1)
        gx, hx = _random_derivatives(b.shape[1], 9)
        g1, h1 = desc.internal_derivatives(p0, b, b2, gx, hx)
        g2, h2 = scaled.internal_derivatives(p0, b, b2, gx, hx)
        assert np.linalg.norm(g1 - g2) < 1e-12 * np.linalg.norm(g1)
        assert np.linalg.norm(h1 - h2) < 1e-11 * np.linalg.norm(h1)

    def test_qr_and_svd_inverses_agree(self, styrene):
        desc = _description(styrene)
        p0, b, _ = _plain(styrene.z_matrix, styrene.coordinates_bohr)
        l_qr, rank, cond = desc.inverse(p0, b, 'qr')
        l_svd, rank2, cond2 = desc.inverse(p0, b, 'svd')
        assert rank == rank2 and cond == pytest.approx(cond2, rel=1e-12)
        assert np.linalg.norm(l_qr - l_svd) < 1e-10 * np.linalg.norm(l_svd)

    def test_the_rank_guard(self, styrene):
        desc = _description(styrene)
        desc.log_weight = np.where(np.arange(desc.n_rows) % 2 == 0, 30.0,
                                   -30.0)
        p0, b, _ = _plain(styrene.z_matrix, styrene.coordinates_bohr)
        with pytest.raises(VeloxChemError, match='not resolved'):
            desc.inverse(p0, b)


def _rotor_library(deviation, unwrap):
    return _library(rotors={
        'family': 'rotor_qm',
        'fallback': {'family': 'rotor_b1', 'threshold': 0.5},
        'deviation': deviation, 'unwrap': unwrap, 'log_weight_new': 0.3,
        'source_new': 'incumbent', 'periodicity': 'lcm',
        'overrides_allowed': True})


class TestTaylorModel:

    @pytest.mark.parametrize('deviation, unwrap, twist', [
        ('difference', True, 0.7), ('difference', True, 0.05),
        ('b1', False, 0.7), ('b1', False, 2.9)])
    def test_gradient_by_finite_differences(self, ethanol, deviation, unwrap,
                                            twist):
        # ethanol: two rotor groups (C-C m = 3, C-O m = 1); the anchor is
        # twisted about C-C so that the q_m form or its fall-back is active
        desc = _description(ethanol, _rotor_library(deviation, unwrap))
        assert len(desc.rotors) == 2
        rng = np.random.default_rng(5)
        x0 = np.array(ethanol.coordinates_bohr)
        rows = desc.rotors[0].rows
        p0, b0, b20 = _plain(ethanol.z_matrix, x0, with_b2=True)
        p0 = p0.copy()
        p0[desc.rotors[0].reference_row] += twist
        gx, hx = _random_derivatives(b0.shape[1], 4)
        g, h = desc.internal_derivatives(p0, b0, b20, gx, hx)
        x = x0 + 0.08 * rng.standard_normal(x0.shape)

        def energy(xyz):
            p, b, _ = _plain(ethanol.z_matrix, xyz)
            return desc.potential(0.5, g, h, (), p, p0, b)[0]

        p, b, _ = _plain(ethanol.z_matrix, x)
        _, gradient, internal = desc.potential(0.5, g, h, (), p, p0, b)
        assert len(rows) > 1
        step = 1e-5
        fd = np.zeros(x.size)
        for i in range(x.size):
            up, down = x.reshape(-1).copy(), x.reshape(-1).copy()
            up[i] += step
            down[i] -= step
            fd[i] = (energy(up) - energy(down)) / (2.0 * step)
        assert np.abs(fd - gradient).max() < 1e-6 * max(1.0,
                                                        np.abs(gradient).max())

    def test_rotor_rows_move_together(self, ethanol):
        desc = _description(ethanol)
        p0, _, _ = _plain(ethanol.z_matrix, ethanol.coordinates_bohr)
        rotor = desc.rotors[0]
        p = p0.copy()
        p[rotor.rows] += 0.4                   # a rigid rotation of the group
        out = desc.rotor_displacement(p, p0)[0]
        rows, d_rows, _, _, _, dtau, f, form = out
        assert abs(dtau - 0.4) < 1e-14
        assert np.allclose(d_rows, f, rtol=0.0, atol=1e-14)
        assert f == pytest.approx(rotor_value_slope(
            form, 0.4, p0[rotor.reference_row], rotor.m)[0], abs=1e-15)


def _settings():
    return {'interpolation_type': 'shepard', 'weightfunction_type': 'cartesian',
            'exponent_p': '8', 'exponent_q': '4', 'confidence_radius': '0.5',
            'use_inverse_bond_length': True, 'use_eq_bond_length': False,
            'use_tc_weights': False, 'use_mass_weight': True}


def _datapoint(assignment, coordinates, energy, gradient, hessian, settings,
               inv_sqrt):
    point = InterpolationDatapoint(assignment.z_matrix)
    point.update_settings(settings)
    point.cartesian_coordinates = np.array(coordinates, dtype=float)
    point.imp_int_coordinates = {k: [] for k in ('bonds', 'angles',
                                                 'dihedrals', 'impropers')}
    point.inv_sqrt_masses = inv_sqrt
    point.energy = float(energy)
    point.gradient = (inv_sqrt * gradient.reshape(-1)).reshape(-1, 3)
    point.hessian = (inv_sqrt[:, None] * hessian) * inv_sqrt[None, :]
    point.transform_gradient_and_hessian()
    point.confidence_radius = 0.5
    return point


class TestDriver:

    def test_the_interpolant_is_exact_at_the_datapoints(self, styrene):
        """
        InterpolationDriver with the description (activated on the instance,
        as a plug-in does; the wiring into the drivers is a later stage): at
        every datapoint the interpolant's energy and gradient are the stored
        ones (the gradient without its rigid-body part, which no internal
        description carries).
        """

        molecule = _styrene()
        desc = _description(styrene)
        settings = _settings()
        masses = np.repeat(molecule.get_masses(), 3)
        inv_sqrt = 1.0 / np.sqrt(masses)
        rng = np.random.default_rng(21)
        x0 = np.array(styrene.coordinates_bohr)
        points, stored = [], []
        for j in range(3):
            x = x0 + 0.1 * j * rng.standard_normal(x0.shape)
            gx, hx = _random_derivatives(x.size, 30 + j)
            rigid = _rigid_basis(x, np.sqrt(masses))
            g_mw = inv_sqrt * gx
            g_mw = g_mw - rigid @ (rigid.T @ g_mw)
            gradient = np.sqrt(masses) * g_mw
            points.append(_datapoint(styrene, x, -300.0 - j, gradient, hx,
                                     settings, inv_sqrt))
            stored.append((x, -300.0 - j, gradient))
        driver = InterpolationDriver(styrene.z_matrix)
        driver.ostream.mute()
        driver.update_settings(settings)
        driver.impes_coordinate.inv_sqrt_masses = inv_sqrt
        start = len(styrene.z_matrix['bonds']) + len(
            styrene.z_matrix['angles'])
        atoms = list(range(styrene.n_atoms))
        driver.symmetry_information = [
            atoms, [], [], atoms, [], [], [], {}, [],
            [start, start + len(styrene.z_matrix['dihedrals'])]]
        driver.qm_data_points = points
        driver.labels = [f'point_{j + 1}' for j in range(len(points))]
        driver.uses_row_description = lambda: True
        driver._get_row_description = lambda: desc
        for x, energy, gradient in stored:
            mol = Molecule(styrene.labels, x, 'bohr')
            driver.compute(mol)
            assert abs(driver.impes_coordinate.energy - energy) < 1e-12 * abs(
                energy)
            out = np.asarray(driver.impes_coordinate.gradient).reshape(-1)
            assert np.linalg.norm(out - gradient) < 1e-10 * np.linalg.norm(
                gradient)
        assert all(p.described_key == desc.key for p in points)


@pytest.mark.skipif(not rdkit_available(), reason='the member rule needs RDKit')
def test_a_member_s_rotor_weight_enters_its_rows(styrene):
    group = styrene.rotors[0]
    ident = {k: styrene.identity[k] for k in (
        'ordered_graph_sha256', 'stereo_smiles', 'n_atoms', 'n_bonds',
        'graph_key')}
    rotor = {'bond': list(group.bond), 'rows': list(group.rows), 'm': group.m,
             'reference_row': group.reference_row, 'family': 'rotor_qm',
             'fallback': {'family': 'rotor_b1', 'threshold': 0.5},
             'deviation': 'difference', 'unwrap': True, 'constants': {},
             'log_weight': 0.8, 'fit': {}}
    members = {'rule': 'ordered_graph_stereo',
               'molecules': {'my-styrene': {'identity': ident,
                                            'rotors': [rotor]}}}
    # S5d (the user's answer A2): a member with a row on R is read as new,
    # so the library of this test covers every class of styrene
    classes = copy.deepcopy(_library().data['classes'])
    generic = {'bond': ('bond_power', {'n': -2.0}, 'inv_r0_sq'),
               'angle': ('angle_mix', {'a': 0.0}, 'one'),
               'proper': ('proper_2sin', {}, 'one'),
               'improper': ('improper_2tan', {}, 'one')}
    for row in styrene.rows:
        if row.class_key not in classes:
            family, constants, base = generic[row.kind]
            classes[row.class_key] = {'family': family, 'constants': constants,
                                      'log_weight': 0.0, 'weight_base': base,
                                      'support': 5, 'fit': {}}
    desc = _description(styrene, _library(members=members, classes=classes))
    plain = _description(styrene, _library(classes=classes))
    assert desc.member == 'my-styrene' and plain.member is None
    rows = list(group.rows)
    assert np.allclose(desc.log_weight[rows] - plain.log_weight[rows], 0.8,
                       rtol=0.0, atol=1e-15)
    others = [r for r in range(desc.n_rows) if r not in rows]
    assert np.array_equal(desc.log_weight[others], plain.log_weight[others])
    assert desc.key[2] == plain.key[2] and desc.key[1] != plain.key[1]


def test_every_family_of_the_format_has_a_closed_form():
    assert set(ROW_FAMILIES) == set(FAMILIES)
