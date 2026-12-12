"""
The couplings of an MSI class library (stage S4: imlibrarycouplings and the
coupled imlibraryrowdescription.LibraryRowDescription): the law forms, zero
value and slope of every increment at the datapoint, its second derivative
by finite differences, K_coupling against finite differences, exactness at a
datapoint with couplings, the Taylor model's gradient by finite differences,
the guard G7 (closed forms against dense scans, scaling per key, the record
mode, laws and pair constants not changed), the description key, the port of
class_features and the pair-law features; and the S3 Verifier's findings:
R's fall-back is R near linear angles (M-1), given rotatable bonds are
checked (L-a), the key names the inverse method (L-b), the rank guard names
the geometry (L-d).

Everything is built in this file: small molecules from xyz strings and small
libraries written here (no files are read). No QM: the partial charges come
from Molecule.get_partial_charges, gradients and Hessians are made up.
"""

import copy
import math

import numpy as np
import pytest

from veloxchem.molecule import Molecule
from veloxchem.outputstream import OutputStream
from veloxchem.errorhandler import VeloxChemError
from veloxchem.interpolationdatapoint import InterpolationDatapoint
from veloxchem.imrowdescription import RowDescription
from veloxchem.imclassassignment import assign_classes
from veloxchem.imclasslibrary import (MSIClassLibrary, FAMILIES,
                                      content_sha256)
from veloxchem.imlibraryrowdescription import LibraryRowDescription
from veloxchem.imlibrarycouplings import (
    law_strength, rotor_factor_sup, rotor_law_sup, class_features,
    bond_angle_values, worst_case_g7, g7_limits)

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


def _xyz(atoms):
    return (f'{len(atoms)}\n\n' + '\n'.join(
        f'{e} {x:.9f} {y:.9f} {z:.9f}' for e, x, y, z in atoms) + '\n')


def _molecule(xyz):
    molecule = Molecule.read_xyz_string(xyz)
    molecule.set_charge(0)
    molecule.set_multiplicity(1)
    return molecule


def _phenylacetylene():
    atoms = []
    for k in range(6):
        a = math.radians(60 * k)
        atoms.append(('C', 1.397 * math.cos(a), 1.397 * math.sin(a), 0.0))
    for k in range(1, 6):
        a = math.radians(60 * k)
        atoms.append(('H', 2.481 * math.cos(a), 2.481 * math.sin(a), 0.0))
    atoms += [('C', 2.827, 0.0, 0.0), ('C', 4.033, 0.0, 0.0),
              ('H', 5.095, 0.0009, 0.0)]
    return _molecule(_xyz(atoms))


def _propyne():
    return _molecule(_xyz([
        ('C', 0.0, 0.0, 0.0), ('C', 1.203, 0.0, 0.0), ('C', 2.661, 0.0, 0.0),
        ('H', -1.062, 0.0005, 0.0), ('H', 3.044, 1.024, 0.0),
        ('H', 3.044, -0.512, 0.887), ('H', 3.044, -0.512, -0.887)]))


def _entry(family, constants, log_weight, base='one', support=5):
    return {'family': family, 'constants': constants,
            'log_weight': log_weight, 'weight_base': base,
            'support': support, 'fit': {}}


def _context(k, support=2):
    return {'form': 'constant', 'constants': {'k': float(k)},
            'support': support, 'fit': {}}


def _law(key, form, constants, entry_features=(), new_context_form=None):
    return {'key': key, 'form': form,
            'constants': {k: float(v) for k, v in constants.items()},
            'entry_features': list(entry_features), 'n_forms': 1,
            'new_context_form': new_context_form, 'fit': {}, 'pysr': None}


def _couplings(mode='cos', two_rotor=0.02, two_rotor_back=-0.015,
               rotor_bond=(-0.01, 0.012), rotor_angle=(0.09, -0.24),
               ab=0.3, aa=0.15, bb=(0.015, -0.0135), ba=-4.1):
    """A coupling block for ethanol (types c3, oh, hc, h1, ho)."""

    if mode == 'cos':
        two = {'two_rotor_cos:bond:c3-c3|bond:c3-oh': _context(two_rotor),
               'two_rotor_cos:bond:c3-oh|bond:c3-c3': _context(two_rotor_back)}
    else:
        two = {'two_rotor:bond:c3-c3|bond:c3-oh': _context(two_rotor)}
    kinds = {
        'two_rotor': {'status': 'constant', 'unseen': 0.0,
                      'two_rotor_fallback': mode, 'contexts': two},
        'rotor_bond': {'status': 'constant', 'unseen': 0.0, 'contexts': {
            'rotor_bond:bond:c3-c3': _context(rotor_bond[0]),
            'rotor_bond:bond:c3-oh': _context(rotor_bond[1])}},
        'rotor_angle': {'status': 'law', 'contexts': {
            'rotor_angle:bond:c3-c3|angle:c3-c3-oh':
                {'form': 'linear_abs_sin'}},
            'law': _law('law:rotor_angle', 'linear_abs_sin',
                        {'c1': rotor_angle[0], 'c2': rotor_angle[1]},
                        new_context_form='linear_abs_sin')},
        'pair:ab': {'status': 'constant', 'unseen': 0.0, 'contexts': {
            'pair:ab:angle:c3-c3-oh|bond:c3-oh': _context(ab),
            'pair:ab:angle:c3-c3-oh|bond:c3-c3': _context(-0.2)}},
        'pair:aa': {'status': 'constant', 'unseen': 0.0, 'contexts': {
            'pair:aa:angle:c3-c3-oh|angle:h1-c3-oh': _context(aa),
            'pair:aa:angle:h1-c3-oh|angle:c3-c3-oh': _context(-0.1)}},
        'pair:bb': {'status': 'law', 'contexts': {
            'pair:bb:bond:c3-c3|bond:c3-oh': {'features': {'in_ring_a': 0.0}}},
            'law': _law('law:pair:bb', 'linear_in_ring_p0',
                        {'c1': bb[0], 'c2': bb[1]}, ['in_ring_a'],
                        'linear_in_ring_p0')},
        'pair:ba': {'status': 'law', 'contexts': {},
                    'law': _law('law:pair:ba', 'power_p0', {'c1': ba},
                                new_context_form='power_p0')},
    }
    return {'order': ['two_rotor', 'rotor_bond', 'rotor_angle', 'pair:ab',
                      'pair:aa', 'pair:bb', 'pair:ba'], 'kinds': kinds}


def _library(couplings=None, classes=None, class_features=None,
             library_id='unit-test-couplings-v1'):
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
        'classes': classes if classes is not None else {
            'bond:c3-c3': _entry('bond_power', {'n': -1.7}, 0.3),
            'bond:c3-oh': _entry('bond_power', {'n': -1.2}, 0.1, 'inv_r0_sq'),
            'angle:c3-c3-oh': _entry('angle_mix', {'a': 0.4}, 0.2),
            'proper:hc-c3-c3-oh': _entry('proper_2sin', {}, -0.3)},
        'parents': {'source': None, 'groups': {}},
        'class_features': class_features if class_features is not None else {
            'bond:c3-oh': {'in_ring': 0.0}},
        'rotors': {'family': 'rotor_qm',
                   'fallback': {'family': 'rotor_b1', 'threshold': 0.5},
                   'deviation': 'difference', 'unwrap': True,
                   'log_weight_new': 0.0, 'source_new': 'incumbent',
                   'periodicity': 'lcm', 'overrides_allowed': True},
        'members': {'rule': 'ordered_graph_stereo', 'molecules': {}},
        'couplings': couplings if couplings is not None else _couplings(),
        'guards': {'g7_bond_bohr': 0.3, 'g7_angle_deg': 20.0,
                   'g7_rotor_deg': 20.0,
                   'g7_mode': 'worst_case_once_per_molecule',
                   'g7_margin': 1e-6, 'inverse': 'the rank guard'},
        'support': {'trusted_min': 3},
    }
    library['content_sha256'] = content_sha256(library)
    return MSIClassLibrary(library, ostream=OutputStream(None))


def _plain(z_matrix, coordinates, with_b2=False):
    point = InterpolationDatapoint(z_matrix)
    point.use_inverse_bond_length = False
    point.use_eq_bond_length = False
    point.cartesian_coordinates = np.array(coordinates,
                                           dtype=float).reshape(-1, 3)
    point.define_internal_coordinates()
    point.calculate_b_matrix()
    if with_b2:
        point.calculate_b2_matrix()
    point.compute_internal_coordinates_values()
    return (np.array(point.internal_coordinates_values, dtype=float),
            np.array(point.b_matrix), point.b2_matrix if with_b2 else None)


def _rotate(x, bond, angle, bonds):
    """Rigid rotation of the side of atom bond[1] about the bond."""

    a, b = bond
    side, front = {b}, {b}
    while front:
        front = {j for i in front for e in bonds for j in e
                 if i in e and j not in side and {i, j} != {a, b}} - {a}
        side |= front
    axis = x[b] - x[a]
    axis /= np.linalg.norm(axis)
    out = x.copy()
    c, s = math.cos(angle), math.sin(angle)
    for i in side:
        v = x[i] - x[b]
        out[i] = (x[b] + v * c + np.cross(axis, v) * s +
                  axis * (axis @ v) * (1.0 - c))
    return out


@pytest.fixture(scope='module')
def ethanol():
    return assign_classes(_molecule(ETHANOL_XYZ))


def _datapoint(assignment, twist=0.0, seed=3):
    """A datapoint geometry of ethanol (noise, the C-C rotor twisted), made
    up g_x and H_x."""

    rng = np.random.default_rng(seed)
    x = np.array(assignment.coordinates_bohr, dtype=float)
    x = _rotate(x, (0, 1), twist, assignment.z_matrix['bonds'])
    x = x + 0.02 * rng.standard_normal(x.shape)
    n3 = x.size
    gx = 0.01 * rng.standard_normal(n3)
    a = 0.05 * rng.standard_normal((n3, n3))
    return x, gx, a @ a.T


# ------------------------------------------------------------------ law forms

class TestLawForms:

    def test_closed_forms(self):
        assert law_strength('constant', {'k': -0.3}, {}) == -0.3
        k = law_strength('linear_abs_sin', {'c1': 0.1, 'c2': -0.2},
                         {'m_a': 2.0, 'phi0_a': 2.0})
        assert k == pytest.approx(0.1 - 0.2 * abs(math.sin(4.0)), abs=0)
        k = law_strength('linear_in_ring_p0', {'c1': 0.5, 'c2': -0.25},
                         {'in_ring_a': 1.0, 'p0_a': 2.6})
        assert k == pytest.approx(0.5 - 0.25 * 2.6, abs=1e-15)
        assert law_strength('power_p0', {'c1': -4.0},
                            {'p0_a': 2.0}) == pytest.approx(1.0 / 16.0)
        with pytest.raises(VeloxChemError):
            law_strength('free_text', {}, {})


# ------------------------------------------------------------------ G7 closed forms

def _scan_factor(m, family, fallback, t, inside, n_phi=2001, n_tau=721):
    """Dense scan of sup |factor| over phi0 and dtau."""

    best = 0.0
    tau = np.linspace(-math.pi, math.pi, n_tau)
    # the grid plus the window's edge (where the sup of q_m is reached)
    edge = math.asin(t) / m
    phis = np.concatenate([np.linspace(-math.pi, math.pi, n_phi),
                           [edge * (1 + 1e-12), -edge * (1 + 1e-12)]])
    for phi0 in phis:
        s0 = math.sin(m * phi0)
        if fallback is not None and abs(s0) < t:
            if inside == 'off':
                continue
            if inside == 'sine':
                f = np.sin(m * tau) / m
            else:
                f = 2.0 * np.sin(0.5 * m * tau) / m
        elif family == 'rotor_b1':
            f = 2.0 * np.sin(0.5 * m * tau) / m
        else:
            f = (math.cos(m * phi0) - np.cos(m * (phi0 + tau))) / (m * s0)
        best = max(best, float(np.max(np.abs(f))))
    return best


class TestG7ClosedForms:

    @pytest.mark.parametrize('m', [1, 2, 3])
    @pytest.mark.parametrize('inside', ['form', 'sine', 'off'])
    def test_rotor_factor_sup_against_a_dense_scan(self, m, inside):
        closed = rotor_factor_sup(m, 'rotor_qm', 'rotor_b1', 0.5, inside)
        scan = _scan_factor(m, 'rotor_qm', 'rotor_b1', 0.5, inside)
        assert scan <= closed * (1.0 + 1e-12)
        assert scan == pytest.approx(closed, rel=1e-4)
        # the study's bound max(2, (1 + sqrt(1 - t^2))/t)/m for 'form'
        if inside == 'form':
            assert closed == pytest.approx((2.0 + math.sqrt(3.0)) / m,
                                           rel=1e-15)

    def test_other_rotor_forms(self):
        assert rotor_factor_sup(2, 'rotor_b1', 'rotor_b1', 0.5) == 1.0
        assert rotor_factor_sup(2, 'rotor_qm', None, None) == math.inf
        assert rotor_factor_sup(1, 'rotor_qm', 'rotor_b1', 1.0,
                                'sine') == pytest.approx(1.0)

    @pytest.mark.parametrize('c1, c2', [(0.0945, -0.2445), (0.2, 0.3),
                                        (-0.05, 0.4), (0.3, -0.05),
                                        (0.0, 1.0), (0.1, 0.0)])
    @pytest.mark.parametrize('m', [1, 2])
    def test_rotor_law_sup_against_a_dense_scan(self, c1, c2, m):
        closed, s = rotor_law_sup('linear_abs_sin', {'c1': c1, 'c2': c2}, m,
                                  'rotor_qm', 'rotor_b1', 0.5)
        best = 0.0
        tau = np.linspace(-math.pi, math.pi, 721)
        edge = math.asin(0.5) / m
        phis = np.concatenate([np.linspace(1e-4, math.pi / m - 1e-4, 6001),
                               [edge * (1 - 1e-12), edge * (1 + 1e-12),
                                0.5 * math.pi / m]])
        for phi0 in phis:
            s0 = math.sin(m * phi0)
            k = abs(c1 + c2 * abs(s0))
            if abs(s0) < 0.5:
                f = 2.0 * np.sin(0.5 * m * tau) / m
            else:
                f = (math.cos(m * phi0) - np.cos(m * (phi0 + tau))) / (m * s0)
            best = max(best, 0.5 * k * float(np.max(f * f)))
        assert best <= closed * (1.0 + 1e-9)
        assert best == pytest.approx(closed, rel=1e-3)
        assert 0.0 <= s <= 1.0

    def test_constant_rotor_law_is_the_bound(self):
        value, _ = rotor_law_sup('constant', {'k': -0.2}, 2, 'rotor_qm',
                                 'rotor_b1', 0.5)
        assert value == pytest.approx(
            0.5 * 0.2 * ((2.0 + math.sqrt(3.0)) / 2.0)**2, rel=1e-15)


# ------------------------------------------------------------------ G7 on a molecule

def _bound_two_rotor_cos(m_first):
    return math.radians(20.0) / (2.0 * (2.0 + math.sqrt(3.0)) / m_first)


class TestG7:

    def test_constants_below_their_bounds_are_kept(self, ethanol):
        report = _library().resolve(ethanol)
        g7 = report['g7']
        assert g7['changes'] == [] and g7['ok_after']
        assert all(e['constants_g7'] == e['constants']
                   for e in report['couplings'])
        assert 'bounds' in g7 and g7['mode'] == 'scale'

    def test_a_constant_above_its_bound_is_scaled_per_key(self, ethanol):
        lib = _library(_couplings(two_rotor=0.9))
        report = lib.resolve(ethanol)
        m = {tuple(r['bond']): r['m'] for r in report['rotors']}
        changes = report['g7']['changes']
        assert [c['key'] for c in changes] == [
            'two_rotor_cos:bond:c3-c3|bond:c3-oh']
        bound = _bound_two_rotor_cos(m[(0, 1)])
        assert changes[0]['bound'] == pytest.approx(bound, rel=1e-14)
        assert changes[0]['after'] == pytest.approx((1.0 - 1e-6) * bound,
                                                    rel=1e-14)
        assert changes[0]['applied'] is True
        entry = [e for e in report['couplings']
                 if e['key'] == changes[0]['key']][0]
        assert entry['constants'] == {'k': 0.9}
        assert entry['constants_g7']['k'] == changes[0]['after']
        assert any(w.startswith('G7: the constant two_rotor_cos')
                   for w in report['warnings'])
        # the description uses the scaled strength
        desc = LibraryRowDescription(lib, ethanol, ethanol.z_matrix)
        index = [i for i, e in enumerate(desc.coupling_entries)
                 if e['key'] == changes[0]['key']][0]
        x, _, _ = _datapoint(ethanol)
        p0, _, _ = _plain(ethanol.z_matrix, x)
        assert desc.coupling_strengths(p0)[index] == changes[0]['after']
        # the record mode records the same and changes nothing
        rec = LibraryRowDescription(lib, ethanol, ethanol.z_matrix,
                                    g7='record')
        assert rec.g7['changes'][0]['applied'] is False
        assert rec.coupling_strengths(p0)[index] == 0.9
        assert rec.key != desc.key and 'g7=record' in rec.key[4]

    def test_a_negative_constant_keeps_its_sign(self, ethanol):
        report = _library(_couplings(rotor_bond=(-2.0, 0.012))).resolve(
            ethanol)
        change = [c for c in report['g7']['changes']
                  if c['key'] == 'rotor_bond:bond:c3-c3'][0]
        assert change['after'] < 0.0 and change['before'] == -2.0

    def test_laws_and_pair_constants_are_not_changed(self, ethanol):
        lib = _library(_couplings(rotor_angle=(5.0, 0.0), ab=3.0))
        report = lib.resolve(ethanol)
        g7 = report['g7']
        assert g7['changes'] == []
        assert [item['key'] for item in g7['laws']] == ['law:rotor_angle']
        assert [item['key'] for item in g7['pair_constants']] == [
            'pair:ab:angle:c3-c3-oh|bond:c3-oh']
        assert not g7['ok_after'] and g7['n_fail_after'] > 0
        assert any('a law is not changed' in w for w in report['warnings'])
        assert any('a pair constant is not changed' in w
                   for w in report['warnings'])
        for e in report['couplings']:
            assert e['constants_g7'] == e['constants']

    def test_worst_case_values_against_dense_scans(self, ethanol):
        report = _library().resolve(ethanol)
        rotors = {tuple(r['bond']): r for r in report['rotors']}
        limits = g7_limits(_library().data['guards'])
        for row, entry in zip(report['g7']['entries'], report['couplings']):
            if entry['kind'] == 'rotor_bond':
                m = rotors[tuple(entry['rotor'])]['m']
                scan = _scan_factor(m, 'rotor_qm', 'rotor_b1', 0.5, 'form')
                k = abs(entry['constants']['k'])
                assert row['value_before'] >= 0.5 * k * scan**2 * (1 - 1e-12)
                assert row['limit'] == limits['bond']
            if entry['kind'] == 'pair' and entry['form'] == 'constant':
                kind_b = ethanol.rows[entry['row_indices'][1]].kind
                assert row['value_before'] == pytest.approx(
                    abs(entry['constants']['k']) * limits['angle'] *
                    limits[kind_b], rel=1e-15)

    def test_pair_laws_at_the_geometry_of_the_assignment(self, ethanol):
        report = _library().resolve(ethanol)
        p_ref = bond_angle_values(ethanol.z_matrix, ethanol.coordinates_bohr)
        for row, entry in zip(report['g7']['entries'], report['couplings']):
            if entry['library_kind'] == 'pair:ba':
                a = entry['row_indices'][0]
                assert row['kappa'] == pytest.approx(p_ref[a]**-4.1,
                                                     rel=1e-14)
        p, _, _ = _plain(ethanol.z_matrix, ethanol.coordinates_bohr)
        n = len(p_ref)
        assert np.allclose(p_ref, p[:n], rtol=0, atol=1e-10)


# ------------------------------------------------------------------ increments

def _modes():
    return ['cos', 'sin', 'off']


class TestIncrements:

    @pytest.mark.parametrize('mode', _modes())
    @pytest.mark.parametrize('twist', [0.0, 0.6])
    def test_zero_value_and_slope_and_second_derivative(self, ethanol, mode,
                                                        twist):
        lib = _library(_couplings(mode=mode))
        desc = LibraryRowDescription(lib, ethanol, ethanol.z_matrix)
        x, _, _ = _datapoint(ethanol, twist)
        p0, _, _ = _plain(ethanol.z_matrix, x)
        kinds = {t.kind for t, _ in desc.couplings.strengths(p0)}
        assert kinds >= {'rotor_angle', 'rotor_bond'}
        assert desc.couplings.pair_matrix(p0) is not None
        assert np.array_equal(desc.coupling_increments(p0, p0),
                              np.zeros(len(p0)))
        assert np.array_equal(desc.increment_jacobian(p0, p0),
                              np.zeros((len(p0), len(p0))))
        # second derivatives of sum_r g_r Delta_r by central differences
        rng = np.random.default_rng(7)
        g = rng.standard_normal(len(p0))
        analytic = desc.coupling_curvature(p0, np.eye(len(p0)), g)
        eps = 1e-4
        eye = np.eye(len(p0))

        def s(p):
            return g @ desc.coupling_increments(p, p0)

        numeric = np.zeros_like(analytic)
        for i in range(len(p0)):
            for j in range(i, len(p0)):
                ei, ej = eye[i] * eps, eye[j] * eps
                numeric[i, j] = numeric[j, i] = (
                    s(p0 + ei + ej) - s(p0 + ei - ej) - s(p0 - ei + ej) +
                    s(p0 - ei - ej)) / (4 * eps * eps)
        scale = max(1.0, float(np.abs(analytic).max()))
        assert np.abs(numeric - analytic).max() <= 2e-7 * scale
        assert np.abs(analytic).max() > 1e-3

    @pytest.mark.parametrize('mode', _modes())
    def test_the_jacobian_by_finite_differences(self, ethanol, mode):
        desc = LibraryRowDescription(_library(_couplings(mode=mode)), ethanol,
                                     ethanol.z_matrix)
        x, _, _ = _datapoint(ethanol, 0.3)
        p0, _, _ = _plain(ethanol.z_matrix, x)
        y = _rotate(x, (1, 2), 0.5, ethanol.z_matrix['bonds'])
        y = _rotate(y, (0, 1), -0.4, ethanol.z_matrix['bonds'])
        p, _, _ = _plain(ethanol.z_matrix, y + 0.02)
        jac = desc.increment_jacobian(p, p0)
        eps = 1e-6
        numeric = np.zeros_like(jac)
        for s in range(len(p)):
            e = np.zeros(len(p))
            e[s] = eps
            numeric[:, s] = (desc.coupling_increments(p + e, p0) -
                             desc.coupling_increments(p - e, p0)) / (2 * eps)
        assert np.abs(numeric - jac).max() <= 1e-7
        assert np.abs(jac).max() > 1e-3


# ------------------------------------------------------------------ exactness and the model

class TestCoupledModel:

    @pytest.mark.parametrize('mode', _modes())
    def test_exactness_and_the_hessian_identity(self, ethanol, mode):
        desc = LibraryRowDescription(_library(_couplings(mode=mode)), ethanol,
                                     ethanol.z_matrix)
        x, gx, hx = _datapoint(ethanol, 0.4)
        p0, b, b2 = _plain(ethanol.z_matrix, x, with_b2=True)
        g, h = desc.internal_derivatives(p0, b, b2, gx, hx)
        assert desc.couplings.active(p0)
        energy, grad, _ = desc.potential(-1.5, g, h, (), p0, p0, b)
        inverse, rank, _ = desc.inverse(p0, b)
        projector = inverse @ b
        assert energy == -1.5
        assert np.linalg.norm(grad - projector.T @ gx) <= 1e-12 * np.linalg.norm(
            gx)
        k = desc.curvature_matrix(p0, b, b2, g)
        assert np.linalg.norm(desc.coupling_curvature(p0, b, g)) > 0.0
        # the model's Cartesian Hessian at the datapoint (central differences
        # of the model gradient)
        n3 = x.size
        model = np.zeros((n3, n3))
        flat = x.reshape(-1)
        for i in range(n3):
            step = np.zeros(n3)
            step[i] = 1e-5
            pp, bp, _ = _plain(ethanol.z_matrix, (flat + step).reshape(-1, 3))
            pm, bm, _ = _plain(ethanol.z_matrix, (flat - step).reshape(-1, 3))
            model[:, i] = (desc.potential(0.0, g, h, (), pp, p0, bp)[1] -
                           desc.potential(0.0, g, h, (), pm, p0, bm)[1]) / 2e-5
        target = projector.T @ (hx - k) @ projector + k
        assert np.linalg.norm(model - target) <= 1e-7 * np.linalg.norm(target)

    def test_k_coupling_against_finite_differences(self, ethanol):
        desc = LibraryRowDescription(_library(), ethanol, ethanol.z_matrix)
        x, gx, hx = _datapoint(ethanol, 0.4)
        p0, b, b2 = _plain(ethanol.z_matrix, x, with_b2=True)
        g, _ = desc.internal_derivatives(p0, b, b2, gx, hx)
        analytic = desc.coupling_curvature(p0, b, g)
        n3 = x.size
        flat = x.reshape(-1)

        def s(v):
            p, _, _ = _plain(ethanol.z_matrix, v.reshape(-1, 3))
            return g @ desc.coupling_increments(p, p0)

        numeric = np.zeros((n3, n3))
        eps = 1e-4
        for i in range(n3):
            for j in range(i, n3):
                ei, ej = np.zeros(n3), np.zeros(n3)
                ei[i], ej[j] = eps, eps
                numeric[i, j] = numeric[j, i] = (
                    s(flat + ei + ej) - s(flat + ei - ej) -
                    s(flat - ei + ej) + s(flat - ei - ej)) / (4 * eps * eps)
        assert np.abs(numeric - analytic).max() <= 1e-6 * max(
            1.0, np.abs(analytic).max())

    @pytest.mark.parametrize('mode', _modes())
    def test_the_model_gradient_by_finite_differences(self, ethanol, mode):
        desc = LibraryRowDescription(_library(_couplings(mode=mode)), ethanol,
                                     ethanol.z_matrix)
        x, gx, hx = _datapoint(ethanol, 0.2)
        p0, b, b2 = _plain(ethanol.z_matrix, x, with_b2=True)
        g, h = desc.internal_derivatives(p0, b, b2, gx, hx)
        y = _rotate(x, (0, 1), 0.9, ethanol.z_matrix['bonds'])
        y = _rotate(y, (1, 2), -1.3, ethanol.z_matrix['bonds'])
        y = y + 0.05 * np.random.default_rng(5).standard_normal(y.shape)
        p, by, _ = _plain(ethanol.z_matrix, y)
        _, grad, _ = desc.potential(0.0, g, h, (), p, p0, by)
        flat = y.reshape(-1)
        numeric = np.zeros(flat.size)
        for i in range(flat.size):
            step = np.zeros(flat.size)
            step[i] = 1e-5
            pp, bp, _ = _plain(ethanol.z_matrix, (flat + step).reshape(-1, 3))
            pm, bm, _ = _plain(ethanol.z_matrix, (flat - step).reshape(-1, 3))
            numeric[i] = (desc.potential(0.0, g, h, (), pp, p0, bp)[0] -
                          desc.potential(0.0, g, h, (), pm, p0, bm)[0]) / 2e-5
        assert np.linalg.norm(grad - numeric) <= 1e-7 * np.linalg.norm(numeric)

    def test_without_couplings_the_s3_path(self, ethanol):
        lib = _library()
        on = LibraryRowDescription(lib, ethanol, ethanol.z_matrix)
        off = LibraryRowDescription(lib, ethanol, ethanol.z_matrix,
                                    couplings=False)
        x, gx, hx = _datapoint(ethanol, 0.4)
        p0, b, b2 = _plain(ethanol.z_matrix, x, with_b2=True)
        g_on, h_on = on.internal_derivatives(p0, b, b2, gx, hx)
        g_off, h_off = off.internal_derivatives(p0, b, b2, gx, hx)
        assert np.array_equal(g_on, g_off)
        assert not np.allclose(h_on, h_off, rtol=1e-6, atol=0)
        assert off.couplings is None and off.couplings_applied is False
        assert on.couplings_applied is True
        # a library without couplings: the same numbers as couplings off
        none = LibraryRowDescription(
            _library({'order': [], 'kinds': {}}), ethanol, ethanol.z_matrix)
        g_n, h_n = none.internal_derivatives(p0, b, b2, gx, hx)
        assert np.array_equal(g_n, g_off) and np.array_equal(h_n, h_off)
        assert none.key[4] == 'couplings:none'


# ------------------------------------------------------------------ the key

class TestKey:

    def test_the_key_says_whether_couplings_are_applied(self, ethanol):
        lib = _library()
        on = LibraryRowDescription(lib, ethanol, ethanol.z_matrix)
        off = LibraryRowDescription(lib, ethanol, ethanol.z_matrix,
                                    couplings=False)
        svd = LibraryRowDescription(lib, ethanol, ethanol.z_matrix,
                                    inverse_method='svd')
        assert on.key[:3] == ('library', lib.content_sha256, ethanol.sha256)
        assert on.key[3] == 'inverse:qr' and svd.key[3] == 'inverse:svd'
        assert off.key[4] == 'couplings:off'
        assert on.key[4].startswith('couplings:on:g7=scale:')
        assert len({on.key, off.key, svd.key}) == 3
        again = LibraryRowDescription(lib, ethanol, ethanol.z_matrix)
        assert again.key == on.key
        other = LibraryRowDescription(_library(_couplings(ab=0.31)), ethanol,
                                      ethanol.z_matrix)
        assert other.key[4] != on.key[4]

    def test_a_datapoint_without_couplings_is_re_derived(self, ethanol):
        lib = _library()
        x, gx, hx = _datapoint(ethanol, 0.4)
        point = InterpolationDatapoint(ethanol.z_matrix)
        point.use_inverse_bond_length = False
        point.use_eq_bond_length = False
        point.cartesian_coordinates = x
        point.gradient = gx.reshape(-1, 3)
        point.hessian = hx
        point.inv_sqrt_masses = np.ones(x.size)
        off = LibraryRowDescription(lib, ethanol, ethanol.z_matrix,
                                    couplings=False)
        point.apply_row_description(off)
        h_off = point.described_hessian.copy()
        on = LibraryRowDescription(lib, ethanol, ethanol.z_matrix)
        # the driver's rule (InterpolationDriver._compute_described_potential)
        assert point.described_key != on.key
        point.apply_row_description(on)
        assert point.described_key == on.key
        assert not np.allclose(point.described_hessian, h_off, rtol=1e-6,
                               atol=0)


# ------------------------------------------------------------------ features

class TestFeatures:

    def test_class_features_port(self, ethanol):
        features = class_features(ethanol)
        ring = RowDescription._ring_bond_flags(
            [tuple(b) for b in ethanol.z_matrix['bonds']])
        assert not ring.any()
        rotor_rows = {r for g in ethanol.rotors for r in g.rows}
        for key in ethanol.class_keys:
            rows = [r for r in ethanol.rows_of(key) if r not in rotor_rows]
            if not rows:
                assert key not in features
                continue
            n_h = [sum(ethanol.labels[a] == 'H' for a in ethanol.rows[r].atoms)
                   for r in rows]
            assert features[key]['n_h'] == int(round(float(np.mean(n_h))))
            assert features[key]['in_ring'] == 0
        for g in ethanol.rotors:
            item = features[f'rotor:{g.bond[0]}-{g.bond[1]}']
            assert item['m'] == g.m and item['rows'] == list(g.rows)

    def test_class_features_of_rings(self):
        styrene = assign_classes(_molecule(_xyz(STYRENE_ATOMS)))
        features = class_features(styrene)
        assert features['bond:ca-ca']['in_ring'] == 1
        assert features['bond:ca-ha']['in_ring'] == 0
        assert features['bond:ca-ha']['n_h'] == 1
        assert features['angle:ca-ca-ca']['in_ring'] == 1

    def test_pair_law_features_by_source(self, ethanol):
        report = _library().resolve(ethanol)
        bb = [e for e in report['couplings'] if e['library_kind'] == 'pair:bb']
        sources = {e['context']: e['features_source']['in_ring_a'] for e in bb}
        assert sources['pair:bb:bond:c3-c3|bond:c3-oh'] == 'context'
        assert sources['pair:bb:bond:c3-oh|bond:c3-c3'] == 'library'
        assert any(s == 'molecule' for c, s in sources.items()
                   if c.startswith('pair:bb:bond:c3-hc'))
        assert all(e['features'] == {'in_ring_a': 0.0} for e in bb)
        ba = [e for e in report['couplings'] if e['library_kind'] == 'pair:ba']
        assert ba and all('features' not in e for e in ba)


# ------------------------------------------------------------------ S3 Verifier M-1, L-a, L-d

def _r_rows_equal(molecule):
    """The rows on the R link of the library path against RowDescription
    with R's switches: weights, value, slope and curvature, except the R
    angle rows where R's floor would act (stage S5, the user's answer 2 (c):
    the plain angle shape there, checked by the callers)."""

    assignment = assign_classes(molecule)
    lib = _library(classes={})
    desc = LibraryRowDescription(lib, assignment, assignment.z_matrix)
    r = RowDescription(assignment.z_matrix, assignment.labels,
                       bond_rule=True, angle_rule=True, exo_sat_lever=True)
    x = np.array(assignment.coordinates_bohr)
    p0, _, _ = _plain(assignment.z_matrix, x)
    rng = np.random.default_rng(11)
    p, _, _ = _plain(assignment.z_matrix, x + 0.03 * rng.standard_normal(
        x.shape))
    floor = np.zeros(desc.n_rows, dtype=bool)
    floor[desc.r_angle_floor_rows(p0)] = True
    plain = ~desc.in_rotor & ~floor
    assert (desc.sources == 'R').all()
    assert np.allclose(desc.weights(p0), r.weights(p0), rtol=1e-15, atol=0)
    d_l, c_l = desc.displacement(p, p0)
    d_r, c_r = r.displacement(p, p0)
    # bond and angle rows where the floor does not act: bit for bit
    block = plain & np.isin(desc.kinds, ('bond', 'angle'))
    assert np.array_equal(d_l[block], d_r[block])
    assert np.array_equal(c_l[block], c_r[block])
    # torsion rows: the same functions; the improper slope 1 + tan^2(x/2)
    # (the format's, the study's) and R's 1/cos^2(x/2) differ by round-off
    assert np.allclose(d_l[plain], d_r[plain], rtol=1e-14, atol=1e-15)
    assert np.allclose(c_l[plain], c_r[plain], rtol=1e-14, atol=0)
    assert np.array_equal(desc.curvature(p0)[plain], r.curvature(p0)[plain])
    return assignment, desc, p0


class TestRFloorAndChecks:

    @pytest.mark.parametrize('build', [_phenylacetylene, _propyne])
    def test_r_rows_equal_r_near_linear_angles(self, build):
        # stage S5 (the user's answer 2 (c)): where R's floor would act, the
        # R row takes the plain angle shape t - t0 with R's weight
        assignment, desc, p0 = _r_rows_equal(build())
        floor = desc.r_angle_floor_rows(p0)
        assert floor and desc.r_angle_guard_rows(p0) == []
        r = RowDescription(assignment.z_matrix, assignment.labels,
                           bond_rule=True, angle_rule=True, exo_sat_lever=True)
        p = p0.copy()
        p[floor] += 0.01
        d, chain = desc.displacement(p, p0)
        for row in floor:
            assert math.sin(p0[row]) < 0.2
            assert desc.curvature(p0)[row] == 0.0
            assert d[row] == p[row] - p0[row]
            assert chain[row] == 1.0
            assert r.curvature(p0)[row] == pytest.approx(
                math.cos(p0[row]) / 0.2, rel=1e-15)
        assert np.array_equal(desc.weights(p0)[floor], r.weights(p0)[floor])
        warned = [w for w in desc.warnings if 'plain angle shape' in w]
        assert len(warned) == len(floor)

    def test_a_library_class_below_the_floor_is_warned(self):
        molecule = _phenylacetylene()
        assignment = assign_classes(molecule)
        lib = _library(classes={'angle:c1-cg-ca': _entry('angle_mix',
                                                         {'a': 1.0}, 0.0),
                                'angle:cg-c1-ha': _entry('angle_mix',
                                                         {'a': 0.5}, 0.0)})
        report = lib.describe(molecule, print_report=False)
        guard = {item['class_key'] for item in report['r_angle_guard_rows']}
        assert guard == {'angle:c1-cg-ca', 'angle:cg-c1-ha'}
        assert sum("below R's floor" in w for w in report['warnings']) == 2
        desc = LibraryRowDescription(lib, assignment, assignment.z_matrix)
        assert sum("below R's floor" in w for w in desc.warnings) == 2
        p0, _, _ = _plain(assignment.z_matrix, assignment.coordinates_bohr)
        rows = desc.r_angle_guard_rows(p0)
        assert {str(desc.cls[r]) for r in rows} == guard
        # the library class keeps the format's angle_mix (sin t0, no floor)
        r = [i for i in rows if desc.cls[i] == 'angle:cg-c1-ha'][0]
        assert desc.curvature(p0)[r] == pytest.approx(
            0.5 * math.cos(p0[r]) / math.sin(p0[r]), rel=1e-12)

    def test_given_rotatable_bonds_are_checked(self, ethanol):
        molecule = _molecule(ETHANOL_XYZ)
        with pytest.raises(VeloxChemError, match='not bond rows'):
            assign_classes(molecule, rotatable_bonds=[(1, 2), (2, 3)])
        with pytest.raises(VeloxChemError, match='not bond rows'):
            assign_classes(molecule, rotatable_bonds=[(0, 2)])
        styrene = _molecule(_xyz(STYRENE_ATOMS))
        with pytest.raises(VeloxChemError, match='ring bonds'):
            assign_classes(styrene, rotatable_bonds=[(2, 3)])
        # the vinyl C=C double bond: not rotatable in the MM force field
        double = assign_classes(styrene, rotatable_bonds=[(1, 2), (0, 1)])
        assert any('does not count as rotatable' in w for w in double.warnings)
        assert any('does not count as rotatable' in w for w in
                   _library().resolve(double)['warnings'])
        # a bond to a hydrogen has no proper rows: no rotor group, a warning
        h = assign_classes(molecule, rotatable_bonds=[(0, 1), (0, 3)])
        assert any('no proper dihedral rows' in w for w in h.warnings)
        assert [g.bond for g in h.rotors] == [(0, 1)]
        # the warnings are not part of the sha256
        same = assign_classes(molecule, rotatable_bonds=[(0, 1), (1, 2)])
        assert same.warnings == [] and same.sha256 == assign_classes(
            molecule, rotatable_bonds=[(1, 0), (2, 1)]).sha256

    def test_the_rank_guard_names_the_geometry(self):
        atoms = [list(a) for a in STYRENE_ATOMS]
        x = np.array([a[1:] for a in atoms])
        u = (x[1] - x[2]) / np.linalg.norm(x[1] - x[2])
        perp = np.cross(u, [0.0, 0.0, 1.0])
        perp /= np.linalg.norm(perp)
        dev = math.radians(0.01)
        x[10] = x[1] + 1.08 * (math.cos(dev) * u + math.sin(dev) * perp)
        styrene = assign_classes(_molecule(_xyz(STYRENE_ATOMS)))
        desc = LibraryRowDescription(_library(classes={}), styrene,
                                     styrene.z_matrix)
        p0, b, _ = _plain(styrene.z_matrix, x / 0.529177210903)
        with pytest.raises(VeloxChemError, match='the geometry makes it '
                           'ill-defined.*near-linear angle rows'):
            desc.inverse(p0, b)
        # a weight 1e12 times too large: the library's weights are named
        heavy = LibraryRowDescription(
            _library(classes={'bond:ca-ca': _entry('bond_power', {'n': -1.0},
                                                   28.0)}),
            styrene, styrene.z_matrix)
        q0, bq, _ = _plain(styrene.z_matrix, styrene.coordinates_bohr)
        with pytest.raises(VeloxChemError, match='the weights of library'):
            heavy.inverse(q0, bq)
