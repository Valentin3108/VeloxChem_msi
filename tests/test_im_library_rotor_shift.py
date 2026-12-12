"""
The K2 coupling kind rotor_shift of an MSI class library (branch
msi-k2-rotor-shift; the study pySR_investiagiton, plan iteration 5g, stage
8a): the shift (k(phi0)/2) F_h^2 on the bond rows next to a rotor bond, with
the kind's harmonic h and window t, and the strength forms constant and
cos_h_feature (k = c1 cos(h phi0) x, x the row feature hd_lo_b).

Tested: the rotor form F_h in both branches of the window; the strength; the
closed-form worst case of G7 against dense scans; the entries of styrene
(contexts, features, rotors whose m does not divide h); the validator; zero
value and slope at the datapoint and the exactness of the model there;
K_coupling against finite differences; the model gradient against finite
differences (h = m and h = 2 m, inside and outside the window); the increment
against its closed form in both branches; the mirror image (k even on a bond
row); the entries under the ring flip of styrene; G7 (a law recorded, a
constant above its bound scaled); and a library without the kind: the values
of the installed VeloxChem 1.0rc4 before the change (GOLDEN, computed with the
same helpers) and the same numbers with a rotor_shift kind of strength 0.

Everything is built here: styrene from coordinates in this file and small
libraries written here. No QM: gradients and Hessians are made up.
"""

import copy
import math

import numpy as np
import pytest

from veloxchem.molecule import Molecule
from veloxchem.outputstream import OutputStream
from veloxchem.interpolationdatapoint import InterpolationDatapoint
from veloxchem.imclassassignment import assign_classes
from veloxchem.imclasslibrary import (MSIClassLibrary, FAMILIES,
                                      content_sha256, library_problems)
from veloxchem.imlibraryrowdescription import (LibraryRowDescription,
                                               rotor_value_slope)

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
ROTOR = (1, 2)
# the ring flip of styrene's phenyl group (atoms 3<->7, 4<->6, 11<->15,
# 12<->14): an automorphism of the bond graph
RING_FLIP = [0, 1, 2, 7, 6, 5, 4, 3, 8, 9, 10, 15, 14, 13, 12, 11]
C1 = 0.05


def _molecule():
    xyz = (f'{len(STYRENE_ATOMS)}\n\n' + '\n'.join(
        f'{e} {x:.9f} {y:.9f} {z:.9f}' for e, x, y, z in STYRENE_ATOMS) +
           '\n')
    molecule = Molecule.read_xyz_string(xyz)
    molecule.set_charge(0)
    molecule.set_multiplicity(1)
    return molecule


def _entry(family, constants, log_weight, base='one', support=5):
    return {'family': family, 'constants': constants,
            'log_weight': log_weight, 'weight_base': base,
            'support': support, 'fit': {}}


def _context(k, form='constant', support=2):
    key = 'k' if form == 'constant' else 'c1'
    return {'form': form, 'constants': {key: float(k)}, 'support': support,
            'fit': {}}


def _law(key, form, constants, entry_features=(), new_context_form=None):
    return {'key': key, 'form': form,
            'constants': {k: float(v) for k, v in constants.items()},
            'entry_features': list(entry_features), 'n_forms': 1,
            'new_context_form': new_context_form, 'fit': {}, 'pysr': None}


SHIFT_CONTEXTS = ('rotor_shift:bond:ca-ce|bond:c2-ce',
                  'rotor_shift:bond:ca-ce|bond:ce-ha',
                  'rotor_shift:bond:ca-ce|bond:ca-ca')


def _shift(harmonic=2, window=0.5, c1=C1, status='law', k=None):
    """A rotor_shift block: the law cos_h_feature (status 'law') or constant
    contexts k (status 'constant')."""

    if status == 'law':
        return {'status': 'law', 'harmonic': harmonic, 'window': window,
                'contexts': {c: {'form': 'cos_h_feature'}
                             for c in SHIFT_CONTEXTS},
                'law': _law('law:rotor_shift', 'cos_h_feature', {'c1': c1},
                            ['hd_lo_b'], 'cos_h_feature')}
    return {'status': 'constant', 'unseen': 0.0, 'harmonic': harmonic,
            'window': window,
            'contexts': {c: _context(k) for c in SHIFT_CONTEXTS}}


def _couplings(shift=None):
    """The other kinds (the format before the change) and, optionally, a
    rotor_shift block."""

    kinds = {
        'rotor_bond': {'status': 'constant', 'unseen': 0.0, 'contexts': {
            'rotor_bond:bond:ca-ce': _context(-0.012)}},
        'rotor_angle': {'status': 'law', 'contexts': {
            'rotor_angle:bond:ca-ce|angle:c2-ce-ca':
                {'form': 'linear_abs_sin'}},
            'law': _law('law:rotor_angle', 'linear_abs_sin',
                        {'c1': 0.05, 'c2': -0.11},
                        new_context_form='linear_abs_sin')},
        'pair:ab': {'status': 'constant', 'unseen': 0.0, 'contexts': {
            'pair:ab:angle:c2-ce-ca|bond:ca-ce': _context(-0.2),
            'pair:ab:angle:ca-ca-ce|bond:ca-ce': _context(0.15)}},
    }
    order = ['rotor_bond', 'rotor_angle', 'pair:ab']
    if shift is not None:
        kinds['rotor_shift'] = shift
        order.insert(2, 'rotor_shift')
    return {'order': order, 'kinds': kinds}


def _data(couplings=None, library_id='unit-test-rotor-shift-v1'):
    library = {
        'schema': 'msi-class-library/1', 'library_id': library_id,
        'status': 'experimental',
        'description': 'a small styrene library for the unit tests',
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
            'bond:ca-ce': _entry('bond_power', {'n': -1.7}, 0.3),
            'bond:c2-ce': _entry('bond_power', {'n': -1.2}, 0.1,
                                 'inv_r0_sq'),
            'bond:ca-ca': _entry('bond_power', {'n': -1.5}, 0.2),
            'angle:c2-ce-ca': _entry('angle_mix', {'a': 0.4}, 0.2),
            'angle:ca-ca-ce': _entry('angle_mix', {'a': 0.2}, -0.1)},
        'parents': {'source': None, 'groups': {}},
        'class_features': {},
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
    return library


def _library(couplings=None):
    return MSIClassLibrary(_data(couplings), ostream=OutputStream(None))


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


def _datapoint(assignment, twist, noise=0.02, seed=3):
    """A datapoint of styrene (the rotor twisted, noise), made-up g_x, H_x."""

    rng = np.random.default_rng(seed)
    x = np.array(assignment.coordinates_bohr, dtype=float)
    x = _rotate(x, ROTOR, twist, assignment.z_matrix['bonds'])
    x = x + noise * rng.standard_normal(x.shape)
    n3 = x.size
    gx = 0.01 * rng.standard_normal(n3)
    a = 0.05 * rng.standard_normal((n3, n3))
    return x, gx, a @ a.T


def _geometry(assignment, x, twist=0.9, noise=0.05, seed=5):
    y = _rotate(x, ROTOR, twist, assignment.z_matrix['bonds'])
    return y + noise * np.random.default_rng(seed).standard_normal(y.shape)


def _phi0(desc, p0):
    rotor = desc.rotors[0]
    return float(p0[rotor.reference_row])


@pytest.fixture(scope='module')
def styrene():
    return assign_classes(_molecule())


# twists of the datapoint about the rotor bond: outside the window of h = 2
# (|sin 2 phi0| >= 0.5) and inside it (non-planar)
TWISTS = {'outside': 0.6, 'inside': 0.12}

# the installed VeloxChem 1.0rc4 before the change (class-library modules of
# the base, veloxchem_patch/base_sha256.json of the study), on _library()
# (no rotor_shift) for styrene: the description key's coupling state, and the
# model's energy and gradient (first 6 components and the norm) at
# _geometry(x of _datapoint(twist)) with E0 = -1.5 (golden_values, run with
# site-packages/veloxchem of vlxenv_im_master on 2026-12-04)
GOLDEN = {
    'state': ('couplings:on:g7=scale:'
              '56e1b3e6214ec9269cec3519f5249281bd8d7685d886f349597c5bc2b001e04a'),
    'assignment_sha256':
        'ccc2c9f8a9142c3b7f3f90c2245071bdf99c4ccc5a6f09fea79a3d07e9cdf81a',
    'values': {
        'inside': {
            'energy': -1.1305185461104874,
            'gradient_head': [-0.06607865113906138, 0.00392840840634948,
                              -0.05889295921418657, -0.045621496538779706,
                              -0.1420220546843835, 0.1189070740481572],
            'gradient_norm': 0.4324424987521753},
        'outside': {
            'energy': -1.174077166343336,
            'gradient_head': [-0.03603158508184854, -0.0016466150999330412,
                              -0.15198223336453082, -0.046573809071985516,
                              -0.1674210822773037, 0.06721290991256275],
            'gradient_norm': 0.47469679248726654}},
}


# ------------------------------------------------------------------ forms

class TestForms:

    @pytest.mark.parametrize('h', [1, 2, 4])
    @pytest.mark.parametrize('phi0', [0.1, 0.4, 1.0, 2.0, -0.7, 3.0])
    def test_harmonic_factor_branches(self, h, phi0):
        """F_h(0) = 0 and F_h'(0) = 1 in both branches; F_h' is the
        derivative of F_h (central differences, 1e-8); F_h equals the
        rotor form rotor_qm (outside the window) or rotor_b1 (inside) of
        imlibraryrowdescription with m = h."""

        from veloxchem.imlibrarycouplings import harmonic_factor

        t = 0.5
        f0, df0 = harmonic_factor(0.0, phi0, h, t)
        assert f0 == 0.0 and abs(df0 - 1.0) <= 1e-14
        family = 'rotor_b1' if abs(math.sin(h * phi0)) < t else 'rotor_qm'
        for dtau in (-2.5, -0.3, 0.2, 1.7):
            f, df = harmonic_factor(dtau, phi0, h, t)
            ref = rotor_value_slope(family, dtau, phi0, h)
            assert abs(f - ref[0]) <= 1e-14 and abs(df - ref[1]) <= 1e-14
            eps = 1e-6
            numeric = (harmonic_factor(dtau + eps, phi0, h, t)[0] -
                       harmonic_factor(dtau - eps, phi0, h, t)[0]) / (2 * eps)
            assert abs(numeric - df) <= 1e-8

    def test_cos_h_feature_strength(self):
        """law_strength('cos_h_feature') = c1 cos(h phi0) x."""

        from veloxchem.imlibrarycouplings import law_strength

        k = law_strength('cos_h_feature', {'c1': 0.3},
                         {'h': 2.0, 'phi0_a': 0.4, 'x': 2.0})
        assert abs(k - 0.3 * math.cos(0.8) * 2.0) <= 1e-15

    @pytest.mark.parametrize('h', [1, 2, 4])
    @pytest.mark.parametrize('t', [0.3, 0.5, 0.8])
    def test_shift_law_sup_against_a_dense_scan(self, h, t):
        """The closed-form worst case of cos_h_feature, sup over phi0 and dtau
        of (|c1 cos(h phi0) x|/2) F_h^2, is at least a dense scan's maximum
        and within 2e-3 of it (the scan holds the window's edges |sin h
        phi0| = t, where the maximum outside the window lies and the value
        is steep); the constant form is (|k|/2) sup F_h^2 with
        rotor_factor_sup(h, rotor_qm, rotor_b1, t)."""

        from veloxchem.imlibrarycouplings import (harmonic_factor,
                                                  shift_law_sup,
                                                  rotor_factor_sup)

        c1, x = 0.07, 2.0
        closed, _ = shift_law_sup('cos_h_feature', {'c1': c1}, {'x': x}, h, t)
        best = 0.0
        a = math.asin(t)
        edges = [(s * a + n * math.pi) / h + e
                 for s in (1.0, -1.0) for n in range(-h, h + 1)
                 for e in (-1e-10, 1e-10)]
        for phi0 in np.concatenate([np.linspace(-math.pi, math.pi, 4001),
                                    edges]):
            k = abs(c1 * math.cos(h * phi0) * x)
            fs = [abs(harmonic_factor(d, phi0, h, t)[0])
                  for d in np.linspace(-math.pi, math.pi, 181)]
            best = max(best, 0.5 * k * max(fs)**2)
        assert closed >= best * (1.0 - 1e-9)
        assert closed <= best * (1.0 + 2e-3)
        constant, _ = shift_law_sup('constant', {'k': -0.2}, {}, h, t)
        f = rotor_factor_sup(h, 'rotor_qm', 'rotor_b1', t)
        assert abs(constant - 0.1 * f * f) <= 1e-15


# ------------------------------------------------------------------ entries and the validator

class TestEntries:

    def test_entries_of_styrene(self, styrene):
        """Styrene's rotor (1, 2), m = 2, has 4 bond rows next to it: (0, 1)
        c2-ce and (1, 10) ce-ha with hd_lo_b = 1, (2, 3) and (2, 7) ca-ca with
        hd_lo_b = 2; their contexts are rotor_shift:bond:ca-ce|<row class>.
        The assignment's canonical content has no rotor_shift (its sha256 is
        that of the code before the change)."""

        [group] = styrene.rotors
        assert tuple(group.bond) == ROTOR and group.m == 2
        entries = styrene.shift_entries(2)
        rows = {tuple(sorted(e['row'])): e for e in entries}
        assert sorted(rows) == [(0, 1), (1, 10), (2, 3), (2, 7)]
        assert rows[(0, 1)]['context'] == SHIFT_CONTEXTS[0]
        assert rows[(1, 10)]['context'] == SHIFT_CONTEXTS[1]
        assert rows[(2, 3)]['context'] == rows[(2, 7)]['context'] == \
            SHIFT_CONTEXTS[2]
        assert [rows[r]['row_features']['hd_lo_b'] for r in sorted(rows)] == \
            [1.0, 1.0, 2.0, 2.0]
        assert all(e['harmonic'] == 2 for e in entries)
        assert 'rotor_shift' not in str(styrene.to_dict()['couplings'])

    def test_a_rotor_whose_m_does_not_divide_h(self, styrene):
        """h = 1 at styrene's m = 2 rotor: no entry, and resolve warns."""

        assert styrene.shift_entries(1) == []
        assert styrene.shift_entries(4) and len(styrene.shift_entries(4)) == 4
        lib = _library(_couplings(_shift(harmonic=1)))
        report = lib.resolve(styrene)
        assert not [c for c in report['couplings']
                    if c['library_kind'] == 'rotor_shift']
        assert any('rotor_shift: the rotors [[1, 2]]' in w
                   for w in report['warnings'])

    def test_resolved_entries(self, styrene):
        """resolve gives the 4 entries the law's strength, the window and
        the feature hd_lo_b of their own row (source 'row')."""

        report = _library(_couplings(_shift())).resolve(styrene)
        shift = [c for c in report['couplings']
                 if c['library_kind'] == 'rotor_shift']
        assert len(shift) == 4
        for c in shift:
            assert c['source'] == 'law' and c['form'] == 'cos_h_feature'
            assert c['window'] == 0.5 and c['harmonic'] == 2
            assert c['features'] == {'hd_lo_b': c['row_features']['hd_lo_b']}
            assert c['features_source'] == {'hd_lo_b': 'row'}
            assert c['label'].startswith('rotor_shift:1-2|')
            assert c['label'].endswith('|h2')

    def test_validator(self):
        """A library with a rotor_shift block passes the validator; each of
        the broken blocks below gives a problem."""

        good = _data(_couplings(_shift()))
        assert library_problems(good) == []
        assert library_problems(_data(_couplings(_shift(
            status='constant', k=0.01)))) == []

        def problems(change):
            data = _data(_couplings(_shift()))
            change(data['couplings']['kinds']['rotor_shift'])
            data['content_sha256'] = content_sha256(data)
            return library_problems(data)

        assert any('missing fields' in p for p in problems(
            lambda b: b.pop('harmonic')))
        assert any('harmonic must be' in p for p in problems(
            lambda b: b.update(harmonic=0)))
        assert any('harmonic must be' in p for p in problems(
            lambda b: b.update(harmonic=2.0)))
        assert any('window must' in p for p in problems(
            lambda b: b.update(window=1.5)))
        assert any("law's form" in p for p in problems(
            lambda b: b['contexts'].update(
                {SHIFT_CONTEXTS[0]: {'form': 'constant'}})))
        assert any('is not a form of rotor_shift' in p for p in problems(
            lambda b: b['law'].update(form='linear_abs_sin',
                                      constants={'c1': 0.1, 'c2': 0.0},
                                      entry_features=[])))
        assert any('exactly one entry feature' in p for p in problems(
            lambda b: b['law'].update(entry_features=[])))
        assert any('not class features' in p for p in problems(
            lambda b: b['law'].update(entry_features=['n_h_b'])))
        assert any('does not belong to the kind' in p for p in problems(
            lambda b: b['contexts'].update(
                {'rotor_bond:bond:ca-ce': {'form': 'cos_h_feature'}})))


# ------------------------------------------------------------------ the model

def _desc(styrene, harmonic=2, c1=C1, couplings=None):
    lib = _library(couplings if couplings is not None else
                   _couplings(_shift(harmonic=harmonic, c1=c1)))
    return LibraryRowDescription(lib, styrene, styrene.z_matrix)


def _shift_terms(desc, p0):
    return [(t, k) for t, k in desc.couplings.strengths(p0)
            if t.kind == 'rotor_shift']


class TestShiftModel:

    @pytest.mark.parametrize('where', ['outside', 'inside'])
    @pytest.mark.parametrize('harmonic', [2, 4])
    def test_zero_value_and_slope_and_exactness(self, styrene, where,
                                                harmonic):
        """At the datapoint the increments and their Jacobian are zero, the
        model gives E0 and the projected Cartesian gradient exactly (1e-12),
        and the four rotor_shift terms act (k != 0) with k = c1 cos(h phi0)
        hd_lo_b."""

        desc = _desc(styrene, harmonic)
        x, gx, hx = _datapoint(styrene, TWISTS[where])
        p0, b, b2 = _plain(styrene.z_matrix, x, with_b2=True)
        phi0 = _phi0(desc, p0)
        inside = abs(math.sin(harmonic * phi0)) < 0.5
        if harmonic == 2:
            assert inside == (where == 'inside')
        terms = _shift_terms(desc, p0)
        assert len(terms) == 4
        for t, k in terms:
            assert abs(k - C1 * math.cos(harmonic * phi0) * t.x) <= 1e-15
            assert k != 0.0
        assert np.array_equal(desc.coupling_increments(p0, p0),
                              np.zeros(len(p0)))
        assert np.array_equal(desc.increment_jacobian(p0, p0),
                              np.zeros((len(p0), len(p0))))
        g, h = desc.internal_derivatives(p0, b, b2, gx, hx)
        energy, grad, _ = desc.potential(-1.5, g, h, (), p0, p0, b)
        inverse, _, _ = desc.inverse(p0, b)
        assert energy == -1.5
        assert np.linalg.norm(grad - (inverse @ b).T @ gx) <= \
            1e-12 * np.linalg.norm(gx)

    @pytest.mark.parametrize('where', ['outside', 'inside'])
    @pytest.mark.parametrize('harmonic', [2, 4])
    def test_k_coupling_against_finite_differences(self, styrene, where,
                                                   harmonic):
        """K_coupling (Cartesian) equals the second derivatives of
        sum_r g_r Delta_r by central differences (1e-6 relative), and the
        rotor_shift part of it is sum k g_r beta beta^T (1e-12)."""

        desc = _desc(styrene, harmonic)
        x, gx, hx = _datapoint(styrene, TWISTS[where])
        p0, b, b2 = _plain(styrene.z_matrix, x, with_b2=True)
        g, _ = desc.internal_derivatives(p0, b, b2, gx, hx)
        analytic = desc.coupling_curvature(p0, b, g)
        n3 = x.size
        flat = x.reshape(-1)

        def s(v):
            p, _, _ = _plain(styrene.z_matrix, v.reshape(-1, 3))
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
        # the rotor_shift part alone
        no_shift = _desc(styrene, couplings=_couplings())
        part = analytic - no_shift.coupling_curvature(p0, b, g)
        beta = b[desc.rotors[0].rows].mean(axis=0)
        expect = sum(k * g[t.row] for t, k in _shift_terms(desc, p0)) * \
            np.outer(beta, beta)
        assert np.abs(part - expect).max() <= 1e-12 * max(
            1.0, np.abs(expect).max())
        assert np.abs(expect).max() > 1e-6

    @pytest.mark.parametrize('where', ['outside', 'inside'])
    @pytest.mark.parametrize('harmonic', [2, 4])
    def test_the_model_gradient_by_finite_differences(self, styrene, where,
                                                      harmonic):
        """The model's Cartesian gradient at a geometry far from the
        datapoint (rotor twisted by 0.9 rad, noise) equals central
        differences of its energy (1e-7 relative); the rotor_shift kind
        changes the energy there."""

        desc = _desc(styrene, harmonic)
        x, gx, hx = _datapoint(styrene, TWISTS[where])
        p0, b, b2 = _plain(styrene.z_matrix, x, with_b2=True)
        g, h = desc.internal_derivatives(p0, b, b2, gx, hx)
        y = _geometry(styrene, x)
        p, by, _ = _plain(styrene.z_matrix, y)
        energy, grad, _ = desc.potential(0.0, g, h, (), p, p0, by)
        flat = y.reshape(-1)
        numeric = np.zeros(flat.size)
        for i in range(flat.size):
            step = np.zeros(flat.size)
            step[i] = 1e-5
            pp, bp, _ = _plain(styrene.z_matrix, (flat + step).reshape(-1, 3))
            pm, bm, _ = _plain(styrene.z_matrix, (flat - step).reshape(-1, 3))
            numeric[i] = (desc.potential(0.0, g, h, (), pp, p0, bp)[0] -
                          desc.potential(0.0, g, h, (), pm, p0, bm)[0]) / 2e-5
        assert np.linalg.norm(grad - numeric) <= 1e-7 * np.linalg.norm(numeric)
        other = _desc(styrene, couplings=_couplings())
        g2, h2 = other.internal_derivatives(p0, b, b2, gx, hx)
        assert abs(other.potential(0.0, g2, h2, (), p, p0, by)[0] -
                   energy) > 1e-8

    @pytest.mark.parametrize('where', ['outside', 'inside'])
    @pytest.mark.parametrize('harmonic', [2, 4])
    def test_the_increment_in_both_branches(self, styrene, where, harmonic):
        """The increment on each target row is (k/2) F_h^2 with F_h of the
        branch of the datapoint: (cos h phi0 - cos h (phi0 + dtau))/(h sin h
        phi0) outside the window, 2 sin(h dtau/2)/h inside (1e-14)."""

        desc = _desc(styrene, harmonic)
        x, _, _ = _datapoint(styrene, TWISTS[where])
        p0, _, _ = _plain(styrene.z_matrix, x)
        p, _, _ = _plain(styrene.z_matrix, _geometry(styrene, x))
        phi0 = _phi0(desc, p0)
        [(rows, _, _, _, _, dtau, _, _)] = desc.rotor_displacement(p, p0)
        s0 = math.sin(harmonic * phi0)
        if abs(s0) < 0.5:
            f = 2.0 * math.sin(0.5 * harmonic * dtau) / harmonic
        else:
            f = (math.cos(harmonic * phi0) -
                 math.cos(harmonic * (phi0 + dtau))) / (harmonic * s0)
        with_shift = desc.coupling_increments(p, p0)
        without = _desc(styrene, couplings=_couplings()).coupling_increments(
            p, p0)
        for t, k in _shift_terms(desc, p0):
            assert abs((with_shift - without)[t.row] - 0.5 * k * f * f) <= \
                1e-14
        assert abs(f) > 1e-3

    def test_the_mirror_image(self, styrene):
        """Mirror image A' = sigma A of a datapoint (x -> (-x, y, z), g ->
        sigma g, H -> D H D): T_A'(sigma y) = T_A(y) (1e-10 relative) and the
        gradients are mirror images; a planar datapoint's model is even,
        T_A(sigma y) = T_A(y) (k even on a bond row, junction_i5 docstring
        section 4)."""

        desc = _desc(styrene, 2)
        sigma = np.array([-1.0, 1.0, 1.0])
        x, gx, hx = _datapoint(styrene, TWISTS['outside'])
        n = x.shape[0]
        d = np.tile(sigma, n)
        xm, gxm, hxm = x * sigma, gx * d, d[:, None] * hx * d[None, :]
        y = _geometry(styrene, x)
        ym = y * sigma

        def model(xa, ga, ha, ya):
            p0, b, b2 = _plain(styrene.z_matrix, xa, with_b2=True)
            g, h = desc.internal_derivatives(p0, b, b2, ga, ha)
            p, by, _ = _plain(styrene.z_matrix, ya)
            assert _shift_terms(desc, p0)
            energy, grad, _ = desc.potential(0.0, g, h, (), p, p0, by)
            return energy, grad.reshape(-1)

        e1, g1 = model(x, gx, hx, y)
        e2, g2 = model(xm, gxm, hxm, ym)
        assert abs(e1 - e2) <= 1e-10 * max(1.0, abs(e1))
        assert np.linalg.norm(g1 * d - g2) <= 1e-10 * np.linalg.norm(g1)
        # a planar datapoint (the coordinates of this file, z set to 0)
        xp = np.array(styrene.coordinates_bohr, dtype=float)
        xp[:, 2] = 0.0
        flip = np.array([1.0, 1.0, -1.0])
        dz = np.tile(flip, n)
        gp = 0.01 * np.random.default_rng(9).standard_normal(xp.size)
        gp = 0.5 * (gp + gp * dz)                  # a planar gradient
        a = 0.05 * np.random.default_rng(10).standard_normal(
            (xp.size, xp.size))
        hp = a @ a.T
        hp = 0.5 * (hp + dz[:, None] * hp * dz[None, :])
        yp = _geometry(styrene, xp)
        e3, _ = model(xp, gp, hp, yp)
        e4, _ = model(xp, gp, hp, yp * flip)
        assert abs(e3 - e4) <= 1e-10 * max(1.0, abs(e3))

    def test_the_entries_under_the_ring_flip(self, styrene):
        """The ring flip P of styrene maps the set of rotor_shift entries
        onto itself (rotor, row, context, feature). At a datapoint whose
        rotor end is planar (the ring plane holds the rotor bond: the
        coordinates of this file with z = 0, the ring twisted by 0.6 rad),
        the strengths at the relabelled datapoint x[P] equal those of the
        entries' images at x (1e-12; even h: cos(h phi0) is the same for
        either substituent's torsion, which differ by pi there). The
        relabelling sum evaluates the datapoint's own terms at x[P], so
        nothing is mapped by hand. (Corrected expectation, see the study's
        report run_logs/P7e/builder_k_report.md: at a datapoint with a
        non-planar end the image's reference torsion is not phi0 + pi, and
        its strength follows its own torsion, as the other rotor kinds'
        forms do.)"""

        perm = np.array(RING_FLIP)
        entries = _library(_couplings(_shift())).resolve(styrene)['couplings']
        entries = [e for e in entries if e['library_kind'] == 'rotor_shift']
        key = {(tuple(sorted(e['rotor'])), tuple(sorted(e['row']))):
               (e['context'], e['features']['hd_lo_b']) for e in entries}
        inverse = np.argsort(perm)
        for (rotor, row), value in key.items():
            image = (tuple(sorted(int(inverse[a]) for a in rotor)),
                     tuple(sorted(int(inverse[a]) for a in row)))
            assert key[image] == value
        desc = _desc(styrene, 2)
        x = np.array(styrene.coordinates_bohr, dtype=float)
        x[:, 2] = 0.0
        x = _rotate(x, ROTOR, TWISTS['outside'], styrene.z_matrix['bonds'])
        p0, _, _ = _plain(styrene.z_matrix, x)
        p0p, _, _ = _plain(styrene.z_matrix, x[perm])
        by_row = {tuple(sorted(int(a) for a in t.label.split('|')[1].split(
            '-'))): k for t, k in _shift_terms(desc, p0)}
        by_row_p = {tuple(sorted(int(a) for a in t.label.split('|')[1].split(
            '-'))): k for t, k in _shift_terms(desc, p0p)}
        for row, k in by_row.items():
            image = tuple(sorted(int(inverse[a]) for a in row))
            assert abs(by_row_p[image] - k) <= 1e-12


# ------------------------------------------------------------------ G7

class TestG7:

    def test_a_law_is_recorded_not_changed(self, styrene):
        """The law cos_h_feature: every entry's worst case is the closed form
        |c1 x| per_unit(h, t) (bond limit 0.3 bohr), its constants are not
        changed; a law above its limit is warned about."""

        from veloxchem.imlibrarycouplings import shift_law_sup

        report = _library(_couplings(_shift())).resolve(styrene)
        rows = [r for r in report['g7']['entries']
                if r['kind'] == 'rotor_shift']
        assert len(rows) == 4
        for r in rows:
            entry = report['couplings'][r['index']]
            value, _ = shift_law_sup('cos_h_feature', {'c1': C1},
                                     {'x': entry['features']['hd_lo_b']}, 2,
                                     0.5)
            assert abs(r['value_after'] - value) <= 1e-15
            assert r['limit'] == 0.3 and r['ok_after']
            assert entry['constants_g7'] == entry['constants']
        big = _library(_couplings(_shift(c1=10.0))).resolve(styrene)
        assert any('law:rotor_shift' in w for w in big['g7']['warnings'])
        assert all(c['constants_g7'] == c['constants']
                   for c in big['couplings'])

    def test_a_constant_above_its_bound_is_scaled(self, styrene):
        """A constant rotor_shift k above its bound 0.3 / ((1/2) sup F_h^2)
        is scaled per key to (1 - margin) of the bound, with its sign; the
        other kinds keep their constants."""

        from veloxchem.imlibrarycouplings import rotor_factor_sup

        report = _library(_couplings(_shift(status='constant',
                                            k=-0.5))).resolve(styrene)
        f = rotor_factor_sup(2, 'rotor_qm', 'rotor_b1', 0.5)
        bound = 0.3 / (0.5 * f * f)
        changed = {c['key'] for c in report['g7']['changes']}
        assert changed == set(SHIFT_CONTEXTS)
        for c in report['couplings']:
            if c['library_kind'] == 'rotor_shift':
                assert abs(c['constants_g7']['k'] + (1 - 1e-6) * bound) <= \
                    1e-15
            else:
                assert c['constants_g7'] == c['constants']


# ------------------------------------------------------------------ a library without the kind

def golden_values(styrene):
    """The numbers of GOLDEN (key state, coupling sha256, energy and gradient)
    for _library() on styrene: computed by this function under the installed
    VeloxChem before the change, and by the test under the branch."""

    desc = LibraryRowDescription(_library(), styrene, styrene.z_matrix)
    out = {'state': desc.key[4], 'assignment_sha256': styrene.sha256,
           'values': {}}
    for name, twist in sorted(TWISTS.items()):
        x, gx, hx = _datapoint(styrene, twist)
        p0, b, b2 = _plain(styrene.z_matrix, x, with_b2=True)
        g, h = desc.internal_derivatives(p0, b, b2, gx, hx)
        p, by, _ = _plain(styrene.z_matrix, _geometry(styrene, x))
        energy, grad, _ = desc.potential(-1.5, g, h, (), p, p0, by)
        out['values'][name] = {'energy': float(energy),
                               'gradient_head': [float(v) for v in
                                                 grad.reshape(-1)[:6]],
                               'gradient_norm': float(np.linalg.norm(grad))}
    return out


class TestWithoutTheKind:

    def test_the_installed_values(self, styrene):
        """A library without rotor_shift gives the description key state,
        the assignment sha256 and the energies and gradients of the
        installed VeloxChem before the change (GOLDEN; 1e-12 relative)."""

        found = golden_values(styrene)
        assert found['state'] == GOLDEN['state']
        assert found['assignment_sha256'] == GOLDEN['assignment_sha256']
        for name, item in GOLDEN['values'].items():
            got = found['values'][name]
            assert abs(got['energy'] - item['energy']) <= \
                1e-12 * abs(item['energy'])
            assert np.allclose(got['gradient_head'], item['gradient_head'],
                               rtol=1e-12, atol=1e-15)
            assert abs(got['gradient_norm'] - item['gradient_norm']) <= \
                1e-12 * item['gradient_norm']

    def test_a_zero_strength_kind_changes_no_number(self, styrene):
        """With a rotor_shift kind whose every strength is 0 (constant
        contexts k = 0), the energies and gradients equal those without the
        kind bit for bit (zero terms are left out); only the key differs
        (another library)."""

        plain = LibraryRowDescription(_library(), styrene, styrene.z_matrix)
        zero = LibraryRowDescription(
            _library(_couplings(_shift(status='constant', k=0.0))), styrene,
            styrene.z_matrix)
        for twist in TWISTS.values():
            x, gx, hx = _datapoint(styrene, twist)
            p0, b, b2 = _plain(styrene.z_matrix, x, with_b2=True)
            p, by, _ = _plain(styrene.z_matrix, _geometry(styrene, x))
            out = []
            for desc in (plain, zero):
                g, h = desc.internal_derivatives(p0, b, b2, gx, hx)
                out.append(desc.potential(-1.5, g, h, (), p, p0, by))
            assert out[0][0] == out[1][0]
            assert np.array_equal(out[0][1], out[1][1])
        assert plain.key != zero.key
