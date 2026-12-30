"""
The coupling kind rotation_shift of an MSI class library: the rotation-shift
formula

    Delta_r = -[s(phi0 + dtau) - s(phi0) - s'(phi0) F(dtau)]
    s(phi)  = a1 side cos(phi) + a2 cos(2 phi)

on the bond and angle rows next to a rotor bond, for a datapoint at any
torsion phi0.

Tested: the formula (value, slope, curvature) for both rotor forms and at any
phi0; its sign at planar and perpendicular datapoints and that a cos(2 phi)
shift is already in the Hessian of a datapoint on the slope; the rows, roles
and sides against the torsions of the geometry; the validator; exactness of
energy, gradient and Hessian at the datapoint; K_coupling and the gradient
against finite differences; the mirror image and the ring flip; G7; an unseen
context; the warning next to the kinds it replaces; a rotor it does not fit;
and a zero shift, which changes no number.

The molecule and the helpers are those of test_im_library_rotor_shift. No QM:
gradients and Hessians are made up.
"""

import copy
import math

import numpy as np
import pytest

from veloxchem.molecule import Molecule
from veloxchem.imclassassignment import assign_classes
from veloxchem.imclasslibrary import (content_sha256, library_problems,
                                      merged_context, split_context)
from veloxchem.imlibraryrowdescription import (LibraryRowDescription,
                                               rotor_curvature,
                                               rotor_value_slope)
from veloxchem.imlibrarycouplings import (rotation_curvature, rotation_shift,
                                          rotation_shift_sup)

from test_im_library_rotor_shift import (RING_FLIP, ROTOR, _couplings, _data,
                                         _datapoint, _geometry, _library,
                                         _molecule, _plain, _rotate, _shift)

DEG = math.pi / 180.0
ANGSTROM = 1.0 / 0.529177210903
# the size of the shifts of styrene's relaxed rotation (mA and deg in bohr
# and radian); the bonds are three times as large, to test well above noise
AMPLITUDES = {
    'rotation_shift:axis:bond:ca-ce|bond:ca-ce': (0.0, -0.027 * ANGSTROM),
    'rotation_shift:bond:bond:ca-ce|bond:c2-ce': (0.0, 0.012 * ANGSTROM),
    'rotation_shift:bond:bond:ca-ce|bond:ca-ca':
        (-0.003 * ANGSTROM, 0.011 * ANGSTROM),
    'rotation_shift:bond:bond:ca-ce|bond:ce-ha': (0.0, -0.001 * ANGSTROM),
    'rotation_shift:angle:bond:ca-ce|angle:ca-ca-ce': (1.9 * DEG, 0.3 * DEG),
    'rotation_shift:angle:bond:ca-ce|angle:c2-ce-ca': (0.0, 1.8 * DEG),
    'rotation_shift:angle:bond:ca-ce|angle:ca-ce-ha': (0.0, -0.7 * DEG),
    'rotation_shift:opposite:bond:ca-ce|angle:c2-ce-ha': (0.0, -1.2 * DEG),
    'rotation_shift:opposite:bond:ca-ce|angle:ca-ca-ca': (0.0, -0.6 * DEG),
}
# datapoints: near planar and near perpendicular (inside the window of the
# rotor form), on the slope, and between (all with noise, so none is ideal)
TWISTS = {'planar': 0.12, 'between': 0.45, 'slope': 0.8,
          'perpendicular': 1.5}


def _block(amplitudes=None):
    amplitudes = AMPLITUDES if amplitudes is None else amplitudes
    return {'status': 'constant', 'unseen': 0.0, 'contexts': {
        key: {'form': 'cos_series',
              'constants': {'a1': float(a1), 'a2': float(a2)},
              'support': 3, 'fit': {}}
        for key, (a1, a2) in amplitudes.items()}}


def _with_shift(amplitudes=None, keep=('pair:ab',)):
    """Couplings with rotation_shift in place of rotor_bond and
    rotor_angle."""

    base = _couplings()
    kinds = {k: v for k, v in base['kinds'].items() if k in keep}
    kinds['rotation_shift'] = _block(amplitudes)
    return {'order': list(kinds), 'kinds': kinds}


def _desc(assignment, couplings=None):
    lib = _library(couplings if couplings is not None else _with_shift())
    return LibraryRowDescription(lib, assignment, assignment.z_matrix)


def _torsion(x, i, j, k, l):
    b0, b1, b2 = x[i] - x[j], x[k] - x[j], x[l] - x[k]
    b1 = b1 / np.linalg.norm(b1)
    v, w = b0 - (b0 @ b1) * b1, b2 - (b2 @ b1) * b1
    return math.atan2(np.cross(b1, v) @ w, v @ w)


def _model(desc, assignment, xa, ga, ha, ya, e0=0.0):
    """Energy and Cartesian gradient at ya of the model of datapoint xa."""

    p0, b, b2 = _plain(assignment.z_matrix, xa, with_b2=True)
    g, h = desc.internal_derivatives(p0, b, b2, ga, ha)
    p, by, _ = _plain(assignment.z_matrix, ya)
    energy, grad, _ = desc.potential(e0, g, h, (), p, p0, by)
    return energy, grad.reshape(-1)


@pytest.fixture(scope='module')
def styrene():
    return assign_classes(_molecule())


# ------------------------------------------------------------------ the formula

class TestFormula:

    @pytest.mark.parametrize('m, family', [(1, 'rotor_qm'), (2, 'rotor_qm'),
                                           (1, 'rotor_b1'), (2, 'rotor_b1')])
    @pytest.mark.parametrize('phi0', [0.35, 0.8, 1.2, 2.0, -0.6, -2.4])
    def test_value_slope_and_curvature(self, m, family, phi0):
        """Delta(0) = Delta'(0) = 0 at any phi0; Delta' is the derivative of
        Delta; Delta''(0) is rotation_curvature with F''(0) of the rotor
        form (central differences)."""

        a, b = 0.03, -0.02

        def delta(t):
            return rotation_shift(t, phi0, a, b,
                                  *rotor_value_slope(family, t, phi0, m))

        value, slope = delta(0.0)
        assert abs(value) <= 1e-16 and abs(slope) <= 1e-16
        eps = 1e-5
        for t in (-2.5, -0.4, 0.3, 1.9):
            numeric = (delta(t + eps)[0] - delta(t - eps)[0]) / (2 * eps)
            assert abs(numeric - delta(t)[1]) <= 1e-9
        second = (delta(eps)[1] - delta(-eps)[1]) / (2 * eps)
        k = rotation_curvature(phi0, a, b, rotor_curvature(family, phi0, m))
        assert abs(second - k) <= 1e-8

    def test_the_formula_in_words(self):
        """The corrected reading is the shift since the datapoint without
        its part linear in F: s = a cos(phi) + b cos(2 phi)."""

        a, b, phi0, t = 0.03, -0.02, 0.7, 1.1
        f, df = rotor_value_slope('rotor_qm', t, phi0, 2)

        def s(phi):
            return a * math.cos(phi) + b * math.cos(2.0 * phi)

        slope = -a * math.sin(phi0) - 2.0 * b * math.sin(2.0 * phi0)
        assert abs(rotation_shift(t, phi0, a, b, f, df)[0] +
                   (s(phi0 + t) - s(phi0) - slope * f)) <= 1e-16

    def test_the_sign_follows_the_datapoint(self):
        """A cos(2 phi) shift curves the row by +4 b at a planar and by -4 b
        at a perpendicular datapoint."""

        b = 0.01
        assert abs(rotation_curvature(0.0, 0.0, b, 0.0) - 4 * b) <= 1e-16
        assert abs(rotation_curvature(math.pi / 2, 0.0, b, 0.0) + 4 * b) <= \
            1e-16

    def test_on_the_slope_the_hessian_knows_the_shift(self):
        """With rotor_qm and m = 2 a cos(2 phi) shift is linear in F: the
        increment is zero at every dtau, for every phi0 outside the
        window."""

        for phi0 in (0.4, 0.8, 1.1, -0.7):
            for t in (-2.0, 0.5, 1.5):
                f, df = rotor_value_slope('rotor_qm', t, phi0, 2)
                value, slope = rotation_shift(t, phi0, 0.0, 0.02, f, df)
                assert abs(value) <= 1e-16 and abs(slope) <= 1e-15

    @pytest.mark.parametrize('m', [1, 2])
    @pytest.mark.parametrize('a, b', [(0.03, 0.0), (0.0, -0.02),
                                      (0.03, 0.01)])
    def test_the_worst_case_against_a_dense_scan(self, m, a, b):
        """rotation_shift_sup (1 deg grid) and a finer, shifted scan over all
        phi0 agree within 1e-3 relative."""

        t0 = 0.5
        found, _ = rotation_shift_sup(a, b, m, 'rotor_qm', 'rotor_b1', t0)
        best = 0.0
        edge = math.asin(t0)
        edges = [(s * edge + n * math.pi) / m + e
                 for n in range(-m, m + 1) for s in (1, -1)
                 for e in (-1e-9, 1e-9)]
        for phi0 in np.concatenate([np.linspace(-math.pi, math.pi, 701),
                                    edges]):
            family = ('rotor_b1' if abs(math.sin(m * phi0)) < t0 else
                      'rotor_qm')
            for t in np.linspace(-math.pi, math.pi, 301):
                best = max(best, abs(rotation_shift(
                    t, phi0, a, b, *rotor_value_slope(family, t, phi0,
                                                      m))[0]))
        assert abs(found - best) <= 1e-3 * best
        assert rotation_shift_sup(0.0, 0.0, m, 'rotor_qm', 'rotor_b1',
                                  t0)[0] == 0.0
        assert rotation_shift_sup(a, b, m, 'rotor_qm', None, None)[0] == \
            math.inf


# ------------------------------------------------------------ rows and format

class TestEntries:

    def test_the_rows_of_styrene(self, styrene):
        """Styrene's rotor has the axis, 4 bonds, 4 angles that hold it and 2
        opposite angles. Only the ring rows with one ring neighbour have a
        side (the vinyl group has one heavy substituent); the ring has two
        equal ones, so no vinyl row and not the axis. The assignment's
        canonical content does not hold the kind."""

        entries = styrene.rotation_entries()
        roles = {}
        for e in entries:
            roles.setdefault(e['role'], []).append(tuple(e['row']))
            assert e['rotor'] == list(ROTOR)
            assert e['context'] in AMPLITUDES
        assert [len(roles[r]) for r in ('axis', 'bond', 'angle',
                                        'opposite')] == [1, 4, 4, 2]
        sides = {tuple(sorted(e['row'])): e['row_features']['side']
                 for e in entries}
        assert sides[(2, 3)] == -sides[(2, 7)] != 0.0
        assert sides[(1, 2, 3)] == sides[(2, 3)]
        assert sides[(1, 2, 7)] == sides[(2, 7)]
        assert sum(s != 0.0 for s in sides.values()) == 4
        assert 'rotation_shift' not in str(styrene.to_dict()['couplings'])
        assert styrene.rotation_skipped() == []

    def test_the_side_is_the_sign_of_the_rows_own_torsion(self, styrene):
        """side cos(phi_ref) = cos(own torsion) for the ring rows, with the
        torsions of the geometry (planar ends, the ring twisted): own torsion
        = ring neighbour, ring atom, CH, CH2."""

        x = np.array(styrene.coordinates_bohr, dtype=float)
        x[:, 2] = 0.0
        x = _rotate(x, ROTOR, 0.7, styrene.z_matrix['bonds'])
        ref = styrene.rows[styrene.rotors[0].reference_row].atoms
        phi = _torsion(x, *ref)
        n = 0
        for e in styrene.rotation_entries():
            side = e['row_features']['side']
            ring = [a for a in e['row'] if a in (3, 7)]
            if side == 0.0:
                continue
            assert len(ring) == 1
            own = _torsion(x, ring[0], 2, 1, 0)
            assert abs(side * math.cos(phi) - math.cos(own)) <= 1e-12
            n += 1
        assert n == 4

    def test_the_contexts(self):
        """Contexts split into role and classes; the merged image is taken
        over both classes together."""

        head, classes, directed = split_context(
            'rotation_shift:angle:bond:ca-cf|angle:ca-ca-cf')
        assert head == 'rotation_shift:angle' and directed
        assert classes == ['bond:ca-cf', 'angle:ca-ca-cf']
        assert merged_context(
            'rotation_shift:angle:bond:ca-cf|angle:ca-ca-cf') == \
            'rotation_shift:angle:bond:ca-ce|angle:ca-ca-ce'

    def test_resolved_entries_and_an_unseen_context(self, styrene):
        """Each entry gets the constants of its context and its side; a
        context that the library does not hold gets a1 = a2 = 0 and the
        warning of the other kinds."""

        part = dict(list(AMPLITUDES.items())[1:])
        report = _library(_with_shift(part)).resolve(styrene)
        found = [c for c in report['couplings']
                 if c['library_kind'] == 'rotation_shift']
        assert len(found) == 11
        for c in found:
            assert c['form'] == 'cos_series'
            assert c['features'] == {'side': c['row_features']['side']}
            a1, a2 = part.get(c['context'], (0.0, 0.0))
            assert c['constants_g7'] == {'a1': a1, 'a2': a2}
            assert c['source'] == ('unseen' if c['role'] == 'axis' else
                                   'specific')
        assert any('strength 0' in w for w in report['warnings'])

    def test_validator(self):
        """A good block passes; broken ones are named."""

        assert library_problems(_data(_with_shift())) == []

        def problems(change):
            data = _data(_with_shift())
            change(data['couplings']['kinds']['rotation_shift'])
            data['content_sha256'] = content_sha256(data)
            return library_problems(data)

        first = next(iter(AMPLITUDES))
        item = _block()['contexts'][first]
        assert any('do not match' in p for p in problems(
            lambda b: b['contexts'][first].update(constants={'a1': 0.1})))
        assert any('is not a form of' in p for p in problems(
            lambda b: b['contexts'][first].update(form='constant',
                                                  constants={'k': 0.1})))
        assert any('not a rotation_shift context' in p for p in problems(
            lambda b: b['contexts'].update(
                {'rotation_shift:ring:bond:ca-ce|bond:ca-ca': item})))
        assert any('does not belong to the kind' in p for p in problems(
            lambda b: b['contexts'].update(
                {'rotor_shift:bond:ca-ce|bond:ca-ca': item})))
        assert any("status 'constant'" in p for p in problems(
            lambda b: b.update(status='law', law={})))
        other = _data(_couplings())
        kind = other['couplings']['kinds']['rotor_bond']
        kind['contexts']['rotor_bond:bond:ca-ce'].update(
            form='cos_series', constants={'a1': 0.0, 'a2': 0.1})
        other['content_sha256'] = content_sha256(other)
        assert any('is not a form of rotor_bond' in p
                   for p in library_problems(other))

    def test_the_kinds_it_replaces(self, styrene):
        """Next to rotor_bond, rotor_angle or rotor_shift a warning says that
        a shift may count twice; with those kinds off there is none."""

        both = _couplings(_shift())
        both['kinds']['rotation_shift'] = _block()
        both['order'].append('rotation_shift')
        lib = _library(both)

        def warned(**options):
            return any('counted twice' in w for w in
                       lib.resolve(styrene, **options)['warnings'])

        assert warned()
        assert not warned(couplings_off=['rotor_bond', 'rotor_angle',
                                         'rotor_shift'])
        assert not warned(couplings_off=['rotation_shift'])
        assert not any('counted twice' in w for w in _library(
            _with_shift()).resolve(styrene)['warnings'])

    def test_a_methyl_rotor_gets_no_entry(self):
        """Propene: an end with three substituents does not have the symmetry
        of s, so the rotor gets no entry and the library says so."""

        propene = Molecule.read_xyz_string("""9

C  -1.2813  0.1787  0.0000
C  -0.1343 -0.4977  0.0000
C   1.2278  0.1303  0.0000
H  -2.2392 -0.3322  0.0000
H  -1.3046  1.2664  0.0000
H  -0.1628 -1.5876  0.0000
H   1.1467  1.2224  0.0000
H   1.8078 -0.1756  0.8790
H   1.8078 -0.1756 -0.8790
""")
        assignment = assign_classes(propene)
        assert len(assignment.rotors) == 1
        assert assignment.rotation_entries() == []
        report = _library(_with_shift()).resolve(assignment)
        assert any(w.startswith('rotation_shift: the rotors')
                   for w in report['warnings'])


# ------------------------------------------------------------------ the model

@pytest.mark.parametrize('where', list(TWISTS))
class TestModel:

    def test_exact_at_the_datapoint(self, styrene, where):
        """At the datapoint the increments and their slopes vanish, and the
        model has the energy, the gradient and the Hessian it was given
        (projected on the space of the rows; the Hessian by central
        differences of the gradient)."""

        desc = _desc(styrene)
        x, gx, hx = _datapoint(styrene, TWISTS[where])
        p0, b, b2 = _plain(styrene.z_matrix, x, with_b2=True)
        phi0 = float(p0[desc.rotors[0].reference_row])
        assert desc.rotors[0].uses_fallback(phi0) == (
            where in ('planar', 'perpendicular'))
        assert np.abs(desc.coupling_increments(p0, p0)).max() <= 1e-15
        assert np.abs(desc.increment_jacobian(p0, p0)).max() <= 1e-15
        projector = desc.inverse(p0, b)[0] @ b
        energy, grad = _model(desc, styrene, x, gx, hx, x, -1.5)
        assert abs(energy + 1.5) <= 1e-15
        assert np.linalg.norm(grad - projector.T @ gx) <= \
            1e-11 * np.linalg.norm(gx)
        g, h = desc.internal_derivatives(p0, b, b2, gx, hx)
        flat, numeric = x.reshape(-1), np.zeros((x.size, x.size))
        for i in range(x.size):
            step = np.zeros(x.size)
            step[i] = 1e-4
            rows = []
            for sign in (1.0, -1.0):
                p, by, _ = _plain(styrene.z_matrix,
                                  (flat + sign * step).reshape(-1, 3))
                rows.append(desc.potential(0.0, g, h, (), p, p0, by)[1])
            numeric[i] = (rows[0] - rows[1]).reshape(-1) / 2e-4
        inner = projector.T @ (numeric - hx) @ projector
        assert np.abs(inner).max() <= 1e-6 * np.abs(hx).max()

    def test_k_coupling_by_finite_differences(self, styrene, where):
        """K_coupling equals the second derivatives of sum_r g_r Delta_r, and
        the rotation_shift part is sum_r g_r Delta_r''(0) beta beta^T."""

        desc = _desc(styrene, _with_shift(keep=()))
        x, gx, hx = _datapoint(styrene, TWISTS[where])
        p0, b, b2 = _plain(styrene.z_matrix, x, with_b2=True)
        g, _ = desc.internal_derivatives(p0, b, b2, gx, hx)
        analytic = desc.coupling_curvature(p0, b, g)
        rng = np.random.default_rng(1)
        flat, eps = x.reshape(-1), 1e-4

        def s(v):
            return g @ desc.coupling_increments(
                _plain(styrene.z_matrix, v.reshape(-1, 3))[0], p0)

        for _ in range(12):
            v = rng.standard_normal(x.size)
            v /= np.linalg.norm(v)
            numeric = (s(flat + eps * v) + s(flat - eps * v)) / eps**2
            assert abs(numeric - v @ analytic @ v) <= 1e-6 * max(
                1.0, np.abs(analytic).max())
        beta = b[desc.rotors[0].rows].mean(axis=0)
        phi0 = float(p0[desc.rotors[0].reference_row])
        ddf0 = desc.rotor_curvature(p0)[0]
        total = sum(g[t.row] * rotation_curvature(phi0, t.a, t.b, ddf0)
                    for t in desc.couplings.terms)
        assert np.abs(analytic - total * np.outer(beta, beta)).max() <= \
            1e-13
        assert len(desc.couplings.terms) == 11

    def test_the_gradient_by_finite_differences(self, styrene, where):
        """The Cartesian gradient far from the datapoint equals central
        differences of the energy (1e-7 relative), and the shift changes the
        energy there."""

        desc = _desc(styrene)
        x, gx, hx = _datapoint(styrene, TWISTS[where])
        p0, b, b2 = _plain(styrene.z_matrix, x, with_b2=True)
        g, h = desc.internal_derivatives(p0, b, b2, gx, hx)
        y = _geometry(styrene, x)

        def energy(v):
            p, by, _ = _plain(styrene.z_matrix, v.reshape(-1, 3))
            return desc.potential(0.0, g, h, (), p, p0, by)

        flat = y.reshape(-1)
        grad = energy(flat)[1].reshape(-1)
        numeric = np.zeros(flat.size)
        for i in range(flat.size):
            step = np.zeros(flat.size)
            step[i] = 1e-5
            numeric[i] = (energy(flat + step)[0] -
                          energy(flat - step)[0]) / 2e-5
        assert np.linalg.norm(grad - numeric) <= 1e-7 * np.linalg.norm(numeric)
        plain = _desc(styrene, _with_shift({}))
        assert abs(_model(plain, styrene, x, gx, hx, y)[0] -
                   energy(flat)[0]) > 1e-6

    def test_the_increments_are_the_formula(self, styrene, where):
        """Every row's increment is the formula with the rotation of the
        group, at a datapoint without an ideal torsion."""

        desc = _desc(styrene, _with_shift(keep=()))
        x, _, _ = _datapoint(styrene, TWISTS[where])
        p0 = _plain(styrene.z_matrix, x)[0]
        p = _plain(styrene.z_matrix, _geometry(styrene, x))[0]
        phi0 = float(p0[desc.rotors[0].reference_row])
        [(_, _, _, _, _, dtau, f, _)] = desc.rotor_displacement(p, p0)
        expect = np.zeros(len(p0))
        for e in styrene.rotation_entries():
            a1, a2 = AMPLITUDES[e['context']]
            a1 *= e['row_features']['side']
            row = [r.index for r in styrene.rows
                   if list(r.atoms) == e['row']][0]
            expect[row] = -(
                a1 * math.cos(phi0 + dtau) + a2 * math.cos(2 * (phi0 + dtau))
                - a1 * math.cos(phi0) - a2 * math.cos(2 * phi0) +
                (a1 * math.sin(phi0) + 2 * a2 * math.sin(2 * phi0)) * f)
        found = desc.coupling_increments(p, p0)
        assert np.abs(found - expect).max() <= 1e-14
        # outside the window the cos(2 phi) parts are linear in F and drop
        # out; the four ring rows with a cos(phi) part remain
        assert np.count_nonzero(np.abs(expect) > 1e-10) == (
            11 if desc.rotors[0].uses_fallback(phi0) else 4)

    def test_the_mirror_image(self, styrene, where):
        """The model of the mirror image of a datapoint is the mirror image
        of its model."""

        desc = _desc(styrene)
        sigma = np.array([-1.0, 1.0, 1.0])
        x, gx, hx = _datapoint(styrene, TWISTS[where])
        d = np.tile(sigma, x.shape[0])
        y = _geometry(styrene, x)
        e1, g1 = _model(desc, styrene, x, gx, hx, y)
        e2, g2 = _model(desc, styrene, x * sigma, gx * d,
                        d[:, None] * hx * d[None, :], y * sigma)
        assert abs(e1 - e2) <= 1e-10 * max(1.0, abs(e1))
        assert np.linalg.norm(g1 * d - g2) <= 1e-10 * np.linalg.norm(g1)

    def test_the_ring_flip(self, styrene, where):
        """Styrene's ring flip renames the atoms of one structure and turns
        phi by pi. With the new names every row gets the increment that its
        image had, cos(phi) part included (datapoint with planar ends, where
        the torsion turns by exactly pi); with the side of one ring row
        reversed it does not. (The increments are compared, not the energies:
        the improper rows of the z-matrix are ordered triples, which the flip
        changes with or without this kind.)"""

        perm = np.array(RING_FLIP)
        inverse = np.argsort(perm)
        desc = _desc(styrene)
        x = np.array(styrene.coordinates_bohr, dtype=float)
        x[:, 2] = 0.0
        x = _rotate(x, ROTOR, TWISTS[where], styrene.z_matrix['bonds'])
        y = _geometry(styrene, x)
        p0, p = (_plain(styrene.z_matrix, v)[0] for v in (x, y))
        q0, q = (_plain(styrene.z_matrix, v[perm])[0] for v in (x, y))
        index = {}
        for r in styrene.rows:
            if r.kind in ('bond', 'angle'):
                index[tuple(r.atoms)] = index[tuple(r.atoms)[::-1]] = r.index
        rows = [e['row'] for e in styrene.rotation_entries()]
        here = [index[tuple(r)] for r in rows]
        image = [index[tuple(int(inverse[a]) for a in r)] for r in rows]

        def difference(d):
            one = d.coupling_increments(p, p0)[here]
            two = d.coupling_increments(q, q0)[image]
            return np.abs(one - two).max()

        assert difference(desc) <= 1e-14
        wrong = copy.deepcopy(desc)
        for t in wrong.couplings.terms:
            if t.kind == 'rotation_shift' and t.a < 0.0:
                t.a = -t.a
        assert difference(wrong) > 1e-4

    def test_a_zero_shift_changes_no_number(self, styrene, where):
        """Zero amplitudes give bit for bit the numbers without the kind."""

        base = _couplings()
        zero = _couplings()
        zero['kinds']['rotation_shift'] = _block(
            {k: (0.0, 0.0) for k in AMPLITUDES})
        zero['order'].append('rotation_shift')
        x, gx, hx = _datapoint(styrene, TWISTS[where])
        y = _geometry(styrene, x)
        one = _model(_desc(styrene, base), styrene, x, gx, hx, y)
        two = _model(_desc(styrene, zero), styrene, x, gx, hx, y)
        assert one[0] == two[0] and np.array_equal(one[1], two[1])


# ------------------------------------------------------------------ G7

class TestG7:

    def test_recorded_and_not_changed(self, styrene):
        """G7 records the worst case of every entry against 0.3 bohr or 20
        deg; the shifts of styrene pass, a shift that is far too large is
        warned about and kept."""

        report = _library(_with_shift()).resolve(styrene)
        rows = [r for r in report['g7']['entries']
                if r['kind'] == 'rotation_shift']
        assert len(rows) == 11
        for r in rows:
            c = report['couplings'][r['index']]
            value, _ = rotation_shift_sup(
                c['constants']['a1'] * c['features']['side'],
                c['constants']['a2'], 2, 'rotor_qm', 'rotor_b1', 0.5)
            assert r['value_after'] == value and r['ok_after']
            assert r['limit'] == (0.3 if len(c['row']) == 2 else 20.0 * DEG)
            assert c['constants_g7'] == c['constants']
        key = 'rotation_shift:axis:bond:ca-ce|bond:ca-ce'
        big = _library(_with_shift({key: (0.0, 1.0)})).resolve(styrene)
        assert any(key in w and 'not changed' in w
                   for w in big['g7']['warnings'])
        assert all(c['constants_g7'] == c['constants']
                   for c in big['couplings'])
