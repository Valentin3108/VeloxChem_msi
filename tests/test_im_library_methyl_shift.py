"""
The coupling kind methyl_shift of an MSI class library and the setting
description_methyl_law: the shift

    Delta_r = -[s(phi0 + dtau) - s(phi0) - s'(phi0) F(dtau)]
    s(phi)  = sum over the torsions phi_t of the row of
              c1 cos(phi_t) + c2 cos(2 phi_t) + c3 cos(3 phi_t)

on the bond and angle rows at a rotating CH3 group, one set (c1, c2, c3) per
role of the row and angle class C-X-Y, together with the symmetric copies of
the CH3 groups (permutation_symmetry 'methyl').

Tested: the formula for both rotor forms and its worst case; the rows, roles
and offsets against the torsions of the geometry; ethane, whose rotor has a
CH3 group at both ends; the rule that a group needs all its classes; crowded
groups; the validator; exactness of energy, gradient and Hessian at the
datapoint; the gradient against finite differences; the mirror image and the
turn by 120 degrees; a zero shift; the setting on a driver, a settings dict,
a generator, the dynamics and the symmetric database; the database record.

No QM: gradients and Hessians are made up.
"""

import json
import math

import numpy as np
import pytest

from veloxchem.errorhandler import VeloxChemError
from veloxchem.imclassassignment import METHYL_ROLES, assign_classes
from veloxchem.imclasslibrary import (LibraryError, content_sha256,
                                      library_problems, merged_context,
                                      split_context)
from veloxchem.imlibrarycouplings import (torsion_curvature, torsion_series,
                                          torsion_series_sup, torsion_shift)
from veloxchem.imlibraryrowdescription import (LibraryRowDescription,
                                               rotor_curvature,
                                               rotor_value_slope)
from veloxchem.interpolationdatapoint import InterpolationDatapoint
from veloxchem.interpolationdriver import InterpolationDriver
from veloxchem.molecule import Molecule
import veloxchem.imlibraryworkflow as workflow
import veloxchem.imlibrarywiring as wiring
import veloxchem.impermutations as impermutations
import veloxchem.imseedsymmetry as imseedsymmetry

from test_im_library_rotor_shift import _data, _library, _plain, _rotate
from test_im_library_twist_energy import _Lines
from test_im_library_workflow import (SETTINGS, _datapoint, _driver,
                                      _generator, _inv_sqrt, _write_database)

DEG = math.pi / 180.0
ACETONE = """10

C -0.052682  1.824112  1.092661
C -0.264925  0.493098  1.775625
O -1.324171  0.175958  2.252152
C  0.948514 -0.400068  1.812117
H  0.961629  1.938103  0.724276
H -0.279775  2.623537  1.795469
H -0.755426  1.914857  0.266522
H  1.757227  0.107834  2.333831
H  1.278719 -0.605100  0.795704
H  0.718331 -1.334430  2.316810
"""
ETHANE = """8

C  0.0000  0.0000  0.7650
C  0.0000  0.0000 -0.7650
H  1.0170  0.0000  1.1580
H -0.5085  0.8808  1.1580
H -0.5085 -0.8808  1.1580
H -1.0170  0.0000 -1.1580
H  0.5085 -0.8808 -1.1580
H  0.5085  0.8808 -1.1580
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
CIS_2_BUTENE = """12

C  1.434740 -0.375215 -0.671969
C  0.659257  0.770003 -0.107184
C -0.566094  0.750539  0.394008
C -1.483559 -0.421570  0.521669
H  2.361157 -0.505470 -0.112379
H  0.878494 -1.306764 -0.641824
H  1.703429 -0.164337 -1.707195
H  1.193169  1.712515 -0.125773
H -0.985438  1.677910  0.765318
H -1.748467 -0.570749  1.568534
H -1.040492 -1.337245  0.143077
H -2.406196 -0.229615 -0.026281
"""
XYZ = {'acetone': ACETONE, 'ethane': ETHANE, 'propene': PROPENE,
       'cis-2-butene': CIS_2_BUTENE}
CLASSES = {'acetone': ('angle:c3-c-o', 'angle:c3-c-c3'),
           'ethane': ('angle:c3-c3-hc',),
           'propene': ('angle:c2-c2-c3', 'angle:c3-c2-ha'),
           'cis-2-butene': ('angle:c2-c2-c3', 'angle:c3-c2-ha')}
# rows that see all three hydrogens: only k = 3 is left of their sum
ALL_HYDROGENS = ('CX', 'XY', 'CXY', 'YXY')


def _contexts(classes, scale=1.0):
    """Made-up numbers of the size of the fitted ones, another set per
    context."""

    out = {}
    for i, role in enumerate(METHYL_ROLES):
        unit = 0.004 if len(role) == 2 else 1.2 * DEG
        for j, key in enumerate(classes):
            c = [unit * scale * x for x in (
                0.5 - 0.1 * i, -0.8 + 0.3 * j, 0.15 + 0.05 * i)]
            if role in ALL_HYDROGENS:
                c[:2] = [0.0, 0.0]
            out[f'methyl_shift:{role}:{key}'] = {
                'form': 'cos_series_3',
                'constants': dict(zip(('c1', 'c2', 'c3'), c)),
                'support': 3, 'fit': {}}
    return out


def _couplings(classes, scale=1.0, drop=()):
    contexts = {k: v for k, v in _contexts(classes, scale).items()
                if k not in drop}
    return {'order': ['methyl_shift'], 'kinds': {'methyl_shift': {
        'status': 'constant', 'unseen': 0.0, 'contexts': contexts}}}


NO_COUPLINGS = {'order': [], 'kinds': {}}


def _molecule(name):
    molecule = Molecule.read_xyz_string(XYZ[name])
    molecule.set_charge(0)
    molecule.set_multiplicity(1)
    return molecule


@pytest.fixture(scope='module')
def made():
    out = {}
    for name in XYZ:
        molecule = _molecule(name)
        out[name] = (molecule, assign_classes(molecule))
    return out


def _desc(assignment, name, couplings=None, **options):
    lib = _library(couplings or _couplings(CLASSES[name]))
    return LibraryRowDescription(lib, assignment, assignment.z_matrix,
                                 **options)


def _turned(assignment, x, angle, group=0):
    item = assignment.methyl_groups()[group]
    return _rotate(np.array(x, dtype=float),
                   (item['neighbour'], item['carbon']), angle,
                   assignment.z_matrix['bonds'])


def _ideal(assignment, x):
    """The hydrogens of every CH3 group exactly 120 degrees apart."""

    out = np.array(x, dtype=float)
    for g in assignment.methyl_groups():
        axis, first = (g['neighbour'], g['carbon']), g['hydrogens'][0]
        turned = [_rotate(out, axis, sign * 120 * DEG,
                          assignment.z_matrix['bonds'])[first]
                  for sign in (1.0, -1.0)]
        for h in g['hydrogens'][1:]:
            out[h] = min(turned, key=lambda v: np.linalg.norm(v - out[h]))
    return out


def _made_up(assignment, turn=0.0, noise=0.02, seed=3):
    rng = np.random.default_rng(seed)
    x = _turned(assignment, assignment.coordinates_bohr, turn)
    x = x + noise * rng.standard_normal(x.shape)
    a = 0.05 * rng.standard_normal((x.size, x.size))
    return x, 0.01 * rng.standard_normal(x.size), a @ a.T


def _model(desc, assignment, x, gx, hx, y, e0=0.0):
    p0, b, b2 = _plain(assignment.z_matrix, x, with_b2=True)
    g, h = desc.internal_derivatives(p0, b, b2, gx, hx)
    p, by, _ = _plain(assignment.z_matrix, y)
    energy, grad, _ = desc.potential(e0, g, h, (), p, p0, by)
    return energy, grad.reshape(-1)


# ------------------------------------------------------------------ the formula

class TestFormula:

    A = np.array([0.03, -0.02, 0.01])
    B = np.array([-0.01, 0.025, 0.004])

    @pytest.mark.parametrize('m', [3, 6])
    @pytest.mark.parametrize('family', ['rotor_qm', 'rotor_b1'])
    @pytest.mark.parametrize('phi0', [0.3, 1.3, -0.7, -2.8])
    def test_value_slope_and_curvature(self, m, family, phi0):

        def delta(t):
            return torsion_shift(t, phi0, self.A, self.B,
                                 *rotor_value_slope(family, t, phi0, m))

        assert max(abs(v) for v in delta(0.0)) <= 1e-16
        eps = 1e-5
        for t in (-2.5, -0.4, 0.3, 1.9):
            numeric = (delta(t + eps)[0] - delta(t - eps)[0]) / (2 * eps)
            assert abs(numeric - delta(t)[1]) <= 1e-9
        second = (delta(eps)[1] - delta(-eps)[1]) / (2 * eps)
        k = torsion_curvature(phi0, self.A, self.B,
                              rotor_curvature(family, phi0, m))
        assert abs(second - k) <= 1e-7

    def test_one_value_per_row(self):
        rows = torsion_series(0.7, np.array([self.A, self.B]),
                              np.array([self.B, self.A]))
        one = torsion_series(0.7, self.A, self.B)
        two = torsion_series(0.7, self.B, self.A)
        for values, a, b in zip(rows, one, two):
            assert np.allclose(values, [a, b], rtol=0, atol=1e-16)

    @pytest.mark.parametrize('m', [3, 6])
    def test_the_worst_case_against_a_dense_scan(self, m):
        found, where = torsion_series_sup(self.A, self.B, m, 'rotor_qm',
                                          'rotor_b1', 0.5)
        # random pairs, and the angles where the form of the rotor changes
        # (the slope factor is largest there)
        rng = np.random.default_rng(2)
        pairs = list(rng.uniform(-math.pi, math.pi, (6000, 2)))
        edge = math.asin(0.5)
        pairs += [((i * math.pi + sign * (edge + shift)) / m, t)
                  for i in range(2 * m) for sign in (1.0, -1.0)
                  for shift in (1e-9, -1e-9)
                  for t in np.radians(np.arange(-180, 180, 2))]
        worst = 0.0
        for phi0, t in pairs:
            form = ('rotor_b1' if abs(math.sin(m * phi0)) < 0.5 else
                    'rotor_qm')
            worst = max(worst, abs(torsion_shift(
                t, phi0, self.A, self.B,
                *rotor_value_slope(form, t, phi0, m))[0]))
        assert worst <= found * (1.0 + 1e-3)
        assert worst >= 0.99 * found
        assert -math.pi <= where <= math.pi
        # the sine terms are not even in phi0: the full turn is needed
        assert torsion_series_sup(self.A, 0 * self.B, m, 'rotor_qm',
                                  'rotor_b1', 0.5)[0] != found
        assert torsion_series_sup(0 * self.A, 0 * self.B, m, 'rotor_qm',
                                  'rotor_b1', 0.5) == (0.0, None)
        assert torsion_series_sup(self.A, self.B, m, 'rotor_qm', None,
                                  None)[0] == math.inf

    def test_a_threefold_row_far_from_the_extrema(self):
        """A row with cos(3 phi) in phase with the rotor alone (every row of
        ethane): the rotor's own coordinate cos(3 phi) holds its shift
        already, nothing is left. Near the extrema, where the rotor is
        followed by the angle, it is not."""

        a = np.array([0.0, 0.0, 0.02])
        for t in (-2.0, 0.4, 1.0):
            away, near = (torsion_shift(
                t, phi0, a, 0 * a, *rotor_value_slope(form, t, phi0, 3))
                for form, phi0 in (('rotor_qm', 0.35), ('rotor_b1', 0.02)))
            assert max(abs(v) for v in away) <= 1e-15
            assert abs(near[0]) > 1e-3


# ------------------------------------------------------------------ the entries

class TestEntries:

    def test_the_rows_of_acetone(self, made):
        assignment = made['acetone'][1]
        entries = [e for e in assignment.methyl_entries() if e['carbon'] == 0]
        rows = {}
        for e in entries:
            assert e['rotor'] == [0, 1]
            rows.setdefault(e['role'], set()).add(tuple(sorted(e['row'])))
        assert rows == {
            'CH': {(0, 4), (0, 5), (0, 6)},
            'XCH': {(0, 1, 4), (0, 1, 5), (0, 1, 6)},
            'HCH': {(0, 4, 5), (0, 4, 6), (0, 5, 6)},
            'CX': {(0, 1)}, 'XY': {(1, 2), (1, 3)},
            'CXY': {(0, 1, 2), (0, 1, 3)}, 'YXY': {(1, 2, 3)}}
        # one entry per angle class C-X-Y that the row's torsions have
        assert len(entries) == 2 * (3 + 3 + 3 + 1 + 1) + 2 + 2
        assert {e['context'].split(':', 2)[2] for e in entries} == set(
            CLASSES['acetone'])

    @pytest.mark.parametrize('name', list(XYZ))
    @pytest.mark.parametrize('turn', [0.0, 0.4, 2.0])
    def test_the_features_are_the_sum_over_the_torsions(self, made, name,
                                                        turn):
        """sum_t c_k cos(k phi_t) with phi_t = the reference torsion plus an
        ideal offset, for any angle of the group: phi_t from the geometry,
        its offset rounded to 60 degrees."""

        assignment = made[name][1]
        x = assignment.coordinates_bohr
        for g in assignment.methyl_groups():
            reference = assignment.rows[g['rotor'].reference_row].atoms
            for e in assignment.methyl_entries():
                if e['carbon'] != g['carbon']:
                    continue
                own = set(e['row'])
                hs = own & set(g['hydrogens']) or g['hydrogens']
                ys = [y for y in (own & set(g['others']) or g['others'])
                      if e['context'].endswith(assignment._methyl_type(
                          g['carbon'], g['neighbour'], y))]
                phi = assignment._torsion(*reference) + turn
                f = e['row_features']
                for k in (1, 2, 3):
                    expect = sum(math.cos(k * (phi + math.radians(
                        60 * round(math.degrees(
                            assignment._torsion(h, g['carbon'],
                                                g['neighbour'], y) -
                            assignment._torsion(*reference)) / 60))))
                        for h in hs for y in ys)
                    found = (f[f'cos{k}'] * math.cos(k * phi) -
                             f[f'sin{k}'] * math.sin(k * phi))
                    assert abs(found - expect) <= 1e-11
                    if e['role'] in ALL_HYDROGENS and k < 3:
                        assert f[f'cos{k}'] == f[f'sin{k}'] == 0.0
        assert x is assignment.coordinates_bohr

    def test_two_groups_on_one_bond(self, made):
        """Ethane: every row gets the shift of its own hydrogens' group and
        the bond C-C only one."""

        entries = made['ethane'][1].methyl_entries()
        rows = [tuple(sorted(e['row'])) for e in entries]
        assert len(rows) == len(set(rows)) == 6 + 6 + 6 + 1
        assert {e['role'] for e in entries} == {'CH', 'XCH', 'HCH', 'CX'}

    def test_a_group_needs_all_its_classes(self, made):
        """One class (or one context) missing: no row of the group gets a
        shift, and the reader is told."""

        assignment = made['acetone'][1]
        full = _library(_couplings(CLASSES['acetone'])).resolve(assignment)
        assert [g['applied'] for g in full['methyl_groups']] == [True, True]
        assert not any('methyl_shift' in w for w in full['warnings'])
        assert not any('rotation_shift' in w for w in full['warnings'])
        for couplings in (
                _couplings(CLASSES['acetone'][:1]),
                _couplings(CLASSES['acetone'],
                           drop=('methyl_shift:YXY:angle:c3-c-o',))):
            library = _library(couplings)
            report = library.resolve(assignment)
            assert all(c['source'] == 'unseen' and
                       set(c['constants_g7'].values()) == {0.0}
                       for c in report['couplings'])
            assert [g['applied'] for g in report['methyl_groups']] == [
                False, False]
            said = [w for w in report['warnings'] if 'gets no shift' in w]
            assert len(said) == 2 and 'atom 1 ' in said[0]
            assert 'c3-c-' in said[0]
            desc = LibraryRowDescription(library, assignment,
                                         assignment.z_matrix)
            assert not desc.couplings.active(_plain(
                assignment.z_matrix, assignment.coordinates_bohr)[0])

    def test_crowded_groups(self, made):
        """CH3 against CH3 on the same side of a double bond."""

        groups = made['cis-2-butene'][1].methyl_groups()
        assert [(g['carbon'], g['crowded_by']) for g in groups] == [
            (0, [3]), (3, [0])]
        report = _library(_couplings(CLASSES['propene'])).resolve(
            made['cis-2-butene'][1])
        assert sum('crowded by the atoms' in w
                   for w in report['warnings']) == 2
        assert all(g['applied'] for g in report['methyl_groups'])
        for name in ('acetone', 'ethane', 'propene'):
            assert all(g['crowded_by'] == []
                       for g in made[name][1].methyl_groups())

    def test_a_distorted_typing_geometry_and_another_periodicity(self, made):
        molecule, assignment = made['propene']
        x = np.array(assignment.coordinates_bohr)
        carbon = assignment.methyl_groups()[0]['carbon']
        # one hydrogen turned onto its neighbour's place
        x[7] = _rotate(x, (1, carbon), 85 * DEG,
                       assignment.z_matrix['bonds'])[7]
        bad = Molecule(molecule.get_labels(), x, 'bohr')
        [group] = assign_classes(bad, z_matrix=assignment.z_matrix
                                 ).methyl_groups()
        assert 'distorted' in group['problem'] and group['steps'] is None
        other = assign_classes(molecule, {(1, 2): 1})
        [group] = other.methyl_groups()
        assert 'periodicity 1' in group['problem']
        assert other.methyl_entries() == []
        report = _library(_couplings(CLASSES['propene'])).resolve(other)
        assert any('periodicity 1' in w for w in report['warnings'])

    def test_the_assignment_does_not_change(self, made):
        text = json.dumps(made['acetone'][1].to_dict())
        assert 'methyl' not in text


# ------------------------------------------------------------------ the format

class TestTheFormat:

    def test_validator(self):
        good = _data(_couplings(CLASSES['acetone']))
        assert library_problems(good) == []

        def problems(change):
            data = json.loads(json.dumps(good))
            change(data['couplings']['kinds']['methyl_shift'])
            data['content_sha256'] = content_sha256(data)
            return ' '.join(library_problems(data))

        key = 'methyl_shift:CH:angle:c3-c-o'

        def rename(new):
            def change(kind):
                kind['contexts'][new] = kind['contexts'].pop(key)
            return change

        assert 'methyl_shift context' in problems(
            rename('methyl_shift:axis:angle:c3-c-o'))
        assert 'methyl_shift context' in problems(
            rename('methyl_shift:CH:bond:c3-c'))
        assert 'canonical order' in problems(
            rename('methyl_shift:CH:angle:o-c-c3'))
        assert 'constants' in problems(
            lambda kind: kind['contexts'][key]['constants'].pop('c2'))
        assert 'not a form of methyl_shift' in problems(
            lambda kind: kind['contexts'][key].update(
                form='cos_series', constants={'a1': 0.0, 'a2': 0.0}))
        assert "status 'constant'" in problems(
            lambda kind: kind.update(status='law', law={}))

    def test_contexts(self):
        context = 'methyl_shift:XCH:angle:c3-cf-ha'
        assert split_context(context) == (
            'methyl_shift:XCH', ['angle:c3-cf-ha'], True)
        assert merged_context(context) == 'methyl_shift:XCH:angle:c3-ce-ha'
        with pytest.raises(LibraryError):
            split_context('methyl_shift:XCH:angle:c3-cf-ha|bond:c3-cf')


# ------------------------------------------------------------------ the model

# see TestFormula.test_a_threefold_row_far_from_the_extrema
NOTHING_LEFT = [('ethane', 0.35)]


@pytest.mark.parametrize('name', ['acetone', 'ethane', 'propene'])
@pytest.mark.parametrize('turn', [0.0, 0.35])
class TestModel:

    def test_exact_at_the_datapoint(self, made, name, turn):
        """Energy, gradient and Hessian (differences of the gradient) of the
        datapoint, projected on the space of the rows."""

        assignment = made[name][1]
        desc = _desc(assignment, name)
        x, gx, hx = _made_up(assignment, turn)
        p0, b, b2 = _plain(assignment.z_matrix, x, with_b2=True)
        assert desc.couplings.active(p0)
        assert np.abs(desc.coupling_increments(p0, p0)).max() <= 1e-15
        assert np.abs(desc.increment_jacobian(p0, p0)).max() <= 1e-15
        projector = desc.inverse(p0, b)[0] @ b
        energy, grad = _model(desc, assignment, x, gx, hx, x, -1.5)
        assert abs(energy + 1.5) <= 1e-15
        assert np.linalg.norm(grad - projector.T @ gx) <= \
            1e-10 * np.linalg.norm(gx)
        g, h = desc.internal_derivatives(p0, b, b2, gx, hx)
        flat, numeric = x.reshape(-1), np.zeros((x.size, x.size))
        for i in range(x.size):
            step = np.zeros(x.size)
            step[i] = 1e-4
            rows = []
            for sign in (1.0, -1.0):
                p, by, _ = _plain(assignment.z_matrix,
                                  (flat + sign * step).reshape(-1, 3))
                rows.append(desc.potential(0.0, g, h, (), p, p0, by)[1])
            numeric[i] = (rows[0] - rows[1]).reshape(-1) / 2e-4
        inner = projector.T @ (numeric - hx) @ projector
        assert np.abs(inner).max() <= 1e-5 * np.abs(hx).max()

    def test_the_gradient_by_finite_differences(self, made, name, turn):
        assignment = made[name][1]
        desc = _desc(assignment, name)
        x, gx, hx = _made_up(assignment, turn)
        y = _turned(assignment, x, 0.8)
        y = y + 0.05 * np.random.default_rng(5).standard_normal(y.shape)
        p0, b, b2 = _plain(assignment.z_matrix, x, with_b2=True)
        g, h = desc.internal_derivatives(p0, b, b2, gx, hx)

        def energy(v):
            p, by, _ = _plain(assignment.z_matrix, v.reshape(-1, 3))
            return desc.potential(0.0, g, h, (), p, p0, by)

        flat = y.reshape(-1)
        numeric = np.zeros(flat.size)
        for i in range(flat.size):
            step = np.zeros(flat.size)
            step[i] = 1e-5
            numeric[i] = (energy(flat + step)[0] -
                          energy(flat - step)[0]) / 2e-5
        grad = energy(flat)[1].reshape(-1)
        assert np.linalg.norm(grad - numeric) <= 1e-7 * np.linalg.norm(numeric)
        plain = _desc(assignment, name, NO_COUPLINGS)
        effect = abs(_model(plain, assignment, x, gx, hx, y)[0] -
                     energy(flat)[0])
        assert (effect <= 1e-15 if (name, turn) in NOTHING_LEFT else
                effect > 1e-6)

    def test_the_increments_are_the_formula(self, made, name, turn):
        """Row by row, summed over the entries and written out."""

        assignment = made[name][1]
        desc = _desc(assignment, name)
        x, _, _ = _made_up(assignment, turn)
        y = _turned(assignment, x, 0.8)
        p0, p = (_plain(assignment.z_matrix, v)[0] for v in (x, y))
        contexts = _contexts(CLASSES[name])
        states = {tuple(sorted(r.bond)): (float(p0[r.reference_row]), s[5],
                                          s[6])
                  for r, s in zip(desc.rotors, desc.rotor_displacement(p, p0))}
        expect = np.zeros(len(p0))
        for e in assignment.methyl_entries():
            phi0, dtau, f = states[tuple(e['rotor'])]
            c, t = contexts[e['context']]['constants'], e['row_features']

            def s(phi, slope=False):
                total = 0.0
                for k in (1, 2, 3):
                    a, b = t[f'cos{k}'], t[f'sin{k}']
                    cos, sin = math.cos(k * phi), math.sin(k * phi)
                    total += c[f'c{k}'] * (
                        -k * (a * sin + b * cos) if slope else
                        a * cos - b * sin)
                return total

            row = [r.index for r in assignment.rows
                   if list(r.atoms) == e['row']][0]
            expect[row] -= (s(phi0 + dtau) - s(phi0) - s(phi0, True) * f)
        found = desc.coupling_increments(p, p0)
        assert np.abs(found - expect).max() <= 1e-14
        assert (np.abs(expect).max() <= 1e-15
                if (name, turn) in NOTHING_LEFT else
                np.abs(expect).max() > 1e-4)

    def test_the_mirror_image(self, made, name, turn):
        """The mirror image with two hydrogens of every CH3 group exchanged
        (the same order of the names around the group)."""

        assignment = made[name][1]
        desc = _desc(assignment, name)
        perm = np.arange(assignment.n_atoms)
        for g in assignment.methyl_groups():
            h = g['hydrogens']
            perm[h] = [h[0], h[2], h[1]]
        x, _, _ = _made_up(assignment, turn)
        y = _turned(assignment, x, 0.8)
        sigma = np.array([-1.0, 1.0, 1.0])
        rows = [r.index for r in assignment.rows
                if r.kind in ('bond', 'angle')]
        inverse = {tuple(sorted(r.atoms)): r.index for r in assignment.rows
                   if r.kind in ('bond', 'angle')}
        image = [inverse[tuple(sorted(int(perm[a])
                                      for a in assignment.rows[r].atoms))]
                 for r in rows]

        def increments(a, b):
            return desc.coupling_increments(
                _plain(assignment.z_matrix, b)[0],
                _plain(assignment.z_matrix, a)[0])

        one = increments(x, y)
        two = increments((x * sigma)[perm], (y * sigma)[perm])
        assert np.abs(one[image] - two[rows]).max() <= 1e-9

    def test_the_turn_by_120_degrees(self, made, name, turn):
        """A datapoint and its copy with relabelled hydrogens have the same
        increments, row by row (hydrogens exactly 120 degrees apart: the
        rotor is followed by one reference torsion)."""

        assignment = made[name][1]
        desc = _desc(assignment, name)
        h = assignment.methyl_groups()[0]['hydrogens']
        perm = np.arange(assignment.n_atoms)
        perm[h] = np.roll(h, 1)
        x = _ideal(assignment, _made_up(assignment, turn, noise=0.0)[0])
        y = _turned(assignment, x, 0.8)
        index = {tuple(sorted(r.atoms)): r.index for r in assignment.rows
                 if r.kind in ('bond', 'angle')}
        rows = list(index.values())
        image = [index[tuple(sorted(int(perm[a]) for a in atoms))]
                 for atoms in index]

        def increments(a, b):
            return desc.coupling_increments(
                _plain(assignment.z_matrix, b)[0],
                _plain(assignment.z_matrix, a)[0])

        assert np.abs(increments(x, y)[image] -
                      increments(x[perm], y[perm])[rows]).max() <= 1e-12

    def test_a_zero_shift_changes_no_number(self, made, name, turn):
        assignment = made[name][1]
        x, gx, hx = _made_up(assignment, turn)
        y = _turned(assignment, x, 0.8)
        zero = _desc(assignment, name, _couplings(CLASSES[name], 0.0))
        none = _desc(assignment, name, NO_COUPLINGS)
        one = _model(zero, assignment, x, gx, hx, y)
        two = _model(none, assignment, x, gx, hx, y)
        assert one[0] == two[0] and np.array_equal(one[1], two[1])

    def test_switched_off(self, made, name, turn):
        assignment = made[name][1]
        x, gx, hx = _made_up(assignment, turn)
        y = _turned(assignment, x, 0.8)
        off = _desc(assignment, name, couplings_off=['methyl_shift'])
        none = _desc(assignment, name, NO_COUPLINGS)
        assert _model(off, assignment, x, gx, hx, y)[0] == \
            _model(none, assignment, x, gx, hx, y)[0]


def test_g7(made):
    """The worst case of every entry is recorded; a shift that is far too
    large is warned about and not changed."""

    assignment = made['acetone'][1]
    small = _library(_couplings(CLASSES['acetone'])).resolve(assignment)
    assert small['g7']['ok_after']
    assert {r['method'] for r in small['g7']['entries']} == {'grid'}
    large = _library(_couplings(CLASSES['acetone'], 60.0)).resolve(assignment)
    assert not large['g7']['ok_after']
    assert any('exceeds its limit' in w for w in large['warnings'])
    assert all(c['constants'] == c['constants_g7'] for c in large['couplings'])


# ------------------------------------------------------------------ the setting

@pytest.fixture
def wired():
    assert not wiring.is_switched_on()
    with wiring.msi_library_wiring():
        yield
    assert not wiring.is_switched_on()


@pytest.fixture(scope='module')
def files(tmp_path_factory, made):
    """A library file with the kind, one without, and a database per
    molecule."""

    folder = tmp_path_factory.mktemp('methyl')
    out = {}
    for name, couplings in (
            ('library', _couplings(CLASSES['acetone'] + CLASSES['propene'])),
            ('old', NO_COUPLINGS)):
        path = folder / f'{name}.json'
        path.write_text(json.dumps(_data(couplings, f'unit-test-{name}')))
        out[name] = str(path)
    for name in ('acetone', 'propene'):
        molecule, assignment = made[name]
        out[name] = str(folder / f'{name}.h5')
        _write_database(folder / f'{name}.h5', assignment.z_matrix, molecule,
                        SETTINGS, n=2)
    return out


def _at(made_one, turn=0.7, noise=0.03):
    molecule, assignment = made_one
    x = _turned(assignment, assignment.coordinates_bohr, turn)
    x = x + noise * np.random.default_rng(8).standard_normal(x.shape)
    return Molecule(molecule.get_labels(), x, 'bohr')


def _result(driver, geometry):
    driver.compute(geometry)
    coordinate = driver.impes_coordinate
    return float(coordinate.energy), np.array(coordinate.gradient)


@pytest.mark.usefixtures('wired')
class TestTheSetting:

    def _settings(self, files, name='acetone', **more):
        return dict(SETTINGS, imforcefield_file=files[name], **more)

    def _made_driver(self, made_one, settings):
        return _driver(made_one[1].z_matrix, made_one[0], settings)

    def test_law_and_copies_come_with_the_library(self, files, made):
        """By use_msi_library on a dict or a driver, or by the key alone; the
        energy does not change when a CH3 group is relabelled."""

        one = made['acetone']
        geometry = _at(one)
        settings = self._settings(files)
        wiring.use_msi_library(settings, files['library'])
        assert settings['permutation_symmetry'] == 'methyl'
        first = self._made_driver(one, settings)
        second = self._made_driver(one, self._settings(files))
        wiring.use_msi_library(second, files['library'])
        third = self._made_driver(one, self._settings(
            files, description_library=files['library']))
        fourth = self._made_driver(one, dict(
            self._settings(files),
            **wiring.msi_library_settings(files['library'])))
        results = []
        for driver in (first, second, third, fourth):
            assert driver.permutation_symmetry == 'methyl'
            results.append(_result(driver, geometry))
            assert len(driver._get_permutations()) == 9
            desc = driver._get_row_description()
            assert desc.couplings_off is None
            assert len(desc.couplings.rotor_terms) == 2
        assert len({e for e, _ in results}) == 1
        assert all(np.array_equal(g, results[0][1]) for _, g in results)
        for h in ([4, 5, 6], [7, 8, 9]):
            perm = np.arange(10)
            perm[h] = np.roll(h, 1)
            x = np.ascontiguousarray(geometry.get_coordinates_in_bohr()[perm])
            e, g = _result(first, Molecule(one[0].get_labels(), x, 'bohr'))
            assert abs(e - results[0][0]) <= 1e-10
            assert np.abs(g - results[0][1][perm]).max() <= 1e-9
        del first, second, third, fourth, driver

    def test_the_switch(self, files, made):
        """methyl_law=False: the numbers of a library without the kind, and
        VeloxChem's own interpolation without copies."""

        one = made['acetone']
        geometry = _at(one)
        results = {}
        for tag, library, options in (('on', 'library', {}),
                                      ('off', 'library',
                                       {'methyl_law': False}),
                                      ('old', 'old', {})):
            settings = self._settings(files)
            wiring.use_msi_library(settings, files[library], **options)
            driver = self._made_driver(one, settings)
            results[tag] = _result(driver, geometry)
            assert driver.permutation_symmetry == (
                'methyl' if tag == 'on' else 'none')
            if tag == 'off':
                desc = driver._get_row_description()
                assert desc.couplings_off == ['methyl_shift']
                assert desc.driver_report['couplings_off'] == ['methyl_shift']
        assert results['off'][0] == results['old'][0] != results['on'][0]
        assert np.array_equal(results['off'][1], results['old'][1])
        # on and off again on one target
        driver = self._made_driver(one, self._settings(files))
        for library, options, copies in (
                ('library', {}, 'methyl'),
                ('library', {'methyl_law': False}, 'none'),
                ('library', {}, 'methyl'), ('old', {}, 'none')):
            wiring.use_msi_library(driver, files[library], **options)
            assert driver.permutation_symmetry == copies
        with pytest.raises(VeloxChemError, match='description_methyl_law'):
            wiring.use_msi_library(dict(SETTINGS), files['library'],
                                   methyl_law=1)
        del driver

    def test_a_choice_of_the_caller_stays(self, files, made):
        one = made['acetone']
        # another value than 'none'
        settings = self._settings(files, permutation_symmetry='all')
        wiring.use_msi_library(settings, files['library'])
        assert settings['permutation_symmetry'] == 'all'
        # 'none' set after the call: the shift without the copies
        settings = self._settings(files)
        wiring.use_msi_library(settings, files['library'])
        settings['permutation_symmetry'] = 'none'
        driver = self._made_driver(one, settings)
        driver.compute(_at(one))
        assert driver._get_permutations() == [None]
        assert driver._get_row_description().couplings.rotor_terms
        # a later update of something else does not bring them back
        driver.update_settings({'exponent_p': 6, 'exponent_q': 2})
        assert driver.permutation_symmetry == 'none'
        # the copies of the symmetric database hold those of the CH3 groups
        settings = self._settings(files, symmetry_permutations=[
            list(range(10))])
        wiring.use_msi_library(settings, files['library'])
        assert settings.get('permutation_symmetry', 'none') == 'none'
        del driver

    def test_too_many_groups(self, files, made, monkeypatch):
        """More copies than the interpolation allows: the shift alone, with a
        warning; without the library's switch it stays an error."""

        one = made['acetone']
        monkeypatch.setattr(impermutations, 'MAX_PERMUTATIONS', 8)
        settings = self._settings(files)
        wiring.use_msi_library(settings, files['library'])
        driver = self._made_driver(one, settings)
        lines = []
        driver.ostream = _Lines(lines)
        driver.compute(_at(one))
        assert driver._get_permutations() == [None]
        assert any('exceed 8 and are left out' in x for x in lines)
        # allowed but expensive: said once, with the way out
        monkeypatch.setattr(impermutations, 'MAX_PERMUTATIONS', 1024)
        monkeypatch.setattr(workflow, 'MANY_COPIES', 9)
        driver = self._made_driver(one, settings)
        lines = []
        driver.ostream = _Lines(lines)
        for _ in range(2):
            driver.compute(_at(one))
        assert len(driver._get_permutations()) == 9
        assert sum('9 evaluations per energy' in x for x in lines) == 1
        monkeypatch.setattr(impermutations, 'MAX_PERMUTATIONS', 8)
        plain = self._made_driver(one, self._settings(
            files, permutation_symmetry='methyl'))
        with pytest.raises(VeloxChemError, match='exceed 8'):
            plain.compute(_at(one))
        del driver, plain

    def test_a_generator(self, files, made, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        generator = _generator(monkeypatch)
        wiring.use_msi_library(generator, files['library'])
        assert generator.permutation_symmetry == 'methyl'
        assert generator._check_user_settings() == []
        generator.set_up_the_system(made['propene'][0])
        frozen = (generator.states_interpolation_settings[0],
                  generator.sampling_states_interpolation_settings[0])
        for settings in frozen:
            assert settings['permutation_symmetry'] == 'methyl'
            assert settings['description_methyl_law'] is True
        summary = workflow.library_summary(generator, made['propene'][0],
                                           print_report=False)
        text = '\n'.join(summary['text'])
        assert 'shift of the library and symmetric copies on' in text
        assert 'CH3 group at atom 3: c2-c2-c3, c3-c2-ha, shift applied' in text
        # after set_up_the_system as well
        wiring.use_msi_library(generator, files['library'], methyl_law=False)
        for settings in frozen:
            assert settings['permutation_symmetry'] == 'none'
            assert settings['description_methyl_law'] is False
        summary = workflow.library_summary(generator, made['propene'][0],
                                           print_report=False)
        text = '\n'.join(summary['text'])
        assert 'off (description_methyl_law)' in text
        assert 'CH3 group at atom 3: c2-c2-c3, c3-c2-ha, no shift' in text
        # the hydrogens are not in the weights
        other = _generator(monkeypatch)
        other.exclude_non_core = True
        wiring.use_msi_library(other, files['library'])
        assert other.permutation_symmetry == 'none'
        old = _generator(monkeypatch)
        wiring.use_msi_library(old, files['old'])
        assert old.permutation_symmetry == 'none'
        del generator, other, old

    def test_the_symmetric_database(self, files, made, tmp_path, monkeypatch):
        """use_symmetric_database sums over the CH3 turns itself."""

        monkeypatch.chdir(tmp_path)
        generator = _generator(monkeypatch)
        wiring.use_msi_library(generator, files['library'])
        generator.set_up_the_system(made['propene'][0])
        imseedsymmetry.use_symmetric_database(generator)
        try:
            assert generator.permutation_symmetry == 'none'
            imseedsymmetry._ensure_sum_keys(generator)
            settings = generator.states_interpolation_settings[0]
            assert settings['permutation_symmetry'] == 'none'
            assert len(settings['symmetry_permutations']) >= 3
            driver = InterpolationDriver(made['propene'][1].z_matrix)
            driver.update_settings({
                k: v for k, v in settings.items()
                if k != 'imforcefield_file'})
            assert driver.permutation_symmetry == 'none'
            del driver
        finally:
            imseedsymmetry.uninstall()
        del generator

    def test_the_dynamics_keeps_the_hydrogens(self, files, made):
        """OpenMMIMDynamics.use_symmetry (default True) would take the CH3
        hydrogens out of the weights; with the copies it is not used."""

        from veloxchem.openmmimdynamics import OpenMMIMDynamics

        molecule, _ = made['acetone']
        for library, excluded in (('library', False), ('old', True)):
            settings = self._settings(files)
            wiring.use_msi_library(settings, files[library])
            dynamics = OpenMMIMDynamics()
            dynamics.ostream.mute()
            assert dynamics.use_symmetry is True
            dynamics.set_up_the_system(molecule, {0: settings})
            information = dynamics.symmetry_information['gs']
            assert bool(information[4]) is excluded
            driver = InterpolationDriver(dynamics.roots_z_matrix[0])
            driver.ostream.mute()
            driver.update_settings(settings)
            driver.impes_coordinate.inv_sqrt_masses = _inv_sqrt(molecule)
            driver.symmetry_information = information
            driver.compute(_at(made['acetone']))
            assert len(driver._get_permutations()) == (1 if excluded else 9)
            del driver, dynamics

    def test_the_comparison(self, files, made):
        """compare_descriptions gives the library its copies."""

        molecule, _ = made['acetone']
        x = _at(made['acetone']).get_coordinates_in_bohr()
        result = workflow.compare_descriptions(
            files['acetone'], [{'coordinates': x, 'energy': 0.0,
                                'gradient': np.zeros(x.shape)}],
            [files['library'], files['old']], molecule,
            im_settings=self._settings(files), print_report=False)
        assert len(result['descriptions']) == 2

    def test_the_database_record(self, files, made, tmp_path):
        """Written for a library with the kind only; reading it under the
        other choice is a warning."""

        molecule, assignment = made['propene']
        rng = np.random.default_rng(1)
        x = molecule.get_coordinates_in_bohr()
        gx, hx = 0.01 * rng.standard_normal(x.size), np.eye(x.size)
        for tag, library, options, recorded in (
                ('on', 'library', {}, True),
                ('off', 'library', {'methyl_law': False}, False),
                ('old', 'old', {}, None)):
            settings = dict(SETTINGS)
            wiring.use_msi_library(settings, files[library], **options)
            point = _datapoint(assignment.z_matrix, molecule, x, -1.0, gx, hx,
                               settings)
            database = tmp_path / f'{tag}.h5'
            point.write_hdf5(str(database), 'point_1')
            record = workflow.read_library_record(database)
            assert record.get('methyl_law') is recorded
            lines = []
            other = InterpolationDatapoint(assignment.z_matrix)
            reader = dict(SETTINGS)
            wiring.use_msi_library(
                reader, files[library],
                methyl_law=not options.get('methyl_law', True))
            other.update_settings(reader)
            other.ostream = _Lines(lines)
            other.read_hdf5(str(database), 'point_1')
            assert any('methyl_law' in x for x in lines) is (
                recorded is not None)
            del point, other
