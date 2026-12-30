#
#                                   VELOXCHEM
#              ----------------------------------------------------
#                          An Electronic Structure Code
#
#  SPDX-License-Identifier: BSD-3-Clause
#
#  Copyright 2018-2025 VeloxChem developers
#
#  Redistribution and use in source and binary forms, with or without modification,
#  are permitted provided that the following conditions are met:
#
#  1. Redistributions of source code must retain the above copyright notice, this
#     list of conditions and the following disclaimer.
#  2. Redistributions in binary form must reproduce the above copyright notice,
#     this list of conditions and the following disclaimer in the documentation
#     and/or other materials provided with the distribution.
#  3. Neither the name of the copyright holder nor the names of its contributors
#     may be used to endorse or promote products derived from this software without
#     specific prior written permission.
#
#  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
#  ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
#  WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
#  DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
#  FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
#  DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
#  SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
#  HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
#  LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT
#  OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""
The couplings of an MSI class library (format msi-class-library/1) and its
guard G7, for the row description imlibraryrowdescription.
LibraryRowDescription.

A coupling is an increment Delta added to the displacement of existing rows,
with Delta = 0 and dDelta/dp = 0 at the datapoint. B, the weights and
L = (S B)^+ S stay as they are; the Hessian transformation gains

    K_coupling = sum_k g_k B^T (d2 Delta_k / dp dp)(p0) B,

and the Taylor model is evaluated at d + Delta. Notation of a rotor group I:
dtau_I its collective rotation, phi0_I the datapoint value of its reference
row, m_I its periodicity, F_I its rotor form (rotor_qm, or the fall-back
rotor_b1 where |sin m phi0| < threshold), beta_I the mean of its B rows,
G_I the sum of g over its rows; u_a the shaped displacement of a bond or
angle row before any increment.

    two_rotor    (I, J)  Delta = k f_I f_J
                 'cos'   on the rows of I only; f_I = F_I outside the window
                         of I, sin(m_I dtau_I)/m_I inside; f_J = cos(m_J
                         phi0_J) - cos(m_J (phi0_J + dtau_J)); never off.
                         K: k m_J sin(m_J phi0_J) G_I (beta_I beta_J^T +
                         beta_J beta_I^T)
                 'sin'   on the rows of I and J; f = F outside the window,
                         sin(m dtau)/m inside; never off. K: k (G_I + G_J)
                         (beta_I beta_J^T + beta_J beta_I^T)
                 'off'   on the rows of I and J; f = F; 0 at a datapoint
                         where either rotor is inside its window. K as 'sin'
    rotor_angle  Delta_a = (k/2) F_I^2 on the angle row a.  K: k g_a beta_I
                 beta_I^T
    rotor_bond   Delta_b = (k/2) F_I^2 on the rotor's bond row b.  K as above
    rotor_shift  (K2 of the study pySR_investiagiton, msi_family.junction_i5
                 'rotor_shift' on its role adj_bond) Delta_r = (k/2) F_h^2 on
                 a bond row r next to the rotor bond (another bond of either
                 end atom), F_h the rotor form with the kind's harmonic h (a
                 multiple of m_I) and window t:
                     |sin h phi0| >= t   F_h = (cos h phi0 - cos h (phi0 +
                                               dtau))/(h sin h phi0)
                     |sin h phi0| <  t   F_h = 2 sin(h dtau/2)/h
                 F_h(0) = 0 and F_h'(0) = 1 in both branches, so K: k g_r
                 beta_I beta_I^T as rotor_bond (harmonic_factor). For h = m_I
                 and t the rotor's fall-back threshold F_h is F_I.
    rotation_shift  the rotation-shift formula, on the bond and angle rows r
                 next to the rotor bond (Assignment.rotation_entries):
                     Delta_r = -[s(phi0 + dtau) - s(phi0) - s'(phi0) F_I]
                     s(phi)  = a1 side cos(phi) + a2 cos(2 phi)
                 s is how the relaxed value of the row follows the torsion
                 phi of the rotor's reference row (side = +1 or -1: the row's
                 own torsion is phi or phi + pi; 0: a1 does not act). The
                 row's reading is corrected by minus the shift since the
                 datapoint; the part linear in F_I is left out, because the
                 datapoint's Hessian holds it. Delta(0) = 0 and Delta'(0) =
                 s'(phi0) (F_I'(0) - 1) = 0, for a datapoint at any phi0.
                 K: k g_r beta_I beta_I^T with k = Delta''(0) =
                 -[s''(phi0) - s'(phi0) F_I''(0)] (rotation_curvature).
                 Its sign follows phi0: with a2 alone k = 4 a2 at a planar
                 and -4 a2 at a perpendicular datapoint, and Delta = 0 for
                 every dtau where F_I is rotor_qm with m = 2 (there cos 2 phi
                 is linear in F_I). rotor_bond, rotor_angle and rotor_shift
                 are its first term (k/2) F^2 with a k that does not follow
                 phi0 this way; a library holds it in place of them.
    methyl_shift the same formula for the rows at a rotating CH3 group
                 (Assignment.methyl_entries), whose rotor has three
                 substituents at one end:
                     s(phi) = sum_t [c1 cos(phi_t) + c2 cos(2 phi_t)
                                     + c3 cos(3 phi_t)]
                 over the torsions t of the row about the bond C-X that end
                 at the atoms Y of the entry's type; phi_t = phi + theta_t
                 with an ideal offset theta_t, thus
                     s(phi) = sum_k A_k cos(k phi) + B_k sin(k phi),
                     A_k = c_k sum_t cos(k theta_t),
                     B_k = -c_k sum_t sin(k theta_t)   (torsion_series).
                 Delta, its slope and K as for rotation_shift. The shift of a
                 row is the sum of its entries (one per type of Y); a turn of
                 the group by 120 deg with its hydrogens relabelled changes
                 nothing.
    pair         Delta_a = kappa(a|b) u_a u_b on the target row a (partner b;
                 relations bb, ab, ba, aa).  K: g_a kappa (b_a b_b^T +
                 b_b b_a^T)

The strength k (kappa) of an entry is a constant of its context or a law of
the closed list, evaluated at each datapoint's p0:

    constant           k
    linear_abs_sin     c1 + c2 |sin(m_a phi0_a)|        (rotor of the entry)
    linear_in_ring_p0  c1 in_ring_a + c2 p0_a           (p0_a of row a; the
                                                         class feature
                                                         in_ring_a of the
                                                         entry)
    power_p0           p0_a^c1
    cos_h_feature      c1 cos(h phi0_a) x               (rotor_shift; x the
                                                         row feature of the
                                                         entry, hd_lo_b)
    cos_series         -[s''(phi0) - s'(phi0) F_I''(0)] (rotation_shift; its
                                                         strength is only the
                                                         curvature at dtau = 0)
    cos_series_3       the same                         (methyl_shift)

The strength of rotor_shift is even in phi0 (constant, cos_h_feature), as the
parity of a bond row asks (junction_i5 docstring section 4): the model of a
planar datapoint stays even and mirror-image datapoints keep mirror-image
models. The same holds for rotation_shift: s is even in phi and F_I odd under
(phi0, dtau) -> (-phi0, -dtau), so Delta is even.

These are the forms of the study's msi_family.coupled and coupled_s2f
(CouplingTerm, S2FCouplingTerm, S2FRowDescription), written as closed forms:
nothing is parsed or evaluated from text.

Guard G7 (decision Q8): once per molecule, when the library is assigned to
it, the largest |Delta| of every entry over the full rotation and over all
torsion values phi0 must not exceed 0.3 bohr on a bond row and 20 deg on an
angle or rotor row (guards g7_* of the library). Closed forms, for the
threshold t of the rotor's fall-back:

    sup |F| over dtau and phi0 = max(2, (1 + sqrt(1 - t^2))/t)/m  (rotor_qm
        with the fall-back rotor_b1; msi_family.coupled_s2f.rotor_form_bound)
    the factor sin(m dtau)/m inside the window: 1/m
    the 'cos' factor of J: 1 + |cos m phi0| <= 2
    two_rotor    |k| sup|f_I| sup|f_J|        (phi0_I and phi0_J independent)
    rotor kinds  (|k|/2) sup F^2              (rotor_shift: F_h, m -> h,
                                               the kind's window t)
    rotor_shift  cos_h_feature: |c1 x| / h^2 times the larger of 2 (inside
                 the window, at sin h phi0 = 0) and c_t (1 + c_t) /
                 (2 (1 - c_t)), c_t = sqrt(1 - t^2) (outside, at |sin h
                 phi0| = t; (|c|/2) (1 + |c|)^2 / (h^2 s^2) grows with |c|)
    rotor law    sup over s = |sin m phi0| of (|c1 + c2 s|/2) (sup_dtau F)^2:
                 inside the window (s < t) linear in s with sup F = 2/m; on
                 s in [t, 1], with u = tan(asin(s)/2) and sup_dtau F = 1/(m u),
                 at s = t, s = 1 and the real roots in (u_t, 1) of
                 c1 u^4 + 3 c2 u^3 + 2 c1 u^2 + c2 u + c1 = 0 (closed form)
    rotation_shift  the maximum of |Delta| over a grid of phi0 and dtau (1
                 deg, with the edges of the window; rotation_shift_sup)
    methyl_shift the same over the full turn of phi0 (its sine terms are not
                 even in phi0; torsion_series_sup), per entry
    pair         |kappa| w_a w_b <= 0.5 w_a (no torsion; a law is evaluated at
                 the bond and angle values of the geometry of the assignment)

A constant rotor strength whose worst case exceeds its limit is scaled back
to (1 - g7_margin) of its bound, per key (the smallest bound of the key's
entries), and the change is recorded; a law and a pair constant are not
changed, their violations are recorded and warned (as the study's
transfer.project, g7_on_molecule). Mode 'record' records the same without
changing any strength.

Units: bohr, radian, hartree. No QM anywhere in this module.
"""

import functools
import hashlib
import json
import math

import numpy as np

from .errorhandler import assert_msg_critical

COUPLING_LAW_FORMS = ('constant', 'linear_abs_sin', 'linear_in_ring_p0',
                      'power_p0', 'cos_h_feature', 'cos_series',
                      'cos_series_3')
ROTOR_COUPLING_KINDS = ('two_rotor', 'rotor_angle', 'rotor_bond',
                        'rotor_shift', 'rotation_shift', 'methyl_shift')
TWO_ROTOR_MODES = ('off', 'sin', 'cos')
G7_MODES = ('scale', 'record')
G7_SLACK = 1.0e-9              # relative slack (a constant at its bound passes)
G7_PAIR_FRACTION = 0.5         # pair increments stay below 0.5 u_a over the widths


# ------------------------------------------------------------------ geometry

def bond_angle_values(z_matrix, coordinates_bohr):
    """
    The plain values of the bond rows (bohr) and angle rows (radian) of a
    z-matrix at Cartesian coordinates (bohr), in the z-matrix's row order.
    """

    x = np.asarray(coordinates_bohr, dtype=np.float64).reshape(-1, 3)
    out = []
    for i, j in z_matrix['bonds']:
        out.append(float(np.linalg.norm(x[int(i)] - x[int(j)])))
    for i, j, k in z_matrix['angles']:
        u = x[int(i)] - x[int(j)]
        v = x[int(k)] - x[int(j)]
        c = float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))
        out.append(math.acos(min(1.0, max(-1.0, c))))
    return np.array(out, dtype=np.float64)


def class_features(assignment, rotor_rows=None):
    """
    A molecule's own class features (port of msi_family.targets.
    class_features): {class key or 'rotor:a-b': {'row_kind', 'rows', 'n_h',
    'in_ring', 'm'}} for the classes with rows outside the rotor groups and
    for the rotor groups.

    :param assignment:
        The Assignment of the molecule.
    :param rotor_rows:
        Rows of rotor groups (excluded from the class rows); None: the rows
        of the assignment's rotor groups.
    """

    from .imclassassignment import ring_bond_flags

    ring = ring_bond_flags(assignment.z_matrix['bonds'])
    labels = assignment.labels

    def in_ring(row):
        a = row.atoms
        if row.kind == 'bond':
            return ring.get(tuple(sorted(a)), False)
        if row.kind == 'angle':
            return (ring.get(tuple(sorted(a[:2])), False) and
                    ring.get(tuple(sorted(a[1:])), False))
        if row.kind == 'proper':
            return ring.get(tuple(sorted(a[1:3])), False)
        return any(flag for bond, flag in ring.items() if a[0] in bond)

    if rotor_rows is None:
        excluded = {int(r) for group in assignment.rotors for r in group.rows}
    else:
        excluded = {int(r) for r in rotor_rows}
    out = {}
    for key in assignment.class_keys:
        rows = [r for r in assignment.rows_of(key) if r not in excluded]
        if not rows:
            continue
        members = [assignment.rows[r] for r in rows]
        n_h = [sum(labels[a] == 'H' for a in row.atoms) for row in members]
        ring_flags = [in_ring(row) for row in members]
        out[key] = {'row_kind': key.split(':')[0], 'rows': rows, 'm': 1,
                    'n_h': int(round(float(np.mean(n_h)))),
                    'in_ring': int(round(float(np.mean(ring_flags))))}
    for group in assignment.rotors:
        out[f'rotor:{group.bond[0]}-{group.bond[1]}'] = {
            'row_kind': 'rotor', 'rows': list(group.rows), 'm': int(group.m),
            'n_h': 0, 'in_ring': 0, 'reference_row': int(group.reference_row)}
    return out


# ------------------------------------------------------------------ law forms

def law_strength(form, constants, features):
    """
    The strength of a coupling entry from a law form of the closed list.

    :param form:
        A name of COUPLING_LAW_FORMS.
    :param constants:
        {'k'} (constant), {'c1', 'c2'} or {'c1'}.
    :param features:
        {'m_a', 'phi0_a'} (linear_abs_sin), {'in_ring_a', 'p0_a'}
        (linear_in_ring_p0), {'p0_a'} (power_p0) or {'h', 'phi0_a', 'x'}
        (cos_h_feature); numbers or arrays.

    :return:
        k (a float or an array).
    """

    if form == 'constant':
        return float(constants['k'])
    if form == 'cos_h_feature':
        return (constants['c1'] * np.cos(features['h'] * features['phi0_a'])
                * features['x'])
    if form == 'linear_abs_sin':
        return (constants['c1'] + constants['c2'] *
                np.abs(np.sin(features['m_a'] * features['phi0_a'])))
    if form == 'linear_in_ring_p0':
        return (constants['c1'] * features['in_ring_a'] +
                constants['c2'] * features['p0_a'])
    if form == 'power_p0':
        return features['p0_a']**constants['c1']
    assert_msg_critical(False, f'coupling law form {form} is not known')


# ------------------------------------------------------------------ G7 closed forms

def rotor_factor_sup(m, family, fallback, threshold, inside='form'):
    """
    sup over the full rotation dtau and over all datapoint angles phi0 of
    the factor of a rotor: outside the window (|sin m phi0| >= threshold) its
    form, inside the fall-back form (inside='form'), sin(m dtau)/m
    (inside='sine') or 0 (inside='off', the two-rotor option 'off').

    rotor_qm outside the window: (1 + sqrt(1 - t^2))/(m t); rotor_b1: 2/m;
    rotor_qm without a fall-back is unbounded (inf).
    """

    m = float(m)
    t = None if fallback is None else float(threshold)
    sups = []
    has_window = t is not None and t > 0.0
    has_outside = t is None or t <= 1.0
    if has_outside:
        if family == 'rotor_b1':
            sups.append(2.0 / m)
        elif t is None or t <= 0.0:
            sups.append(math.inf)
        else:
            sups.append((1.0 + math.sqrt(1.0 - t * t)) / (m * t))
    if has_window:
        if inside == 'sine':
            sups.append(1.0 / m)
        elif inside == 'off':
            sups.append(0.0)
        else:
            sups.append(2.0 / m if fallback == 'rotor_b1' else math.inf)
    return max(sups) if sups else 0.0


def _q_m_law_candidates(c1, c2, t):
    """(s, value without the factor 1/(2 m^2)) of |c1 + c2 s| / u^2 on
    s in [t, 1] (u = tan(asin(s)/2)): the ends and the real critical
    points (roots of c1 u^4 + 3 c2 u^3 + 2 c1 u^2 + c2 u + c1 = 0)."""

    u_t = t / (1.0 + math.sqrt(1.0 - t * t))
    us = [u_t, 1.0]
    coefficients = [c1, 3.0 * c2, 2.0 * c1, c2, c1]
    if any(c != 0.0 for c in coefficients):
        for root in np.roots(coefficients):
            if abs(root.imag) <= 1.0e-12 * max(1.0, abs(root.real)):
                u = float(root.real)
                if u_t < u < 1.0:
                    us.append(u)
    out = []
    for u in us:
        s = 2.0 * u / (1.0 + u * u)
        out.append((s, abs(c1 + c2 * s) / (u * u)))
    return out


def rotor_law_sup(form, constants, m, family, fallback, threshold):
    """
    (sup over phi0 and dtau of (|k(phi0)|/2) F(dtau; phi0)^2, the |sin m
    phi0| where it is reached) for a rotor_angle or rotor_bond entry whose
    strength is the law form (constant or linear_abs_sin).
    """

    m = float(m)
    if form == 'constant':
        f = rotor_factor_sup(m, family, fallback, threshold)
        return 0.5 * abs(float(constants['k'])) * f * f, None
    assert_msg_critical(form == 'linear_abs_sin',
                        f'G7: no worst case for the rotor law form {form}')
    c1, c2 = float(constants['c1']), float(constants['c2'])
    t = None if fallback is None else float(threshold)
    best = (0.0, None)

    def take(value, s):
        nonlocal best
        if value > best[0] or best[1] is None:
            best = (value, s)

    if t is not None and t > 0.0:
        f_in = 2.0 / m if fallback == 'rotor_b1' else math.inf
        for s in (0.0, min(t, 1.0)):
            k = abs(c1 + c2 * s)
            take(0.5 * k * f_in * f_in if k > 0.0 else 0.0, s)
    if t is None or t <= 1.0:
        if family == 'rotor_b1':
            for s in (0.0 if t is None else t, 1.0):
                take(0.5 * abs(c1 + c2 * s) * 4.0 / (m * m), s)
        elif t is None or t <= 0.0:
            take(math.inf, 0.0)
        else:
            for s, value in _q_m_law_candidates(c1, c2, t):
                take(0.5 * value / (m * m), s)
    return best


def harmonic_factor(dtau, phi0, h, window):
    """
    (F_h, F_h') of rotor_shift (K2) at the collective rotation dtau from the
    datapoint angle phi0: the rotor form with harmonic h, rotor_qm outside
    the window (|sin h phi0| >= window), rotor_b1 inside (module docstring;
    msi_family.junction_i5.rotor_factor).
    """

    s0 = math.sin(h * phi0)
    if abs(s0) < window:
        return 2.0 * math.sin(0.5 * h * dtau) / h, math.cos(0.5 * h * dtau)
    return ((math.cos(h * phi0) - math.cos(h * (phi0 + dtau))) / (h * s0),
            math.sin(h * (phi0 + dtau)) / s0)


def _shift_x(features):
    """The feature x of a cos_h_feature entry: its one feature value."""

    assert_msg_critical(
        len(features) == 1,
        f'coupling: a cos_h_feature entry needs exactly one feature, not '
        f'{sorted(features)}')
    return float(next(iter(features.values())))


def shift_law_sup(form, constants, features, h, window):
    """
    (sup over phi0 and dtau of (|k(phi0)|/2) F_h(dtau; phi0)^2, the |sin h
    phi0| where it is reached) of a rotor_shift entry (module docstring,
    G7): constant k, or cos_h_feature c1 cos(h phi0) x.
    """

    h, t = float(h), float(window)
    if form == 'constant':
        f = rotor_factor_sup(h, 'rotor_qm', 'rotor_b1', t)
        return 0.5 * abs(float(constants['k'])) * f * f, None
    assert_msg_critical(form == 'cos_h_feature',
                        f'G7: no worst case for the rotor_shift form {form}')
    scale = abs(float(constants['c1']) * float(features['x'])) / (h * h)
    inside = 2.0 if t > 0.0 else 0.0
    if t <= 0.0:
        outside = math.inf
    else:
        c_t = math.sqrt(max(0.0, 1.0 - t * t))
        outside = (0.5 * c_t * (1.0 + c_t) / (1.0 - c_t) if c_t < 1.0
                   else math.inf)
    if inside >= outside:
        return scale * inside, 0.0
    return scale * outside, min(t, 1.0)


# ------------------------------------------------------------------ rotation shift

def rotation_series(phi, a, b):
    """
    (s, s', s'') of the shift s(phi) = a cos(phi) + b cos(2 phi) of a row
    along the rotation (a = a1 side, b = a2; bohr or radian). Numbers.
    """

    c1, s1 = math.cos(phi), math.sin(phi)
    c2, s2 = math.cos(2.0 * phi), math.sin(2.0 * phi)
    return (a * c1 + b * c2, -a * s1 - 2.0 * b * s2,
            -a * c1 - 4.0 * b * c2)


def rotation_shift(dtau, phi0, a, b, f, df):
    """
    (Delta, dDelta/ddtau) of the rotation-shift formula

        Delta = -[s(phi0 + dtau) - s(phi0) - s'(phi0) F(dtau)]

    at the collective rotation dtau from the datapoint angle phi0.

    :param a, b:
        The amplitudes of cos(phi) and cos(2 phi) (rotation_series).
    :param f, df:
        F(dtau) and F'(dtau) of the rotor group at the datapoint (the form
        its rows are displaced with; F(0) = 0, F'(0) = 1).
    """

    s0, ds0, _ = rotation_series(phi0, a, b)
    s, ds, _ = rotation_series(phi0 + dtau, a, b)
    return -(s - s0 - ds0 * f), -(ds - ds0 * df)


def rotation_curvature(phi0, a, b, ddf0):
    """
    Delta''(0) = -[s''(phi0) - s'(phi0) F''(0)] of the rotation-shift
    formula, with ddf0 = F''(0) of the rotor form at the datapoint.
    """

    _, ds0, dds0 = rotation_series(phi0, a, b)
    return -(dds0 - ds0 * ddf0)


@functools.lru_cache(maxsize=4096)
def rotation_shift_sup(a, b, m, family, fallback, threshold):
    """
    (max |Delta| over phi0 and dtau, the phi0 where it is reached) of a
    rotation_shift entry on a grid of 1 deg in both, phi0 in [0, pi]
    (|Delta| is even under (phi0, dtau) -> (-phi0, -dtau)) with the edges of
    the rotor's window added on both sides; inf for rotor_qm without a
    fall-back.
    """

    if a == 0.0 and b == 0.0:
        return 0.0, None
    if family == 'rotor_qm' and (fallback is None or not threshold > 0.0):
        return math.inf, None
    phi0 = np.linspace(0.0, math.pi, 181)
    if fallback is not None and threshold <= 1.0:
        edge = math.asin(threshold)
        edges = [(sign * edge + n * math.pi) / m + shift
                 for n in range(m + 1) for sign in (1.0, -1.0)
                 for shift in (-1.0e-9, 1.0e-9)]
        phi0 = np.concatenate([phi0, [e for e in edges
                                      if 0.0 <= e <= math.pi]])
    phi0 = phi0[:, None]
    dtau = np.linspace(-math.pi, math.pi, 361)[None, :]
    sine = np.sin(m * phi0)
    qm = np.full(phi0.shape, family == 'rotor_qm')
    if fallback is not None:
        qm = np.where(np.abs(sine) < threshold, fallback == 'rotor_qm', qm)
    f = np.where(qm, (np.cos(m * phi0) - np.cos(m * (phi0 + dtau))) /
                 (m * np.where(qm, sine, 1.0)),
                 2.0 * np.sin(0.5 * m * dtau) / m)
    phi = phi0 + dtau
    delta = np.abs(a * (np.cos(phi) - np.cos(phi0)) +
                   b * (np.cos(2.0 * phi) - np.cos(2.0 * phi0)) +
                   (a * np.sin(phi0) + 2.0 * b * np.sin(2.0 * phi0)) * f)
    i = int(np.argmax(delta.max(axis=1)))
    return float(delta.max()), float(phi0[i, 0])


# ------------------------------------------------------------------ CH3 groups

_ORDERS = np.arange(1.0, 4.0)


def torsion_series(phi, cosines, sines):
    """
    (s, s', s'') of s(phi) = sum_k A_k cos(k phi) + B_k sin(k phi), k = 1 to
    3, with A = cosines and B = sines, (3,) or (rows, 3): numbers or one value
    per row.
    """

    c, s = np.cos(_ORDERS * phi), np.sin(_ORDERS * phi)
    k2 = _ORDERS * _ORDERS
    return (cosines @ c + sines @ s,
            sines @ (_ORDERS * c) - cosines @ (_ORDERS * s),
            -(cosines @ (k2 * c)) - sines @ (k2 * s))


def torsion_shift(dtau, phi0, cosines, sines, f, df):
    """(Delta, dDelta/ddtau) of the shift formula (rotation_shift) with
    torsion_series."""

    s0, ds0, _ = torsion_series(phi0, cosines, sines)
    s, ds, _ = torsion_series(phi0 + dtau, cosines, sines)
    return -(s - s0 - ds0 * f), -(ds - ds0 * df)


def torsion_curvature(phi0, cosines, sines, ddf0):
    """Delta''(0) = -[s''(phi0) - s'(phi0) F''(0)] with torsion_series."""

    _, ds0, dds0 = torsion_series(phi0, cosines, sines)
    return -(dds0 - ds0 * ddf0)


def methyl_amplitudes(constants, features):
    """(A, B) of a methyl_shift entry: A_k = c_k cos_k, B_k = -c_k sin_k
    (Assignment.methyl_entries)."""

    c = [float(constants[f'c{k}']) for k in (1, 2, 3)]
    return (np.array([x * float(features[f'cos{k}'])
                      for k, x in zip((1, 2, 3), c)]),
            np.array([-x * float(features[f'sin{k}'])
                      for k, x in zip((1, 2, 3), c)]))


@functools.lru_cache(maxsize=16)
def _series_grid(m, family, fallback, threshold):
    """(phi0, the six functions of (phi0, dtau) whose sum with the weights
    (A, B) is -Delta) on a grid of 1 deg, phi0 over the full turn with the
    edges of the rotor's window on both sides."""

    phi0 = np.linspace(-math.pi, math.pi, 361)
    if fallback is not None and threshold <= 1.0:
        edge = math.asin(threshold)
        phi0 = np.concatenate([phi0, [
            (sign * edge + n * math.pi) / m + shift for n in range(-m, m)
            for sign in (1.0, -1.0) for shift in (-1.0e-9, 1.0e-9)]])
    start = phi0[:, None]
    dtau = np.linspace(-math.pi, math.pi, 361)[None, :]
    sine = np.sin(m * start)
    qm = np.full(start.shape, family == 'rotor_qm')
    if fallback is not None:
        qm = np.where(np.abs(sine) < threshold, fallback == 'rotor_qm', qm)
    f = np.where(qm, (np.cos(m * start) - np.cos(m * (start + dtau))) /
                 (m * np.where(qm, sine, 1.0)),
                 2.0 * np.sin(0.5 * m * dtau) / m)
    parts = [np.cos(k * (start + dtau)) - np.cos(k * start) +
             k * np.sin(k * start) * f for k in _ORDERS]
    parts += [np.sin(k * (start + dtau)) - np.sin(k * start) -
              k * np.cos(k * start) * f for k in _ORDERS]
    return phi0, np.array(parts)


def torsion_series_sup(cosines, sines, m, family, fallback, threshold):
    """(max |Delta| over phi0 and dtau, the phi0 where it is reached) of a
    methyl_shift entry (_series_grid); inf for rotor_qm without a fall-back."""

    weights = np.concatenate([cosines, sines])
    if not weights.any():
        return 0.0, None
    if family == 'rotor_qm' and (fallback is None or not threshold > 0.0):
        return math.inf, None
    phi0, parts = _series_grid(m, family, fallback, threshold)
    delta = np.abs(np.tensordot(weights, parts, 1))
    i = int(np.argmax(delta.max(axis=1)))
    return float(delta.max()), float(phi0[i])


# ------------------------------------------------------------------ G7

def entry_label(entry):
    """The study's label of a coupling entry (coupled.term_label,
    coupled_s2f.pair_label)."""

    def bond(b):
        return '-'.join(str(a) for a in sorted(int(x) for x in b))

    kind = entry['kind']
    if kind == 'two_rotor':
        return 'two_rotor:' + '|'.join(bond(b) for b in entry['rotors'])
    if kind == 'rotor_angle':
        return (f"rotor_angle:{bond(entry['rotor'])}|" +
                '-'.join(str(int(a)) for a in entry['row']))
    if kind == 'rotor_bond':
        return f"rotor_bond:{bond(entry['rotor'])}"
    if kind == 'rotor_shift':
        # msi_family.junction_i5.junction_label
        return (f"rotor_shift:{bond(entry['rotor'])}|" +
                '-'.join(str(int(a)) for a in entry['row']) +
                f"|h{int(entry['harmonic'])}")
    if kind == 'rotation_shift':
        return (f"rotation_shift:{bond(entry['rotor'])}|" +
                '-'.join(str(int(a)) for a in entry['row']))
    if kind == 'methyl_shift':
        # one entry per CH3 group, row and angle class of its context
        return (f"methyl_shift:{int(entry['carbon'])}|" +
                '-'.join(str(int(a)) for a in entry['row']) + '|' +
                entry['context'].split(':', 2)[2])
    atoms_a, atoms_b = entry['rows']
    return (f"pair:{entry['relation']}:" +
            '-'.join(str(int(a)) for a in atoms_a) + '|' +
            '-'.join(str(int(a)) for a in atoms_b))


def g7_limits(guards):
    """The G7 widths {'bond' (bohr), 'angle', 'rotor' (radian)} of a
    library's guards."""

    return {'bond': float(guards['g7_bond_bohr']),
            'angle': math.radians(float(guards['g7_angle_deg'])),
            'rotor': math.radians(float(guards['g7_rotor_deg']))}


def worst_case_g7(entries, rotors, row_kinds, p_ref, guards, mode='scale'):
    """
    Guard G7 once per molecule (decision Q8; module docstring).

    :param entries:
        The coupling entries (MSIClassLibrary.coupling_entries): kind,
        rotors / rotor (+ row), relation, row_indices, form, constants,
        features (pair laws), key (the key a constant shares), source.
    :param rotors:
        The rotor entries of the molecule (MSIClassLibrary.rotor_entries).
    :param row_kinds:
        The kind of every row.
    :param p_ref:
        The bond and angle values at the geometry of the assignment
        (bond_angle_values).
    :param guards:
        The library's guards.
    :param mode:
        'scale' (scale constant rotor strengths) or 'record'.

    :return:
        (the constants of every entry after G7, the record).
    """

    assert_msg_critical(mode in G7_MODES,
                        f'G7: mode must be one of {G7_MODES}, not {mode}')
    limits = g7_limits(guards)
    units = {'bond': 'bohr', 'angle': 'rad', 'rotor': 'rad'}
    margin = float(guards['g7_margin'])
    by_bond = {tuple(sorted(int(a) for a in r['bond'])): r for r in rotors}

    def rotor_of(bond):
        item = by_bond[tuple(sorted(int(a) for a in bond))]
        fallback = item['fallback']
        return (int(item['m']), item['family'],
                None if fallback is None else fallback['family'],
                None if fallback is None else float(fallback['threshold']))

    rows = []
    for index, entry in enumerate(entries):
        kind, form = entry['kind'], entry['form']
        constants = {k: float(v) for k, v in entry['constants'].items()}
        info = {'index': index, 'kind': kind,
                'relation': entry.get('relation', ''),
                'label': entry_label(entry), 'key': entry.get('key'),
                'context': entry['context'], 'form': form,
                'constant': kind != 'pair' and form == 'constant' and
                entry.get('source') != 'law',
                'per_unit': None, 'where': None, 'method': 'closed_form'}
        if kind == 'two_rotor':
            mode_2r = entry.get('mode', 'off')
            m_i, fam_i, fb_i, t_i = rotor_of(entry['rotors'][0])
            m_j, fam_j, fb_j, t_j = rotor_of(entry['rotors'][1])
            if mode_2r == 'cos':
                factors = (rotor_factor_sup(m_i, fam_i, fb_i, t_i, 'sine'),
                           2.0)
            elif mode_2r == 'sin':
                factors = (rotor_factor_sup(m_i, fam_i, fb_i, t_i, 'sine'),
                           rotor_factor_sup(m_j, fam_j, fb_j, t_j, 'sine'))
            else:
                factors = (rotor_factor_sup(m_i, fam_i, fb_i, t_i, 'off'),
                           rotor_factor_sup(m_j, fam_j, fb_j, t_j, 'off'))
            info['row_kind'] = 'rotor'
            assert_msg_critical(form == 'constant',
                                f'G7: two_rotor form {form} is not known')
            info['per_unit'] = factors[0] * factors[1]
            value = abs(constants['k']) * info['per_unit']
        elif kind in ('rotor_angle', 'rotor_bond'):
            m, family, fallback, threshold = rotor_of(entry['rotor'])
            info['row_kind'] = 'angle' if kind == 'rotor_angle' else 'bond'
            if form == 'constant':
                f = rotor_factor_sup(m, family, fallback, threshold)
                info['per_unit'] = 0.5 * f * f
                value = abs(constants['k']) * info['per_unit']
            else:
                value, s = rotor_law_sup(form, constants, m, family,
                                         fallback, threshold)
                info['where'] = {'abs_sin_m_phi0': s,
                                 'phi0': (None if s is None else
                                          math.asin(min(1.0, s)) / m)}
        elif kind == 'rotor_shift':
            h, window = int(entry['harmonic']), float(entry['window'])
            info['row_kind'] = 'bond'
            if form == 'constant':
                f = rotor_factor_sup(h, 'rotor_qm', 'rotor_b1', window)
                info['per_unit'] = 0.5 * f * f
                value = abs(constants['k']) * info['per_unit']
            else:
                features = dict(entry.get('features') or {})
                value, s = shift_law_sup(
                    form, constants, {'x': _shift_x(features)}, h, window)
                info['where'] = {'abs_sin_h_phi0': s,
                                 'phi0': (None if s is None else
                                          math.asin(min(1.0, s)) / h)}
        elif kind == 'rotation_shift':
            m, family, fallback, threshold = rotor_of(entry['rotor'])
            info['row_kind'] = 'bond' if len(entry['row']) == 2 else 'angle'
            info['method'] = 'grid'
            value, phi0 = rotation_shift_sup(
                constants['a1'] * float(entry['features']['side']),
                constants['a2'], m, family, fallback, threshold)
            info['where'] = {'phi0': phi0}
        elif kind == 'methyl_shift':
            info['row_kind'] = 'bond' if len(entry['row']) == 2 else 'angle'
            info['method'] = 'grid'
            value, phi0 = torsion_series_sup(
                *methyl_amplitudes(constants, entry['features']),
                *rotor_of(entry['rotor']))
            info['where'] = {'phi0': phi0}
        else:
            a, b = (int(r) for r in entry['row_indices'])
            kind_a, kind_b = row_kinds[a], row_kinds[b]
            info['row_kind'] = kind_a
            features = dict(entry.get('features') or {})
            features['p0_a'] = float(p_ref[a])
            kappa = float(law_strength(form, constants, features))
            info['kappa'] = kappa
            if form != 'constant':
                info['where'] = 'the geometry of the assignment'
            value = abs(kappa) * limits[kind_a] * limits[kind_b]
        info['limit'] = (G7_PAIR_FRACTION * limits[info['row_kind']]
                         if kind == 'pair' else limits[info['row_kind']])
        info['unit'] = units[info['row_kind']]
        info['value_before'] = float(value)
        rows.append(info)

    # constant rotor strengths: one bound per key
    after = [{k: float(v) for k, v in e['constants'].items()} for e in entries]
    record = {'checked': True, 'mode': mode,
              'g7_mode': 'worst_case_once_per_molecule', 'margin': margin,
              'limits': dict(limits), 'bounds': {}, 'changes': [],
              'laws': [], 'pair_constants': [], 'entries': rows}
    worst = {}
    for info in rows:
        if not info['constant'] or not info['per_unit']:
            continue
        key = str(info['key'] or info['label'])
        ratio = info['per_unit'] / info['limit']
        if key not in worst or ratio > worst[key][0]:
            worst[key] = (ratio, info)
    for key in sorted(worst):
        per_unit, info = worst[key]
        bound = 1.0 / per_unit
        record['bounds'][key] = bound
        members = [r['index'] for r in rows
                   if r['constant'] and str(r['key'] or r['label']) == key]
        k = float(entries[members[0]]['constants']['k'])
        if abs(k) * per_unit <= 1.0 + G7_SLACK:
            continue
        new = math.copysign((1.0 - margin) * bound, k)
        change = {'key': key, 'kind': info['kind'], 'before': k, 'after': new,
                  'bound': bound, 'ratio_before': abs(k) * per_unit,
                  'entry': info['label'], 'n_entries': len(members),
                  'applied': mode == 'scale'}
        record['changes'].append(change)
        if mode == 'scale':
            for i in members:
                after[i]['k'] = new

    # the worst case after the changes
    laws = {}
    n_fail, ratio_max = 0, 0.0
    for info in rows:
        if info['constant'] and info['per_unit'] is not None:
            value = abs(after[info['index']]['k']) * info['per_unit']
        else:
            value = info['value_before']
        ratio = value / info['limit']
        ok = bool(ratio <= 1.0 + G7_SLACK)
        info.update(value_after=float(value), ratio_after=float(ratio),
                    ok_after=ok)
        n_fail += int(not ok)
        ratio_max = max(ratio_max, ratio)
        if info['form'] != 'constant':
            key = str(info['key'])
            item = laws.setdefault(key, {'key': key, 'n_entries': 0,
                                         'n_fail': 0, 'ratio_max': 0.0,
                                         'entry': None})
            item['n_entries'] += 1
            item['n_fail'] += int(not ok)
            if ratio > item['ratio_max']:
                item.update(ratio_max=float(ratio), entry=info['label'])
        elif info['kind'] == 'pair' and not ok:
            record['pair_constants'].append(
                {'key': info['key'], 'entry': info['label'],
                 'ratio': float(ratio)})
    record['laws'] = [item for _, item in sorted(laws.items())
                      if item['n_fail']]
    record['law_ratio_max'] = {key: item['ratio_max']
                               for key, item in sorted(laws.items())}
    record.update(ok_after=bool(n_fail == 0), n_fail_after=int(n_fail),
                  ratio_max_after=float(ratio_max))
    warnings = []
    for change in record['changes']:
        verb = 'scaled' if change['applied'] else 'would be scaled (mode record)'
        warnings.append(
            f"G7: the constant {change['key']} ({change['kind']}) {verb} from "
            f"{change['before']:.6g} to {change['after']:.6g}: its worst case "
            f"over all torsion values is {change['ratio_before']:.3g} times "
            'the limit')
    for item in record['laws']:
        warnings.append(
            f"G7: the law {item['key']} exceeds its limit on {item['n_fail']} "
            f"of {item['n_entries']} entries (worst {item['ratio_max']:.3g} "
            f"times the limit, {item['entry']}); a law is not changed")
    for item in record['pair_constants']:
        warnings.append(
            f"G7: the pair constant {item['key']} is {item['ratio']:.3g} "
            f"times its limit ({item['entry']}); a pair constant is not "
            'changed')
    record['warnings'] = warnings
    return after, record


# ------------------------------------------------------------------ the terms

class CouplingTerm:
    """One coupling entry of a description (module docstring)."""

    def __init__(self, entry, constants, rotor_index, angle_row, bond_row):
        self.kind = entry['kind']
        self.label = entry_label(entry)
        self.context = entry['context']
        self.key = entry.get('key')
        self.source = entry.get('source')
        self.form = entry['form']
        self.constants = {k: float(v) for k, v in constants.items()}
        self.features = {k: float(v) for k, v in
                         (entry.get('features') or {}).items()}
        self.mode = entry.get('mode', 'off')
        self.relation = entry.get('relation', '')
        self.rotors = ()
        self.row = -1
        self.target = self.partner = -1
        if self.kind == 'two_rotor':
            self.rotors = tuple(rotor_index(b) for b in entry['rotors'])
            assert_msg_critical(self.mode in TWO_ROTOR_MODES,
                                f'coupling: unknown two-rotor mode {self.mode}')
        elif self.kind == 'rotor_angle':
            self.rotors = (rotor_index(entry['rotor']),)
            self.row = angle_row(entry['row'])
        elif self.kind == 'rotor_bond':
            self.rotors = (rotor_index(entry['rotor']),)
            self.row = bond_row(entry['rotor'])
        elif self.kind == 'rotor_shift':
            # K2: a bond row next to the rotor bond (one shared atom)
            rotor = sorted(int(a) for a in entry['rotor'])
            row = sorted(int(a) for a in entry['row'])
            assert_msg_critical(
                len(row) == 2 and row != rotor and
                len(set(row) & set(rotor)) == 1,
                f'coupling: rotor_shift row {row} is not a bond next to the '
                f'rotor bond {rotor}')
            self.rotors = (rotor_index(entry['rotor']),)
            self.row = bond_row(entry['row'])
            self.harmonic = int(entry['harmonic'])
            self.window = float(entry['window'])
            assert_msg_critical(
                self.harmonic >= 1 and 0.0 < self.window <= 1.0,
                f'coupling: rotor_shift needs a harmonic >= 1 and a window in '
                f'(0, 1] ({self.harmonic}, {self.window})')
            if self.form == 'cos_h_feature':
                self.x = _shift_x(self.features)
        elif self.kind == 'rotation_shift':
            # the rotation-shift formula: a bond or angle row next to the
            # rotor bond (Assignment.rotation_entries)
            assert_msg_critical(
                self.form == 'cos_series',
                f'coupling: rotation_shift has the form cos_series, not '
                f'{self.form}')
            rotor = {int(a) for a in entry['rotor']}
            row = [int(a) for a in entry['row']]
            assert_msg_critical(
                (len(row) == 2 and rotor & set(row)) or
                (len(row) == 3 and row[1] in rotor),
                f'coupling: rotation_shift row {row} is not next to the '
                f'rotor bond {sorted(rotor)}')
            self.rotors = (rotor_index(entry['rotor']),)
            self.row = (bond_row(row) if len(row) == 2 else angle_row(row))
            self.a = self.constants['a1'] * self.features['side']
            self.b = self.constants['a2']
        elif self.kind == 'methyl_shift':
            # a bond or angle row at a CH3 group (Assignment.methyl_entries)
            assert_msg_critical(
                self.form == 'cos_series_3',
                f'coupling: methyl_shift has the form cos_series_3, not '
                f'{self.form}')
            row = [int(a) for a in entry['row']]
            self.rotors = (rotor_index(entry['rotor']),)
            self.row = (bond_row(row) if len(row) == 2 else angle_row(row))
            self.cosines, self.sines = methyl_amplitudes(self.constants,
                                                         self.features)
        else:
            self.target, self.partner = (int(r) for r in entry['row_indices'])
        assert_msg_critical(self.form in COUPLING_LAW_FORMS,
                            f'coupling: unknown law form {self.form}')

    def to_dict(self):
        """The part that defines the potential (for the description key;
        rotor_shift adds its harmonic and window, the other kinds are as
        before)."""

        out = {'kind': self.kind, 'label': self.label, 'form': self.form,
               'constants': dict(sorted(self.constants.items())),
               'features': dict(sorted(self.features.items())),
               'mode': self.mode if self.kind == 'two_rotor' else None,
               'rotors': list(self.rotors), 'row': self.row,
               'target': self.target, 'partner': self.partner}
        if self.kind == 'rotor_shift':
            out.update(harmonic=self.harmonic, window=self.window)
        return out


class MethylTerms:
    """The methyl_shift entries of one rotor group summed per row: rows
    (R,), cosines and sines (R, 3) of torsion_series."""

    kind = 'methyl_shift'
    form = 'cos_series_3'
    mode = 'off'

    def __init__(self, rotor, terms):
        self.rotors = (rotor,)
        self.rows = np.array(sorted({t.row for t in terms}), dtype=int)
        place = {int(r): n for n, r in enumerate(self.rows)}
        self.cosines = np.zeros((len(self.rows), 3))
        self.sines = np.zeros((len(self.rows), 3))
        for t in terms:
            self.cosines[place[t.row]] += t.cosines
            self.sines[place[t.row]] += t.sines


class CouplingTerms:
    """
    The coupling terms of one molecule's description: the strengths at a
    datapoint, the increments and their derivatives at a geometry, and
    K_coupling (module docstring).
    """

    def __init__(self, entries, constants, rotors, z_matrix, n_rows):
        """
        :param entries:
            The coupling entries of the library for the molecule.
        :param constants:
            The constants of every entry after G7.
        :param rotors:
            The rotor groups of the description (objects with bond, rows, m,
            reference_row, uses_fallback(phi0)).
        :param z_matrix:
            The z-matrix (0-based tuples).
        :param n_rows:
            The number of rows.
        """

        self.rotors = list(rotors)
        self.n_rows = int(n_rows)
        self.n_block = len(z_matrix['bonds']) + len(z_matrix['angles'])
        index_of_bond = {tuple(sorted(r.bond)): i
                         for i, r in enumerate(self.rotors)}
        bonds = {tuple(sorted(int(a) for a in b)): i
                 for i, b in enumerate(z_matrix['bonds'])}
        angles = {}
        start = len(z_matrix['bonds'])
        for i, a in enumerate(z_matrix['angles']):
            angles[tuple(int(x) for x in a)] = start + i
            angles[tuple(int(x) for x in a)[::-1]] = start + i

        def rotor_index(bond):
            key = tuple(sorted(int(a) for a in bond))
            assert_msg_critical(key in index_of_bond,
                                f'coupling: {list(key)} is not a rotor group')
            return index_of_bond[key]

        def angle_row(atoms):
            key = tuple(int(a) for a in atoms)
            assert_msg_critical(key in angles,
                                f'coupling: {list(key)} is not an angle row')
            return angles[key]

        def bond_row(bond):
            key = tuple(sorted(int(a) for a in bond))
            assert_msg_critical(key in bonds,
                                f'coupling: {list(key)} is not a bond row')
            return bonds[key]

        self.terms = [CouplingTerm(e, c, rotor_index, angle_row, bond_row)
                      for e, c in zip(entries, constants)]
        for t in self.terms:
            if t.kind == 'rotor_shift':
                m = int(self.rotors[t.rotors[0]].m)
                assert_msg_critical(
                    t.harmonic % m == 0,
                    f'coupling: {t.label}: the harmonic {t.harmonic} is not '
                    f'a multiple of the rotor\'s periodicity {m}')
            elif t.kind == 'rotation_shift':
                m = int(self.rotors[t.rotors[0]].m)
                assert_msg_critical(
                    m in (1, 2),
                    f'coupling: {t.label}: the rotation shift needs a rotor '
                    f'with the periodicity 1 or 2, not {m}')
            elif t.kind == 'methyl_shift':
                m = int(self.rotors[t.rotors[0]].m)
                assert_msg_critical(
                    m % 3 == 0,
                    f'coupling: {t.label}: the methyl shift needs a rotor '
                    f'with a multiple of 3 as periodicity, not {m}')
        self.rotor_terms = [t for t in self.terms
                            if t.kind not in ('pair', 'methyl_shift')]
        by_rotor = {}
        for t in self.terms:
            if (t.kind == 'methyl_shift' and
                    (t.cosines.any() or t.sines.any())):
                by_rotor.setdefault(t.rotors[0], []).append(t)
        self.rotor_terms += [MethylTerms(i, terms)
                             for i, terms in sorted(by_rotor.items())]
        pairs = [t for t in self.terms if t.kind == 'pair']
        self.n_pairs = len(pairs)
        self.pair_target = np.array([t.target for t in pairs], dtype=int)
        self.pair_partner = np.array([t.partner for t in pairs], dtype=int)
        assert_msg_critical(
            not self.n_pairs or (self.pair_target.max() < self.n_block and
                                 self.pair_partner.max() < self.n_block),
            'coupling: a pair row is not a bond or angle row')
        self.pair_flat = self.pair_target * self.n_block + self.pair_partner
        groups = {}
        for e, t in enumerate(pairs):
            key = (t.form, tuple(sorted(t.constants.items())),
                   tuple(sorted(t.features)))
            groups.setdefault(key, []).append(e)
        self.pair_groups = []
        for (form, constants, names), members in groups.items():
            members = np.array(members, dtype=int)
            features = {n: np.array([pairs[e].features[n] for e in members])
                        for n in names}
            self.pair_groups.append((form, dict(constants), members, features))
        self._pair_cache = {}

    def __len__(self):
        return len(self.terms)

    def to_list(self):
        return [t.to_dict() for t in self.terms]

    def sha256(self):
        text = json.dumps(self.to_list(), sort_keys=True,
                          separators=(',', ':'), ensure_ascii=True)
        return hashlib.sha256(text.encode('ascii')).hexdigest()

    # -------------------------------------------------------------- strengths

    def _inside(self, i, p0):
        rotor = self.rotors[i]
        return bool(rotor.uses_fallback(float(p0[rotor.reference_row])))

    def _rotor_second(self, i, p0):
        """F''(0) of rotor group i at the datapoint p0
        (imlibraryrowdescription.rotor_curvature)."""

        rotor = self.rotors[i]
        phi0 = float(p0[rotor.reference_row])
        if rotor.form(phi0) != 'rotor_qm':
            return 0.0
        return (rotor.m * math.cos(rotor.m * phi0) /
                math.sin(rotor.m * phi0))

    def term_strength(self, term, p0):
        """
        (k at the datapoint p0, False) or (None, True) where the term is off
        (two-rotor option 'off' with a rotor inside its window). For
        rotation_shift k is Delta''(0) (rotation_curvature), for
        methyl_shift too (one value per row for MethylTerms).
        """

        if term.kind == 'two_rotor' and term.mode == 'off' and any(
                self._inside(i, p0) for i in term.rotors):
            return None, True
        if term.kind == 'rotation_shift':
            i = term.rotors[0]
            return rotation_curvature(
                float(p0[self.rotors[i].reference_row]), term.a, term.b,
                self._rotor_second(i, p0)), False
        if term.kind == 'methyl_shift':
            i = term.rotors[0]
            return torsion_curvature(
                float(p0[self.rotors[i].reference_row]), term.cosines,
                term.sines, self._rotor_second(i, p0)), False
        if term.form == 'constant':
            return term.constants['k'], False
        if term.kind in ('rotor_angle', 'rotor_bond'):
            rotor = self.rotors[term.rotors[0]]
            features = {'m_a': float(rotor.m),
                        'phi0_a': float(p0[rotor.reference_row]),
                        'p0_a': float(p0[term.row])}
        elif term.kind == 'rotor_shift':
            rotor = self.rotors[term.rotors[0]]
            features = {'h': float(term.harmonic),
                        'phi0_a': float(p0[rotor.reference_row]),
                        'x': term.x}
        else:
            features = dict(term.features, p0_a=float(p0[term.target]))
        return float(law_strength(term.form, term.constants, features)), False

    def strengths(self, p0):
        """[(term, k)] of the rotor terms that act at the datapoint (off
        terms and terms with k = 0 left out, as the study's skip_zero; a
        rotation_shift term is left out only if both amplitudes are 0: its
        increment does not vanish with its curvature k at dtau = 0; the
        methyl_shift entries of a rotor are one MethylTerms with k per
        row)."""

        out = []
        for term in self.rotor_terms:
            if term.kind == 'rotation_shift':
                if term.a == 0.0 and term.b == 0.0:
                    continue
                out.append((term, self.term_strength(term, p0)[0]))
                continue
            if term.kind == 'methyl_shift':
                out.append((term, self.term_strength(term, p0)[0]))
                continue
            k, off = self.term_strength(term, p0)
            if off or k == 0.0:
                continue
            out.append((term, k))
        return out

    def pair_kappa(self, p0):
        """kappa of every pair entry at the datapoint p0."""

        p0 = np.asarray(p0, dtype=np.float64)
        out = np.zeros(self.n_pairs)
        for form, constants, members, features in self.pair_groups:
            values = dict(features)
            values['p0_a'] = p0[self.pair_target[members]]
            out[members] = np.broadcast_to(
                np.asarray(law_strength(form, constants, values),
                           dtype=np.float64), members.shape)
        return out

    def pair_matrix(self, p0):
        """
        K (n_block, n_block) with K[a, b] the sum of kappa(a|b) at the
        datapoint p0, or None where no pair coupling acts (kept per
        datapoint).
        """

        if not self.n_pairs:
            return None
        key = np.asarray(p0, dtype=np.float64).tobytes()
        if key not in self._pair_cache:
            matrix = np.zeros(self.n_block * self.n_block)
            np.add.at(matrix, self.pair_flat, self.pair_kappa(p0))
            matrix = matrix.reshape(self.n_block, self.n_block)
            self._pair_cache[key] = matrix if np.any(matrix) else None
        return self._pair_cache[key]

    def active(self, p0):
        """True if any coupling acts at the datapoint p0."""

        return bool(self.strengths(p0)) or self.pair_matrix(p0) is not None

    # -------------------------------------------------------------- curvature

    def curvature_factor(self, term, p0):
        """d2 Delta / dtau_I dtau_J at the datapoint divided by k."""

        if term.mode != 'cos':
            return 1.0
        second = self.rotors[term.rotors[1]]
        return second.m * math.sin(second.m * float(p0[second.reference_row]))

    def curvature(self, p0, b_matrix, g):
        """
        K_coupling = sum_k g_k B^T (d2 Delta_k / dp dp)(p0) B (module
        docstring) in the coordinates of b_matrix.
        """

        n3 = b_matrix.shape[1]
        matrix = np.zeros((n3, n3))
        beta = {}

        def beta_of(i):
            if i not in beta:
                beta[i] = b_matrix[self.rotors[i].rows].mean(axis=0)
            return beta[i]

        for term, k in self.strengths(p0):
            if term.kind == 'two_rotor':
                i, j = term.rotors
                to_j = term.mode != 'cos'
                c = k * self.curvature_factor(term, p0) * (
                    g[self.rotors[i].rows].sum() +
                    (g[self.rotors[j].rows].sum() if to_j else 0.0))
                bi, bj = beta_of(i), beta_of(j)
                matrix += c * (np.outer(bi, bj) + np.outer(bj, bi))
            elif term.kind == 'methyl_shift':
                bi = beta_of(term.rotors[0])
                matrix += float(k @ g[term.rows]) * np.outer(bi, bi)
            else:
                bi = beta_of(term.rotors[0])
                matrix += (k * g[term.row]) * np.outer(bi, bi)
        pair = self.pair_matrix(p0)
        if pair is not None:
            n = self.n_block
            c = g[:n, None] * pair
            block = b_matrix[:n]
            matrix += block.T @ (c + c.T) @ block
        return matrix

    # -------------------------------------------------------------- increments

    def _factors(self, term, p0, states):
        """(f_I, f_I', f_J, f_J', target rows) of a two-rotor term."""

        factors = []
        for slot, i in enumerate(term.rotors):
            rotor = self.rotors[i]
            dtau, f, df = states[i]
            if term.mode == 'cos' and slot == 1:
                phi0 = float(p0[rotor.reference_row])
                factors.append((math.cos(rotor.m * phi0) -
                                math.cos(rotor.m * (phi0 + dtau)),
                                rotor.m * math.sin(rotor.m * (phi0 + dtau))))
            elif term.mode != 'off' and self._inside(i, p0):
                factors.append((math.sin(rotor.m * dtau) / rotor.m,
                                math.cos(rotor.m * dtau)))
            else:
                factors.append((f, df))
        i, j = term.rotors
        rows = (self.rotors[i].rows if term.mode == 'cos' else
                np.concatenate([self.rotors[i].rows, self.rotors[j].rows]))
        return factors[0][0], factors[0][1], factors[1][0], factors[1][1], rows

    def increments(self, p0, states, u, strengths=None, pair=None):
        """
        The increments at a geometry.

        :param p0:
            The plain values at the datapoint.
        :param states:
            Per rotor group (dtau, F(dtau), F'(dtau)) at the geometry.
        :param u:
            The shaped displacements of the rows before any increment.

        :return:
            (Delta (R,), [(target rows, {rotor index: dDelta/ddtau})], K u
            (or None), K (or None)). dDelta/ddtau is one number for all
            target rows, or for methyl_shift one per target row.
        """

        strengths = self.strengths(p0) if strengths is None else strengths
        pair = self.pair_matrix(p0) if pair is None else pair
        inc = np.zeros(self.n_rows)
        derivatives = []
        for term, k in strengths:
            if term.kind == 'two_rotor':
                i, j = term.rotors
                fi, dfi, fj, dfj, rows = self._factors(term, p0, states)
                inc[rows] += k * fi * fj
                derivatives.append((rows, {i: k * dfi * fj, j: k * fi * dfj}))
            elif term.kind == 'rotor_shift':
                # K2: F_h with the term's harmonic and window
                i = term.rotors[0]
                rotor = self.rotors[i]
                f, df = harmonic_factor(states[i][0],
                                        float(p0[rotor.reference_row]),
                                        term.harmonic, term.window)
                inc[term.row] += 0.5 * k * f * f
                derivatives.append((np.array([term.row]), {i: k * f * df}))
            elif term.kind == 'rotation_shift':
                i = term.rotors[0]
                dtau, f, df = states[i]
                value, slope = rotation_shift(
                    dtau, float(p0[self.rotors[i].reference_row]), term.a,
                    term.b, f, df)
                inc[term.row] += value
                derivatives.append((np.array([term.row]), {i: slope}))
            elif term.kind == 'methyl_shift':
                i = term.rotors[0]
                dtau, f, df = states[i]
                value, slope = torsion_shift(
                    dtau, float(p0[self.rotors[i].reference_row]),
                    term.cosines, term.sines, f, df)
                inc[term.rows] += value
                derivatives.append((term.rows, {i: slope}))
            else:
                i = term.rotors[0]
                _, f, df = states[i]
                inc[term.row] += 0.5 * k * f * f
                derivatives.append((np.array([term.row]), {i: k * f * df}))
        ku = None
        if pair is not None:
            n = self.n_block
            ku = pair @ u[:n]
            inc[:n] += u[:n] * ku
        return inc, derivatives, ku, pair
