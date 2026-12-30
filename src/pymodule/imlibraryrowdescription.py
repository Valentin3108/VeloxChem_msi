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
The row description of an MSI class library (format msi-class-library/1):
the shapes, weights and rotor groups that imclasslibrary.MSIClassLibrary
gives the rows of a molecule, as a RowDescription for the Taylor models of
the interpolation (InterpolationDatapoint.apply_row_description,
InterpolationDriver._compute_described_potential), with the library's
couplings between rows (stage S4, imlibrarycouplings: increments Delta,
K_coupling, the laws evaluated at each datapoint, the Taylor model at
d + Delta, and the guard G7 once per molecule).

    lib = MSIClassLibrary('msi_library_t016_v1.json')
    desc = LibraryRowDescription.from_molecule(
        lib, molecule, z_matrix=generator.roots_z_matrix[0],
        rotatable_bonds=generator.all_rotatable_bonds)

The rows are the z-matrix of the database or of the generator, used as
given, never a rebuilt one; the assignment (imclassassignment) must have been
made on exactly these rows.

Every row has a unit-slope shape d(p; p0) (d(p0) = 0, d'(p0) = 1), so the B
rows are the plain rows (bonds in r, bohr; angles and dihedrals in radian),
and a weight in the pseudo-inverse L = (S B)^+ S:

    family          d(p; p0), delta = p - p0         d'(p)              kappa = d''(p0)
    bond_power      p0 ((p/p0)^n - 1)/n              (p/p0)^(n-1)       (n - 1)/p0
    angle_mix       (1-a) delta                      (1-a)              a cos(p0)/sin(p0)
                    + a (cos p0 - cos p)/sin p0      + a sin p/sin p0
    proper_2sin     2 sin(delta/2), delta wrapped    cos(delta/2)       0
    improper_2tan   2 tan(delta/2), delta wrapped    1 + tan^2(delta/2) 0

    weight          exp(log_weight) * base(p0), base 1/p0^2 (inv_r0_sq) or 1

The row's family, constants and log-weight come from the library's chain for
its class (specific, merged, parent) or from R (imclasslibrary.r_row_entries).
A row on the R link gets exactly R's numbers (S3 Verifier M-1), with one
exception (the user's answer 2 (c) of 2026-11-26): an R angle row at a
datapoint where R's floor would act (sin t0 < 0.2, within about 11.5 deg of
linear; R divides by max(sin t0, 0.2)) takes the plain angle shape t - t0
(unit slope, zero curvature, R's weight), so that the Taylor model stays
exact at its datapoint there; such rows are listed (r_angle_floor_rows) and
warned about. The format's angle_mix of a library class divides by sin t0
(the rows where a library class falls below 0.2 are warned about:
r_angle_guard_rows). Closed forms only: nothing is parsed or evaluated from
text.

A rotor group (every proper row around one rotatable non-ring bond) carries a
collective rotation:

    dphi_k = wrap(p_k - p0_k) of the rows k of the group, unwrapped onto the
             branch of their circular mean if the entry says so;
    dtau   = mean_k dphi_k;  phi0 = p0 of the reference row;
    d_k    = dev_k + F(dtau)
    dev_k  = 2 sin((dphi_k - dtau)/2)                 deviation 'difference'
           = 2 sin(dphi_k/2) - 2 sin(dtau/2)          deviation 'b1'
    F      = rotor_qm  (cos m phi0 - cos m (phi0 + dtau)) / (m sin m phi0),
                       F'(0) = 1, F''(0) = m cos(m phi0)/sin(m phi0),
             with its fall-back rotor_b1  2 sin(m dtau/2)/m (F''(0) = 0) at
             a datapoint where |sin m phi0| < threshold.

The rows of a rotor group keep their class's log-weight plus the rotor
entry's log-weight; their own shape is replaced by the collective one, so
their per-row curvature is 0 and the rotor curvature enters the Hessian as a
collective term (path A):

    g = L^T g_x
    H = L^T [ H_x - sum_k g_k (B2_k + kappa_k b_k b_k^T)
                  - sum_I (sum_{k in I} g_k) kappa_I beta_I beta_I^T ] L,
    beta_I = the mean of the B rows of the group I.

L is RowDescription's: truncated at the physical rank (the rank of the
unweighted B, at most 3N - 6) with its rank and condition guard. It is
computed as V (S B V)^+ S with the row space V of the unweighted B and a QR
factorisation (method 'qr', the default), which is the same matrix as the
SVD formula of RowDescription.internal_derivatives (method 'svd') up to
round-off and the more accurate one for strongly non-uniform weights.

Only the ratios of the weights matter (L(cS) = L(S)), and the energy and
gradient of every datapoint's model are exact at the datapoint for any
weights.

Couplings (couplings=True, the default; imlibrarycouplings): an increment
Delta_k with zero value and slope at the datapoint is added to the
displacement of existing rows; B, the weights and L stay as they are, the
curvature matrix gains K_coupling = sum_k g_k B^T (d2 Delta_k/dp dp)(p0) B,
and the Taylor model is evaluated at d + Delta. The strengths are the
library's constants (after G7) and laws evaluated at the datapoint's p0;
G7 is applied once, when the description is made (g7='scale', decision Q8;
'record' only records).

key = ('library', content sha256 of the library, sha256 of the assignment,
'inverse:<method>', 'couplings:<state>') with the state 'off' (couplings=
False), 'none' (no coupling entry) or 'on:g7=<mode>:<sha256 of the coupling
terms>': a datapoint re-derives g and H from its Cartesian data when the
key changes, so a datapoint described without couplings is re-derived when
couplings come.

Twist energy (twist_energy=True, default False; imtwistenergy): the energy
Delta_E(dtau) of the rotation beyond the second order in F, fitted to the
datapoints of the driver, is added to the energy of the model. It is 0 up to
second order at the datapoint, so g, H and the key do not depend on it; for a
molecule with exactly two rotors the kind two_rotor is switched off (in the
key, as with couplings_off).

Contact energy (contact_energy=True, default False; imcontactenergy): g and H
are those of the datapoint without the contact energy of the library
(InterpolationDatapoint.apply_row_description), and the driver adds it at the
geometry. The key holds it, so a datapoint described without it is re-derived.

Units: bohr, radian, hartree. No QM anywhere in this module.
"""

import math

import numpy as np

from .errorhandler import assert_msg_critical
from .imrowdescription import RowDescription
from .imclassassignment import Assignment, Z_KEYS
from .imclasslibrary import MSIClassLibrary, R_ANGLE_SIN_FLOOR
from .imlibrarycouplings import CouplingTerms, G7_MODES
from .imcontactenergy import ContactEnergy
from .imtwistenergy import (TwistEnergy, effective_couplings_off,
                            twist_energy_problems)

ROW_FAMILIES = ('bond_power', 'angle_mix', 'proper_2sin', 'improper_2tan')
ROW_FAMILY_KIND = {'bond_power': 'bond', 'angle_mix': 'angle',
                   'proper_2sin': 'proper', 'improper_2tan': 'improper'}
ROTOR_FAMILY_NAMES = ('rotor_qm', 'rotor_b1')
DEVIATION_NAMES = ('b1', 'difference')
TORSION_KINDS = ('proper', 'improper')
# R's angle rule divides by max(sin t0, R_ANGLE_SIN_FLOOR) (imclasslibrary);
# an R row of this description has R's numbers where the floor does not act
# and the plain angle shape t - t0 where it would act (answer 2 (c),
# _angle_constants); the format's angle_mix of a library class divides by
# sin t0 (r_angle_guard_rows)
INVERSE_METHODS = ('qr', 'svd')


def _wrap(x):
    """Wraps angle differences to [-pi, pi) (as imrowdescription)."""

    return (x + np.pi) % (2.0 * np.pi) - np.pi


# ------------------------------------------------------------------ closed forms

def _angle_constants(p0, a, floor):
    """
    (a, s0) of angle_mix rows at their datapoint values p0: s0 = sin(p0).
    Where floor > 0 (a row on the R link) and sin(p0) < floor, i.e. where
    R's floor max(sin t0, 0.2) would act, the row takes the plain angle shape
    t - t0 (the user's answer 2 (c) of 2026-11-26: unit slope, zero
    curvature): a = 0 and s0 = 1 there. Elsewhere a and s0 = sin(p0) are
    unchanged (bit for bit R's numbers, max(sin t0, 0.2) = sin t0 there).
    """

    s0 = np.sin(p0)
    if floor is None:
        return a, s0
    floor = np.broadcast_to(np.asarray(floor, dtype=np.float64), s0.shape)
    plain = (floor > 0.0) & (s0 < floor)
    if not np.any(plain):
        return a, s0
    a = np.where(plain, 0.0, np.broadcast_to(a, s0.shape))
    return a, np.where(plain, 1.0, s0)


def row_value_slope(family, delta, p0, constants):
    """
    d and dd/dp of the rows of one family at p = p0 + delta (delta wrapped
    by the caller for proper and improper rows).

    :param family:
        A name of ROW_FAMILIES.
    :param delta:
        p - p0 (array).
    :param p0:
        The values at the datapoint (array of the same shape).
    :param constants:
        {'n': array} for bond_power, {'a': array} for angle_mix (optional
        'sin_floor': per row, 0.2 for R's rows, 0 for the format's rows: an
        R row whose sin p0 is below it takes the plain angle shape t - t0,
        _angle_constants), {} else.

    :return:
        (d, dd/dp) as arrays.
    """

    delta = np.asarray(delta, dtype=np.float64)
    p0 = np.asarray(p0, dtype=np.float64)
    if family == 'bond_power':
        n = np.asarray(constants['n'], dtype=np.float64)
        x = (p0 + delta) / p0
        return p0 * (x**n - 1.0) / n, x**(n - 1.0)
    if family == 'angle_mix':
        a, s0 = _angle_constants(
            p0, np.asarray(constants['a'], dtype=np.float64),
            constants.get('sin_floor'))
        t = p0 + delta
        return ((1.0 - a) * delta + a * (np.cos(p0) - np.cos(t)) / s0,
                (1.0 - a) + a * np.sin(t) / s0)
    if family == 'proper_2sin':
        return 2.0 * np.sin(0.5 * delta), np.cos(0.5 * delta)
    if family == 'improper_2tan':
        t = np.tan(0.5 * delta)
        return 2.0 * t, 1.0 + t * t
    assert_msg_critical(False, f'LibraryRowDescription: unknown family {family}')


def row_curvature(family, p0, constants):
    """
    The curvature kappa = d''(p0) of the rows of one family at their
    datapoint values p0 (array).
    """

    p0 = np.asarray(p0, dtype=np.float64)
    if family == 'bond_power':
        return (np.asarray(constants['n'], dtype=np.float64) - 1.0) / p0
    if family == 'angle_mix':
        a, s0 = _angle_constants(
            p0, np.asarray(constants['a'], dtype=np.float64),
            constants.get('sin_floor'))
        return a * np.cos(p0) / s0
    if family in ('proper_2sin', 'improper_2tan'):
        return np.zeros_like(p0)
    assert_msg_critical(False, f'LibraryRowDescription: unknown family {family}')


def rotor_value_slope(family, dtau, phi0, m):
    """
    F(dtau) and F'(dtau) of a rotor form at the anchor angle phi0 (rotor_qm
    or rotor_b1, periodicity m).
    """

    if family == 'rotor_qm':
        s0 = math.sin(m * phi0)
        return ((math.cos(m * phi0) - math.cos(m * (phi0 + dtau))) / (m * s0),
                math.sin(m * (phi0 + dtau)) / s0)
    if family == 'rotor_b1':
        return 2.0 * math.sin(0.5 * m * dtau) / m, math.cos(0.5 * m * dtau)
    assert_msg_critical(False,
                        f'LibraryRowDescription: unknown rotor family {family}')


def rotor_curvature(family, phi0, m):
    """F''(0) of a rotor form at the anchor angle phi0."""

    if family == 'rotor_qm':
        return m * math.cos(m * phi0) / math.sin(m * phi0)
    if family == 'rotor_b1':
        return 0.0
    assert_msg_critical(False,
                        f'LibraryRowDescription: unknown rotor family {family}')


# ------------------------------------------------------------------ the description

class _Rotor:
    """One rotor group of the description (rows sorted, reference row,
    periodicity, forms and their switch)."""

    def __init__(self, entry):
        self.bond = tuple(int(a) for a in entry['bond'])
        self.rows = np.array(sorted(int(r) for r in entry['rows']), dtype=int)
        self.m = int(entry['m'])
        self.reference_row = int(entry['reference_row'])
        self.family = str(entry['family'])
        fallback = entry.get('fallback')
        self.fallback = None if fallback is None else str(fallback['family'])
        self.threshold = (None if fallback is None else
                          float(fallback['threshold']))
        self.deviation = str(entry['deviation'])
        self.unwrap = bool(entry['unwrap'])
        self.log_weight = float(entry['log_weight'])
        self.source = entry.get('source')

    def uses_fallback(self, phi0):
        """True where |sin(m phi0)| < threshold (the fall-back form)."""

        if self.fallback is None:
            return False
        return abs(math.sin(self.m * float(phi0))) < self.threshold

    def form(self, phi0):
        return self.fallback if self.uses_fallback(phi0) else self.family


class LibraryRowDescription(RowDescription):
    """
    The RowDescription of an MSI class library for one molecule (module
    docstring). RowDescription's constructor is not called: the classes,
    shapes, weights and rotor groups come from the library, not from the
    switches. The rank rule and the rank guard of the inverse are
    RowDescription's.

    Instance variables
        - key: ('library', library content sha256, assignment sha256,
          'inverse:<method>', 'couplings:<state>') (module docstring).
        - library_id, library_sha256, assignment_sha256.
        - cls: the class key of every row.
        - n_bonds, n_angles, n_rows.
        - kinds: the row kind of every row.
        - family: the family name of every row (of its class or R entry).
        - n, a: the constants of bond_power and angle_mix rows (NaN else).
        - log_weight: the log-weight of every row (class or R, plus the
          rotor entry's for the rows of a rotor group).
        - inv_r0_sq: True for the rows with the weight base 1/p0^2.
        - sources: the source of every row's entry (specific, merged,
          parent, R).
        - rotors: the rotor groups (bond, rows, m, reference row, forms,
          deviation, unwrap, log-weight, source member or new).
        - groups: (rows, m) of every rotor group.
        - in_rotor: True for the rows of a rotor group.
        - member, member_info, warnings: the member status and the warnings
          of the library's resolve.
        - row_entries, rotor_entries: the resolved entries.
        - sin_floor: R's floor 0.2 for the angle rows on the R link, else 0;
          an R angle row whose sin t0 at a datapoint is below it takes the
          plain angle shape t - t0 there (answer 2 (c), r_angle_floor_rows).
        - couplings: the CouplingTerms of the molecule (None without
          couplings); coupling_entries: the library's entries; g7: the G7
          record (imlibrarycouplings.worst_case_g7).
        - couplings_applied: True if coupling terms are applied.
        - inverse_method: 'qr' (default) or 'svd'.
        - twist_energy: the TwistEnergy of the molecule, or None (switched
          off, or not applicable: a warning). It acts once it is fitted
          (TwistEnergy.update; imlibraryworkflow.driver_row_description does
          it for a driver).
        - contact_energy: the ContactEnergy of the molecule, or None.
    """

    def __init__(self, library, assignment, z_matrix, labels=None,
                 inverse_method='qr', couplings=True, g7='scale',
                 couplings_off=None, twist_energy=False, contact_energy=False):
        """
        Initializes the description of the rows of z_matrix.

        :param library:
            The MSIClassLibrary (or the path of a library file).
        :param assignment:
            The Assignment of the molecule, made on the rows of z_matrix
            (assign_classes(..., z_matrix=z_matrix) or
            MSIClassLibrary.assign).
        :param z_matrix:
            The z-matrix of the database or of the generator (the generator's
            roots_z_matrix[0] after set_up_the_system), used as given.
        :param labels:
            Optional element labels; they must be the assignment's.
        :param inverse_method:
            'qr' (default) or 'svd' (RowDescription's formula).
        :param couplings:
            Apply the library's couplings (default True).
        :param g7:
            'scale' (default, decision Q8) or 'record': the guard G7 once
            per molecule (imclasslibrary.MSIClassLibrary.resolve).
        :param couplings_off:
            S5d: coupling kinds of the library not applied (default None:
            every kind), e.g. ['two_rotor']. G7 acts per key, and a key
            belongs to one kind, so the other kinds keep their strengths.
        :param twist_energy:
            True: with the twist-energy correction (default False).
        :param contact_energy:
            True: with the contact energy of the library, which must hold it
            (default False).
        """

        if not isinstance(library, MSIClassLibrary):
            library = MSIClassLibrary(library)
        assert_msg_critical(
            isinstance(assignment, Assignment),
            'LibraryRowDescription: an Assignment of the molecule is needed')
        assert_msg_critical(
            z_matrix is not None,
            'LibraryRowDescription: the z-matrix of the database or of the '
            'generator is needed (it is used as given, never rebuilt)')
        given = {key: [tuple(int(a) for a in row) for row in
                       z_matrix.get(key, [])] for key in Z_KEYS}
        assert_msg_critical(
            given == assignment.z_matrix,
            'LibraryRowDescription: the assignment was not made on the rows '
            'of this z-matrix; make it with assign_classes(molecule, '
            'z_matrix=<the z-matrix of the database or generator>)')
        if labels is not None:
            assert_msg_critical(
                [str(x) for x in labels] == list(assignment.labels),
                'LibraryRowDescription: the atom labels are not those of the '
                'assignment')
        assert_msg_critical(
            inverse_method in INVERSE_METHODS,
            f'LibraryRowDescription: inverse_method must be one of '
            f'{INVERSE_METHODS}')
        assert_msg_critical(
            g7 in G7_MODES,
            f'LibraryRowDescription: g7 must be one of {G7_MODES}')

        report = library.resolve(assignment, g7=g7,
                                 contact_energy=contact_energy)
        self.contact_energy = (ContactEnergy(library, assignment)
                               if contact_energy else None)

        self.library_id = library.library_id
        self.library_sha256 = library.content_sha256
        self.assignment_sha256 = assignment.sha256
        self.inverse_method = inverse_method
        self.g7_mode = g7

        self.n_bonds = len(assignment.z_matrix['bonds'])
        self.n_angles = len(assignment.z_matrix['angles'])
        self.n_rows = assignment.n_rows
        self.cls = np.array([row.class_key for row in assignment.rows],
                            dtype=object)
        self.kinds = np.array([row.kind for row in assignment.rows],
                              dtype=object)
        self._torsion = np.isin(self.kinds, TORSION_KINDS)

        self.row_entries = report['rows']
        self.rotor_entries = report['rotors']
        self.member = report['member']['member']
        self.member_info = report['member']
        self.g7 = report['g7']
        self.coupling_entries = report['couplings']
        self.r_angle_floor_at_assignment = report['r_angle_floor_rows']
        self.warnings = [w for w in report['warnings'] if couplings or
                         w not in report['g7']['warnings']]
        self._guard_warned = {item['row']
                              for item in report['r_angle_guard_rows']}
        # answer 2 (c): the R rows where R's floor would act at the geometry
        # of the assignment are warned about by resolve already
        self._floor_warned = {item['row']
                              for item in report['r_angle_floor_rows']}
        self.sources = np.array([r['source'] for r in report['rows']],
                                dtype=object)

        self.family = np.empty(self.n_rows, dtype=object)
        self.n = np.full(self.n_rows, np.nan)
        self.a = np.full(self.n_rows, np.nan)
        self.sin_floor = np.zeros(self.n_rows)
        self.log_weight = np.zeros(self.n_rows)
        self.inv_r0_sq = np.zeros(self.n_rows, dtype=bool)
        for r, entry in enumerate(report['rows']):
            family = entry['family']
            assert_msg_critical(
                family in ROW_FAMILIES and
                ROW_FAMILY_KIND[family] == self.kinds[r],
                f'LibraryRowDescription: row {r} ({self.cls[r]}) has the '
                f'family {family}, not one of its kind')
            self.family[r] = family
            if family == 'bond_power':
                n = float(entry['constants']['n'])
                assert_msg_critical(
                    math.isfinite(n) and n != 0.0,
                    f'LibraryRowDescription: row {r} ({self.cls[r]}): the '
                    f'exponent n = {n} is not a finite non-zero number')
                self.n[r] = n
            elif family == 'angle_mix':
                a = float(entry['constants']['a'])
                assert_msg_critical(
                    math.isfinite(a),
                    f'LibraryRowDescription: row {r} ({self.cls[r]}): the '
                    f'constant a = {a} is not finite')
                self.a[r] = a
                if entry['source'] == 'R':
                    # R's fall-back is R (S3 Verifier M-1): its floor
                    self.sin_floor[r] = R_ANGLE_SIN_FLOOR
            self.log_weight[r] = float(entry['log_weight'])
            self.inv_r0_sq[r] = (entry['weight_base'] == 'inv_r0_sq')

        # rotor groups: the rows lose their own shape and gain the rotor
        # entry's log-weight
        self.rotors = []
        self.in_rotor = np.zeros(self.n_rows, dtype=bool)
        proper = np.flatnonzero(self.kinds == 'proper')
        for entry in report['rotors']:
            rotor = _Rotor(entry)
            assert_msg_critical(
                rotor.family in ROTOR_FAMILY_NAMES and
                rotor.fallback in ROTOR_FAMILY_NAMES + (None,) and
                rotor.deviation in DEVIATION_NAMES,
                f'LibraryRowDescription: the rotor entry of bond '
                f'{list(rotor.bond)} has an unknown form')
            assert_msg_critical(
                len(rotor.rows) > 0 and np.isin(rotor.rows, proper).all() and
                not self.in_rotor[rotor.rows].any() and
                rotor.reference_row in rotor.rows,
                f'LibraryRowDescription: the rotor rows {rotor.rows.tolist()} '
                f'of bond {list(rotor.bond)} are not proper rows of one group')
            self.in_rotor[rotor.rows] = True
            self.log_weight[rotor.rows] += rotor.log_weight
            self.rotors.append(rotor)
        self.groups = [(rotor.rows.copy(), rotor.m) for rotor in self.rotors]

        # the rows of each family outside the rotor groups
        self._forms = []
        for family in ROW_FAMILIES:
            rows = np.flatnonzero((self.family == family) & ~self.in_rotor)
            if len(rows):
                constants = ({'n': self.n[rows]} if family == 'bond_power' else
                             {'a': self.a[rows]} if family == 'angle_mix' else
                             {})
                if family == 'angle_mix' and np.any(self.sin_floor[rows]):
                    constants['sin_floor'] = self.sin_floor[rows]
                self._forms.append((family, rows, constants))

        # the twist-energy correction; two rotors: in place of two_rotor
        self.twist_energy = None
        if twist_energy:
            problems = twist_energy_problems(assignment)
            if problems:
                self.warnings.append('twist energy: not applied, '
                                     + '; '.join(problems))
            else:
                self.twist_energy = TwistEnergy(library, assignment,
                                                self.contact_energy)
                couplings_off = effective_couplings_off(library, assignment,
                                                        couplings_off)

        # couplings (stage S4): the library's entries with the strengths
        # after G7 (resolve); the laws are evaluated at each datapoint
        # S5d: the kinds of couplings_off are left out
        off = sorted({str(k) for k in (couplings_off or [])})
        kinds = list(library.data['couplings']['order'])
        unknown = [k for k in off if k not in kinds]
        assert_msg_critical(
            not unknown,
            f'LibraryRowDescription: couplings_off {unknown} are not coupling '
            f'kinds of {library.library_id} ({kinds})')
        self.couplings_off = off or None
        entries = [e for e in report['couplings']
                   if e['library_kind'] not in off]
        self.couplings = None
        if couplings and entries:
            self.couplings = CouplingTerms(
                entries, [e['constants_g7'] for e in entries],
                self.rotors, assignment.z_matrix, self.n_rows)
        self.couplings_applied = self.couplings is not None
        if not couplings:
            state = 'couplings:off'
        elif off:
            state = (f"couplings:on:g7={g7}:off={','.join(off)}:"
                     + (self.couplings.sha256() if self.couplings is not None
                        else 'none'))
        elif self.couplings is None:
            state = 'couplings:none'
        else:
            state = f'couplings:on:g7={g7}:{self.couplings.sha256()}'
        self.key = ('library', library.content_sha256, assignment.sha256,
                    f'inverse:{inverse_method}', state)
        # S5d: a run-time fall-back chain other than the library's own
        if list(library.chain) != list(library.data['fallback_chain']):
            self.fallback_chain = list(library.chain)
            self.key = self.key + ('chain:' + '>'.join(library.chain),)
        else:
            self.fallback_chain = None
        if self.contact_energy is not None:
            self.key = self.key + (self.contact_energy.key,)

    @classmethod
    def from_molecule(cls, library, molecule, z_matrix, rotatable_bonds=None,
                      rotor_overrides=None, drop_improper_h_dihedrals=False,
                      inverse_method='qr', couplings=True, g7='scale',
                      couplings_off=None, twist_energy=False,
                      contact_energy=False):
        """
        Types the molecule on the given rows and returns its description.

        :param library:
            The MSIClassLibrary (or a library file).
        :param molecule:
            The molecule.
        :param z_matrix:
            The z-matrix of the database or of the generator (needed: the
            rows are used as given, never rebuilt).
        :param rotatable_bonds:
            Optional: the driver's rotatable bonds (0-based; the generator's
            all_rotatable_bonds after set_up_the_system). Default: those of
            the MM force field.
        :param rotor_overrides:
            Optional {bond: m}.
        :param drop_improper_h_dihedrals:
            The generator's setting (recorded).
        :param inverse_method:
            'qr' (default) or 'svd'.
        :param couplings:
            Apply the library's couplings (default True).
        :param g7:
            'scale' (default) or 'record'.
        :param couplings_off, twist_energy, contact_energy:
            See the constructor.
        """

        if not isinstance(library, MSIClassLibrary):
            library = MSIClassLibrary(library)
        assert_msg_critical(
            z_matrix is not None,
            'LibraryRowDescription.from_molecule: the z-matrix of the '
            'database or of the generator is needed')
        assignment = library.assign(molecule, rotor_overrides, z_matrix,
                                    drop_improper_h_dihedrals,
                                    rotatable_bonds)
        return cls(library, assignment, z_matrix, molecule.get_labels(),
                   inverse_method=inverse_method, couplings=couplings, g7=g7,
                   couplings_off=couplings_off, twist_energy=twist_energy,
                   contact_energy=contact_energy)

    # -------------------------------------------------------------- per datapoint

    def weights(self, p0):
        """The pseudo-inverse weights of the rows at the plain values p0."""

        p0 = np.asarray(p0, dtype=np.float64)
        base = np.ones(self.n_rows)
        base[self.inv_r0_sq] = 1.0 / p0[self.inv_r0_sq]**2
        return np.exp(self.log_weight) * base

    def curvature(self, p0):
        """
        The curvatures d''(p0) of the row shapes (0 for the rows of rotor
        groups: their curvature is the collective one, rotor_curvature).
        """

        p0 = np.asarray(p0, dtype=np.float64)
        k = np.zeros(self.n_rows)
        for family, rows, constants in self._forms:
            k[rows] = row_curvature(family, p0[rows], constants)
        return k

    def rotor_curvature(self, p0):
        """F''(0) of every rotor group at the datapoint (0 for the fall-back
        form)."""

        out = np.zeros(len(self.rotors))
        for i, rotor in enumerate(self.rotors):
            phi0 = float(p0[rotor.reference_row])
            out[i] = rotor_curvature(rotor.form(phi0), phi0, rotor.m)
        return out

    def rotor_forms(self, p0):
        """The form of every rotor group at the datapoint (its family or
        its fall-back)."""

        return [rotor.form(float(p0[rotor.reference_row]))
                for rotor in self.rotors]

    def displacement(self, p, p0):
        """
        d and dd/dp of the rows taken one by one at the plain values p
        (bonds in bohr, angles and dihedrals in radian); the rows of rotor
        groups are 0 and 1 here and are filled in by potential.
        """

        p0 = np.asarray(p0, dtype=np.float64)
        delta = np.asarray(p, dtype=np.float64) - p0
        delta[self._torsion] = _wrap(delta[self._torsion])
        d = np.zeros(self.n_rows)
        chain = np.ones(self.n_rows)
        for family, rows, constants in self._forms:
            d[rows], chain[rows] = row_value_slope(family, delta[rows],
                                                   p0[rows], constants)
        return d, chain

    def rotor_displacement(self, p, p0):
        """
        The collective part of every rotor group at p: [(rows, d of the rows,
        own, shared, F'(dtau), dtau, F(dtau), form)], where d_k = dev_k + F,
        and the derivative of d_k by dphi_j is own_k delta_kj
        + (shared_k + F')/n (module docstring).
        """

        out = []
        p = np.asarray(p, dtype=np.float64)
        p0 = np.asarray(p0, dtype=np.float64)
        for rotor in self.rotors:
            rows = rotor.rows
            dphi = _wrap(p[rows] - p0[rows])
            if rotor.unwrap:
                centre = math.atan2(np.sin(dphi).mean(), np.cos(dphi).mean())
                dphi = dphi + 2.0 * np.pi * np.round(
                    (centre - dphi) / (2.0 * np.pi))
            dtau = float(dphi.mean())
            phi0 = float(p0[rotor.reference_row])
            form = rotor.form(phi0)
            f, df = rotor_value_slope(form, dtau, phi0, rotor.m)
            if rotor.deviation == 'b1':
                dev = 2.0 * np.sin(0.5 * dphi) - 2.0 * math.sin(0.5 * dtau)
                own = np.cos(0.5 * dphi)
                shared = np.full(len(rows), -math.cos(0.5 * dtau))
            else:
                dev = 2.0 * np.sin(0.5 * (dphi - dtau))
                own = np.cos(0.5 * (dphi - dtau))
                shared = -own
            out.append((rows, dev + f, own, shared, df, dtau, f, form))
        return out

    def full_displacement(self, p, p0):
        """d of every row at p, rotor rows included (for checks)."""

        d, _ = self.displacement(p, p0)
        for rows, d_rows, *_ in self.rotor_displacement(p, p0):
            d[rows] = d_rows
        return d

    def r_angle_guard_rows(self, p0):
        """
        The angle_mix rows of library classes (not on the R link) with
        a != 0 whose sin(p0) is below R's floor 0.2: the format's angle_mix
        divides by sin t0 there, R would divide by 0.2 (S3 Verifier M-1;
        warned about in describe and by internal_derivatives).
        """

        p0 = np.asarray(p0, dtype=np.float64)
        rows = np.flatnonzero((self.family == 'angle_mix') &
                              (np.nan_to_num(self.a) != 0.0) &
                              (self.sources != 'R'))
        return [int(r) for r in rows if np.sin(p0[r]) < R_ANGLE_SIN_FLOOR]

    def r_angle_floor_rows(self, p0):
        """The angle rows on the R link with a != 0 where R's floor would act
        (sin(p0) < 0.2; R divides by 0.2 there): they take the plain angle
        shape t - t0 at this datapoint (answer 2 (c))."""

        p0 = np.asarray(p0, dtype=np.float64)
        rows = np.flatnonzero((self.sin_floor > 0.0) &
                              (np.nan_to_num(self.a) != 0.0))
        return [int(r) for r in rows if np.sin(p0[r]) < self.sin_floor[r]]

    def _warn_angle_guard(self, p0):
        """A warning for every library-class row that falls below R's floor
        at a datapoint, and for every R row that takes the plain angle shape
        there (answer 2 (c)); once per row."""

        for r in self.r_angle_guard_rows(p0):
            if r in self._guard_warned:
                continue
            self._guard_warned.add(r)
            self.warnings.append(
                f'angle row {r} ({self.cls[r]}): sin t0 = {np.sin(p0[r]):.3g} '
                f'at a datapoint is below R\'s floor {R_ANGLE_SIN_FLOOR}: the '
                'library\'s angle_mix divides by sin t0 there')
        for r in self.r_angle_floor_rows(p0):
            if r in self._floor_warned:
                continue
            self._floor_warned.add(r)
            self.warnings.append(
                f'angle row {r} ({self.cls[r]}, R link): sin t0 = '
                f'{np.sin(p0[r]):.3g} at a datapoint is below R\'s floor '
                f'{R_ANGLE_SIN_FLOOR}: the plain angle shape t - t0 is used '
                'there (R would divide by the floor)')

    def inverse(self, p0, b_matrix, method=None):
        """
        L = (S B)^+ S truncated at the physical rank, the rank, and the
        condition of S B at that rank. Rank rule and rank guard are
        RowDescription's: the rank of the unweighted B (singular values above
        1e-8 times the largest), at most 3N - 6; the weighted B must resolve
        it (condition <= 1e10, gap s[rank]/s[rank-1] <= 1e-6).

        :param method:
            'qr' (V (S B V)^+ S with the row space V of the unweighted B and
            a QR factorisation) or 'svd' (RowDescription's formula); default
            the description's inverse_method.
        """

        method = self.inverse_method if method is None else method
        assert_msg_critical(
            method in INVERSE_METHODS,
            f'LibraryRowDescription: unknown inverse method {method}')
        n_atoms = b_matrix.shape[1] // 3
        weight = self.weights(p0)
        _, sv, vt0 = np.linalg.svd(b_matrix, full_matrices=False)
        rank = min(max(3 * n_atoms - 6, 1), int(np.sum(sv > 1.0e-8 * sv[0])))
        if method == 'svd':
            u, s, vt = np.linalg.svd(weight[:, None] * b_matrix,
                                     full_matrices=False)
        else:
            s = np.linalg.svd(weight[:, None] * b_matrix, compute_uv=False)
        resolved = (s[0] / s[rank - 1] <= 1.0e10 and
                    (rank == len(s) or s[rank] / s[rank - 1] <= 1.0e-6))
        if not resolved:
            assert_msg_critical(False,
                                self._rank_message(p0, b_matrix, sv, rank, s))
        if method == 'svd':
            inverse = ((vt[:rank].T / s[:rank]) @ u[:, :rank].T) * weight[None, :]
        else:
            basis = vt0[:rank].T
            q, tri = np.linalg.qr(weight[:, None] * (b_matrix @ basis))
            inverse = (basis @ np.linalg.solve(tri, q.T)) * weight[None, :]
        return inverse, rank, float(s[0] / s[rank - 1])

    def _rank_message(self, p0, b_matrix, sv, rank, s):
        """
        The text of a failed rank guard (S3 Verifier L-d): it names the
        geometry when the unweighted B-matrix has the same problem or an
        angle row is near linear, else the library's weights.
        """

        condition = s[0] / s[rank - 1]
        geometry = (sv[0] / sv[rank - 1] > 1.0e10 or
                    (rank < len(sv) and sv[rank] / sv[rank - 1] > 1.0e-6))
        p0 = np.asarray(p0, dtype=np.float64)
        angles = [int(r) for r in np.flatnonzero(self.kinds == 'angle')
                  if math.sin(float(p0[r])) < 1.0e-3]
        head = (f'LibraryRowDescription: the rank {rank} of the weighted '
                f'B-matrix is not resolved (condition {condition:.1e}); ')
        if geometry or angles:
            names = ', '.join(f'{r} ({self.cls[r]}, '
                              f'{math.degrees(float(p0[r])):.4f} deg)'
                              for r in angles)
            return (head + 'the geometry makes it ill-defined: the unweighted '
                    'B-matrix ' + ('has the same problem' if geometry else
                                   'is resolved') +
                    (f'; near-linear angle rows: {names}' if angles else '') +
                    ' (a linear angle has no well-defined angle row).')
        return (head + f'the weights of library {self.library_id} make the '
                'transformation ill-defined.')

    def curvature_matrix(self, p0, b_matrix, b2_matrix, g):
        """
        K = sum_k g_k (B2_k + kappa_k b_k b_k^T)
            + sum_I (sum_{k in I} g_k) kappa_I beta_I beta_I^T
            + K_coupling (stage S4, coupling_curvature).
        """

        k = self.curvature(p0)
        matrix = np.einsum('q,qij->ij', g, b2_matrix, optimize=True)
        bent = np.flatnonzero(k != 0.0)
        matrix += np.einsum('q,qi,qj->ij', g[bent] * k[bent], b_matrix[bent],
                            b_matrix[bent], optimize=True)
        for rotor, kappa in zip(self.rotors, self.rotor_curvature(p0)):
            if kappa != 0.0:
                beta = b_matrix[rotor.rows].mean(axis=0)
                matrix += g[rotor.rows].sum() * kappa * np.outer(beta, beta)
        if self.couplings is not None and self.couplings.active(p0):
            matrix += self.couplings.curvature(p0, b_matrix, g)
        return matrix

    # -------------------------------------------------------------- couplings

    def coupling_strengths(self, p0):
        """
        The strength of every coupling entry at the datapoint p0 (after G7
        and the laws), in the order of coupling_entries; NaN where an entry
        is off (two-rotor option 'off'); [] without couplings.
        """

        if self.couplings is None:
            return []
        p0 = np.asarray(p0, dtype=np.float64)
        kappa = iter(self.couplings.pair_kappa(p0))
        out = []
        for term in self.couplings.terms:
            if term.kind == 'pair':
                out.append(float(next(kappa)))
                continue
            k, off = self.couplings.term_strength(term, p0)
            out.append(math.nan if off else float(k))
        return out

    def coupling_curvature(self, p0, b_matrix, g):
        """K_coupling at the datapoint p0 in the coordinates of b_matrix (0
        without couplings)."""

        n3 = b_matrix.shape[1]
        if self.couplings is None:
            return np.zeros((n3, n3))
        return self.couplings.curvature(np.asarray(p0, dtype=np.float64),
                                        b_matrix, g)

    @staticmethod
    def _states(collective):
        return [(dtau, f, df) for _, _, _, _, df, dtau, f, _ in collective]

    def coupling_increments(self, p, p0):
        """Delta (R,) of every coupling at the plain values p (datapoint
        p0); zeros without couplings."""

        if self.couplings is None:
            return np.zeros(self.n_rows)
        p, p0 = (np.asarray(x, dtype=np.float64) for x in (p, p0))
        d, _ = self.displacement(p, p0)
        collective = self.rotor_displacement(p, p0)
        return self.couplings.increments(p0, self._states(collective), d)[0]

    def increment_jacobian(self, p, p0):
        """dDelta_r/dp_s (R, R) of the couplings at the plain values p
        (datapoint p0), analytic (the chain rule of potential)."""

        out = np.zeros((self.n_rows, self.n_rows))
        if self.couplings is None:
            return out
        p, p0 = (np.asarray(x, dtype=np.float64) for x in (p, p0))
        d, chain = self.displacement(p, p0)
        collective = self.rotor_displacement(p, p0)
        _, derivatives, ku, pair = self.couplings.increments(
            p0, self._states(collective), d)
        for targets, parts in derivatives:
            for i, c in parts.items():
                rows = self.rotors[i].rows
                for t, slope in zip(targets, np.broadcast_to(c, len(targets))):
                    out[t, rows] += slope / len(rows)
        if pair is not None:
            n = self.couplings.n_block
            out[:n, :n] += np.diag(chain[:n] * ku)
            out[:n, :n] += (d[:n, None] * pair) * chain[None, :n]
        return out

    def internal_derivatives(self, p0, b_matrix, b2_matrix, gradient, hessian):
        """
        Returns g and H of a datapoint in the rows of this description
        (module docstring, path A with the collective rotor term).

        :param p0:
            The plain internal coordinates of the datapoint.
        :param b_matrix:
            The B-matrix with bonds in r, in the metric of gradient and
            hessian.
        :param b2_matrix:
            The second derivatives of the coordinates, in the same metric.
        :param gradient:
            The Cartesian gradient (mass-weighted if the database is).
        :param hessian:
            The Cartesian Hessian (mass-weighted if the database is).
        """

        p0 = np.asarray(p0, dtype=np.float64)
        self._warn_angle_guard(p0)
        inverse, _, _ = self.inverse(p0, b_matrix)
        g = inverse.T @ np.asarray(gradient, dtype=np.float64).reshape(-1)
        residual = (0.5 * (hessian + hessian.T) -
                    self.curvature_matrix(p0, b_matrix, b2_matrix, g))
        h = inverse.T @ residual @ inverse
        return g, 0.5 * (h + h.T)

    def group_sums(self, g, hessian):
        """Not needed by this description (the collective term is
        evaluated directly in potential)."""

        return ()

    def potential(self, energy, g, hessian, sums, p, p0, b_matrix,
                  rotor_form=None, window_deg=None):
        """
        Returns the Taylor model of one datapoint: the energy, its gradient
        B^T dT/dp with respect to the coordinates of b_matrix, and dT/dp (all
        rows, the collective rotor terms included). rotor_form and
        window_deg of the driver are not used: the rotor groups of the
        library decide. With couplings that act at the datapoint the model
        is evaluated at d + Delta (imlibrarycouplings), with the chain rule
        through the increments. With a fitted twist energy its correction is
        added (imtwistenergy).

        :param energy, g, hessian:
            E0, g and H of the datapoint in the rows of this description.
        :param sums:
            group_sums(g, hessian) (not used).
        :param p, p0:
            The plain internal coordinates at the current geometry and at the
            datapoint.
        :param b_matrix:
            The B-matrix (bonds in r) at the current geometry.
        """

        d, chain = self.displacement(p, p0)
        collective = self.rotor_displacement(p, p0)
        coupled = self.couplings
        strengths, pair = None, None
        if coupled is not None:
            strengths, pair = coupled.strengths(p0), coupled.pair_matrix(p0)
            if not strengths and pair is None:
                coupled = None
        if coupled is not None:
            # the increments at this geometry, from the shaped displacements
            # of the bond and angle rows before any increment
            u = d.copy()
            inc, derivatives, ku, pair = coupled.increments(
                p0, self._states(collective), u, strengths, pair)
        for rows, d_rows, *_ in collective:
            d[rows] = d_rows
        if coupled is not None:
            d = d + inc
        hd = hessian @ d
        slope = g + hd
        internal = slope * chain
        for rows, _, own, shared, df, *_ in collective:
            s = slope[rows]
            internal[rows] = s * own + (s @ shared + df * s.sum()) / len(rows)
        if coupled is not None:
            for targets, parts in derivatives:
                total = slope[targets].sum()
                for i, c in parts.items():
                    rows = self.rotors[i].rows
                    # one slope for all target rows, or one per row
                    # (methyl_shift)
                    value = total * c if np.ndim(c) == 0 else slope[targets] @ c
                    internal[rows] += value / len(rows)
            if pair is not None:
                n = coupled.n_block
                internal[:n] += chain[:n] * (slope[:n] * ku +
                                             pair.T @ (slope[:n] * u[:n]))
        twist = self.twist_energy
        if twist is not None and twist.coefficients is not None:
            extra, by_twist = twist.correction(p0, self._states(collective),
                                               self.rotor_curvature(p0))
            energy = energy + extra
            for (rows, *_), value in zip(collective, by_twist):
                internal[rows] += value / len(rows)
        return energy + d @ g + 0.5 * d @ hd, b_matrix.T @ internal, internal
