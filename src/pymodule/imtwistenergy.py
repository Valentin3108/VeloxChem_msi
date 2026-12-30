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
The twist-energy correction of an MSI class library (setting
description_twist_energy, default False): the energy of a rotation between
the datapoints, from the datapoints themselves, with the library's values as
the starting guess.

A datapoint at the twist phi0 describes the energy V along the twist with its
rotor coordinate F(tau) (imlibraryrowdescription) up to second order. The rest
of V is added to the energy of its Taylor model:

    Delta_E(tau) = V(phi0 + tau) - V(phi0) - a.F - 1/2 F.B.F
    a_i  = dV/dphi_i (phi0)
    B_ij = d2V/dphi_i dphi_j (phi0) - delta_ij a_i F_i''(0)

F(0) = 0 and F'(0) = 1, so Delta_E, its slope and its curvature are 0 at the
datapoint: energy, gradient and Hessian of every datapoint stay exact for any
V, g and H of the datapoint do not change, and the description key does not
depend on V. The part of V that F describes already (cos m phi) drops out
where F is linear in it.

    phi_i   the mean twist of rotor i: its reference torsion plus the mean
            deviation of its torsions from it, taken modulo pi (planar ends)
    V       sum_i sum_k a_ik cos(k phi_i), k = 1 to 6, only even k if the two
            substituents of one end are equivalent (colour refinement of the
            bond graph); with exactly two rotors also
            cos(k phi_1) cos(l phi_2) and sin(k phi_1) sin(l phi_2), k, l = 1, 2

V is fitted to the datapoints of the driver (TwistEnergy.update, again
whenever its list of datapoints changes) by a linear least-squares fit with a
prior (Bayesian regression). Data of every datapoint: its energy, and the
slope and curvature of the relaxed energy along the twist from its own
gradient and Hessian (relaxed_jet: the minimum over every other coordinate at
fixed twist, second order). No other QM data are used. Prior of a coefficient:
the library's value (block 'twist_energy', by the bond class of the rotor and
its crowding), else 0 with a width of 4/k^2 kcal/mol (mixed terms always 0,
2/(k+l)^2). Few datapoints: the library decides; later the datapoints do.

    crowding  the number of the rotor's neighbours (the substituents of its
              two ends) with three heavy neighbours: ortho substituents and
              fused rings next to the bond
    side      +1, -1 or 0: the sign of the odd k, that of the rotor's own row
              in the kind rotation_shift (Assignment.rotation_entries, role
              axis); 0 where an end has no main substituent, and the library's
              odd values are not used

With exactly two rotors the mixed terms replace the library's coupling kind
two_rotor, which is switched off (effective_couplings_off). With three or
more there are no mixed terms and two_rotor stays.

Not applied (twist_energy_problems, a warning, the whole molecule): a rotor
with an end of more than two substituents or a periodicity other than 1 and
2. The energies of the datapoints depend on such a rotor too, and V does not
describe it.

A datapoint informs V only if it is near the relaxed path: its energy at most
RELAXATION_LIMIT above the estimated minimum at its twist, and a Hessian with
a minimum there. A snapshot of a dynamics is not; its thermal energy would
enter V. Its own model stays exact.

misfit is the rms residual of the fit in units of the data widths. Above
MISFIT_WARNING a warning is given. It is a hint only: of 97 databases of 24
hydrocarbons it named 4 of the 22 that the correction made worse (by more
than 10 % in energy) and 7 of the other 75.
What decides is the energy error with and without the correction, which every
QM check of a construction logs (imlibraryworkflow.twist_energy_check).

Tested on 24 hydrocarbons with one or two planar-ended rotors (GFN2-xTB
data): playground/hydrocarbon_laws/k2_rotation_shift/twist_energy of the
study. Forces do not change much; crowded rotors gain less, and some lose.

Units: bohr, radian, hartree; the coefficients of the library block and of
the reports are in kcal/mol. No QM anywhere in this module.
"""

import math

import numpy as np

from .errorhandler import assert_msg_critical
from .veloxchemlib import hartree_in_kcalpermol

K_MAX = 6
MIXED_ORDERS = (1, 2)
# prior widths (kcal/mol) of the coefficients the library does not hold
SINGLE_WIDTH = 4.0
MIXED_WIDTH = 2.0
OFFSET_WIDTH = 50.0
# widths of the data: energy (kcal/mol), slope (per rad), curvature (per rad^2)
ENERGY_WIDTH = 0.02
SLOPE_WIDTH = 0.1
CURVATURE_WIDTH = 0.5
# kcal/mol above the minimum at the datapoint's twist
RELAXATION_LIMIT = 2.0
MISFIT_WARNING = 5.0
MIXED_KIND = 'two_rotor'
_CACHE_LIMIT = 4096


def _wrap(x):
    return (np.asarray(x, dtype=np.float64) + np.pi) % (2.0 * np.pi) - np.pi


# ------------------------------------------------------------------ the rotors

def _neighbours(assignment):
    out = [set() for _ in assignment.labels]
    for i, j in assignment.z_matrix['bonds']:
        out[int(i)].add(int(j))
        out[int(j)].add(int(i))
    return out


def equivalent_atoms(assignment):
    """
    A number per atom, equal for atoms that colour refinement of the bond
    graph (elements, then the multiset of the neighbours' colours) does not
    tell apart.
    """

    near = _neighbours(assignment)

    def numbered(keys):
        order = {key: n for n, key in enumerate(sorted(set(keys)))}
        return [order[key] for key in keys]

    colour = numbered([str(x) for x in assignment.labels])
    while True:
        refined = numbered([(colour[i], tuple(sorted(colour[j] for j in atoms)))
                            for i, atoms in enumerate(near)])
        if len(set(refined)) == len(set(colour)):
            return refined
        colour = refined


def twist_energy_problems(assignment):
    """Why the correction can not be applied to a molecule (a list of texts;
    empty: it can)."""

    if not assignment.rotors:
        return ['the molecule has no rotor group']
    skipped = assignment.rotation_skipped()
    if skipped:
        return [f'the rotors {skipped} have an end with more than two '
                'substituents or a periodicity other than 1 and 2']
    return []


def effective_couplings_off(library, assignment, couplings_off):
    """
    couplings_off (a list of kinds or None) of a description with the
    correction: two_rotor is added for a molecule with exactly two rotors,
    whose mixed terms replace it.
    """

    off = sorted({str(k) for k in (couplings_off or [])})
    if (len(assignment.rotors) == 2 and not twist_energy_problems(assignment)
            and MIXED_KIND in library.data['couplings']['order']):
        off = sorted(set(off) | {MIXED_KIND})
    return off or None


def rotor_records(assignment):
    """
    What the correction needs of every rotor group, in the order of
    assignment.rotors: a list of dicts {'bond', 'rows', 'reference_row',
    'class' (of the bond row), 'crowding', 'side', 'even'} (module docstring).
    """

    near = _neighbours(assignment)
    colour = equivalent_atoms(assignment)
    side = {tuple(e['rotor']): float(e['row_features']['side'])
            for e in assignment.rotation_entries() if e['role'] == 'axis'}
    out = []
    for group in assignment.rotors:
        bond = tuple(int(a) for a in group.bond)
        ends = assignment.rotor_substituents(group)
        crowding = sum(
            sum(assignment.labels[n] != 'H' for n in near[atom]) == 3
            for atoms in ends.values() for atom in atoms
            if assignment.labels[atom] != 'H')
        out.append({
            'bond': list(bond), 'rows': sorted(int(r) for r in group.rows),
            'reference_row': int(group.reference_row),
            'class': assignment.rotor_class(group), 'crowding': int(crowding),
            'side': side[bond],
            'even': any(len(atoms) == 2 and colour[atoms[0]] == colour[atoms[1]]
                        for atoms in ends.values())})
    return out


# ------------------------------------------------------------------ one datapoint

def relaxed_jet(coordinates, gradient, hessian, slopes, curvatures):
    """
    Slope and curvature of the relaxed energy along the twists at a geometry:
    the minimum of g.u + u.H.u/2 over the displacements u (without rigid
    motions) at given twists, whose own curvature enters through the Lagrange
    multipliers.

    :param coordinates:
        The geometry (N, 3) in bohr.
    :param gradient, hessian:
        The Cartesian gradient (3N,) and Hessian (3N, 3N), not mass-weighted.
    :param slopes:
        d phi_i / dx of every twist, (R, 3N).
    :param curvatures:
        d2 phi_i / dx dx of every twist, (R, 3N, 3N).

    :return:
        (slope (R,), curvature (R, R), relaxation): in hartree and radian;
        relaxation is the energy of the geometry above the minimum at its
        twists, inf where the Hessian has none.
    """

    x = np.asarray(coordinates, dtype=np.float64).reshape(-1, 3)
    n_atoms, n_rotors = len(x), len(slopes)
    centred = x - x.mean(axis=0)
    rigid = np.array([np.tile(e, n_atoms) for e in np.eye(3)] +
                     [np.cross(e, centred).reshape(-1) for e in np.eye(3)])
    basis = np.linalg.svd(rigid.T, full_matrices=True)[0][:, 6:]
    g = basis.T @ np.asarray(gradient, dtype=np.float64).reshape(-1)
    h = np.asarray(hessian, dtype=np.float64)
    h = basis.T @ (0.5 * (h + h.T)) @ basis
    j = np.asarray(slopes, dtype=np.float64) @ basis
    c = np.array([basis.T @ (0.5 * (m + m.T)) @ basis for m in curvatures])
    slope = np.zeros(n_rotors)
    for _ in range(4):
        effective = h - np.einsum('i,iab->ab', slope, c)
        solved = np.linalg.solve(effective, np.column_stack([g, j.T]))
        curvature = np.linalg.inv(j @ solved[:, 1:])
        slope = curvature @ (j @ solved[:, 0])
    across = np.linalg.svd(j, full_matrices=True)[2][n_rotors:].T
    effective = across.T @ (h - np.einsum('i,iab->ab', slope, c)) @ across
    values, vectors = np.linalg.eigh(effective)
    if len(values) and values[0] <= 0.0:
        relaxation = math.inf
    else:
        relaxation = float(0.5 * np.sum((vectors.T @ (across.T @ g))**2 /
                                        values))
    return slope, 0.5 * (curvature + curvature.T), relaxation


# ------------------------------------------------------------------ the correction

class TwistEnergy:
    """
    The twist-energy correction of one molecule (module docstring).

    Instance variables
        - records: the rotors (rotor_records), each with 'source' ('library'
          or 'datapoints') and 'support' (fit molecules of the library's
          value).
        - terms: the terms of V, ('single', rotor, k), ('cos', k, l) or
          ('sin', k, l).
        - prior_mean, prior_width: per term, kcal/mol.
        - coefficients: of V, per term, kcal/mol (None before the first fit).
        - misfit: rms residual of the last fit in units of the data widths.
        - n_points, n_used, left_out: the datapoints of the last fit, how
          many informed it, and the labels of the others.
        - n_fits: how often V was fitted.
    """

    def __init__(self, library, assignment, contact_energy=None):
        """
        :param library:
            The MSIClassLibrary.
        :param assignment:
            The Assignment of the molecule (twist_energy_problems empty).
        :param contact_energy:
            The ContactEnergy of the molecule (imcontactenergy) or None: V is
            then fitted to the datapoints without it, as the models are.
        """

        problems = twist_energy_problems(assignment)
        assert_msg_critical(not problems, 'TwistEnergy: ' + '; '.join(problems))
        self.records = rotor_records(assignment)
        self.n_rotors = len(self.records)
        self.contact_energy = contact_energy
        self._jet_key = ('twist-jet', assignment.sha256)
        if contact_energy is not None:
            self._jet_key += (library.content_sha256, contact_energy.key)

        singles = [(i, k) for i, r in enumerate(self.records)
                   for k in range(1, K_MAX + 1) if not (r['even'] and k % 2)]
        mixed = []
        if self.n_rotors == 2:
            mixed = [(sine, k, l) for sine in (0, 1) for k in MIXED_ORDERS
                     for l in MIXED_ORDERS
                     if not (self.records[0]['even'] and k % 2) and
                     not (self.records[1]['even'] and l % 2)]
        self.terms = ([('single', i, k) for i, k in singles] +
                      [(('cos', 'sin')[s], k, l) for s, k, l in mixed])
        self._single = np.array(singles, dtype=int).reshape(-1, 2)
        self._mixed = np.array(mixed, dtype=int).reshape(-1, 3)
        self._set_prior(library)

        self.coefficients = None
        self.misfit = None
        self.n_points = self.n_used = self.n_fits = 0
        self.left_out = []
        self._points = None
        self._anchors = {}

    def _set_prior(self, library):
        mean, width = [], []
        for record in self.records:
            entry = library.lookup_twist_energy(record['class'],
                                                record['crowding'])
            record['source'] = 'datapoints' if entry is None else 'library'
            record['support'] = 0 if entry is None else int(entry['support'])
            record['_terms'] = {} if entry is None else entry['terms']
        for kind, a, b in self.terms:
            if kind != 'single':
                mean.append(0.0)
                width.append(MIXED_WIDTH / (a + b)**2)
                continue
            value = self.records[a]['_terms'].get(str(b), {})
            side = self.records[a]['side']
            if b % 2 and side == 0.0:
                # the sign of an odd term is not known here
                mean.append(0.0)
                width.append(value.get('width_no_side', SINGLE_WIDTH / b**2))
            elif 'mean' in value:
                mean.append(value['mean'] * (side if b % 2 else 1.0))
                width.append(value['width'])
            else:
                mean.append(0.0)
                width.append(SINGLE_WIDTH / b**2)
        for record in self.records:
            del record['_terms']
        self.prior_mean = np.array(mean, dtype=np.float64)
        self.prior_width = np.array(width, dtype=np.float64)

    # ---------------------------------------------------------- the series V

    def design(self, phi, derivative=()):
        """The terms of V at the twists phi (R,), differentiated once by
        every rotor index in derivative: (n_terms,)."""

        def harmonic(k, x, n, sine=0):
            return k**n * np.cos(k * x + 0.5 * np.pi * (n - sine))

        rotor, k = self._single.T
        n = len(derivative)
        out = harmonic(k, np.asarray(phi)[rotor], n)
        for q in derivative:
            out = np.where(rotor == q, out, 0.0)
        if len(self._mixed):
            sine, k, l = self._mixed.T
            first = sum(1 for q in derivative if q == 0)
            out = np.concatenate([out, harmonic(k, phi[0], first, sine) *
                                  harmonic(l, phi[1], n - first, sine)])
        return out

    def energy(self, phi):
        """V at the twists phi (R,), kcal/mol (its zero is arbitrary)."""

        return float(self.design(phi) @ self.coefficients)

    def twists(self, p):
        """The mean twist of every rotor at the plain internal coordinates p
        (all rows): (R,)."""

        out = np.zeros(self.n_rotors)
        for i, record in enumerate(self.records):
            reference = float(p[record['reference_row']])
            off = _wrap(np.asarray(p)[record['rows']] - reference)
            out[i] = reference + (off - np.pi * np.round(off / np.pi)).mean()
        return out

    # ---------------------------------------------------------- the fit

    def jet(self, point):
        """
        (twists, energy, slope, curvature, relaxation) of an
        InterpolationDatapoint, kcal/mol and radian, from its stored
        Cartesian data (relaxed_jet), without the contact energy if the
        description has one; kept on the datapoint (attribute
        twist_jet, never written to the database).
        """

        kept = getattr(point, 'twist_jet', None)
        if kept is not None and kept[0] == self._jet_key:
            return kept[1]
        if point.internal_coordinates is None:
            point.define_internal_coordinates()
        x = np.asarray(point.cartesian_coordinates,
                       dtype=np.float64).reshape(-1)
        n = len(x)
        values = np.zeros(len(point.internal_coordinates))
        slopes = np.zeros((self.n_rotors, n))
        curvatures = np.zeros((self.n_rotors, n, n))
        for i, record in enumerate(self.records):
            for row in record['rows']:
                q = point.internal_coordinates[row]
                values[row] = q.value(x)
                slopes[i] += q.derivative(x).reshape(-1) / len(record['rows'])
                curvatures[i] += (q.second_derivative(x).reshape(n, n) /
                                  len(record['rows']))
        energy, g, h = float(point.energy), point.gradient, point.hessian
        if self.contact_energy is not None:
            contact, g, h = self.contact_energy.rest_of(point)
            energy -= contact
        g = np.asarray(g, dtype=np.float64).reshape(-1)
        h = np.asarray(h, dtype=np.float64).reshape(n, n)
        if point.inv_sqrt_masses is not None:
            w = np.asarray(point.inv_sqrt_masses, dtype=np.float64).reshape(-1)
            g, h = g / w, h / w[:, None] / w[None, :]
        to_kcal = hartree_in_kcalpermol()
        try:
            slope, curvature, relaxation = relaxed_jet(x, g, h, slopes,
                                                       curvatures)
        except np.linalg.LinAlgError:
            slope = np.zeros(self.n_rotors)
            curvature = np.zeros((self.n_rotors, self.n_rotors))
            relaxation = math.inf
        jet = (self.twists(values), energy * to_kcal,
               slope * to_kcal, curvature * to_kcal, relaxation * to_kcal)
        point.twist_jet = (self._jet_key, jet)
        return jet

    def update(self, points):
        """
        Fits V to the datapoints if they are not those of the last fit.

        :param points:
            The InterpolationDatapoints of the driver (None: none).

        :return:
            True if V was fitted.
        """

        points = tuple(points or ())
        if (self._points is not None and len(points) == len(self._points) and
                all(a is b for a, b in zip(points, self._points))):
            return False
        self._points = points
        self._anchors = {}
        jets, self.left_out = [], []
        for number, point in enumerate(points):
            jet = self.jet(point)
            usable = (jet[4] <= RELAXATION_LIMIT and
                      all(np.all(np.isfinite(x)) for x in jet))
            if usable:
                jets.append(jet)
            else:
                label = getattr(point, 'point_label', None)
                self.left_out.append(str(label or f'number {number + 1}'))
        self.n_points, self.n_used = len(points), len(jets)
        self.n_fits += 1

        # rows: the prior, the offset of the energies, then the data
        n = len(self.terms)
        a = [np.diag(np.append(1.0 / self.prior_width, 1.0 / OFFSET_WIDTH))]
        y = [np.append(self.prior_mean / self.prior_width, 0.0)]
        lowest = min((jet[1] for jet in jets), default=0.0)

        def add(row, offset, value, width):
            a.append(np.append(row, offset)[None, :] / width)
            y.append(np.array([value / width]))

        for phi, energy, slope, curvature, _ in jets:
            add(self.design(phi), 1.0, energy - lowest, ENERGY_WIDTH)
            for i in range(self.n_rotors):
                add(self.design(phi, (i,)), 0.0, slope[i], SLOPE_WIDTH)
                for j in range(i, self.n_rotors):
                    add(self.design(phi, (i, j)), 0.0, curvature[i, j],
                        CURVATURE_WIDTH)
        a, y = np.concatenate(a), np.concatenate(y)
        solution = np.linalg.lstsq(a, y, rcond=None)[0]
        self.coefficients = solution[:n]
        residual = a[n + 1:] @ solution - y[n + 1:]
        self.misfit = (float(np.sqrt(np.mean(residual**2))) if len(residual)
                       else 0.0)
        return True

    # ---------------------------------------------------------- the model

    def correction(self, p0, states, curvatures):
        """
        Delta_E and its derivatives by the collective rotations at one
        geometry, for the model of one datapoint.

        :param p0:
            The plain internal coordinates of the datapoint.
        :param states:
            [(dtau, F(dtau), F'(dtau))] of every rotor.
        :param curvatures:
            F''(0) of every rotor at the datapoint.

        :return:
            (Delta_E in hartree, d Delta_E / d dtau in hartree/radian (R,)).
        """

        kept = self._anchors.get(id(p0))
        if kept is None or kept[0] is not p0:
            phi0 = self.twists(p0)
            rotors = range(self.n_rotors)
            slope = np.array([self.design(phi0, (i,)) @ self.coefficients
                              for i in rotors])
            second = np.array([[self.design(phi0, (i, j)) @ self.coefficients
                                for j in rotors] for i in rotors])
            second -= np.diag(slope * np.asarray(curvatures, dtype=np.float64))
            if len(self._anchors) >= _CACHE_LIMIT:
                self._anchors = {}
            kept = (p0, phi0, self.energy(phi0), slope, second)
            self._anchors[id(p0)] = kept
        _, phi0, v0, slope, second = kept
        dtau, f, df = np.array(states, dtype=np.float64).T
        phi = phi0 + dtau
        bent = second @ f
        energy = self.energy(phi) - v0 - f @ slope - 0.5 * f @ bent
        derivative = np.array([self.design(phi, (i,)) @ self.coefficients
                               for i in range(self.n_rotors)])
        derivative -= df * (slope + bent)
        to_hartree = 1.0 / hartree_in_kcalpermol()
        return float(energy) * to_hartree, derivative * to_hartree

    # ---------------------------------------------------------- the report

    def warnings(self):
        """The warnings of the last fit (a list of texts)."""

        out = []
        if self.left_out:
            out.append(
                f'twist energy: {len(self.left_out)} of {self.n_points} '
                f'datapoints do not inform the curve ({", ".join(self.left_out)}'
                f'): more than {RELAXATION_LIMIT:g} kcal/mol above the minimum '
                'at their twist, or no minimum there (not relaxed)')
        if self.misfit is not None and self.misfit > MISFIT_WARNING:
            out.append(
                f'twist energy: the curve fits the datapoints poorly (misfit '
                f'{self.misfit:.1f}, warning above {MISFIT_WARNING:g}): the '
                'energy may not depend on the twist alone. Compare the errors '
                'with and without the correction at the QM checks')
        return out

    def report(self):
        """The state of the correction as a dict (JSON-friendly)."""

        return {
            'rotors': [dict(r) for r in self.records],
            'terms': [[kind, int(a), int(b)] for kind, a, b in self.terms],
            'coefficients_kcal_per_mol': (
                None if self.coefficients is None else
                [float(c) for c in self.coefficients]),
            'prior_mean_kcal_per_mol': [float(x) for x in self.prior_mean],
            'prior_width_kcal_per_mol': [float(x) for x in self.prior_width],
            'n_datapoints': self.n_points, 'n_datapoints_used': self.n_used,
            'left_out': list(self.left_out), 'misfit': self.misfit,
            'n_fits': self.n_fits, 'warnings': self.warnings()}

    def text(self):
        """The report as text lines."""

        lines = ['twist energy: on']
        for r in self.records:
            guess = (f"starting guess from the library ({r['support']} "
                     'molecules)' if r['source'] == 'library' else
                     'no value in the library: from the datapoints alone')
            lines.append(f"  rotor {r['bond']} ({r['class']}, crowding "
                         f"{r['crowding']}): {guess}")
        if self.coefficients is not None:
            lines.append(f'  curve from {self.n_used} of {self.n_points} '
                         f'datapoints, misfit {self.misfit:.2f}')
        return lines + [f'  warning: {x}' for x in self.warnings()]
