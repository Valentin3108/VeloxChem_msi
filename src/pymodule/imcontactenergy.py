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
The contact energy of an MSI class library: the push and the weak attraction
between atoms that touch without being bonded (optional block
'contact_energy', setting description_contact_energy, default True; without
the block nothing changes).

The internal coordinates of the database are bonds, angles and torsions. Two
atoms that are four or more bonds apart have no coordinate of their own, and a
torsion can bring them together while every coordinate keeps its value. A
second-order model of a datapoint does not see that. The energy

    V(x) = sum over the pairs ij of  A exp(-b d_ij) - C / (d_ij^6 + d0^6)

is therefore treated explicitly: the models of the datapoints describe the
rest of the energy,

    T_i(x) = [Taylor model of (E_i - V(x_i), g_i - grad V(x_i),
              H_i - hess V(x_i))]  +  V(x)

which is exact at every datapoint in energy, gradient and Hessian for any V.
The weights sum to 1, so the interpolation is that of the rest plus V(x). The
datapoints themselves and the database keep the pure QM data (at_datapoint
gives what is taken off when a datapoint is described), so a database can be
used with and without the contact energy.

    pairs     two atoms at least 'min_bonds' bonds apart (no path counts as
              far apart) whose elements the block holds. An element listed in
              'bonded_to' takes part only if it is bonded to one of the
              elements given there: H only on C. The numbers of a hydrogen on
              carbon do not hold for one on O or N.
    rotors    'two_fold_rotors': a rotor between two planar carbons whose
              substituents are all C or H, and whose periodicity by the rule
              is 1, is described as two-fold. Its two orientations differ
              mainly by the contacts, which V holds now; what is left is the
              conjugation, and it is two-fold. With m = 1 a turn by half a
              circle would cost twice the curvature of the rest, which is
              large without the contacts. A periodicity given by the user
              (rotor_overrides) stays.

The numbers of the block are those of a fit (GFN2-xTB data of hydrocarbons:
playground/hydrocarbon_laws/k2_rotation_shift/crowding and contact_test of the
study). Pairs of other elements get no contact energy: a note in the report,
not an error, because their models are what they were.

Units: bohr and hartree; kcal/mol and angstrom in the block. No QM anywhere in
this module.
"""

import math

import numpy as np

from .errorhandler import assert_msg_critical
from .veloxchemlib import bohr_in_angstrom, hartree_in_kcalpermol

BLOCK = 'contact_energy'
UNIT = 'kcal/mol, angstrom'
FORM = 'A*exp(-b*d) - C/(d**6 + d0**6)'
CONSTANTS = ('A', 'b', 'C', 'd0')
SOURCE = 'contact_energy'  # the m_source of a rotor made two-fold


def pair_key(first, second):
    """The key of a pair of elements in the block ('C-H')."""

    return '-'.join(sorted((str(first), str(second))))


def bond_distances(n_atoms, bonds):
    """(N, N) the number of bonds between the atoms (N: no path)."""

    out = np.full((n_atoms, n_atoms), n_atoms, dtype=int)
    np.fill_diagonal(out, 0)
    for i, j in bonds:
        out[int(i), int(j)] = out[int(j), int(i)] = 1
    for k in range(n_atoms):
        out = np.minimum(out, out[:, k:k + 1] + out[k:k + 1])
    return out


class ContactEnergy:
    """
    The contact energy of one molecule.

    Instance variables
        - pairs: (n, 2) the atom pairs, sorted by element key and atoms.
        - keys: the element key of every pair.
        - left_out: {'<key>': number} the pairs far enough apart that the
          block has no numbers for; an atom left out by 'bonded_to' is
          written as 'H(no C)'.
        - n_pairs.
        - two_fold_rotors: see the module docstring.
        - key: the text that joins the key of the description.
    """

    def __init__(self, library, assignment):
        """
        :param library:
            The MSIClassLibrary; it must hold the block.
        :param assignment:
            The Assignment of the molecule (labels and bonds).
        """

        block = library.data.get(BLOCK)
        assert_msg_critical(
            block is not None,
            f'ContactEnergy: {library.library_id} holds no {BLOCK} block')
        labels = [str(x) for x in assignment.labels]
        bonds = [tuple(int(a) for a in b) for b in assignment.z_matrix['bonds']]
        neighbours = [set() for _ in labels]
        for i, j in bonds:
            neighbours[i].add(j)
            neighbours[j].add(i)
        self._labels, self._neighbours = labels, neighbours
        self.two_fold_rotors = bool(block['two_fold_rotors'])
        allowed = block['bonded_to']
        alone = [a for a, element in enumerate(labels) if element in allowed and
                 not any(labels[b] in allowed[element] for b in neighbours[a])]
        distances = bond_distances(len(labels), bonds)
        found, self.left_out = [], {}
        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                if distances[i, j] < block['min_bonds']:
                    continue
                key = pair_key(labels[i], labels[j])
                if key not in block['pairs'] or i in alone or j in alone:
                    if key in block['pairs']:
                        key = '-'.join(sorted(
                            f'{labels[a]}(no {"/".join(allowed[labels[a]])})'
                            if a in alone else labels[a] for a in (i, j)))
                    self.left_out[key] = self.left_out.get(key, 0) + 1
                else:
                    found.append((key, i, j))
        found.sort()
        self.keys = [key for key, _, _ in found]
        self.pairs = np.array([pair[1:] for pair in found],
                              dtype=int).reshape(-1, 2)
        self.n_pairs = len(found)

        kcal, angstrom = hartree_in_kcalpermol(), bohr_in_angstrom()
        numbers = np.array([[float(block['pairs'][key][name])
                             for name in CONSTANTS] for key in self.keys],
                           dtype=np.float64).reshape(-1, 4)
        self._a = numbers[:, 0] / kcal
        self._b = numbers[:, 1] * angstrom
        self._c = numbers[:, 2] / kcal / angstrom**6
        self._d6 = (numbers[:, 3] / angstrom)**6
        self.key = 'contact' + (':two-fold' if self.two_fold_rotors else '')
        self._last = (None, None, None)

    # ------------------------------------------------------------- the energy

    def _pair_terms(self, x):
        """v (n, 3), d, V, dV/dd of the pairs at x (N, 3)."""

        i, j = self.pairs.T
        v = x[i] - x[j]
        d = np.sqrt(np.einsum('ka,ka->k', v, v))
        push = self._a * np.exp(-self._b * d)
        d5 = d**5
        below = d5 * d + self._d6
        return (v, d, push - self._c / below,
                -self._b * push + 6.0 * self._c * d5 / below**2)

    def energy_gradient(self, coordinates):
        """
        V and its Cartesian gradient (N, 3) at a geometry (hartree, bohr). The
        values of the last geometry are kept: the driver asks once for every
        datapoint. The returned array must not be changed.
        """

        x = np.asarray(coordinates, dtype=np.float64).reshape(-1, 3)
        if self._last[0] is not None and np.array_equal(self._last[0], x):
            return self._last[1:]
        gradient = np.zeros_like(x)
        energy = 0.0
        if self.n_pairs:
            v, d, values, slopes = self._pair_terms(x)
            energy = float(values.sum())
            force = (slopes / d)[:, None] * v
            np.add.at(gradient, self.pairs[:, 0], force)
            np.add.at(gradient, self.pairs[:, 1], -force)
        self._last = (x.copy(), energy, gradient)
        return energy, gradient

    def hessian(self, coordinates):
        """The Cartesian Hessian (3N, 3N) of V at a geometry."""

        x = np.asarray(coordinates, dtype=np.float64).reshape(-1, 3)
        n = len(x)
        out = np.zeros((n, 3, n, 3))
        if self.n_pairs:
            v, d, _, slopes = self._pair_terms(x)
            d4 = d**4
            below = d4 * d * d + self._d6
            second = (self._b**2 * self._a * np.exp(-self._b * d) +
                      30.0 * self._c * d4 / below**2 -
                      72.0 * self._c * d4 * d4 * d * d / below**3)
            unit = v / d[:, None]
            blocks = ((second - slopes / d)[:, None, None] *
                      unit[:, :, None] * unit[:, None, :] +
                      (slopes / d)[:, None, None] * np.eye(3))
            for (i, j), block in zip(self.pairs, blocks):
                out[i, :, i, :] += block
                out[j, :, j, :] += block
                out[i, :, j, :] -= block
                out[j, :, i, :] -= block
        return out.reshape(3 * n, 3 * n)

    def rest_of(self, point):
        """
        (V, gradient, Hessian) of an InterpolationDatapoint: V at its geometry
        and its Cartesian gradient and Hessian without V, in the shape and the
        metric (mass-weighted with inv_sqrt_masses, or not) of the datapoint.
        The datapoint is not changed.
        """

        x = np.asarray(point.cartesian_coordinates,
                       dtype=np.float64).reshape(-1, 3)
        energy, gradient = self.energy_gradient(x)
        hessian = self.hessian(x)
        gradient = gradient.reshape(-1)
        if point.inv_sqrt_masses is not None:
            w = np.asarray(point.inv_sqrt_masses, dtype=np.float64).reshape(-1)
            gradient = gradient * w
            hessian = hessian * w[:, None] * w[None, :]
        g = np.asarray(point.gradient, dtype=np.float64)
        h = np.asarray(point.hessian, dtype=np.float64)
        return (energy, g - gradient.reshape(g.shape),
                h - hessian.reshape(h.shape))

    # ------------------------------------------------------------- the rotors

    def is_two_fold(self, rotor):
        """
        True if a rotor entry of the library (resolve: 'bond', 'm',
        'm_source') is described as two-fold (module docstring).
        """

        if (not self.two_fold_rotors or int(rotor['m']) != 1 or
                rotor.get('m_source') == 'override'):
            return False
        return all(
            self._labels[a] == 'C' and len(self._neighbours[a]) == 3 and
            all(self._labels[b] in ('C', 'H') for b in self._neighbours[a])
            for a in (int(x) for x in rotor['bond']))

    def rotors(self, entries):
        """The rotor entries of the description: the two-fold ones as copies
        with m = 2 and the m_source 'contact_energy', the others as given."""

        return [dict(entry, m=2, m_source=SOURCE) if self.is_two_fold(entry)
                else entry for entry in entries]

    # ------------------------------------------------------------- the report

    def shortest(self, coordinates):
        """{'<key>': the shortest distance of its pairs in angstrom}."""

        x = np.asarray(coordinates, dtype=np.float64).reshape(-1, 3)
        out = {}
        for key, (i, j) in zip(self.keys, self.pairs):
            d = float(np.linalg.norm(x[i] - x[j])) * bohr_in_angstrom()
            out[key] = min(d, out.get(key, math.inf))
        return out

    def report(self):
        """The dict of the driver's report (JSON-friendly)."""

        return {'n_pairs': self.n_pairs,
                'pairs': {key: self.keys.count(key)
                          for key in sorted(set(self.keys))},
                'pairs_without_numbers': dict(sorted(self.left_out.items())),
                'two_fold_rotors': self.two_fold_rotors}


def report_text(report, rotors):
    """
    The lines of a report of ContactEnergy.

    :param report:
        ContactEnergy.report().
    :param rotors:
        The rotor entries of the description (ContactEnergy.rotors).
    """

    def counted(items):
        return ', '.join(f'{n} {key}' for key, n in items.items()) or 'none'

    lines = [f"contact energy on, pairs: {counted(report['pairs'])}"]
    if report['pairs_without_numbers']:
        lines.append('contact energy: no numbers, and so no energy, for the '
                     f"pairs {counted(report['pairs_without_numbers'])}")
    bonds = ['-'.join(str(int(a) + 1) for a in entry['bond'])
             for entry in rotors if entry.get('m_source') == SOURCE]
    if bonds:
        lines.append('contact energy: described as two-fold, the rotors '
                     f"(atoms 1-based) {', '.join(bonds)}")
    return lines


# ------------------------------------------------------------------ the block

def block_problems(p, block, number):
    """
    Checks the block of a library file (imclasslibrary.library_problems).

    :param p:
        The collector of problems of imclasslibrary.
    :param block:
        The block.
    :param number:
        The test for a finite number.
    """

    where = f'$.{BLOCK}'
    if not p.fields(where, block, ('unit', 'form', 'min_bonds', 'bonded_to',
                                   'two_fold_rotors', 'pairs'), ('source',)):
        return
    if block['unit'] != UNIT:
        p.add(f'{where}.unit', f"must be '{UNIT}'")
    if block['form'] != FORM:
        p.add(f'{where}.form', f"must be '{FORM}'")
    if (isinstance(block['min_bonds'], bool) or
            not isinstance(block['min_bonds'], int) or block['min_bonds'] < 4):
        p.add(f'{where}.min_bonds', 'must be an integer >= 4: atoms up to '
              'three bonds apart have a bond, angle or torsion')
    if not isinstance(block['two_fold_rotors'], bool):
        p.add(f'{where}.two_fold_rotors', 'must be true or false')
    if 'source' in block and not isinstance(block['source'], (str, dict)):
        p.add(f'{where}.source', 'must be a text or a dict')
    if not (isinstance(block['bonded_to'], dict) and all(
            isinstance(v, list) and v and all(isinstance(x, str) for x in v)
            for v in block['bonded_to'].values())):
        p.add(f'{where}.bonded_to', 'must be {element: [elements]}')
    if not isinstance(block['pairs'], dict) or not block['pairs']:
        p.add(f'{where}.pairs', 'must be a dict with at least one pair')
        return
    for key, item in block['pairs'].items():
        here = f'{where}.pairs.{key}'
        elements = str(key).split('-')
        if len(elements) != 2 or not all(elements) or pair_key(*elements) != key:
            p.add(here, "a pair is two elements in alphabetical order, 'C-H'")
        if not p.fields(here, item, CONSTANTS):
            continue
        for name in CONSTANTS:
            if not number(item[name]) or item[name] < 0.0:
                p.add(here, f'{name} must be a finite number >= 0')
            elif name in ('b', 'd0') and item[name] == 0.0:
                p.add(here, f'{name} must be above 0')
