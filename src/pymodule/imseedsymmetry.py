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
A symmetry-aware conformer-network seed stage for IMForceFieldGenerator
(stage S8 of the MSI library project; opt-in). Importing veloxchem (or this
module) changes nothing. One explicit call switches it on for one generator:

    vlx.use_symmetric_seed(generator, unique_range=True, images=True,
                           tolerance_angstrom=0.15, max_images=23,
                           scan_bonds=True, range_tolerance_angstrom=0.5)

It acts only on the conformer-network seed stage (seed_conformer_network =
True), through run-time wrappers of five IMForceFieldGenerator methods, each
of which calls the original unchanged for a generator without the setting:

    _seed_conformer_network      before the original: the group G of the
                                 molecule and part 1; during it the seed
                                 stage is marked (images are written only
                                 then); after it the sidecar log
    _relaxed_path_scan           part 2: for a one-state (self-loop) path whose
                                 symmetric unique range is exact, the scan
                                 specification of that call is the unique
                                 range (the static _path_scan_spec is shadowed
                                 on the instance for that call only)
    _grow_path                   remembers the in-memory driver of the growth,
                                 so that the images of an accepted point enter
                                 it as the point does
    _write_interpolation_datapoint
                                 part 3: after the original write of a seed
                                 datapoint, its symmetry images are written
                                 (labels <label>_symmetry_<j>)
    determine_datapoint_density  the images are not counted (the dynamics'
                                 "Datapoints in the database" and the target
                                 desired_point_density count the computed
                                 points only)

None of these is one of the seven methods of the MSI library wiring
(imlibrarywiring.TARGETS) or a method whose source its drift check reads
(SOURCE_FACTS), so both can be on for the same generator, in either order.

The three parts (the user's request of 2026-11-29, records/decisions.md):

  1. Scan every rotatable bond. ConformerGenerator leaves out a bond whose
     end carbon has symmetry-equivalent other neighbours (as many as the
     torsion's periodicity), so the network never scans it. Before the
     original seed stage runs, every rotatable bond of the generator
     (all_rotatable_bonds, after exclude_rot_bonds) without a scanned
     dihedral gets one: a proper dihedral of the z-matrix around that bond
     (both end atoms heavy if there is such a row). The conformers stay as
     ConformerGenerator made them. A bond in a ring, or one without a
     z-matrix dihedral, is skipped with a message.

  2. Scan only the unique range where that is exact. For a one-state path on
     bond b from minimum A (the network's full-circle arc): if a feasible
     automorphism P of G fixes every atom on one side of b, and rotating the
     other side of A rigidly about the bond axis by 360/m deg (m the order of
     P) reproduces P(A) within range_tolerance_angstrom (RMSD over the
     rotated atoms, atom by atom, no realignment),
     the path scans only [a, a + 360/m) from A, without a point at
     a + 360/m (which is P(A), already in the database as an image of A).
     The images of the scanned points cover the rest of the circle. Otherwise
     the path keeps its full circle. Needs images=True. The rotation axis is
     the bond, not the side's own symmetry axis: in optimised structures the
     two differ by a few degrees (unequal ipso angles), which moves the far
     atoms of the rotated side by a few tenths of an Angstrom although the
     side is symmetric; a side whose substituents are in different torsion
     states misses by an Angstrom or more. Hence its own tolerance (default
     0.5 Angstrom; the S8 records give the measured values).

  3. Symmetry images of every seed datapoint, with the QM data reused. G is
     the set of feasible automorphisms: element-preserving permutations of the
     bond graph such that every rigid fragment (a connected component after
     cutting the generator's rotatable bonds), together with the atoms bonded
     to it across a rotatable bond (they lie on the bond axis, so they do not
     move relative to it), maps onto a rigid fragment by a proper rotation,
     within the tolerance, at the reference geometry (the generator's input
     molecule). The image of a datapoint x under P is the
     geometry x[P] (atom a of the image sits where atom P[a] of x sat), with
     the same energy and the gradient and Hessian permuted the same way (in
     the database's mass weighting: permuted atoms are the same element, so
     they have the same mass); its important coordinates are mapped through P
     and kept only if they are z-matrix rows. Images equal to x, to each
     other, or to a datapoint already in the database, after a rigid (proper)
     alignment within the tolerance are left out: VeloxChem's Cartesian weights align the structures before the
     distance (InterpolationDriver.cartesian_distance), so such an image
     would be the same datapoint twice. Images are written right after their
     original, during the seed stage only (minima, transition states and the
     accepted growth points), and an accepted growth point's images enter the
     in-memory driver of the growth as the point does.

The sidecar seed_symmetry_log.json (next to the database) records G, the
bonds added, each path's unique-range decision with its RMSD, and the image
labels of every datapoint.

Limits: the images are written for seed datapoints only (the dynamics stage
adds no images; it reads those of the seed); the interpolation's own
permutation_symmetry would count the same images twice (a warning); the
image's Taylor model away from the datapoint is the original's only if the
z-matrix rows and the description are invariant under P (measured in the S8
records, not assumed).

Stage S12 (the user's request of 2026-12-01, records/decisions.md): symmetry
for every datapoint of the seed stage and of the dynamics stage. Off unless
asked for; use_symmetric_seed keeps its S8 defaults:

    vlx.use_symmetric_database(generator)       # relabel='sum', images=False,
                                                # mirror=True, dynamics=True
    vlx.use_symmetric_seed(generator, relabel='sum', mirror=True,
                           dynamics=True, images=False)   # the same
    vlx.use_symmetric_interpolation()           # driver side only (frozen MD,
                                                # compare_descriptions)
    vlx.symmetric_interpolation_settings(log)   # {'symmetry_permutations': G}

  Relabellings by the sum (relabel='sum'). G (as in part 3) is checked to be
  a group and written as 'symmetry_permutations' (0-based lists, identity
  first) into the interpolation settings of every root (and the sampling
  dict). A wrapper of InterpolationDriver._get_permutations returns
  [None] + (G without the identity) for a driver whose settings carry the
  key, so the driver's existing permutation sum
      E(x) = sum_P sum_i w_i(x[P]) T_i(x[P]) / sum_P sum_i w_i(x[P])
  runs over G: every datapoint also acts at its relabelled geometries, with
  its own Taylor model evaluated at x[P]. E(x[Q]) = E(x) for every Q of G
  and any datapoints and description (P -> P o Q permutes the terms), and
  the copies share the datapoint's confidence radius. No image is stored.
  The important-coordinate diagnosis maps the rows of a relabelled copy back
  (InterpolationDriver._permuted_rows); where the strict map fails because an
  improper maps onto the same atoms in another order, a wrapper of
  determine_important_internal_coordinates maps an improper by (centre, set
  of the other three atoms), if that is a bijection.

  Mirror images (mirror=True). For every computed datapoint x: the image
  sigma x with sigma = diag(-1, 1, 1) (identity atom map), gradient sigma g,
  Hessian D H D (D = diag(sigma, ..., sigma)), in the stored mass weighting
  (sigma commutes with it); energy, eq_bond_lengths, confidence radius,
  z-matrix and all important coordinates unchanged. Its Taylor model is an
  exact copy: T_m(sigma y) = T(y) (bonds and angles are invariant under
  sigma, every dihedral and improper changes sign, and so do its gradient
  and Hessian entries), and so are its Cartesian and tc weights. Label
  <label>_symmetry_m; left out (logged) if sigma x lies within
  mirror_duplicate_angstrom (proper Kabsch RMSD) of x[P] for a P of G (S12b,
  M3; a mirror close to another datapoint is written). Seed stage: written right
  after its source (and into the in-memory driver of the growth). Dynamics
  stage (dynamics=True): after IMDatabasePointCollecter.add_point, inserted
  before the new point in the collector's lists (the new computed point
  stays last for the radius fit), written to the database.

  Radius tie (dynamics=True, or mirror=True; S12b M1, L4): after
  IMDatabasePointCollecter.determine_trust_radius_gradient, a datapoint and
  its images (labels with '_symmetry') share one radius (that of the member
  the fit moved, or the mean of the moved members), so that E(sigma x) =
  E(x) holds after every fit. Restart: on a database that exists already, G
  is computed when the generator counts its datapoints before the dynamics
  (S12b: the missing mirrors are written then too).

  The sidecar seed_symmetry_log.json records the mode, G, every mirror image
  or why it was left out (seed stage: 'mirrors'; dynamics stage, with the
  uses of the improper map and the radius ties: 'dynamics_stage'; a restart:
  'restarts').

Stage S12b (the S12 Verifier's findings, records/S12/verifier_S12.md):

  H1. The sum's key is refused, before anything is written and before any
      QM, for a database that holds stored relabelled images (S8's labels
      <label>_symmetry_<j>) or whose sidecar log says images: true: the sum
      would count every relabelled copy twice (the refusal of relabel='sum'
      with images=True, now also on a restart).
  M2. A restart (or a seed stage other than the network) with mirror=True
      writes the missing mirror of every computed datapoint of the database
      before the dynamics (no QM; mirror_datapoint and the duplicate rule;
      logged in 'mirrors' with stage 'restart'), so that the database is
      closed under sigma.
  M1. The radius tie is mirror-equivariant: per group (a computed datapoint
      and its images), if the fit moved exactly one member all take its
      radius, if it moved several all take the mean of the moved ones, if it
      moved none each keeps its radius. Logged per group.
  M3. A mirror image is left out only if sigma x lies within
      mirror_duplicate_angstrom of x[P] for a P of G (the identity included):
      then the sum's copies of x hold it, and the closure under sigma stays
      exact through the sum. A mirror close to another datapoint or a copy
      of one is written anyway and logged as near_duplicate_of.
  L4. mirror=True with dynamics=False: the dynamics key is written for the
      radius tie (the seed mirrors stay tied after every radius fit); the
      dynamics' new points get no mirror.
"""

import copy
import json
import math
import numbers
import re
import sys
import types
import weakref
from pathlib import Path

import numpy as np

from .errorhandler import assert_msg_critical

WRAPPER_FLAG = '_symmetric_seed_wrapper'
SETTINGS_ATTRIBUTE = 'symmetric_seed'
STATE_ATTRIBUTE = '_symmetric_seed_state'
LOG_NAME = 'seed_symmetry_log.json'
IMAGE_TAG = '_symmetry_'
DEFAULTS = {'unique_range': True, 'images': True, 'tolerance_angstrom': 0.15,
            'max_images': 23, 'scan_bonds': True,
            'range_tolerance_angstrom': 0.5}
CONVENTION = ('image coordinates = x[perm]: atom a of the image sits where '
              'atom perm[a] of the datapoint sat (0-based); the gradient and '
              'Hessian are permuted the same way')

# (method, the leading parameters the wrapper relies on)
TARGETS = (
    ('_seed_conformer_network', ('self', 'molecule', 'states_basis')),
    ('_relaxed_path_scan', ('self', 'path', 'network', 'minima',
                            'states_basis', 'settings', 'path_log')),
    ('_grow_path', ('self', 'path', 'candidates', 'driver')),
    ('_write_interpolation_datapoint', ('self', 'impes_coordinate',
                                        'target_root',
                                        'interpolation_settings', 'label')),
    ('determine_datapoint_density', ('self', 'imforcefieldfile')),
)
# what the wrappers read from the generator's own code (checked at install)
SOURCE_FACTS = (
    ('_seed_conformer_network',
     'dih_keys = [key for key in self.seed_structures[root].keys() '
     'if key is not None]'),
    ('_seed_conformer_network', 'self._zmat_oriented(key, '
     "self.roots_z_matrix[root]['dihedrals'])"),
    ('_relaxed_path_scan', 'spec = self._path_scan_spec(a_min['),
    ('_relaxed_path_scan', 'full_circle=(s1 == s2))'),
    ('_grow_path', 'driver.qm_data_points.append(trial)'),
    ('_grow_path', 'label = self._write_interpolation_datapoint(trial, root, '
     'self.states_interpolation_settings)'),
    ('_write_interpolation_datapoint',
     "labels = [lbl for lbl in org_labels if '_symmetry' not in lbl]"),
    ('add_point',
     "labels = [label for label in org_labels if '_symmetry' not in label]"),
)

_STATE = {'installed': False, 'originals': {}, 'wrappers': {},
          'installed_by': []}
_ENABLED = weakref.WeakSet()

# ------------------------------------------------------------------ S12 constants
# the key of the interpolation settings that switches the driver's
# permutation sum onto G (0-based lists, the identity first)
PERMUTATIONS_KEY = 'symmetry_permutations'
# the key that switches the dynamics-stage wrappers of the collector on (a
# dict: mirror, mirror_duplicate_angstrom, tie_radii, log_file)
DYNAMICS_KEY = 'symmetry_dynamics'
MIRROR_TAG = '_symmetry_m'
# the key of the dynamics-stage block in the sidecar log (the key 'dynamics'
# holds the option)
DYNAMICS_LOG_KEY = 'dynamics_stage'
SIGMA = np.array([-1.0, 1.0, 1.0])
RELABEL_MODES = ('images', 'sum')
SECTIONS = ('bonds', 'angles', 'dihedrals', 'impropers')
# the S12 options of use_symmetric_seed (all off: S8's behaviour)
S12_DEFAULTS = {'relabel': 'images', 'mirror': False, 'dynamics': False,
                'mirror_duplicate_angstrom': 0.01}
# use_symmetric_database
DATABASE_DEFAULTS = dict(DEFAULTS, relabel='sum', images=False, mirror=True,
                         dynamics=True, mirror_duplicate_angstrom=0.01)
# (group, module, class, method, the leading parameters the wrapper relies
# on); group 'driver' is installed by use_symmetric_interpolation, both by
# use_symmetric_seed with relabel='sum'
DB_TARGETS = (
    ('driver', 'interpolationdriver', 'InterpolationDriver',
     '_get_permutations', ('self',)),
    ('driver', 'interpolationdriver', 'InterpolationDriver',
     'determine_important_internal_coordinates',
     ('self', 'qm_gradient', 'molecule', 'z_matrix', 'datapoints')),
    ('collector', 'imdatabasepointcollecter', 'IMDatabasePointCollecter',
     'add_point', ('self', 'state_specific_molecules')),
    ('collector', 'imdatabasepointcollecter', 'IMDatabasePointCollecter',
     'determine_trust_radius_gradient',
     ('self', 'molecules', 'qm_energies', 'qm_gradients', 'im_energies',
      'datapoints', 'interpolation_setting', 'sym_dict', 'z_matrix',
      'exponent_p_q')),
)
# what the S12 wrappers read from VeloxChem's code (checked at install)
DB_SOURCE_FACTS = (
    ('interpolationdriver', 'InterpolationDriver', 'update_settings',
     'self.impes_dict = dict(impes_dict)'),
    ('interpolationdriver', 'InterpolationDriver', 'update_settings',
     'self.permutations = None'),
    ('interpolationdriver', 'InterpolationDriver', '_get_permutations',
     "if self.permutation_symmetry == 'none':"),
    ('interpolationdriver', 'InterpolationDriver', '_get_permutations',
     'excluded = set(int(a) for a in self.symmetry_information[4])'),
    ('interpolationdriver', 'InterpolationDriver', 'shepard_interpolation',
     'permutations = self._get_permutations()'),
    ('interpolationdriver', 'InterpolationDriver', 'shepard_interpolation',
     'self.define_impes_coordinate(coordinates[perm])'),
    ('interpolationdriver', 'InterpolationDriver', 'shepard_interpolation',
     'gradient = self._unpermuted(gradient, perm)'),
    ('interpolationdriver', 'InterpolationDriver',
     'determine_important_internal_coordinates',
     'rows = None if perm is None else self._permuted_rows(perm, '
     'coords_flat, kinds_flat)'),
    ('imdatabasepointcollecter', 'IMDatabasePointCollecter', 'add_point',
     'root = 0'),
    ('imdatabasepointcollecter', 'IMDatabasePointCollecter', 'add_point',
     'self.qm_data_point_dict[root].append(impes_coordinate)'),
    ('imdatabasepointcollecter', 'IMDatabasePointCollecter', 'add_point',
     'self.sorted_state_spec_im_labels[root].append(new_label)'),
    ('imdatabasepointcollecter', 'IMDatabasePointCollecter', 'add_point',
     "impes_coordinate.write_hdf5( "
     "self.interpolation_settings[root]['imforcefield_file'], new_label )"),
    ('imdatabasepointcollecter', 'IMDatabasePointCollecter',
     'point_correlation_check',
     'trust_radii = self.determine_trust_radius_gradient('),
    ('imdatabasepointcollecter', 'IMDatabasePointCollecter',
     'point_correlation_check',
     "self.qm_data_point_dict[self.current_state][idx].update_confidence_"
     "radius(self.interpolation_settings[self.current_state]"
     "['imforcefield_file'], self.sorted_state_spec_im_labels"
     "[self.current_state][idx], trust_radius)"),
    ('imdatabasepointcollecter', 'IMDatabasePointCollecter',
     'determine_trust_radius_gradient', 'dp_wo_last = datapoints[:-1]'),
    ('imforcefieldgenerator', 'IMForceFieldGenerator', 'compute',
     'density_of_datapoints = self.determine_datapoint_density('
     'self.states_interpolation_settings)'),
    ('imforcefieldgenerator', 'IMForceFieldGenerator', 'compute',
     'im_database_driver.update_settings(self.dynamics_settings, '
     'self.states_interpolation_settings, '
     'self.sampling_states_interpolation_settings)'),
)
_DB_STATE = {'installed': {'driver': False, 'collector': False},
             'originals': {}, 'wrappers': {}, 'installed_by': []}
# the dynamics part of the sidecar log, per log file (merged into the file)
_DYNAMICS_LOGS = {}


# ------------------------------------------------------------------ geometry and graph

def _neighbours(n_atoms, bonds):
    nb = [set() for _ in range(n_atoms)]
    for i, j in bonds:
        i, j = int(i), int(j)
        nb[i].add(j)
        nb[j].add(i)
    return nb


def bonds_of(connectivity):
    """The bonds (i < j, 0-based) of a connectivity matrix."""

    conn = np.asarray(connectivity)
    n = conn.shape[0]
    return [(i, j) for i in range(n) for j in range(i + 1, n) if conn[i, j]]


def kabsch_rmsd(a, b):
    """The RMSD of the point sets a and b (same order) after the best proper
    rotation and translation (Kabsch with det = +1)."""

    a = np.asarray(a, dtype=float).reshape(-1, 3)
    b = np.asarray(b, dtype=float).reshape(-1, 3)
    if len(a) < 2:
        return 0.0
    a0 = a - a.mean(axis=0)
    b0 = b - b.mean(axis=0)
    u, _, vt = np.linalg.svd(a0.T @ b0)
    d = 1.0 if np.linalg.det(vt.T @ u.T) >= 0.0 else -1.0
    rotation = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    diff = a0 @ rotation.T - b0
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def rigid_fragments(n_atoms, bonds, rotatable_bonds):
    """The rigid fragments: the connected components of the bond graph after
    cutting the rotatable bonds. Returns (fragments as sorted tuples,
    fragment index of every atom)."""

    cut = {frozenset((int(i), int(j))) for i, j in rotatable_bonds}
    kept = [b for b in bonds if frozenset((int(b[0]), int(b[1]))) not in cut]
    nb = _neighbours(n_atoms, kept)
    of = [-1] * n_atoms
    fragments = []
    for start in range(n_atoms):
        if of[start] >= 0:
            continue
        stack, members = [start], []
        of[start] = len(fragments)
        while stack:
            a = stack.pop()
            members.append(a)
            for c in nb[a]:
                if of[c] < 0:
                    of[c] = len(fragments)
                    stack.append(c)
        fragments.append(tuple(sorted(members)))
    return fragments, of


def _refined_classes(labels, nb):
    """Atom classes by iterative refinement of (element, degree) with the
    classes of the neighbours (automorphic atoms share a class)."""

    colours = [(str(labels[i]).strip().upper(), len(nb[i]))
               for i in range(len(labels))]
    index = {c: k for k, c in enumerate(sorted(set(colours)))}
    current = [index[c] for c in colours]
    while True:
        signature = [(current[i], tuple(sorted(current[j] for j in nb[i])))
                     for i in range(len(labels))]
        index = {c: k for k, c in enumerate(sorted(set(signature)))}
        new = [index[s] for s in signature]
        if len(set(new)) == len(set(current)):
            return new
        current = new


def feasible_automorphisms(labels, coordinates, bonds, rotatable_bonds,
                           tolerance, max_count=None):
    """
    The group G of the feasible automorphisms: element-preserving
    permutations of the bond graph that map every rigid fragment (connected
    component after cutting the rotatable bonds) onto a rigid fragment by a
    proper rotation, within the tolerance (Kabsch RMSD over the fragment and
    the atoms bonded to it across a rotatable bond, which do not move
    relative to it; at the given geometry). The anchors exclude, e.g., the
    swap of the two H of a CH2 between two rotatable bonds (an inversion of
    the centre).

    :param labels:
        The element symbols.
    :param coordinates:
        The reference geometry (N, 3), in Angstrom (the unit of tolerance).
    :param bonds:
        The bonds (0-based pairs).
    :param rotatable_bonds:
        The rotatable bonds (0-based pairs) that delimit the rigid fragments.
    :param tolerance:
        The largest fragment RMSD (Angstrom) of a proper rotation.
    :param max_count:
        Refuse (ValueError) if G has more elements than this (None: no cap).

    :return:
        The list of permutations (tuples, perm[a] = the atom of the
        reference that atom a of the image is), the identity first.
    """

    labels = [str(x).strip().upper() for x in labels]
    x = np.asarray(coordinates, dtype=float).reshape(-1, 3)
    n = len(labels)
    nb = _neighbours(n, bonds)
    fragments, frag_of = rigid_fragments(n, bonds, rotatable_bonds)
    fragment_sets = {frozenset(f) for f in fragments}
    classes = _refined_classes(labels, nb)
    members = {}
    for a, c in enumerate(classes):
        members.setdefault(c, []).append(a)

    # a breadth-first order (each atom after a neighbour where possible),
    # started in the smallest class
    order, placed = [], [False] * n
    while len(order) < n:
        start = min((a for a in range(n) if not placed[a]),
                    key=lambda a: (len(members[classes[a]]), a))
        queue = [start]
        placed[start] = True
        while queue:
            a = queue.pop(0)
            order.append(a)
            for c in sorted(nb[a], key=lambda c: (len(members[classes[c]]), c)):
                if not placed[c]:
                    placed[c] = True
                    queue.append(c)
    position = {a: d for d, a in enumerate(order)}
    # a fragment with its anchors: the atoms bonded to it across a rotatable
    # bond (on the bond axis, rigid with the fragment)
    extended = [set(f) for f in fragments]
    for i, j in rotatable_bonds:
        i, j = int(i), int(j)
        if frag_of[i] != frag_of[j]:
            extended[frag_of[i]].add(j)
            extended[frag_of[j]].add(i)
    # the depth at which every atom of a fragment and its anchors is assigned
    complete_at = {}
    for f, ext in zip(fragments, extended):
        complete_at.setdefault(max(position[a] for a in ext), []).append(
            (f, sorted(ext)))
    earlier = [[c for c in nb[a] if position[c] < position[a]] for a in range(n)]

    sigma = [-1] * n
    used = [False] * n
    found = []

    def fragment_ok(item):
        f, ext = item
        if frozenset(sigma[a] for a in f) not in fragment_sets:
            return False
        return kabsch_rmsd(x[ext], x[[sigma[a] for a in ext]]) <= tolerance

    def search(depth):
        if depth == n:
            found.append(tuple(sigma))
            if max_count is not None and len(found) > max_count:
                raise ValueError(
                    f'the molecule has more than {max_count} feasible '
                    'automorphisms (symmetry images per datapoint: more than '
                    f'{max_count - 1}); raise max_images or switch images '
                    'off')
            return
        a = order[depth]
        for c in members[classes[a]]:
            if used[c]:
                continue
            if any(sigma[p] not in nb[c] for p in earlier[a]):
                continue
            sigma[a] = c
            used[c] = True
            if all(fragment_ok(f) for f in complete_at.get(depth, [])):
                search(depth + 1)
            sigma[a] = -1
            used[c] = False

    limit = sys.getrecursionlimit()
    if n + 100 > limit:
        sys.setrecursionlimit(n + 100)
    try:
        search(0)
    finally:
        sys.setrecursionlimit(limit)
    identity = tuple(range(n))
    assert_msg_critical(identity in found,
                        'feasible_automorphisms: the identity is not feasible '
                        '(the tolerance is too small for the reference '
                        'geometry)')
    found.remove(identity)
    return [identity] + sorted(found)


def permutation_order(perm):
    """The order of a permutation (the smallest k with perm^k = identity)."""

    perm = list(perm)
    seen, order = [False] * len(perm), 1
    for start in range(len(perm)):
        if seen[start]:
            continue
        length, a = 0, start
        while not seen[a]:
            seen[a] = True
            a = perm[a]
            length += 1
        order = order * length // math.gcd(order, length)
    return order


def inverse_permutation(perm):
    inv = [0] * len(perm)
    for a, b in enumerate(perm):
        inv[int(b)] = a
    return inv


def bond_sides(n_atoms, bonds, j, k):
    """The two sides of the bond j-k: (atoms on the side of j, atoms on the
    side of k), each including its end atom; None if the bond is in a ring."""

    nb = _neighbours(n_atoms, bonds)
    side_j, stack = {int(j)}, [int(j)]
    while stack:
        a = stack.pop()
        for c in nb[a]:
            if a == int(j) and c == int(k):
                continue
            if c not in side_j:
                if c == int(k):
                    return None
                side_j.add(c)
                stack.append(c)
    side_k = set(range(n_atoms)) - side_j
    return sorted(side_j), sorted(side_k)


def _rotate(points, origin, axis, angle):
    """Rodrigues rotation of points about the axis through origin."""

    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    p = np.asarray(points, dtype=float) - origin
    cos, sin = math.cos(angle), math.sin(angle)
    rotated = (p * cos + np.cross(axis, p) * sin +
               np.outer(p @ axis, axis) * (1.0 - cos))
    return rotated + origin


def unique_range_decision(coordinates, perms, bonds, dihedral, tolerance):
    """
    Part 2: is the symmetric unique range of a one-state path exact?

    For every non-identity P of G that fixes every atom on one side of the
    bond (the central atoms of the dihedral): rotate the other side of the
    geometry A rigidly about the bond axis by +-360/m deg (m the order of P)
    and compare it with P(A) = A[P] atom by atom, without realignment (RMSD
    over the rotated side). Exact if the best such RMSD is within the
    tolerance; with several, the largest m is taken.

    :param coordinates:
        The geometry A (N, 3), Angstrom.
    :param perms:
        G (feasible_automorphisms).
    :param bonds:
        The bonds (0-based).
    :param dihedral:
        The scanned dihedral (1-based).
    :param tolerance:
        Angstrom.

    :return:
        A dict: 'exact', 'm', 'permutation_index', 'rotated_side' (1-based),
        'rmsd_angstrom', 'direction' (+1/-1: the sense of the rotation about
        the axis from the fixed to the rotated end atom), 'n_candidates',
        'best_rmsd_angstrom', 'reason'.
    """

    x = np.asarray(coordinates, dtype=float).reshape(-1, 3)
    n = len(x)
    j, k = int(dihedral[1]) - 1, int(dihedral[2]) - 1
    sides = bond_sides(n, bonds, j, k)
    out = {'exact': False, 'm': None, 'permutation_index': None,
           'rotated_side': None, 'rmsd_angstrom': None, 'direction': None,
           'n_candidates': 0, 'best_rmsd_angstrom': None,
           'tolerance_angstrom': float(tolerance), 'dihedral': list(dihedral)}
    if sides is None:
        out['reason'] = 'the bond is in a ring'
        return out
    side_j, side_k = sides
    candidates = []
    for index, perm in enumerate(perms):
        perm = np.asarray(perm, dtype=int)
        if np.array_equal(perm, np.arange(n)):
            continue
        image = x[perm]
        for moving, fixed, a_fixed, a_moving in ((side_k, side_j, j, k),
                                                 (side_j, side_k, k, j)):
            if any(perm[a] != a for a in fixed):
                continue
            m = permutation_order(perm)
            for direction in (+1, -1):
                rotated = _rotate(x[moving], x[a_fixed], x[a_moving] - x[a_fixed],
                                  direction * 2.0 * math.pi / m)
                diff = rotated - image[moving]
                rmsd = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))
                candidates.append((m, rmsd, index, moving, direction))
    out['n_candidates'] = len(candidates)
    if not candidates:
        out['reason'] = ('no feasible automorphism fixes one side of the bond '
                         'and maps the other onto itself')
        return out
    best = min(candidates, key=lambda c: c[1])
    out['best_rmsd_angstrom'] = best[1]
    passing = [c for c in candidates if c[1] <= tolerance]
    if not passing:
        out['reason'] = (f'the best rigid rotation by 360/{best[0]} deg misses '
                         f'P(A) by an RMSD of {best[1]:.3f} Angstrom (tolerance '
                         f'{tolerance} Angstrom)')
        return out
    m, rmsd, index, moving, direction = max(passing, key=lambda c: (c[0], -c[1]))
    out.update(exact=True, m=int(m), permutation_index=int(index),
               rotated_side=[a + 1 for a in moving], rmsd_angstrom=float(rmsd),
               direction=int(direction),
               reason=f'rotating {len(moving)} atoms by 360/{m} deg about the '
                      f'bond reproduces P(A) (RMSD {rmsd:.4f} Angstrom)')
    return out


def unique_range_spec(angle_a_deg, step_deg, m):
    """
    The scan specification of a unique range (part 2), in the form of
    IMForceFieldGenerator._path_scan_spec: one half A from the minimum's
    dihedral a in the positive direction over 360/m deg, without its end
    point a + 360/m deg (P(A), an image of A) and without a itself (A); no
    half B. The step divides 360/m into an integer number (at least 2) of
    steps near step_deg.
    """

    length = 360.0 / float(m)
    a = float(angle_a_deg) % 360.0
    n_steps = max(2, int(round(length / float(step_deg))))
    step = length / n_steps
    start_a = a - 360.0 if a > 180.0 else a
    return {'length': length, 'midpoint': (a + length) % 360.0, 'step': step,
            'A': {'start': start_a + step, 'end': start_a + length - step,
                  'n': n_steps - 1},
            'B': {'start': start_a, 'end': start_a, 'n': 0},
            'unique_range': {'m': int(m), 'from_deg': a,
                             'to_deg_excluded': a + length,
                             'end_point': 'not scanned: an image of A'}}


def distinct_images(coordinates, perms, tolerance, others=()):
    """
    The images of a geometry under G without those equal to it, to an
    earlier image, or to one of the other given geometries (the datapoints
    already in the database), after a rigid (proper) alignment within the
    tolerance.

    :param others:
        [(label, coordinates)] in the unit of coordinates.

    :return:
        (kept: [permutation index], dropped: [(permutation index, 'original',
        the index of the equal earlier image or the label of the equal other
        geometry, RMSD)]).
    """

    x = np.asarray(coordinates, dtype=float).reshape(-1, 3)
    seen = [('original', x)] + [(str(name), np.asarray(other, dtype=float).reshape(-1, 3))
                                for name, other in others]
    kept, dropped = [], []
    for index, perm in enumerate(perms):
        perm = np.asarray(perm, dtype=int)
        if np.array_equal(perm, np.arange(len(x))):
            continue
        y = x[perm]
        match = None
        for name, other in seen:
            rmsd = kabsch_rmsd(y, other)
            if rmsd <= tolerance:
                match = (index, name, rmsd)
                break
        if match is None:
            kept.append(index)
            seen.append((index, y))
        else:
            dropped.append(match)
    return kept, dropped


def permuted_cartesian(perm, coordinates, gradient, hessian):
    """The coordinates, gradient and Hessian of the image x[perm]: every
    Cartesian index 3a + k of the image is 3 perm[a] + k of the original
    (shapes kept)."""

    perm = np.asarray(perm, dtype=int)
    idx = (3 * perm[:, None] + np.arange(3)[None, :]).reshape(-1)
    x = np.asarray(coordinates, dtype=float)
    g = np.asarray(gradient, dtype=float)
    h = np.asarray(hessian, dtype=float)
    n3 = idx.size
    x_img = x.reshape(-1, 3)[perm].reshape(x.shape)
    g_img = g.reshape(-1)[idx].reshape(g.shape)
    h_img = h.reshape(n3, n3)[np.ix_(idx, idx)].reshape(h.shape)
    return x_img, g_img, h_img


def mapped_constraint(constraint, perm):
    """A coordinate (atom indices) of the original, on the atoms that carry it
    in the image x[perm] (same index base)."""

    inv = inverse_permutation(perm)
    return tuple(inv[int(a)] for a in constraint)


def seed_dihedral_keys(labels, bonds, z_dihedrals, rotatable_bonds,
                       existing_keys):
    """
    Part 1: a scanned dihedral for every rotatable bond that has none.

    :param labels:
        The element symbols.
    :param bonds:
        The bonds (0-based).
    :param z_dihedrals:
        The proper dihedrals of the z-matrix (0-based tuples).
    :param rotatable_bonds:
        The generator's rotatable bonds (0-based).
    :param existing_keys:
        The scanned dihedrals already there (1-based).

    :return:
        (added: [{'bond', 'dihedral'} 1-based], skipped: [{'bond', 'reason'}]).
    """

    labels = [str(x).strip().upper() for x in labels]
    covered = {frozenset((int(key[1]) - 1, int(key[2]) - 1))
               for key in existing_keys if key is not None}
    added, skipped = [], []
    for i, j in rotatable_bonds:
        bond = frozenset((int(i), int(j)))
        one_based = [int(i) + 1, int(j) + 1]
        if bond in covered:
            continue
        if bond_sides(len(labels), bonds, int(i), int(j)) is None:
            skipped.append({'bond': one_based, 'reason': 'the bond is in a ring'})
            continue
        rows = [tuple(int(a) for a in d) for d in z_dihedrals
                if frozenset((int(d[1]), int(d[2]))) == bond]
        if not rows:
            skipped.append({'bond': one_based,
                            'reason': 'no proper dihedral of the z-matrix '
                                      'around the bond'})
            continue
        heavy = [d for d in rows if labels[d[0]] != 'H' and labels[d[3]] != 'H']
        choice = (heavy or rows)[0]
        added.append({'bond': one_based, 'dihedral': [a + 1 for a in choice]})
        covered.add(bond)
    return added, skipped


def image_label(label, index):
    """The label of the image of a datapoint under G[index]."""

    return f'{label}{IMAGE_TAG}{int(index)}'


def is_image_label(label):
    return '_symmetry' in str(label)


# ------------------------------------------------------------------ S12: group, mirror, row map

def mirror_label(label):
    """The label of the mirror image sigma x of a datapoint."""

    return f'{label}{MIRROR_TAG}'


def relabelled_image_labels(labels):
    """The stored relabelled images among labels (S8, relabel 'images'):
    the labels <label>_symmetry_<digits>. Mirror images (<label>_symmetry_m)
    are not among them."""

    return [str(lab) for lab in labels if re.search(r'_symmetry_\d+$', str(lab))]


def source_label(label):
    """The label of the computed datapoint of an image (stored G image or
    mirror image); a computed datapoint's own label."""

    return str(label).split('_symmetry')[0]


def check_group(perms, labels):
    """
    Checks that perms is a permutation group of the atoms that preserves the
    elements: every member a permutation of range(n), the identity first,
    labels[p[a]] == labels[a], and closed under composition (x[p][q] =
    x[p[q]], so p o q = p[q]).

    :return:
        The list of problems (empty: a group).
    """

    labels = [str(x).strip().upper() for x in labels]
    n = len(labels)
    problems = []
    tuples = []
    for k, perm in enumerate(perms):
        perm = tuple(int(a) for a in perm)
        if sorted(perm) != list(range(n)):
            problems.append(f'member {k} is not a permutation of {n} atoms')
            continue
        moved = [a for a in range(n) if labels[perm[a]] != labels[a]]
        if moved:
            problems.append(f'member {k} maps atoms of other elements '
                            f'(1-based {[a + 1 for a in moved[:6]]})')
        tuples.append(perm)
    if problems:
        return problems
    identity = tuple(range(n))
    if not tuples or tuples[0] != identity:
        problems.append('the identity is not the first member')
    members = set(tuples)
    if len(members) != len(tuples):
        problems.append('a member is listed twice')
    for p in tuples:
        for q in tuples:
            if tuple(p[a] for a in q) not in members:
                problems.append('not closed under composition')
                return problems
    return problems


def mirrored_cartesian(coordinates, gradient, hessian):
    """The coordinates, gradient and Hessian of the mirror image sigma x,
    sigma = diag(-1, 1, 1) on every atom: x -> sigma x, g -> sigma g,
    H -> D H D with D = diag(sigma, ..., sigma) (shapes kept). A per-atom
    mass weighting commutes with sigma."""

    x = np.asarray(coordinates, dtype=float)
    g = np.asarray(gradient, dtype=float)
    h = np.asarray(hessian, dtype=float)
    n_atoms = x.size // 3
    d = np.tile(SIGMA, n_atoms)
    x_m = (x.reshape(-1) * d).reshape(x.shape)
    g_m = (g.reshape(-1) * d).reshape(g.shape)
    h_m = (d[:, None] * h.reshape(3 * n_atoms, 3 * n_atoms) *
           d[None, :]).reshape(h.shape)
    return x_m, g_m, h_m


def mirror_duplicate(coordinates, perms, tolerance, others=()):
    """
    Is the mirror image sigma x a duplicate? It is if, after a proper
    alignment (Kabsch RMSD over all atoms), it lies within the tolerance of
    x[P] for a P of perms (the identity included: a planar x), or of y[P]
    for one of the other geometries y (datapoints already there) and a P.

    :param coordinates:
        x (N, 3), in the unit of the tolerance.
    :param perms:
        G (the identity first).
    :param others:
        [(label, coordinates)] in the same unit.

    :return:
        None, or {'equal_to': 'itself' or the label, 'permutation_index',
        'rmsd'} of the first match (x itself is tried first). Only a match
        with 'itself' leaves the mirror out (S12b, M3: mirror_is_left_out);
        a match with another datapoint is a near-duplicate, logged.
    """

    x = np.asarray(coordinates, dtype=float).reshape(-1, 3)
    y = x * SIGMA
    candidates = [('itself', x)] + [(str(name), np.asarray(z, dtype=float).reshape(-1, 3))
                                    for name, z in others]
    for name, z in candidates:
        for index, perm in enumerate(perms):
            rmsd = kabsch_rmsd(y, z[np.asarray(perm, dtype=int)])
            if rmsd <= tolerance:
                return {'equal_to': name, 'permutation_index': int(index),
                        'rmsd': float(rmsd)}
    return None


def mirror_is_left_out(match):
    """S12b (M3): a mirror image is left out only if it is a copy of its own
    datapoint under G (sigma x within the duplicate distance of x[P], the
    identity included): the sum over G then holds it, and the closure under
    sigma stays exact through the sum. A mirror close to another datapoint is
    written (a near-duplicate datapoint is harmless; leaving it out would
    break the closure, records/S12/verifier_S12.md M3)."""

    return match is not None and match.get('equal_to') == 'itself'


def _near_duplicate_record(match):
    return {'label': match['equal_to'], 'permutation_index': int(match['permutation_index']),
            'rmsd_angstrom': float(match['rmsd'])}


def improper_tolerant_rows(perm, coords_flat, kinds_flat):
    """
    The row map of InterpolationDriver._permuted_rows (for every row of the
    flat z-matrix, the row that measures at x the coordinate it measures at
    x[perm]), where an improper is matched by (centre, set of the other
    three atoms) instead of exactly: VeloxChem's impropers have their centre
    first, and a relabelling can map one onto the same atoms in another
    order. Bonds, angles and dihedrals as in the strict map (either
    direction). None unless this is a bijection (and no two rows share a
    key).
    """

    def key(kind, atoms):
        if kind == 'improper':
            return kind, (atoms[0], frozenset(atoms[1:]))
        return kind, min(atoms, atoms[::-1])

    index = {}
    for r, (coord, kind) in enumerate(zip(coords_flat, kinds_flat)):
        k = key(kind, tuple(int(a) for a in coord))
        if k in index:
            return None
        index[k] = r
    rows = [index.get(key(kind, tuple(int(perm[a]) for a in coord)))
            for coord, kind in zip(coords_flat, kinds_flat)]
    if None in rows or len(set(rows)) != len(rows):
        return None
    return np.array(rows, dtype=np.int64)


def mirror_datapoint(datapoint, settings):
    """
    The mirror image of a datapoint, as a new InterpolationDatapoint: the
    stored Cartesian data mirrored (mirrored_cartesian, in the stored mass
    weighting); energy, eq_bond_lengths, z-matrix, inv_sqrt_masses, atom
    labels, confidence radius and all important coordinates (the four
    sections) copied unchanged (the atom map is the identity); then
    update_settings(settings) and transform_gradient_and_hessian, as for any
    datapoint (the MSI library, if on, enters through settings).
    """

    from .interpolationdatapoint import InterpolationDatapoint

    x_m, g_m, h_m = mirrored_cartesian(datapoint.cartesian_coordinates,
                                       datapoint.gradient, datapoint.hessian)
    point = InterpolationDatapoint(datapoint.z_matrix_dict)
    point.update_settings(settings)
    point.cartesian_coordinates = x_m
    point.eq_bond_lengths = copy.deepcopy(datapoint.eq_bond_lengths)
    point.imp_int_coordinates = copy.deepcopy(datapoint.imp_int_coordinates)
    point.inv_sqrt_masses = datapoint.inv_sqrt_masses
    point.atom_labels = copy.deepcopy(datapoint.atom_labels)
    point.energy = datapoint.energy
    point.gradient = g_m
    point.hessian = h_m
    point.transform_gradient_and_hessian()
    point.confidence_radius = datapoint.confidence_radius
    return point


# ------------------------------------------------------------------ the generator side

def _generator_class():
    from .imforcefieldgenerator import IMForceFieldGenerator
    return IMForceFieldGenerator


def _settings_of(generator):
    """The generator's checked settings, or None (the original then runs)."""

    settings = generator.__dict__.get(SETTINGS_ATTRIBUTE)
    if not isinstance(settings, dict):
        return None
    return settings


def _state_of(generator):
    state = generator.__dict__.get(STATE_ATTRIBUTE)
    if not isinstance(state, dict):
        state = {}
        generator.__dict__[STATE_ATTRIBUTE] = state
    return state


def _active_state(generator):
    """The state of a generator with the setting during its seed stage, or
    None (the wrappers then call the original; nothing is created on a
    generator without the setting)."""

    if _settings_of(generator) is None:
        return None
    state = generator.__dict__.get(STATE_ATTRIBUTE)
    if not isinstance(state, dict) or not state.get('active'):
        return None
    return state


def _info(generator, text):
    generator.ostream.print_info(f'symmetric seed: {text}')
    generator.ostream.flush()


def _warn(generator, state, text):
    generator.ostream.print_warning(f'symmetric seed: {text}')
    generator.ostream.flush()
    state.setdefault('log', {}).setdefault('warnings', []).append(text)


def _json_default(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (set, tuple, frozenset)):
        return list(obj)
    return str(obj)


def _write_log(generator, state):
    path = state.get('log_file')
    if path is None:
        return
    with open(path, 'w') as handle:
        json.dump(state['log'], handle, indent=1, default=_json_default)


def _reference(generator, molecule):
    """(labels, coordinates in Angstrom, bonds) of the reference geometry: the
    generator's input molecule."""

    labels = list(molecule.get_labels())
    coordinates = np.asarray(molecule.get_coordinates_in_angstrom(), dtype=float)
    bonds = bonds_of(molecule.get_connectivity_matrix())
    return labels, coordinates, bonds


def _s12_on(settings):
    """True if any S12 option is set (relabel 'sum', mirror or dynamics)."""

    return bool(settings) and (settings.get('relabel', 'images') == 'sum' or
                               bool(settings.get('mirror')) or
                               bool(settings.get('dynamics')))


def _database_labels(generator, root, settings):
    """The labels of the database of settings (read_labels, as the density
    count reads them); [] if there is no database yet."""

    database = settings.get('imforcefield_file') if isinstance(settings, dict) else None
    if not database or not Path(database).exists():
        return []
    from .interpolationdriver import InterpolationDriver
    driver = InterpolationDriver(generator.roots_z_matrix[root])
    driver.update_settings(settings)
    labels, _ = driver.read_labels()
    return [str(lab) for lab in labels]


def _refuse_stored_images(generator):
    """S12b, H1: the sum's key is refused for a database that holds stored
    relabelled images (S8's <label>_symmetry_<j>) or whose sidecar log says
    images: true, since the sum over G would count every relabelled copy
    twice (the refusal of relabel='sum' with images=True). Nothing is read
    for a database that does not exist yet (a new construction)."""

    for root, settings in (generator.states_interpolation_settings or {}).items():
        if not isinstance(settings, dict):
            continue
        database = settings.get('imforcefield_file')
        if not database or not Path(database).exists():
            continue
        images = relabelled_image_labels(_database_labels(generator, root, settings))
        reasons = []
        if images:
            reasons.append(f'it holds {len(images)} stored relabelled image(s) '
                           f"({', '.join(images[:3])}{', ...' if len(images) > 3 else ''})")
        log_file = Path(database).parent / LOG_NAME
        if log_file.exists():
            try:
                log = json.loads(log_file.read_text())
            except (OSError, ValueError):
                log = {}
            if isinstance(log, dict):
                flag = log.get('images', (log.get('settings') or {}).get('images'))
                if bool(flag):
                    reasons.append(f'its log {log_file} says images: true')
        assert_msg_critical(
            not reasons,
            f"use_symmetric_seed: relabel='sum' on the database {database}: "
            + '; '.join(reasons) + '. The sum over G with stored images would '
            'count every relabelled copy twice. Nothing was computed. Start a '
            'new database, or continue this one with S8\'s use_symmetric_seed '
            "(relabel='images').")


def _put_sum_keys(generator, perms, labels, state):
    """relabel='sum': check that G is a group (refuse otherwise) and write it
    as 'symmetry_permutations' into the interpolation settings of every root
    and into the sampling dicts; with dynamics=True also the dynamics key
    (mirror, duplicate rule, radius tie, log file) into the interpolation
    settings. S12b: refused for a database with stored relabelled images
    (H1); with mirror=True and dynamics=False the dynamics key is written for
    the radius tie only (L4: 'mirror' False, no mirror of the dynamics'
    points)."""

    _refuse_stored_images(generator)
    problems = check_group(perms, labels)
    assert_msg_critical(not problems,
                        'use_symmetric_seed: G is not a group of the atoms '
                        f'({"; ".join(problems)}); relabel=\'sum\' needs one. '
                        'Nothing was computed.')
    value = [[int(a) for a in p] for p in perms]
    dynamics = bool(state.get('dynamics'))
    tie_only = bool(state.get('mirror')) and not dynamics
    for settings in (generator.states_interpolation_settings or {}).values():
        if isinstance(settings, dict):
            settings[PERMUTATIONS_KEY] = copy.deepcopy(value)
            if dynamics or tie_only:
                settings[DYNAMICS_KEY] = {
                    'mirror': bool(state.get('mirror')) and dynamics,
                    'mirror_duplicate_angstrom': float(state['mirror_tolerance']),
                    'tie_radii': True, 'log_file': str(state['log_file'])}
    for settings in (getattr(generator, 'sampling_states_interpolation_settings', None)
                     or {}).values():
        if isinstance(settings, dict):
            settings[PERMUTATIONS_KEY] = copy.deepcopy(value)
    state['perms'] = perms
    _info(generator, f"'{PERMUTATIONS_KEY}' ({len(perms)} relabellings) written "
                     'into the interpolation settings of every driver' +
                     (f"; '{DYNAMICS_KEY}' for the dynamics stage (mirror "
                      f"{bool(state.get('mirror'))}, radius tie)"
                      if dynamics else
                      f"; '{DYNAMICS_KEY}' for the radius tie of the stored mirrors "
                      "(dynamics=False: the dynamics' new points get no mirror, so "
                      'the interpolation is not mirror-symmetric near them)'
                      if tie_only else ''))


def _ensure_sum_keys(generator):
    """relabel='sum' on a generator whose seed stage did not run in this
    process (a restart from an existing database, or another seed stage):
    G is computed at the generator's input molecule and the keys written
    before the dynamics. Nothing if the keys are there."""

    settings = _settings_of(generator)
    root = generator.roots_to_follow[0]
    target = (generator.states_interpolation_settings or {}).get(root)
    if (not isinstance(target, dict) or target.get(PERMUTATIONS_KEY) is not None
            or getattr(generator, 'molecule', None) is None):
        return
    # S12b, H1: before anything is printed or written
    _refuse_stored_images(generator)
    molecule = generator.molecule
    labels, coordinates, bonds = _reference(generator, molecule)
    rotatable = [tuple(int(a) for a in b) for b in (generator.all_rotatable_bonds or [])]
    # >>> msi-library (2026-12-30): the copies of a library with the methyl
    # shift give way to G
    from .imlibraryworkflow import yield_methyl_copies
    yield_methyl_copies(generator)
    # <<< msi-library
    perm_sym = str(target.get('permutation_symmetry', 'none')).lower()
    assert_msg_critical(perm_sym == 'none',
                        f"use_symmetric_seed: relabel='sum' and permutation_symmetry "
                        f"'{perm_sym}' would sum the same copies twice")
    if settings.get('dynamics'):
        assert_msg_critical(
            not bool((generator.sampling_settings or {}).get('enabled', False)),
            'use_symmetric_seed: dynamics=True with the xTB sampling pre-screen '
            'is not supported')
    try:
        perms = feasible_automorphisms(labels, coordinates, bonds, rotatable,
                                       float(settings['tolerance_angstrom']),
                                       max_count=int(settings['max_images']) + 1)
    except ValueError as error:
        assert_msg_critical(False, f'use_symmetric_seed: {error}.')
    state = _state_of(generator)
    log_file = str(Path(target['imforcefield_file']).parent / LOG_NAME)
    state.update({'log_file': log_file, 'mirror': bool(settings.get('mirror')),
                  'dynamics': bool(settings.get('dynamics')),
                  'mirror_tolerance': float(settings.get(
                      'mirror_duplicate_angstrom',
                      S12_DEFAULTS['mirror_duplicate_angstrom'])),
                  'relabel': 'sum', 'labels': labels, 'bonds': bonds})
    _info(generator, f'no seed stage in this run (restart): G computed at the input '
                     f'molecule, {len(perms)} element(s)')
    _put_sum_keys(generator, perms, labels, state)
    entry = {'settings': dict(settings), 'group_n': len(perms),
             'permutations': [list(p) for p in perms],
             'reference_geometry': 'the generator input molecule (Angstrom)'}
    log = {}
    if Path(log_file).exists():
        try:
            log = json.loads(Path(log_file).read_text())
        except (OSError, ValueError):
            log = {}
    if not isinstance(log, dict):
        log = {}
    if not log:
        log = {'kind': 'seed_symmetry_log', 'module': 'veloxchem.imseedsymmetry',
               'settings': dict(settings), 'database': str(target['imforcefield_file']),
               'convention': CONVENTION,
               'group': {'n': len(perms), 'permutations': [list(p) for p in perms]},
               'relabel': 'sum', 'mirror': bool(settings.get('mirror')),
               'dynamics': bool(settings.get('dynamics')), 'mirrors': []}
    else:
        # S12b (H1, the reader): from this run on the construction uses the
        # sum, so a reader of this log (symmetric_interpolation_settings) must
        # too; an older log without 'relabel' (S8, images False after H1)
        # gets it, and the group if it has none
        if log.get('relabel') != 'sum':
            entry['log_relabel_before'] = log.get('relabel')
            log.update({'relabel': 'sum', 'mirror': bool(settings.get('mirror')),
                        'dynamics': bool(settings.get('dynamics')),
                        'mirror_duplicate_angstrom': state['mirror_tolerance']})
            log.setdefault('mirrors', [])
        group = log.get('group') or {}
        if not group.get('permutations'):
            log['group'] = {'n': len(perms), 'permutations': [list(p) for p in perms]}
        elif ({tuple(int(a) for a in p) for p in group['permutations']} !=
              {tuple(int(a) for a in p) for p in perms}):
            entry['group_differs_from_log'] = True
            generator.ostream.print_warning(
                f"symmetric seed: the relabellings G at this run's input molecule "
                f"({len(perms)}) differ from those of the log "
                f"({len(group['permutations'])}): the dynamics sums over the new G, a "
                'reader of the log over the old one')
            generator.ostream.flush()
    if settings.get('mirror'):
        # S12b, M2: every computed datapoint gets its mirror before the
        # dynamics (no QM), so that the database is closed under sigma
        backfill = _backfill_mirrors(generator, root, target, perms, state)
        log.setdefault('mirrors', []).extend(backfill)
        entry['mirrors_backfilled'] = {
            'n_written': sum(1 for b in backfill if not b['left_out']),
            'n_left_out': sum(1 for b in backfill if b['left_out']),
            'labels': [b['label'] for b in backfill if not b['left_out']]}
    log.setdefault('restarts', []).append(entry)
    with open(log_file, 'w') as handle:
        json.dump(log, handle, indent=1, default=_json_default)


def _backfill_mirrors(generator, root, settings, perms, state):
    """S12b, M2: on a restart (or after a seed stage other than the network)
    with mirror=True, the mirror image of every computed datapoint of the
    database that has none, written before the dynamics: the source read
    from the database (its stored metric: mass-weighted if the stored
    Cartesian gradient says so), mirror_datapoint, the duplicate rule (left
    out only as a copy of the datapoint itself under G), written to the
    database (as the dynamics' mirrors are). No QM. Returns the log entries
    (stage 'restart')."""

    import h5py
    from .interpolationdatapoint import InterpolationDatapoint
    from .interpolationdriver import InterpolationDriver
    from .veloxchemlib import bohr_in_angstrom

    database = settings.get('imforcefield_file')
    if not database or not Path(database).exists():
        return []
    driver = InterpolationDriver(generator.roots_z_matrix[root])
    driver.update_settings(settings)
    labels, z_matrix = driver.read_labels()
    labels = [str(lab) for lab in labels]
    present = set(labels)
    def order(lab):
        parts = lab.split('_')
        return (int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0, lab)

    computed = sorted((lab for lab in labels if not is_image_label(lab)), key=order)
    missing = [lab for lab in computed if mirror_label(lab) not in present]
    if not missing:
        return []
    tolerance = float(state['mirror_tolerance'])
    masses = np.asarray(generator.molecule.get_masses(), dtype=float)
    inv_sqrt = 1.0 / np.sqrt(np.repeat(masses, 3))
    entries = []
    geometries = None
    for label in missing:
        point = InterpolationDatapoint(z_matrix)
        point.update_settings(settings)
        point.read_hdf5(database, label)
        with h5py.File(database, 'r') as h5f:
            name = str(point.point_label) + '_cartesian_gradient'
            weighted = h5f[name].attrs.get('mass_weighted') if name in h5f else None
        if weighted is None:
            weighted = bool(settings.get('use_mass_weight', False))
        point.inv_sqrt_masses = inv_sqrt if bool(weighted) else None
        if geometries is None:
            geometries = [(n, xyz * bohr_in_angstrom())
                          for n, xyz in _database_geometries(generator, point)]
        x = np.asarray(point.cartesian_coordinates, dtype=float).reshape(-1, 3)
        others = [(n, xyz) for n, xyz in geometries if n != label]
        match = mirror_duplicate(x * bohr_in_angstrom(), perms, tolerance, others)
        entry = {'stage': 'restart', 'source': label}
        if mirror_is_left_out(match):
            entry.update(label=None, left_out=True, equal_to=match['equal_to'],
                         permutation_index=match['permutation_index'],
                         rmsd_angstrom=match['rmsd'])
            _info(generator, f"{label}: no mirror image in the database; left out (equal "
                             f"to itself under G[{match['permutation_index']}] after a "
                             f"proper alignment, RMSD {match['rmsd']:.2e} Angstrom)")
        else:
            mirror = mirror_datapoint(point, settings)
            name = mirror_label(label)
            mirror.write_hdf5(database, name)
            geometries.append((name, np.asarray(mirror.cartesian_coordinates,
                                                dtype=float).reshape(-1, 3) * bohr_in_angstrom()))
            entry.update(label=name, left_out=False,
                         important_coordinates={
                             s: len((mirror.imp_int_coordinates or {}).get(s, []))
                             for s in SECTIONS})
            if match is not None:
                entry['near_duplicate_of'] = _near_duplicate_record(match)
            _info(generator, f'{label}: no mirror image in the database; {name} written '
                             '(restart, before the dynamics)' +
                             (f" (a near-duplicate of {match['equal_to']} under "
                              f"G[{match['permutation_index']}], RMSD {match['rmsd']:.2e} "
                              'Angstrom)' if match is not None else ''))
        entries.append(entry)
    n_written = sum(1 for e in entries if not e['left_out'])
    _info(generator, f'restart: {len(computed)} computed datapoint(s), {len(missing)} '
                     f'without a mirror image: {n_written} mirror image(s) written, '
                     f'{len(entries) - n_written} left out as copies of themselves under G')
    return entries


def _start_seed_stage(generator, molecule):
    """Before the original seed stage: G, part 1, the log. Raises before any
    QM (G larger than max_images)."""

    settings = _settings_of(generator)
    state = _state_of(generator)
    root = generator.roots_to_follow[0]
    database = generator.states_interpolation_settings[root]['imforcefield_file']
    labels, coordinates, bonds = _reference(generator, molecule)
    rotatable = [tuple(int(a) for a in b) for b in (generator.all_rotatable_bonds or [])]
    images = bool(settings['images'])
    # S12: relabel='sum' covers the relabelled copies in the driver's sum
    relabel = settings.get('relabel', S12_DEFAULTS['relabel'])
    summed = relabel == 'sum'
    mirror = bool(settings.get('mirror', False))
    dynamics = bool(settings.get('dynamics', False))
    unique = bool(settings['unique_range']) and (images or summed)
    state.clear()
    state.update({
        'active': False, 'drivers': [], 'writing': False,
        'log_file': str(Path(database).parent / LOG_NAME),
        'perms': None, 'bonds': bonds, 'labels': labels,
        'images': images, 'unique_range': unique,
        'tolerance': float(settings['tolerance_angstrom']),
        'range_tolerance': float(settings['range_tolerance_angstrom']),
        'relabel': relabel, 'mirror': mirror, 'dynamics': dynamics,
        'mirror_tolerance': float(settings.get(
            'mirror_duplicate_angstrom', S12_DEFAULTS['mirror_duplicate_angstrom'])),
    })
    log = {'kind': 'seed_symmetry_log', 'module': 'veloxchem.imseedsymmetry',
           'settings': dict(settings), 'database': str(database),
           'reference_geometry': 'the generator input molecule (Angstrom)',
           'convention': CONVENTION, 'group': None, 'bonds_added': [],
           'bonds_skipped': [], 'paths': [], 'datapoints': [], 'warnings': []}
    if _s12_on(settings):
        log.update({'relabel': relabel, 'mirror': mirror, 'dynamics': dynamics,
                    'mirror_convention': 'sigma = diag(-1, 1, 1) on every atom; '
                                         'identity atom map',
                    'mirror_duplicate_angstrom': state['mirror_tolerance'],
                    'mirrors': []})
    state['log'] = log
    _info(generator, f"on (unique_range {settings['unique_range']}, images "
                     f"{images}, tolerance {state['tolerance']} Angstrom, "
                     f"max_images {settings['max_images']}, scan_bonds "
                     f"{settings['scan_bonds']}, range tolerance "
                     f"{state['range_tolerance']} Angstrom)")
    if _s12_on(settings):
        _info(generator, f"relabel '{relabel}', mirror {mirror}, dynamics "
                         f"{dynamics}, mirror duplicate rule "
                         f"{state['mirror_tolerance']} Angstrom")
    if settings['unique_range'] and not (images or summed):
        _warn(generator, state, 'unique_range needs images: the unique range '
                                '(part 2) is off because images=False')
    if summed:
        # >>> msi-library (2026-12-30): the copies of a library with the
        # methyl shift give way to G
        from .imlibraryworkflow import yield_methyl_copies
        yield_methyl_copies(generator)
        # <<< msi-library
    perm_sym = str(generator.states_interpolation_settings[root].get(
        'permutation_symmetry', 'none')).lower()
    if summed:
        assert_msg_critical(
            perm_sym == 'none',
            f"use_symmetric_seed: relabel='sum' and the interpolation's "
            f"permutation_symmetry '{perm_sym}' would sum the same copies "
            "twice; set permutation_symmetry = 'none'. Nothing was computed.")
    elif images and perm_sym != 'none':
        _warn(generator, state,
              f"the interpolation's permutation_symmetry is '{perm_sym}': it "
              'and the symmetry images would count the same images twice; '
              "set permutation_symmetry = 'none' or images = False")
    if dynamics:
        assert_msg_critical(
            not bool((generator.sampling_settings or {}).get('enabled', False)),
            'use_symmetric_seed: dynamics=True with the xTB sampling '
            "pre-screen (sampling_settings['enabled']) is not supported (the "
            "collector's sampling lists are parallel to its datapoints). "
            'Nothing was computed.')

    if images or unique or summed:
        fragments, _ = rigid_fragments(len(labels), bonds, rotatable)
        try:
            perms = feasible_automorphisms(
                labels, coordinates, bonds, rotatable, state['tolerance'],
                max_count=int(settings['max_images']) + 1)
        except ValueError as error:
            assert_msg_critical(False, f'use_symmetric_seed: {error}. Nothing '
                                       'was computed (refused before the '
                                       'seed stage).')
        state['perms'] = perms
        log['group'] = {'n': len(perms), 'permutations': [list(p) for p in perms],
                        'orders': [permutation_order(p) for p in perms],
                        'rigid_fragments_1based': [[a + 1 for a in f]
                                                   for f in fragments],
                        'rotatable_bonds_1based': [[a + 1, b + 1]
                                                   for a, b in rotatable]}
        if summed:
            _info(generator, f'the group G of feasible automorphisms has '
                             f'{len(perms)} element(s) ({len(fragments)} rigid '
                             f'fragments, {len(rotatable)} rotatable bonds): the '
                             'interpolation sums over them (relabel sum)')
            _put_sum_keys(generator, perms, labels, state)
        else:
            _info(generator, f'the group G of feasible automorphisms has {len(perms)} '
                             f'element(s) ({len(fragments)} rigid fragments, '
                             f'{len(rotatable)} rotatable bonds): up to '
                             f'{len(perms) - 1} image(s) per seed datapoint')

    seeds = (generator.seed_structures or {}).get(root)
    if settings['scan_bonds'] and seeds is None:
        _info(generator, 'no seed structures: part 1 skipped (the seed stage '
                         'checks this itself)')
    elif settings['scan_bonds']:
        z_dihedrals = generator.roots_z_matrix[root]['dihedrals']
        added, skipped = seed_dihedral_keys(labels, bonds, z_dihedrals, rotatable,
                                            list(seeds.keys()))
        for entry in added:
            key = tuple(entry['dihedral'])
            # the network reads only the keys (the conformers are
            # seed_conformers); the value mirrors set_up_the_system's
            seeds[key] = [(generator._copy_molecule(c, molecule), 'normal')
                          for c in (generator.seed_conformers or [])]
        log['bonds_added'] = added
        log['bonds_skipped'] = skipped
        if added:
            _info(generator, 'scanned dihedrals added for the rotatable bonds '
                             'without one (1-based): '
                             f"{[tuple(e['dihedral']) for e in added]}")
        else:
            _info(generator, 'every rotatable bond has a scanned dihedral '
                             'already; none added')
        for entry in skipped:
            _info(generator, f"bond {entry['bond']} not added: {entry['reason']}")
    _write_log(generator, state)
    return state


def _database_geometries(generator, datapoint):
    """[(label, coordinates in bohr)] of the datapoints in the database of
    the root (read with h5py; the bond mode of the datapoint)."""

    import h5py
    root = generator.roots_to_follow[0]
    database = generator.states_interpolation_settings[root]['imforcefield_file']
    if not Path(database).exists():
        return []
    suffix = datapoint._full_point_label('') + '_cartesian_coordinates'
    out = []
    with h5py.File(database, 'r') as h5f:
        for key in h5f.keys():
            if key.endswith(suffix):
                out.append((key[:-len(suffix)], np.array(h5f[key], dtype=float)))
    return out


def _image_datapoints(generator, state, datapoint, label):
    """The image datapoints of a written seed datapoint: [(label, point,
    record)] and the record of the datapoint for the log."""

    perms = state['perms']
    from .veloxchemlib import bohr_in_angstrom
    x_bohr = np.asarray(datapoint.cartesian_coordinates, dtype=float).reshape(-1, 3)
    others = [(name, xyz * bohr_in_angstrom())
              for name, xyz in _database_geometries(generator, datapoint)
              if name != label]
    kept, dropped = distinct_images(x_bohr * bohr_in_angstrom(), perms,
                                    state['tolerance'], others)
    entry = {'label': label, 'images': [], 'dropped': [
        {'permutation_index': int(i),
         'equal_to': image_label(label, name) if isinstance(name, int) else name,
         'rmsd_angstrom': float(r)}
        for i, name, r in dropped]}
    z_matrix = datapoint.z_matrix_dict
    root = generator.roots_to_follow[0]
    settings = generator.states_interpolation_settings[root]
    molecule = generator.molecule
    inv_sqrt = datapoint.inv_sqrt_masses
    out = []
    from .molecule import Molecule
    for index in kept:
        perm = np.asarray(perms[index], dtype=int)
        x_img, g_img, h_img = permuted_cartesian(perm, datapoint.cartesian_coordinates,
                                                 datapoint.gradient, datapoint.hessian)
        n3 = g_img.size
        if inv_sqrt is not None:
            inv = np.asarray(inv_sqrt, dtype=float).reshape(-1)
            idx = (3 * perm[:, None] + np.arange(3)[None, :]).reshape(-1)
            assert_msg_critical(np.array_equal(inv[idx], inv),
                                'symmetric seed: a permutation maps atoms of '
                                'different masses')
            g_plain = g_img.reshape(-1) / inv
            h_plain = h_img.reshape(n3, n3) / inv[:, None] / inv[None, :]
        else:
            g_plain = g_img.reshape(-1)
            h_plain = h_img.reshape(n3, n3)
        constraints, dropped_constraints = [], []
        for section in ('bonds', 'angles', 'dihedrals', 'impropers'):
            for coordinate in (datapoint.imp_int_coordinates or {}).get(section, []):
                mapped = mapped_constraint(coordinate, perm)
                one_based = tuple(a + 1 for a in mapped)
                oriented = None
                if section != 'impropers':
                    oriented = generator._zmat_oriented(one_based, z_matrix[section])
                if oriented is None:
                    dropped_constraints.append({
                        'section': section,
                        'original_1based': [int(a) + 1 for a in coordinate],
                        'image_1based': list(one_based)})
                    _info(generator, f'{image_label(label, index)}: the important '
                                     f'coordinate {tuple(int(a) + 1 for a in coordinate)} '
                                     f'maps to {one_based}, not a z-matrix row; '
                                     'dropped')
                else:
                    constraints.append(oriented)
        image_molecule = Molecule(molecule.get_labels(), x_img.reshape(-1, 3), 'bohr')
        image_molecule.set_charge(molecule.get_charge())
        image_molecule.set_multiplicity(molecule.get_multiplicity())
        point = generator._build_interpolation_datapoint(
            image_molecule, z_matrix, settings, constraints, datapoint.energy,
            g_plain.reshape(-1, 3), h_plain, inv_sqrt)
        # the stored Cartesian data are exactly the permuted stored data
        if not (np.array_equal(np.asarray(point.gradient).reshape(-1), g_img.reshape(-1))
                and np.array_equal(np.asarray(point.hessian).reshape(n3, n3),
                                   h_img.reshape(n3, n3))):
            point.gradient = g_img.reshape(np.shape(datapoint.gradient))
            point.hessian = h_img.reshape(np.shape(datapoint.hessian))
            point.transform_gradient_and_hessian()
        point.confidence_radius = datapoint.confidence_radius
        record = {'label': image_label(label, index), 'permutation_index': int(index),
                  'constraints_1based': [list(c) for c in constraints],
                  'constraints_dropped': dropped_constraints}
        out.append((image_label(label, index), point, record))
    return out, entry


def _write_images(generator, original, impes_coordinate, target_root,
                  interpolation_settings, label):
    state = _state_of(generator)
    images, entry = _image_datapoints(generator, state, impes_coordinate, label)
    driver = state['drivers'][-1] if state['drivers'] else None
    state['writing'] = True
    try:
        for image, point, record in images:
            original(generator, point, target_root, interpolation_settings, image)
            if driver is not None:
                driver.qm_data_points.append(point)
            record['in_memory_driver'] = driver is not None
            entry['images'].append(record)
    finally:
        state['writing'] = False
    state['log']['datapoints'].append(entry)
    _write_log(generator, state)
    names = [r['label'] for r in entry['images']]
    text = f'{label}: {len(names)} symmetry image(s) written'
    if names:
        text += f" ({', '.join(names)})"
    if entry['dropped']:
        text += (f"; {len(entry['dropped'])} image(s) equal to the datapoint or "
                 'to another image after alignment left out')
    if driver is not None and names:
        text += '; added to the in-memory driver of the growth'
    _info(generator, text)


def _write_mirror(generator, original, impes_coordinate, target_root,
                  interpolation_settings, label):
    """Seed stage, mirror=True: the mirror image of a written computed
    datapoint, written right after it (database and _org copy, with the
    original writer) and appended to the in-memory driver of the growth;
    left out if a duplicate (mirror_duplicate against x[P] and every
    datapoint of the database under G)."""

    from .veloxchemlib import bohr_in_angstrom

    state = _state_of(generator)
    perms = state.get('perms') or [tuple(range(len(state['labels'])))]
    x = np.asarray(impes_coordinate.cartesian_coordinates, dtype=float).reshape(-1, 3)
    others = [(name, xyz * bohr_in_angstrom())
              for name, xyz in _database_geometries(generator, impes_coordinate)
              if name != label]
    match = mirror_duplicate(x * bohr_in_angstrom(), perms, state['mirror_tolerance'],
                             others)
    entry = {'stage': 'seed', 'source': label}
    driver = state['drivers'][-1] if state['drivers'] else None
    if mirror_is_left_out(match):
        entry.update(label=None, left_out=True, equal_to=match['equal_to'],
                     permutation_index=match['permutation_index'],
                     rmsd_angstrom=match['rmsd'])
        _info(generator, f"{label}: mirror image left out (equal to "
                         f"{match['equal_to']} under G[{match['permutation_index']}] "
                         f"after a proper alignment, RMSD {match['rmsd']:.2e} Angstrom)")
    else:
        point = mirror_datapoint(impes_coordinate,
                                 interpolation_settings[target_root])
        name = mirror_label(label)
        state['writing'] = True
        try:
            original(generator, point, target_root, interpolation_settings, name)
        finally:
            state['writing'] = False
        if driver is not None:
            driver.qm_data_points.append(point)
        entry.update(label=name, left_out=False, in_memory_driver=driver is not None,
                     important_coordinates={s: len((point.imp_int_coordinates or {}).get(s, []))
                                            for s in SECTIONS})
        if match is not None:
            # S12b, M3: close to another datapoint (or a copy of one): written
            entry['near_duplicate_of'] = _near_duplicate_record(match)
        _info(generator, f'{label}: mirror image {name} written' +
                         ('; added to the in-memory driver of the growth'
                          if driver is not None else '') +
                         (f" (a near-duplicate of {match['equal_to']} under "
                          f"G[{match['permutation_index']}], RMSD {match['rmsd']:.2e} "
                          'Angstrom)' if match is not None else ''))
    state['log'].setdefault('mirrors', []).append(entry)
    _write_log(generator, state)


def _make_wrapper(name, original):

    if name == '_seed_conformer_network':

        def wrapper(self, *args, **kwargs):
            if _settings_of(self) is None:
                return original(self, *args, **kwargs)
            molecule = args[0] if args else kwargs['molecule']
            state = _start_seed_stage(self, molecule)
            state['active'] = True
            completed = False
            try:
                result = original(self, *args, **kwargs)
                completed = True
                return result
            finally:
                state['active'] = False
                state['drivers'] = []
                n_images = sum(len(e['images']) for e in state['log']['datapoints'])
                state['log']['summary'] = {
                    'n_datapoints_with_images': len(state['log']['datapoints']),
                    'n_images': n_images,
                    'n_paths_unique_range': sum(1 for p in state['log']['paths']
                                                if p.get('exact')),
                    'n_bonds_added': len(state['log']['bonds_added']),
                    'completed': completed}
                if 'mirrors' in state['log']:
                    mirrors = state['log']['mirrors']
                    state['log']['summary'].update(
                        n_mirrors=sum(1 for m in mirrors if not m.get('left_out')),
                        n_mirrors_left_out=sum(1 for m in mirrors if m.get('left_out')))
                _write_log(self, state)
                _info(self, f"seed stage {'done' if completed else 'stopped by an exception'}: "
                            f"{n_images} symmetry image(s) of "
                            f"{len(state['log']['datapoints'])} datapoint(s); "
                            f"log {state['log_file']}")
                if 'mirrors' in state['log']:
                    summary = state['log']['summary']
                    _info(self, f"seed stage: {summary['n_mirrors']} mirror image(s), "
                                f"{summary['n_mirrors_left_out']} left out as duplicates")

    elif name == '_relaxed_path_scan':

        def wrapper(self, path, network, minima, states_basis, settings,
                    path_log, *args, **kwargs):
            state = _active_state(self)
            if state is None or not state.get('unique_range'):
                return original(self, path, network, minima, states_basis,
                                settings, path_log, *args, **kwargs)
            if path.get('kind') == 'reaction' or path.get('orphan'):
                return original(self, path, network, minima, states_basis,
                                settings, path_log, *args, **kwargs)
            bond = network['bonds'][path['bond']]
            s1, s2 = bond['arcs'][path['arc']]
            if s1 != s2 or path['A'] != path['B']:
                return original(self, path, network, minima, states_basis,
                                settings, path_log, *args, **kwargs)
            key = tuple(int(a) for a in bond['key'])
            a_min = minima[path['A']]
            decision = unique_range_decision(
                a_min['molecule'].get_coordinates_in_angstrom(), state['perms'],
                state['bonds'], key, state['range_tolerance'])
            decision.update(path=int(path['index']), bond=int(path['bond']),
                            minimum=int(path['A']))
            state['log']['paths'].append(decision)
            if not decision['exact']:
                _info(self, f"path {path['index']}: full circle kept "
                            f"({decision['reason']})")
                _write_log(self, state)
                return original(self, path, network, minima, states_basis,
                                settings, path_log, *args, **kwargs)
            cls = type(self)
            m = decision['m']

            def spec(angle_a_deg, angle_b_deg, step_deg, full_circle=False,
                     single=False, direction=1):
                if full_circle and not single:
                    out = unique_range_spec(angle_a_deg, step_deg, m)
                    out['unique_range'].update(
                        rmsd_angstrom=decision['rmsd_angstrom'],
                        permutation_index=decision['permutation_index'])
                    decision['spec'] = dict(out)
                    return out
                return cls._path_scan_spec(angle_a_deg, angle_b_deg, step_deg,
                                           full_circle=full_circle,
                                           single=single, direction=direction)

            _info(self, f"path {path['index']}: bond {key} has an exact {m}-fold "
                        f"symmetry at minimum {path['A']} (RMSD "
                        f"{decision['rmsd_angstrom']:.4f} Angstrom): the unique "
                        f"range of {360.0 / m:g} deg is scanned; the images "
                        'cover the rest of the circle' if state.get('relabel') != 'sum'
                        else f"path {path['index']}: bond {key} has an exact {m}-fold "
                        f"symmetry at minimum {path['A']} (RMSD "
                        f"{decision['rmsd_angstrom']:.4f} Angstrom): the unique "
                        f"range of {360.0 / m:g} deg is scanned; the relabelled "
                        'copies of the sum over G cover the rest of the circle')
            self.__dict__['_path_scan_spec'] = spec
            try:
                return original(self, path, network, minima, states_basis,
                                settings, path_log, *args, **kwargs)
            finally:
                self.__dict__.pop('_path_scan_spec', None)
                _write_log(self, state)

    elif name == '_grow_path':

        def wrapper(self, path, candidates, driver, *args, **kwargs):
            state = _active_state(self)
            if state is None or not (state.get('images') or state.get('mirror')):
                return original(self, path, candidates, driver, *args, **kwargs)
            state['drivers'].append(driver)
            try:
                return original(self, path, candidates, driver, *args, **kwargs)
            finally:
                state['drivers'].pop()

    elif name == '_write_interpolation_datapoint':

        def wrapper(self, impes_coordinate, target_root, interpolation_settings,
                    label=None, *args, **kwargs):
            written = original(self, impes_coordinate, target_root,
                               interpolation_settings, label, *args, **kwargs)
            state = _active_state(self)
            if (state is None or state.get('writing') or
                    is_image_label(written)):
                return written
            if state.get('images') and state.get('perms') is not None:
                _write_images(self, original, impes_coordinate, target_root,
                              interpolation_settings, written)
            if state.get('mirror'):
                _write_mirror(self, original, impes_coordinate, target_root,
                              interpolation_settings, written)
            return written

    elif name == 'determine_datapoint_density':

        def wrapper(self, imforcefieldfile, *args, **kwargs):
            settings = _settings_of(self)
            if (settings is not None and settings.get('relabel') == 'sum' and
                    _active_state(self) is None):
                # S12: G and the keys before the dynamics also when no seed
                # stage ran in this process (restart)
                _ensure_sum_keys(self)
            densities = original(self, imforcefieldfile, *args, **kwargs)
            if settings is None or not (settings.get('images') or _s12_on(settings)):
                return densities
            from .interpolationdriver import InterpolationDriver
            out = dict(densities)
            for state_index in out:
                file = imforcefieldfile[state_index]['imforcefield_file']
                if not Path(file).exists():
                    continue
                driver = InterpolationDriver(self.roots_z_matrix[state_index])
                driver.update_settings(imforcefieldfile[state_index])
                labels, _ = driver.read_labels()
                out[state_index] -= sum(1 for lbl in labels if is_image_label(lbl))
            return out

    else:
        raise KeyError(name)

    wrapper.__name__ = original.__name__
    wrapper.__qualname__ = original.__qualname__
    wrapper.__doc__ = original.__doc__
    wrapper.__wrapped__ = original
    setattr(wrapper, WRAPPER_FLAG, True)
    return wrapper


def _is_wrapper(func):
    return bool(getattr(func, WRAPPER_FLAG, False))


# ------------------------------------------------------------------ S12: driver and collector wrappers

def _driver_key(driver):
    """The 'symmetry_permutations' of a driver's settings (update_settings
    keeps them in impes_dict), or None."""

    settings = driver.__dict__.get('impes_dict')
    if not isinstance(settings, dict):
        return None
    return settings.get(PERMUTATIONS_KEY)


def _driver_permutations(driver, value):
    """[None] + (G without the identity) as int arrays (the form of InterpolationDriver.
    _get_permutations), built once per update_settings (cached in
    driver.permutations, which update_settings resets): G checked to be an
    element-preserving group, the original's check that no permuted atom is
    excluded from the weights (symmetry_information[4]), one info line."""

    assert_msg_critical(
        str(driver.permutation_symmetry) == 'none',
        f"InterpolationDriver: '{PERMUTATIONS_KEY}' (imseedsymmetry, relabel "
        f"'sum') and permutation_symmetry '{driver.permutation_symmetry}' would "
        "sum the same copies twice; set permutation_symmetry = 'none'.")
    if driver.permutations is None:
        labels = list(driver.molecule.get_labels())
        perms = [tuple(int(a) for a in p) for p in value]
        problems = check_group(perms, labels)
        assert_msg_critical(not problems,
                            f"InterpolationDriver: '{PERMUTATIONS_KEY}' is not an "
                            f'element-preserving group of the {len(labels)} atoms: '
                            + '; '.join(problems))
        moved = sorted({a for p in perms for a in range(len(p)) if p[a] != a})
        excluded = set(int(a) for a in driver.symmetry_information[4])
        assert_msg_critical(
            not (excluded & set(moved)),
            f"InterpolationDriver: '{PERMUTATIONS_KEY}' needs the permuted atoms "
            f'{[a + 1 for a in moved]} (1-based) in the weights, but '
            'symmetry_information[4] excludes some of them. Set use_symmetry = '
            'False (OpenMMIMDynamics) or exclude_non_core = False '
            '(IMForceFieldGenerator).')
        driver.permutations = [None] + [np.asarray(p, dtype=np.int64)
                                        for p in perms[1:]]
        driver.ostream.print_info(
            f'Symmetric interpolation ({PERMUTATIONS_KEY}): the Shepard sum runs '
            f'over the {len(perms)} relabellings of G, moving the atoms '
            f'{[a + 1 for a in moved]} (1-based).')
        driver.ostream.flush()
    return driver.permutations


def _row_map_stats(driver):
    stats = driver.__dict__.get('_symmetric_row_map')
    if not isinstance(stats, dict):
        stats = {'calls': 0, 'strict': 0, 'improper_map': 0, 'unmapped': 0,
                 'improper_rows_remapped': 0}
        driver.__dict__['_symmetric_row_map'] = stats
    return stats


def _dynamics_config(settings):
    """The dynamics key of an interpolation settings dict that also carries
    G, or None (the collector wrappers then call the originals)."""

    if not isinstance(settings, dict):
        return None
    config = settings.get(DYNAMICS_KEY)
    if not isinstance(config, dict) or settings.get(PERMUTATIONS_KEY) is None:
        return None
    return config


def _dynamics_log(config):
    """The dynamics-stage block (log key 'dynamics_stage') of the sidecar log
    of config['log_file'] (kept per file in this process, started from the
    file's block if there is one)."""

    path = str(config.get('log_file'))
    block = _DYNAMICS_LOGS.get(path)
    if block is None:
        block = None
        if Path(path).exists():
            try:
                block = json.loads(Path(path).read_text()).get(DYNAMICS_LOG_KEY)
            except (OSError, ValueError, AttributeError):
                block = None
        if not isinstance(block, dict):
            block = {'mirrors': [], 'radius_ties': [], 'row_map': [],
                     'n_points_added': 0}
        _DYNAMICS_LOGS[path] = block
    return block


def _write_dynamics_log(config, block):
    """Merges the dynamics block into the sidecar log file."""

    path = config.get('log_file')
    if not path:
        return
    log = {}
    if Path(path).exists():
        try:
            log = json.loads(Path(path).read_text())
        except (OSError, ValueError):
            log = {}
    if not isinstance(log, dict):
        log = {}
    log[DYNAMICS_LOG_KEY] = block
    with open(path, 'w') as handle:
        json.dump(log, handle, indent=1, default=_json_default)


def _collector_info(collector, text):
    collector.ostream.print_info(f'symmetric database: {text}')
    collector.ostream.flush()


def _dynamics_mirrors(collector, settings, config, before):
    """After IMDatabasePointCollecter.add_point: the mirror image of every new
    computed point (or a logged leave-out), written to the database and
    inserted before its source in the collector's parallel lists
    (qm_data_point_dict, sorted_state_spec_im_labels), so that the newest
    computed point stays last; the driver's lists and caches refreshed."""

    from .veloxchemlib import bohr_in_angstrom

    root = 0
    points = collector.qm_data_point_dict[root]
    labels = collector.sorted_state_spec_im_labels[root]
    assert_msg_critical(len(points) == len(labels),
                        'symmetric database: the collector\'s datapoints and labels '
                        'are not parallel')
    block = _dynamics_log(config)
    new = list(zip(points[before:], labels[before:]))
    block['n_points_added'] = int(block.get('n_points_added', 0)) + len(new)
    driver = collector.impes_drivers[root]
    stats = dict(_row_map_stats(driver))
    block['row_map'].append(dict(stats, after_point=[str(lab) for _, lab in new]))
    if config.get('mirror'):
        perms = [np.asarray(p, dtype=int) for p in settings[PERMUTATIONS_KEY]]
        tolerance = float(config.get('mirror_duplicate_angstrom',
                                     S12_DEFAULTS['mirror_duplicate_angstrom']))
        database = settings['imforcefield_file']
        for point, label in new:
            x = np.asarray(point.cartesian_coordinates, dtype=float).reshape(-1, 3)
            others = [(str(lab), np.asarray(p.cartesian_coordinates, dtype=float).reshape(-1, 3)
                       * bohr_in_angstrom())
                      for p, lab in zip(points, labels) if p is not point]
            match = mirror_duplicate(x * bohr_in_angstrom(), perms, tolerance, others)
            entry = {'stage': 'dynamics', 'source': str(label)}
            if mirror_is_left_out(match):
                entry.update(label=None, left_out=True, equal_to=match['equal_to'],
                             permutation_index=match['permutation_index'],
                             rmsd_angstrom=match['rmsd'])
                block['mirrors'].append(entry)
                _collector_info(collector, f"{label}: mirror image left out (equal to "
                                           f"{match['equal_to']} under "
                                           f"G[{match['permutation_index']}], RMSD "
                                           f"{match['rmsd']:.2e} Angstrom)")
                continue
            mirror = mirror_datapoint(point, settings)
            name = mirror_label(label)
            mirror.point_label = mirror._full_point_label(name)
            mirror.write_hdf5(database, name)
            index = next(i for i, p in enumerate(points) if p is point)
            points.insert(index, mirror)
            labels.insert(index, name)
            entry.update(label=name, left_out=False, position=int(index),
                         important_coordinates={
                             s: len((mirror.imp_int_coordinates or {}).get(s, []))
                             for s in SECTIONS})
            if match is not None:
                # S12b, M3: close to another datapoint (or a copy of one): written
                entry['near_duplicate_of'] = _near_duplicate_record(match)
            block['mirrors'].append(entry)
            _collector_info(collector, f'{label}: mirror image {name} written and '
                                       'inserted before it' +
                                       (f" (a near-duplicate of {match['equal_to']} under "
                                        f"G[{match['permutation_index']}], RMSD "
                                        f"{match['rmsd']:.2e} Angstrom)"
                                        if match is not None else ''))
        driver.qm_data_points = points
        driver.labels = labels
        collector._refresh_interpolation_driver_caches(root)
    _write_dynamics_log(config, block)


def _tie_radii(collector, radii, datapoints, config, initial):
    """After the radius fit (S12b, M1: mirror-equivariant): per group, a
    computed datapoint and its images (labels with '_symmetry': mirror and
    stored G images, grouped by source_label), compare the radii before the
    fit (initial) and after it (radii):
      - the fit moved exactly one member: every member takes its radius;
      - it moved several: every member takes the mean of the moved ones;
      - it moved none: every member keeps its radius.
    A pair and its reflection therefore end with the same radii whichever
    side the fit's references lie on. The labels come from the collector's
    list that is parallel to datapoints (checked by point_label), else from
    the datapoints' own point_label. An image without its source keeps its
    radius (logged). Logged per group."""

    root = collector.current_state
    labels = None
    parallel = False
    own = collector.sorted_state_spec_im_labels.get(root)
    if (datapoints is collector.qm_data_point_dict.get(root) and own is not None
            and len(own) == len(datapoints)):
        parallel = all(str(dp.point_label) == dp._full_point_label(lab)
                       for dp, lab in zip(datapoints, own))
        if parallel:
            labels = list(own)
    if labels is None:
        labels = []
        for dp in datapoints:
            full = str(dp.point_label)
            suffix = dp._full_point_label('')
            labels.append(full[:-len(suffix)] if full.endswith(suffix) else full)
    fitted = np.array(radii, dtype=float).reshape(-1)
    before = np.array(initial, dtype=float).reshape(-1)
    assert_msg_critical(before.size == fitted.size == len(labels),
                        'symmetric database: the radii before and after the fit and '
                        'the datapoints differ in number')
    out = fitted.copy()
    index = {lab: i for i, lab in enumerate(labels)}
    members = {}
    for i, lab in enumerate(labels):
        if is_image_label(lab):
            members.setdefault(source_label(lab), []).append(i)
    ties, missing, groups = 0, [], []
    fit_moved = {'both': 0, 'source_only': 0, 'image_only': 0, 'neither': 0}
    rules = {'one': 0, 'mean': 0, 'neither': 0}
    for source in sorted(members, key=lambda s: index.get(s, -1)):
        images = members[source]
        j = index.get(source)
        if j is None:
            missing.extend(labels[i] for i in images)
            continue
        group = [j] + images
        moved = [k for k in group if fitted[k] != before[k]]
        for i in images:
            ties += 1
            key = ('both' if j in moved and i in moved else
                   'source_only' if j in moved else
                   'image_only' if i in moved else 'neither')
            fit_moved[key] += 1
        if len(moved) == 1:
            rule, value = 'one', float(fitted[moved[0]])
        elif moved:
            rule, value = 'mean', float(np.mean([fitted[k] for k in moved]))
        else:
            rule, value = 'neither', None
        rules[rule] += 1
        if value is not None:
            for k in group:
                out[k] = value
        record = {'source': labels[j], 'members': [labels[k] for k in group],
                  'moved': [labels[k] for k in moved], 'rule': rule,
                  'radius_before': [float(before[k]) for k in group],
                  'radius_fitted': [float(fitted[k]) for k in group],
                  'radius': [float(out[k]) for k in group]}
        if rule == 'neither' and len({float(fitted[k]) for k in group}) > 1:
            record['unequal_unmoved'] = True
        groups.append(record)
    changes = [abs(float(out[k]) - float(fitted[k])) for k in range(len(labels))]
    block = _dynamics_log(config)
    record = {'n_datapoints': len(labels), 'n_ties': ties,
              'n_changed': int(sum(1 for c in changes if c > 0.0)),
              'max_abs_change': float(max(changes)) if changes else 0.0,
              'labels_parallel_checked': bool(parallel), 'missing_source': missing,
              'fit_moved': fit_moved, 'rule': rules, 'groups': groups}
    block['radius_ties'].append(record)
    _write_dynamics_log(config, block)
    _collector_info(collector, f"radius tie: {ties} image(s) tied to their source "
                               f"({rules['one']} group(s) take the radius of the member "
                               f"the fit moved, {rules['mean']} the mean of the moved "
                               f"members, {rules['neither']} unmoved; {record['n_changed']} "
                               f"radii changed, largest change {record['max_abs_change']:.3g})")
    if isinstance(radii, np.ndarray):
        return out.reshape(radii.shape).astype(radii.dtype, copy=False)
    return out


def _make_db_wrapper(name, original):

    if name == '_get_permutations':

        def wrapper(self, *args, **kwargs):
            value = _driver_key(self)
            if value is None:
                return original(self, *args, **kwargs)
            return _driver_permutations(self, value)

    elif name == 'determine_important_internal_coordinates':

        def wrapper(self, *args, **kwargs):
            if _driver_key(self) is None:
                return original(self, *args, **kwargs)
            stats = _row_map_stats(self)
            strict = type(self)._permuted_rows

            def rows_map(perm, coords_flat, kinds_flat):
                stats['calls'] += 1
                rows = strict(perm, coords_flat, kinds_flat)
                if rows is not None:
                    stats['strict'] += 1
                    return rows
                rows = improper_tolerant_rows(perm, coords_flat, kinds_flat)
                if rows is None:
                    stats['unmapped'] += 1
                    return None
                stats['improper_map'] += 1
                stats['improper_rows_remapped'] += int(sum(
                    1 for r, (coord, kind) in enumerate(zip(coords_flat, kinds_flat))
                    if kind == 'improper' and
                    tuple(int(perm[a]) for a in coord) != tuple(coords_flat[rows[r]])))
                return rows

            saved = self.__dict__.get('_permuted_rows')
            self.__dict__['_permuted_rows'] = rows_map
            try:
                return original(self, *args, **kwargs)
            finally:
                if saved is None:
                    self.__dict__.pop('_permuted_rows', None)
                else:
                    self.__dict__['_permuted_rows'] = saved

    elif name == 'add_point':

        def wrapper(self, state_specific_molecules, *args, **kwargs):
            settings = (getattr(self, 'interpolation_settings', None) or {}).get(0)
            config = _dynamics_config(settings)
            if config is None:
                return original(self, state_specific_molecules, *args, **kwargs)
            # the mirrors are inserted into the lists (not with the sampling
            # pre-screen's parallel lists); S12b, L4: a key for the radius tie
            # only ('mirror' False) inserts nothing
            assert_msg_critical(
                not (config.get('mirror') and getattr(self, 'sampling_enabled', False)),
                'symmetric database: the dynamics stage with the xTB sampling '
                'pre-screen is not supported (its lists are parallel to the '
                'datapoints)')
            before = len(self.qm_data_point_dict[0])
            result = original(self, state_specific_molecules, *args, **kwargs)
            _dynamics_mirrors(self, settings, config, before)
            return result

    elif name == 'determine_trust_radius_gradient':

        def wrapper(self, molecules, qm_energies, qm_gradients, im_energies,
                    datapoints, interpolation_setting, *args, **kwargs):
            config = _dynamics_config(interpolation_setting)
            initial = None
            if config is not None:
                initial = [float(np.asarray(dp.confidence_radius).reshape(-1)[0])
                           for dp in datapoints]
            radii = original(self, molecules, qm_energies, qm_gradients, im_energies,
                             datapoints, interpolation_setting, *args, **kwargs)
            if config is None or not config.get('tie_radii', True):
                return radii
            return _tie_radii(self, radii, datapoints, config, initial)

    else:
        raise KeyError(name)

    wrapper.__name__ = original.__name__
    wrapper.__qualname__ = original.__qualname__
    wrapper.__doc__ = original.__doc__
    wrapper.__wrapped__ = original
    setattr(wrapper, WRAPPER_FLAG, True)
    return wrapper


def _db_class(module_name, class_name):
    import importlib
    module = importlib.import_module(f'{__package__}.{module_name}')
    return getattr(module, class_name)


def check_db_drift():
    """What the S12 wrappers rely on in InterpolationDriver,
    IMDatabasePointCollecter and IMForceFieldGenerator: the methods with
    their leading parameters, _permuted_rows a staticmethod, and the source
    lines of DB_SOURCE_FACTS. Returns the list of problems."""

    import inspect

    problems = []
    for _, module_name, class_name, name, params in DB_TARGETS:
        cls = _db_class(module_name, class_name)
        func = cls.__dict__.get(name)
        if _is_wrapper(func):
            func = func.__wrapped__
        if not isinstance(func, types.FunctionType):
            problems.append(f'{class_name}.{name} is missing or not a plain method')
            continue
        have = tuple(inspect.signature(func).parameters)
        if have[:len(params)] != params:
            problems.append(f'{class_name}.{name}{inspect.signature(func)}: the wrapper '
                            f'needs the leading parameters {params}')
    driver_cls = _db_class('interpolationdriver', 'InterpolationDriver')
    if not isinstance(driver_cls.__dict__.get('_permuted_rows'), staticmethod):
        problems.append('InterpolationDriver._permuted_rows is not a staticmethod '
                        '(the row map shadows it on the instance)')
    for module_name, class_name, name, text in DB_SOURCE_FACTS:
        func = _db_class(module_name, class_name).__dict__.get(name)
        if _is_wrapper(func):
            func = func.__wrapped__
        try:
            source = inspect.getsource(func)
        except (TypeError, OSError):
            problems.append(f'{class_name}.{name}: no source to check')
            continue
        if ' '.join(text.split()) not in ' '.join(source.split()):
            problems.append(f'{class_name}.{name} no longer contains {text!r}')
    return problems


def _db_foreign(groups):
    """[(method, what is installed)] of S12 target methods that are neither
    their module's function nor this module's wrapper."""

    out = []
    for group, module_name, class_name, name, _ in DB_TARGETS:
        if group not in groups:
            continue
        cls = _db_class(module_name, class_name)
        func = cls.__dict__.get(name)
        key = f'{class_name}.{name}'
        if _is_wrapper(func) and func is _DB_STATE['wrappers'].get(key):
            continue
        module = sys.modules.get(cls.__module__)
        if not (isinstance(func, types.FunctionType) and
                func.__module__ == cls.__module__ and
                func.__qualname__ == f'{cls.__qualname__}.{name}' and
                module is not None and
                Path(func.__code__.co_filename).resolve() ==
                Path(module.__file__).resolve()):
            out.append((key, f'{getattr(func, "__module__", "?")}.'
                             f'{getattr(func, "__qualname__", repr(func))}'))
    return out


def install_interpolation(groups=('driver',), by='an explicit call'):
    """Installs the S12 wrappers of the given groups ('driver': the
    permutation sum and the row map; 'collector': the dynamics mirrors and
    the radius tie), once per process each. Refused, with nothing changed, if
    a target is patched by someone else or what the wrappers rely on has
    drifted."""

    groups = tuple(g for g in groups if not _DB_STATE['installed'].get(g))
    if not groups:
        return status()
    foreign = _db_foreign(groups)
    assert_msg_critical(not foreign,
                        'symmetric database: the methods it wraps are patched '
                        'already: ' + '; '.join(f'{m} is {w}' for m, w in foreign))
    problems = check_db_drift()
    assert_msg_critical(not problems,
                        'symmetric database: the VeloxChem code it wraps has '
                        'changed: ' + '; '.join(problems) +
                        '. imseedsymmetry.py must be updated to the new code.')
    for group, module_name, class_name, name, _ in DB_TARGETS:
        if group not in groups:
            continue
        cls = _db_class(module_name, class_name)
        key = f'{class_name}.{name}'
        original = cls.__dict__[name]
        wrapper = _make_db_wrapper(name, original)
        _DB_STATE['originals'][key] = (cls, name, original)
        _DB_STATE['wrappers'][key] = wrapper
        setattr(cls, name, wrapper)
    for group in groups:
        _DB_STATE['installed'][group] = True
    _DB_STATE['installed_by'].append(f'{by}: {list(groups)}')
    return status()


def _uninstall_interpolation():
    for key, (cls, name, _) in _DB_STATE['originals'].items():
        assert_msg_critical(cls.__dict__.get(name) is _DB_STATE['wrappers'][key],
                            f'symmetric database: {key} is covered by a later '
                            'patch; remove it first')
    for key, (cls, name, original) in _DB_STATE['originals'].items():
        setattr(cls, name, original)
    _DB_STATE['originals'] = {}
    _DB_STATE['wrappers'] = {}
    for group in _DB_STATE['installed']:
        _DB_STATE['installed'][group] = False


def _db_methods():
    out = {}
    foreign = dict(_db_foreign(('driver', 'collector')))
    for group, module_name, class_name, name, _ in DB_TARGETS:
        key = f'{class_name}.{name}'
        func = _db_class(module_name, class_name).__dict__.get(name)
        if func is not None and func is _DB_STATE['wrappers'].get(key):
            out[key] = 'wrapper'
        elif key not in foreign:
            out[key] = 'original'
        else:
            out[key] = f'other: {foreign[key]}'
    return out


def check_drift(cls=None):
    """What the wrappers rely on in IMForceFieldGenerator: the methods with
    their leading parameters, and the source lines of SOURCE_FACTS. Returns
    the list of problems (empty: nothing has drifted)."""

    import inspect

    cls = _generator_class() if cls is None else cls
    problems = []
    for name, params in TARGETS:
        func = cls.__dict__.get(name)
        if _is_wrapper(func):
            func = func.__wrapped__
        if not isinstance(func, types.FunctionType):
            problems.append(f'IMForceFieldGenerator.{name} is missing or not a '
                            f'plain method ({func!r})')
            continue
        have = tuple(inspect.signature(func).parameters)
        if have[:len(params)] != params:
            problems.append(f'IMForceFieldGenerator.{name}{inspect.signature(func)}: '
                            f'the wrapper needs the leading parameters {params}')
    for name, text in SOURCE_FACTS:
        func = cls.__dict__.get(name)
        if _is_wrapper(func):
            func = func.__wrapped__
        try:
            source = inspect.getsource(func)
        except (TypeError, OSError):
            problems.append(f'IMForceFieldGenerator.{name}: no source to check')
            continue
        if ' '.join(text.split()) not in ' '.join(source.split()):
            problems.append(f'IMForceFieldGenerator.{name} no longer contains {text!r}')
    spec = cls.__dict__.get('_path_scan_spec')
    if not isinstance(spec, staticmethod):
        problems.append('IMForceFieldGenerator._path_scan_spec is not a '
                        'staticmethod (part 2 shadows it on the instance)')
    return problems


def _foreign(cls):
    """[(method, what is installed)] of target methods that are neither the
    function of the generator's module nor this module's wrapper."""

    out = []
    module = sys.modules.get(cls.__module__)
    for name, _ in TARGETS:
        func = cls.__dict__.get(name)
        if _is_wrapper(func) and func is _STATE['wrappers'].get(name):
            continue
        if not (isinstance(func, types.FunctionType) and
                func.__module__ == cls.__module__ and
                func.__qualname__ == f'{cls.__qualname__}.{name}' and
                module is not None and
                Path(func.__code__.co_filename).resolve() ==
                Path(module.__file__).resolve()):
            out.append((name, f'{getattr(func, "__module__", "?")}.'
                              f'{getattr(func, "__qualname__", repr(func))}'))
    return out


def install(by='an explicit call (use_symmetric_seed)'):
    """Installs the wrappers (once per process). Refused, with nothing
    changed, if a target method is patched by someone else or what the
    wrappers rely on has drifted. Returns status()."""

    cls = _generator_class()
    if _STATE['installed']:
        return status()
    foreign = _foreign(cls)
    assert_msg_critical(not foreign,
                        'use_symmetric_seed: the methods it wraps are patched '
                        'already: ' + '; '.join(f'{m} is {w}' for m, w in foreign))
    problems = check_drift(cls)
    assert_msg_critical(not problems,
                        'use_symmetric_seed: the IMForceFieldGenerator code it '
                        'wraps has changed: ' + '; '.join(problems) +
                        '. imseedsymmetry.py must be updated to the new code.')
    originals, wrappers = {}, {}
    for name, _ in TARGETS:
        originals[name] = cls.__dict__[name]
        wrappers[name] = _make_wrapper(name, originals[name])
    for name, wrapper in wrappers.items():
        setattr(cls, name, wrapper)
    _STATE.update(installed=True, originals=originals, wrappers=wrappers)
    _STATE['installed_by'].append(str(by))
    return status()


def uninstall():
    """Puts the original functions back (identity), the S12 wrappers of the
    driver and the collector included. Generators with the setting then run
    the original seed stage."""

    if any(_DB_STATE['installed'].values()):
        _uninstall_interpolation()
    if not _STATE['installed']:
        return status()
    cls = _generator_class()
    for name, original in _STATE['originals'].items():
        assert_msg_critical(cls.__dict__.get(name) is _STATE['wrappers'][name],
                            f'symmetric seed: IMForceFieldGenerator.{name} is '
                            'covered by a later patch; remove it first')
    for name, original in _STATE['originals'].items():
        setattr(cls, name, original)
    _STATE.update(installed=False, originals={}, wrappers={})
    return status()


def status(generator=None):
    """
    The state of the symmetric seed (vlx.symmetric_seed_status): whether the
    wrappers are installed, what each target method is now, and with a
    generator its settings and, after a seed stage, the log file and summary.
    """

    cls = _generator_class()
    foreign = dict(_foreign(cls))
    methods = {}
    for name, _ in TARGETS:
        func = cls.__dict__.get(name)
        if _STATE['installed'] and func is _STATE['wrappers'].get(name):
            methods[name] = 'wrapper'
        elif name not in foreign:
            methods[name] = 'original'
        else:
            methods[name] = f'other: {foreign[name]}'
    out = {'installed': bool(_STATE['installed']), 'methods': methods,
           'installed_by': list(_STATE['installed_by']),
           'generators_with_setting': len(_ENABLED),
           'interpolation': {'installed': dict(_DB_STATE['installed']),
                             'methods': _db_methods(),
                             'installed_by': list(_DB_STATE['installed_by'])}}
    if generator is not None:
        settings = _settings_of(generator)
        state = generator.__dict__.get(STATE_ATTRIBUTE) or {}
        log = state.get('log') or {}
        out['generator'] = {
            'settings': None if settings is None else dict(settings),
            'log_file': state.get('log_file'),
            'group_size': (log.get('group') or {}).get('n'),
            'bonds_added': log.get('bonds_added'),
            'summary': log.get('summary')}
    return out


def _check_options(unique_range, images, tolerance_angstrom, max_images,
                   scan_bonds, range_tolerance_angstrom):
    for name, value in (('unique_range', unique_range), ('images', images),
                        ('scan_bonds', scan_bonds)):
        assert_msg_critical(isinstance(value, (bool, np.bool_)),
                            f'use_symmetric_seed: {name} must be True or False '
                            f'(got {value!r})')
    for name, value in (('tolerance_angstrom', tolerance_angstrom),
                        ('range_tolerance_angstrom', range_tolerance_angstrom)):
        assert_msg_critical(
            isinstance(value, numbers.Real) and
            not isinstance(value, (bool, np.bool_)) and
            math.isfinite(float(value)) and float(value) > 0,
            f'use_symmetric_seed: {name} must be a positive number '
            f'(got {value!r})')
    assert_msg_critical(
        isinstance(max_images, numbers.Integral) and
        not isinstance(max_images, (bool, np.bool_)) and int(max_images) >= 1,
        f'use_symmetric_seed: max_images must be an integer >= 1 (got {max_images!r})')


def _check_s12_options(generator, images, relabel, mirror, dynamics,
                       mirror_duplicate_angstrom):
    assert_msg_critical(relabel in RELABEL_MODES,
                        f"use_symmetric_seed: relabel must be one of {RELABEL_MODES} "
                        f'(got {relabel!r})')
    for name, value in (('mirror', mirror), ('dynamics', dynamics)):
        assert_msg_critical(isinstance(value, (bool, np.bool_)),
                            f'use_symmetric_seed: {name} must be True or False '
                            f'(got {value!r})')
    assert_msg_critical(
        isinstance(mirror_duplicate_angstrom, numbers.Real) and
        not isinstance(mirror_duplicate_angstrom, (bool, np.bool_)) and
        math.isfinite(float(mirror_duplicate_angstrom)) and
        float(mirror_duplicate_angstrom) > 0,
        'use_symmetric_seed: mirror_duplicate_angstrom must be a positive number '
        f'(got {mirror_duplicate_angstrom!r})')
    assert_msg_critical(
        not (relabel == 'sum' and images),
        "use_symmetric_seed: relabel='sum' with images=True would count every "
        'relabelled copy twice (stored images and the sum); set images=False')
    for name, value in (('mirror', mirror), ('dynamics', dynamics)):
        assert_msg_critical(
            not (value and relabel != 'sum'),
            f"use_symmetric_seed: {name}=True needs relabel='sum' (the stored "
            'images of relabel=\'images\' are not made for the mirror or the '
            'dynamics stage)')
    if relabel == 'sum':
        # >>> msi-library (2026-12-30): the copies of a library with the
        # methyl shift give way to G
        from .imlibraryworkflow import yield_methyl_copies
        yield_methyl_copies(generator)
        # <<< msi-library
        perm_sym = str(getattr(generator, 'permutation_symmetry', 'none')).lower()
        for settings in (getattr(generator, 'states_interpolation_settings', None)
                         or {}).values():
            if isinstance(settings, dict):
                perm_sym = (perm_sym if perm_sym != 'none' else
                            str(settings.get('permutation_symmetry', 'none')).lower())
        assert_msg_critical(
            perm_sym == 'none',
            f"use_symmetric_seed: relabel='sum' and permutation_symmetry "
            f"'{perm_sym}' would sum the same copies twice; set "
            "permutation_symmetry = 'none'")
    if dynamics:
        assert_msg_critical(
            not bool((getattr(generator, 'sampling_settings', None) or {}).get(
                'enabled', False)),
            'use_symmetric_seed: dynamics=True with the xTB sampling pre-screen '
            "(sampling_settings['enabled']) is not supported: the collector's "
            'sampling lists are parallel to its datapoints')


def use_symmetric_seed(generator, unique_range=DEFAULTS['unique_range'],
                       images=DEFAULTS['images'],
                       tolerance_angstrom=DEFAULTS['tolerance_angstrom'],
                       max_images=DEFAULTS['max_images'],
                       scan_bonds=DEFAULTS['scan_bonds'],
                       range_tolerance_angstrom=DEFAULTS[
                           'range_tolerance_angstrom'],
                       relabel=S12_DEFAULTS['relabel'],
                       mirror=S12_DEFAULTS['mirror'],
                       dynamics=S12_DEFAULTS['dynamics'],
                       mirror_duplicate_angstrom=S12_DEFAULTS[
                           'mirror_duplicate_angstrom']):
    """
    Switches the symmetry-aware conformer-network seed stage on for one
    IMForceFieldGenerator (before compute; before or after set_up_the_system
    and use_msi_library, in either order). Every check runs before anything
    is set.

    :param generator:
        The IMForceFieldGenerator (seed_conformer_network = True).
    :param unique_range:
        Part 2: scan only 360/m deg of a one-state bond where that is exact
        (needs images).
    :param images:
        Part 3: write the symmetry images of every seed datapoint (QM data
        reused); the dynamics' datapoint count and target leave them out.
    :param tolerance_angstrom:
        The RMSD (Angstrom) within which a rigid fragment maps by a proper
        rotation (G) and two images are the same structure after a rigid
        alignment (part 3).
    :param max_images:
        Refuse a molecule with more than max_images images per datapoint
        (|G| - 1), before any QM.
    :param scan_bonds:
        Part 1: give every rotatable bond without one a scanned dihedral.
    :param range_tolerance_angstrom:
        Part 2: the RMSD (Angstrom, over the rotated side, no realignment)
        within which the side of minimum A rotated by 360/m deg about the
        bond reproduces P(A).
    :param relabel:
        S12: 'images' (S8: store the relabelled images of the seed
        datapoints) or 'sum' (store none; every driver sums over G, written
        as 'symmetry_permutations' into the interpolation settings). 'sum'
        refuses images=True and permutation_symmetry other than 'none'.
    :param mirror:
        S12: store the mirror image sigma x (sigma = diag(-1, 1, 1)) of every
        computed datapoint (seed stage; with dynamics also the dynamics
        stage; on a restart the missing ones are written before the
        dynamics), and tie the radii after every radius fit. Needs
        relabel='sum'.
    :param dynamics:
        S12: also the dynamics stage: the mirror images of its new points.
        Needs relabel='sum'; not with the xTB sampling pre-screen. With
        mirror=True and dynamics=False the stored mirrors are still tied
        after every radius fit (S12b), but the new points get no mirror.
    :param mirror_duplicate_angstrom:
        S12: a mirror image within this RMSD (Angstrom, proper alignment) of
        x[P] (a P of G, the identity included) is left out; S12b: one within
        it of another datapoint (or a relabelled copy of one) is written and
        logged as near_duplicate_of.

    :return:
        The generator. Its attribute symmetric_seed holds the settings
        (set it to None to switch the generator back to the original seed
        stage); vlx.symmetric_seed_status(generator) shows the state.
    """

    cls = _generator_class()
    assert_msg_critical(isinstance(generator, cls),
                        'use_symmetric_seed: the target must be an '
                        f'IMForceFieldGenerator, not {type(generator).__name__}')
    _check_options(unique_range, images, tolerance_angstrom, max_images,
                   scan_bonds, range_tolerance_angstrom)
    _check_s12_options(generator, images, relabel, mirror, dynamics,
                       mirror_duplicate_angstrom)
    known = getattr(generator, '_known_attributes', None)
    assert_msg_critical(isinstance(known, set),
                        'use_symmetric_seed: IMForceFieldGenerator has no '
                        '_known_attributes')
    install()
    settings = {'unique_range': bool(unique_range), 'images': bool(images),
                'tolerance_angstrom': float(tolerance_angstrom),
                'max_images': int(max_images), 'scan_bonds': bool(scan_bonds),
                'range_tolerance_angstrom': float(range_tolerance_angstrom)}
    s12 = {'relabel': str(relabel), 'mirror': bool(mirror),
           'dynamics': bool(dynamics),
           'mirror_duplicate_angstrom': float(mirror_duplicate_angstrom)}
    if s12 != S12_DEFAULTS:
        # the S12 options are kept only when one is set (S8's settings dict
        # stays as it was otherwise)
        settings.update(s12)
    if s12['relabel'] == 'sum':
        install_interpolation(('driver', 'collector'),
                              by="use_symmetric_seed(relabel='sum')")
    generator.__dict__[SETTINGS_ATTRIBUTE] = settings
    generator.__dict__[STATE_ATTRIBUTE] = {}
    known.update({SETTINGS_ATTRIBUTE, STATE_ATTRIBUTE})
    _ENABLED.add(generator)
    lines = ['symmetric seed (vlx.use_symmetric_seed) set: '
             + ', '.join(f'{k} {v}' for k, v in settings.items())]
    lines.append('  part 1 (scan_bonds): every rotatable bond gets a scanned '
                 'dihedral' if settings['scan_bonds'] else
                 '  part 1 (scan_bonds): off')
    summed = settings.get('relabel') == 'sum'
    if settings['unique_range'] and (settings['images'] or summed):
        lines.append('  part 2 (unique_range): a one-state bond is scanned over '
                     '360/m deg where that is an exact symmetry')
    elif settings['unique_range']:
        lines.append('  part 2 (unique_range): off, it needs images=True')
    else:
        lines.append('  part 2 (unique_range): off')
    lines.append('  part 3 (images): the symmetry images of every seed datapoint '
                 'are written (labels <label>_symmetry_<j>, QM data reused)'
                 if settings['images'] else '  part 3 (images): off')
    if summed:
        lines.append("  relabellings (relabel 'sum'): every interpolation sums over "
                     f"G ('{PERMUTATIONS_KEY}' in the interpolation settings); no "
                     'relabelled image is stored')
    if settings.get('mirror'):
        lines.append('  mirror: the mirror image (x -> diag(-1, 1, 1) x) of every '
                     'computed datapoint is written (label <label>_symmetry_m, QM '
                     'data reused)' + (', in the seed and the dynamics stage'
                                       if settings.get('dynamics') else
                                       ', in the seed stage'))
    if settings.get('dynamics'):
        lines.append('  dynamics: after every radius fit a datapoint and its images '
                     'share one radius (that of the member the fit moved, or the '
                     'mean of the moved members)')
    elif settings.get('mirror'):
        # S12b, L4
        lines.append('  radius tie: the stored mirrors are tied to their source after '
                     'every radius fit; the dynamics\' new points get no mirror '
                     '(dynamics False), so the interpolation is not mirror-symmetric '
                     'near them')
    for line in lines:
        generator.ostream.print_info(line)
    if not getattr(generator, 'seed_conformer_network', False):
        generator.ostream.print_warning(
            'use_symmetric_seed: seed_conformer_network is False; the symmetric '
            'seed acts only on the conformer-network seed stage (set '
            'generator.seed_conformer_network = True)')
    if settings['images'] and str(getattr(generator, 'permutation_symmetry',
                                          'none')).lower() != 'none':
        generator.ostream.print_warning(
            "use_symmetric_seed: permutation_symmetry is not 'none'; it and the "
            'symmetry images would count the same images twice')
    generator.ostream.flush()
    return generator


# ------------------------------------------------------------------ S12: entry points

def use_symmetric_database(generator, **options):
    """
    Symmetry for every datapoint of the construction (stage S12): the
    relabellings of G by the driver's permutation sum, the mirror image of
    every computed datapoint of the seed stage and of the dynamics stage, and
    the radius tie after every radius fit. use_symmetric_seed with the
    defaults DATABASE_DEFAULTS (relabel='sum', images=False, mirror=True,
    dynamics=True and S8's other defaults); any option of use_symmetric_seed
    may be given.

    :param generator:
        The IMForceFieldGenerator (seed_conformer_network = True for the
        seed-stage mirrors).

    :return:
        The generator.
    """

    unknown = sorted(set(options) - set(DATABASE_DEFAULTS))
    assert_msg_critical(not unknown,
                        f'use_symmetric_database: unknown option(s) {unknown}; the '
                        f'options are {sorted(DATABASE_DEFAULTS)}')
    return use_symmetric_seed(generator, **dict(DATABASE_DEFAULTS, **options))


def use_symmetric_interpolation():
    """
    Installs only the driver-side wrappers (the permutation sum over the
    'symmetry_permutations' of a driver's settings, and the row map of the
    important-coordinate diagnosis), for a process that reads a database
    built with relabel='sum' without a generator: frozen MD
    (OpenMMIMDynamics) or compare_descriptions. The settings dict must carry
    the key (symmetric_interpolation_settings). Returns status().
    """

    return install_interpolation(('driver',), by='use_symmetric_interpolation')


def symmetric_interpolation_settings(log_file):
    """
    The interpolation-settings additions of a database built with
    relabel='sum', from its sidecar log (seed_symmetry_log.json):
    {'symmetry_permutations': G}. Add them to the settings dict of a reader
    (OpenMMIMDynamics, compare_descriptions) and call
    use_symmetric_interpolation(). Refused for a log of relabel='images'
    (its images are stored: the sum would count them twice).
    """

    log = json.loads(Path(log_file).read_text())
    relabel = log.get('relabel') or (log.get('settings') or {}).get('relabel', 'images')
    assert_msg_critical(relabel == 'sum',
                        f'symmetric_interpolation_settings: {log_file} is the log of '
                        f"relabel '{relabel}'; only a database built with relabel "
                        "'sum' is read with the sum")
    group = log.get('group') or {}
    perms = group.get('permutations')
    assert_msg_critical(isinstance(perms, list) and perms,
                        f'symmetric_interpolation_settings: {log_file} holds no group')
    perms = [[int(a) for a in p] for p in perms]
    labels_free = check_group(perms, ['X'] * len(perms[0]))
    assert_msg_critical(not labels_free,
                        f'symmetric_interpolation_settings: the group of {log_file} '
                        f'is not a group ({"; ".join(labels_free)})')
    return {PERMUTATIONS_KEY: perms}
