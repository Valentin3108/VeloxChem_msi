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
MSI class libraries (format msi-class-library/1): a parameter file that gives
every internal row of a molecule a shape, a weight and its couplings by the
GAFF class of the row, without QM and without a fit at run time.

    lib = MSIClassLibrary('msi_library_t016_v1.json')
    report = lib.describe(molecule)

The library is data only: names from closed lists (families, weight bases,
law forms) and numbers, fixed by content_sha256 (the sha256 of the canonical
JSON of the library without that field). Loading checks the schema and the
sha256.

The lookup chain of a class key (fallback_chain of the library: specific,
then merged and parent if listed, then R):

    specific   the library holds the key: its entry.
    merged     the library holds keys with the merged key of the class (the
               smallest image under the swaps ce<->cf and cp<->cq): the one
               held by most fit molecules (support), then the smallest.
    parent     the parent group of the class has a parent value: an entry of
               the group's family (the most common family of the library's
               classes in the group) with the parent's constants and
               log-weight.
    R          VeloxChem's own rule for the row: RowDescription with
               bond_rule, angle_rule and exo_sat_lever (heavy-atom bonds
               n = -2, ring bonds weight 2 with base 1, non-ring angles with
               an H end cosine, exocyclic propers of saturated rings weight
               1/4). Not stored in the library.

With the merged link, lookups use merged keys (scheme 'merged'), else the
keys as GAFF writes them (scheme 'gaff'). Coupling contexts are looked up the
same way and end with 'unseen' (strength 0) instead of R; a coupling kind
held as a law always gives its law.

The K2 kind rotor_shift (branch msi-k2-rotor-shift, the study
pySR_investiagiton, plan iteration 5g): the shift (k(phi0)/2) F_h^2 on the
bond rows next to a rotor bond, with the kind's own harmonic h and window t
(fields 'harmonic' and 'window' of its block; imlibrarycouplings), contexts
rotor_shift:<bond class of the rotor>|<bond class of the row>, strength
'constant' (k) or 'cos_h_feature' (c1 cos(h phi0) x, x the row feature
hd_lo_b of the entry, imclassassignment.Assignment.shift_entries). A file
without the kind is read as before; a reader without the kind refuses a file
that holds it (unknown coupling kind), so the schema stays
msi-class-library/1.

The rotation-shift kind rotation_shift (imlibrarycouplings): the shift
-[s(phi0 + dtau) - s(phi0) - s'(phi0) F(dtau)] of the bond and angle rows next
to a rotor bond, with s(phi) = a1 side cos(phi) + a2 cos(2 phi) (the form
'cos_series', a1 and a2 in bohr or radian; side the row feature of the entry,
imclassassignment.Assignment.rotation_entries). Contexts
rotation_shift:<role>:<bond class of the rotor>|<class of the row>, role axis,
bond, angle or opposite; status 'constant' only; an unseen context gets
a1 = a2 = 0. It is the full form of what rotor_bond, rotor_angle and
rotor_shift approximate by (k/2) F^2, so a library holds it in place of them
(resolve warns if it holds both).

The methyl kind methyl_shift: the same formula for the bond and angle rows at a
rotating CH3 group (imclassassignment.Assignment.methyl_entries), with s(phi) =
the sum over the torsions phi_t of the row of c1 cos(phi_t) + c2 cos(2 phi_t) +
c3 cos(3 phi_t) (the form 'cos_series_3', bohr or radian). Contexts
methyl_shift:<role>:<angle class C-X-Y> (C the methyl carbon, X its neighbour, Y
a further neighbour of X), roles CH, XCH, HCH, CX, XY, CXY, YXY; status
'constant' only, no parent values. A CH3 group gets the shift only if the
library holds every context of its rows; else none of its rows gets one
(resolve lists every group in 'methyl_groups' and warns). A library should hold
an angle class only if at least three molecules of its fit have it. With this
kind the driver also sums over the symmetric copies of the CH3 groups
(permutation_symmetry 'methyl') unless description_methyl_law is False
(imlibraryworkflow).

Twist energy (optional block 'twist_energy', imtwistenergy; read only with the
setting description_twist_energy): the starting guess of the coefficients a_k
of the energy sum_k a_k cos(k phi) along the twist phi of a rotor,

    {'unit': 'kcal/mol', 'contexts': {'<bond class of the rotor, merged>|
     crowding:<n>': {'support': <molecules>, 'terms': {'<k>': {...}}}}}

with 'mean' and 'width' (the normal prior) per k. For an odd k the mean holds
for side = +1 (its sign follows side); 'width_no_side' is the width around 0
for a rotor with side = 0. A context the block does not hold has no guess
(lookup_twist_energy). A file without the block is read as before; a reader
without it refuses a file that holds it (unknown field).

Contact energy (optional block 'contact_energy', imcontactenergy; not used with
the setting description_contact_energy False): the push and the attraction of
two atoms at least 'min_bonds' bonds apart,

    {'unit': 'kcal/mol, angstrom', 'form': 'A*exp(-b*d) - C/(d**6 + d0**6)',
     'min_bonds': 4, 'bonded_to': {'H': ['C']}, 'two_fold_rotors': true,
     'pairs': {'C-H': {'A': ..., 'b': ..., 'C': ..., 'd0': ...}}}

It is taken off the datapoints when they are described and added at the
geometry. Pairs of other elements get none. A reader without the block refuses a
file that holds it.

Members: a molecule of the fit keeps its fitted rotor entries. It is
recognised by the rule ordered_graph_stereo (imclassassignment): the ordered
bond graph and the stereo SMILES must equal the stored identity; the name is
not used. A near miss (a member's ordered graph with another stereo, or a
member's bond graph in another atom order) gives a warning and the molecule
is read as new (rotor log-weight 0). So does a member whose rows differ from
the rows of its fit (rows_differ_from_fit): a given z-matrix other than the
one set_up_the_system builds with the drop rule off (for example the
generator's z-matrix with drop_improper_h_dihedrals on), a rotor group
with other rows or reference row than its fitted entry, or rotor groups that
are not its fitted rotors (stage S3, L-d: a fitted rotor bond left out of
the driver's rotatable bonds, e.g. by the generator's exclude_rot_bonds, or a
rotor group without a fitted entry). Its class entries apply row by row, its
fitted rotor entries are not used. A member with the fit's rows but another
periodicity m (an override) is refused.

Couplings (stage S4): every coupling entry carries its strength's source
(coupling_entries), and resolve applies the guard G7 once per molecule
(decision Q8; imlibrarycouplings.worst_case_g7): the largest increment of
every entry over all torsion values against the library's widths; a constant
rotor strength above its bound is scaled back to (1 - g7_margin) of the
bound per key ('scale', the default), or only recorded ('record'); a law
and a pair constant are never changed, their violations are warned.
Near-linear angles (S3 Verifier M-1, and the user's answer 2 (c) of
2026-11-26): a row on the R link gets R's numbers where R's floor
max(sin t0, 0.2) does not act, and the plain angle shape t - t0 where it
would act (sin t0 < 0.2; imlibraryrowdescription), with a warning; a library
class whose sin t0 falls below the floor keeps the format's angle_mix and is
warned about.

Stage S5d (the user's answers of 2026-11-26 17:55 UTC): a recognised member
with any row on R is read as new, with a warning that names the rows and the
likely cause, the typing geometry (answer A2; all 30 dev molecules have no
row on R at the geometry of their fit); with_fallback_chain gives the
library with a run-time chain within its own (describe(...,
fallback_chain=...)); report_tables gives a report as flat tables.

Stage S5e (the S5d Verifier's findings, records/S5/verifier_S5d.md): resolve
and describe take couplings and couplings_off (M-d2): every coupling entry
says whether it is applied ('applied'), report['couplings_applied'] counts
the entries applied and names the kinds that are not, and the text, the
couplings table of report_tables (column 'applied') and the G7 lines show
the kinds switched off as not applied, as LibraryRowDescription leaves them
out; describe also takes typing_xyz (L-d4), the geometry at which the
molecule is typed (as a driver's description_typing_xyz); attach's docstring
lists every option.

This module looks up and reports (describe). The row description that uses
the shapes, weights and couplings is imlibraryrowdescription.
LibraryRowDescription (stages S3, S4).
Units: bohr, radian, hartree. No QM anywhere in this module.
"""

import collections
import copy
import hashlib
import json
import math
import re
from pathlib import Path

from .errorhandler import assert_msg_critical
from .outputstream import OutputStream
from .imcontactenergy import (BLOCK as CONTACT_BLOCK, ContactEnergy,
                              block_problems, report_text)
from .imclassassignment import (Assignment, assign_classes, class_key,
                                canonical_json, drop_rule_on, RELATIONS,
                                ROTOR_KINDS, JUNCTION_KINDS,
                                SHIFT_ROW_FEATURES, ROTATION_KINDS,
                                ROTATION_ROLES, METHYL_KINDS, METHYL_ROLES)

SCHEMA = 'msi-class-library/1'
KINDS = ('bond', 'angle', 'proper', 'improper')
N_TYPES = {'bond': 2, 'angle': 3, 'proper': 4, 'improper': 4}

# the closed lists of the format (a new name is a new format version; the
# names of the K2 kind rotor_shift are the exception of plan iteration 5g of
# the study: no file of the older readers holds them, and those readers
# refuse a file that does, so the version stays msi-class-library/1)
FAMILIES = {
    'bond_power': {'kind': 'bond', 'constants': ['n'],
                   'd': 'r0 ((r/r0)^n - 1)/n'},
    'angle_mix': {'kind': 'angle', 'constants': ['a'],
                  'd': '(1 - a)(t - t0) + a (cos t0 - cos t)/sin t0'},
    'proper_2sin': {'kind': 'proper', 'constants': [],
                    'd': '2 sin(d/2), d wrapped'},
    'improper_2tan': {'kind': 'improper', 'constants': [],
                      'd': '2 tan(d/2), d wrapped'},
}
ROTOR_FAMILIES = {
    'rotor_qm': {'constants': [], 'd': '(cos m p0 - cos m p)/(m sin m p0)'},
    'rotor_b1': {'constants': [], 'd': '2 sin(m d/2)/m'},
}
WEIGHT_BASES = {'inv_r0_sq': '1/r0^2', 'one': '1'}
# the expression texts of the format's families and weight bases; they only
# order families (the parent link takes the most common family of a group,
# ties to the smallest by these texts) and are never evaluated
FAMILY_TEXT = {'bond_power': 'r0*((r/r0)**n - 1)/n',
               'angle_mix': '(1 - a)*(t - t0) + a*(cos(t0) - cos(t))/sin(t0)',
               'proper_2sin': '2*sin(d/2)', 'improper_2tan': '2*tan(d/2)'}
WEIGHT_BASE_TEXT = {'inv_r0_sq': '1/r0**2', 'one': '1'}
LAW_FORMS = {
    'constant': {'constants': ['k'], 'class_features': [],
                 'kinds': ['two_rotor', 'rotor_angle', 'rotor_bond',
                           'pair:bb', 'pair:ab', 'pair:ba', 'pair:aa',
                           'rotor_shift']},
    # K2: k = c1 cos(h phi0) x, x the row feature of the entry (one name of
    # class_features, imclassassignment.SHIFT_ROW_FEATURES)
    'cos_h_feature': {'constants': ['c1'],
                      'class_features': list(SHIFT_ROW_FEATURES),
                      'kinds': ['rotor_shift']},
    # the rotation shift: s(phi) = a1 side cos(phi) + a2 cos(2 phi)
    'cos_series': {'constants': ['a1', 'a2'], 'class_features': [],
                   'kinds': ['rotation_shift']},
    # the methyl shift: f(phi) = c1 cos(phi) + c2 cos(2 phi) + c3 cos(3 phi)
    # per torsion
    'cos_series_3': {'constants': ['c1', 'c2', 'c3'], 'class_features': [],
                     'kinds': ['methyl_shift']},
    'linear_abs_sin': {'constants': ['c1', 'c2'], 'class_features': [],
                       'kinds': ['rotor_angle', 'rotor_bond']},
    'linear_in_ring_p0': {'constants': ['c1', 'c2'],
                          'class_features': ['in_ring_a'],
                          'kinds': ['pair:bb', 'pair:ab', 'pair:ba',
                                    'pair:aa']},
    'power_p0': {'constants': ['c1'], 'class_features': [],
                 'kinds': ['pair:bb', 'pair:ab', 'pair:ba', 'pair:aa']},
}
CHAIN_LINKS = ('specific', 'merged', 'parent', 'R')
SCHEMES = ('gaff', 'merged')
COUPLING_KINDS = (ROTOR_KINDS + JUNCTION_KINDS + ROTATION_KINDS + METHYL_KINDS +
                  tuple(f'pair:{r}' for r in RELATIONS))
# the fields of a rotor_shift block besides status, contexts, unseen | law:
# the harmonic h of every entry and the window t of its rotor form F_h
SHIFT_FIELDS = ('harmonic', 'window')
# the kinds that rotation_shift replaces (both together count a shift twice)
ROTATION_REPLACES = ('rotor_bond', 'rotor_angle', 'rotor_shift')
TWO_ROTOR_FALLBACK = ('off', 'sin', 'cos')
STATUSES = ('constant', 'law')
MEMBER_RULES = ('ordered_graph_stereo',)
DEVIATIONS = ('b1', 'difference')
LIBRARY_STATUS = ('default', 'experimental')
PYSR_FIELDS = ('search_id', 'target', 'equation', 'features', 'law')
CLASS_FIT_FIELDS = ('source', 'prior', 'bounds')
CONTEXT_FIT_FIELDS = ('bounds', 'prior', 'prior_bounds')
FEATURE_FLAGS = ('n_h', 'in_ring')

_CHAIN = {'ce': 'cf', 'cf': 'ce'}
_BRIDGE = {'cp': 'cq', 'cq': 'cp'}
IMAGE_SWAPS = ({}, _CHAIN, _BRIDGE, {**_CHAIN, **_BRIDGE})
ROTOR_HEADS = ('rotor_bond', 'rotor_angle', 'two_rotor_cos', 'two_rotor',
               'rotor_shift')
UNDIRECTED_HEADS = ('two_rotor',)
HEADS = {'two_rotor': ('two_rotor_cos', 'two_rotor'),
         'rotor_angle': ('rotor_angle',), 'rotor_bond': ('rotor_bond',),
         'rotor_shift': ('rotor_shift',),
         'rotation_shift': tuple(f'rotation_shift:{r}'
                                 for r in ROTATION_ROLES),
         'methyl_shift': tuple(f'methyl_shift:{r}' for r in METHYL_ROLES),
         **{f'pair:{r}': (f'pair:{r}',) for r in RELATIONS}}
LAW_PREFIX = 'law:'
HEX64 = re.compile(r'^[0-9a-f]{64}$')

TOP_FIELDS = {'schema': str, 'library_id': str, 'status': str,
              'description': str, 'content_sha256': str, 'typing': dict,
              'units': dict, 'key_scheme': str, 'fallback_chain': list,
              'provenance': dict, 'families': dict, 'classes': dict,
              'parents': dict, 'class_features': dict, 'rotors': dict,
              'members': dict, 'couplings': dict, 'guards': dict,
              'support': dict}
# fields a library may leave out
OPTIONAL_FIELDS = {'twist_energy': dict, CONTACT_BLOCK: dict}
TWIST_UNIT = 'kcal/mol'
TWIST_VALUES = ('mean', 'width', 'width_no_side')
THETA_FIELDS = {'file': str, 'sha256': str, 'theta_id': str,
                'description_sha256': str, 'schema_version': int,
                'arm': (str, type(None)), 'prior': (dict, type(None)),
                'parents_block': bool, 'ties': bool, 'key_scheme': str}
CLASS_FIELDS = ('family', 'constants', 'log_weight', 'weight_base', 'support',
                'fit')
ROTOR_BLOCK = ('family', 'fallback', 'deviation', 'unwrap', 'log_weight_new',
               'source_new', 'periodicity', 'overrides_allowed')
MEMBER_ROTOR = ('bond', 'rows', 'm', 'reference_row', 'family', 'fallback',
                'deviation', 'unwrap', 'constants', 'log_weight', 'fit')
IDENTITY = ('ordered_graph_sha256', 'stereo_smiles', 'n_atoms', 'n_bonds',
            'graph_key')
GUARDS = ('g7_bond_bohr', 'g7_angle_deg', 'g7_rotor_deg', 'g7_mode',
          'g7_margin', 'inverse')

# names of the sources in the projection record of the study's reference
# (msi_family.transfer.project), for comparisons
STUDY_SOURCE = {'specific': 'class', 'R': 'fallback:R', 'unseen': 'fallback:0'}


class LibraryError(ValueError):
    """A library that does not follow the format, or a lookup it cannot
    serve."""


# ------------------------------------------------------------------ keys

def content_sha256(library):
    """The sha256 of the canonical JSON of a library without the field
    content_sha256."""

    body = {k: v for k, v in library.items() if k != 'content_sha256'}
    return hashlib.sha256(canonical_json(body).encode('ascii')).hexdigest()


def is_class_key(key):
    return str(key).split(':', 1)[0] in KINDS


def is_law_key(key):
    return str(key).startswith(LAW_PREFIX)


def split_class_key(key):
    """(kind, [types]) of a class key; an improper gives its centre first."""

    kind, _, body = str(key).partition(':')
    if kind not in KINDS or not body:
        raise LibraryError(f"'{key}' is not a class key")
    if kind == 'improper':
        centre, _, rest = body.partition(';')
        types = [centre] + rest.split(',')
    else:
        types = body.split('-')
    if len(types) != N_TYPES[kind] or not all(types):
        raise LibraryError(f"'{key}' is not a class key of kind {kind}")
    return kind, types


def merged_key(key):
    """The merged key of a class key: the smallest of its four images."""

    kind, types = split_class_key(key)
    return min(class_key(kind, [swap.get(t, t) for t in types])
               for swap in IMAGE_SWAPS)


def split_context(context):
    """(head, [class keys], directed) of a coupling context."""

    text = str(context)
    if is_law_key(text):
        return text, [], True
    if is_class_key(text):
        raise LibraryError(f"'{context}' is a class key, not a context")
    if text.startswith('pair:'):
        parts = text.split(':', 2)
        if len(parts) != 3 or parts[1] not in RELATIONS:
            raise LibraryError(f"'{context}' is not a pair context")
        head, body = f'pair:{parts[1]}', parts[2]
    elif text.startswith('rotation_shift:'):
        parts = text.split(':', 2)
        if len(parts) != 3 or parts[1] not in ROTATION_ROLES:
            raise LibraryError(f"'{context}' is not a rotation_shift context")
        head, body = f'rotation_shift:{parts[1]}', parts[2]
    elif text.startswith('methyl_shift:'):
        parts = text.split(':', 2)
        if (len(parts) != 3 or parts[1] not in METHYL_ROLES or
                split_class_key(parts[2])[0] != 'angle'):
            raise LibraryError(f"'{context}' is not a methyl_shift context")
        return f'methyl_shift:{parts[1]}', [parts[2]], True
    else:
        head, _, body = text.partition(':')
        if head not in ROTOR_HEADS:
            raise LibraryError(f"'{context}' is not a coupling context")
    classes = body.split('|')
    if len(classes) != (1 if head == 'rotor_bond' else 2):
        raise LibraryError(f"'{context}': wrong number of class keys")
    for key in classes:
        split_class_key(key)
    return head, classes, head not in UNDIRECTED_HEADS


def merged_context(context):
    """The merged context: one image applied to all its class keys, their
    order kept (sorted for an undirected head); the smallest image."""

    head, classes, directed = split_context(context)
    if not classes:
        return head
    images = []
    for swap in IMAGE_SWAPS:
        keys = []
        for key in classes:
            kind, types = split_class_key(key)
            keys.append(class_key(kind, [swap.get(t, t) for t in types]))
        images.append(f'{head}:' + '|'.join(keys if directed else sorted(keys)))
    return min(images)


def key_of(key, scheme):
    """A class key or context under a scheme ('gaff': as it is; 'merged')."""

    if scheme not in SCHEMES:
        raise LibraryError(f"unknown key scheme '{scheme}'")
    if scheme == 'gaff' or is_law_key(key):
        return str(key)
    return merged_key(key) if is_class_key(key) else merged_context(key)


def _type_label(gaff_type, scheme):
    if scheme == 'gaff':
        return gaff_type
    return min(swap.get(gaff_type, gaff_type) for swap in IMAGE_SWAPS)


def _pair_label(type_a, type_b, scheme):
    swaps = IMAGE_SWAPS if scheme == 'merged' else ({},)
    return min('-'.join(sorted((s.get(type_a, type_a), s.get(type_b, type_b))))
               for s in swaps)


def parent_group(key, scheme):
    """The parent group label of a class key or a coupling context."""

    if is_class_key(key):
        kind, types = split_class_key(key)
        if kind == 'bond':
            return 'bond'
        if kind == 'angle':
            return f'angle:{_type_label(types[1], scheme)}'
        if kind == 'proper':
            return 'proper:' + _pair_label(types[1], types[2], scheme)
        return f'improper:{_type_label(types[0], scheme)}'
    if is_law_key(key):
        raise LibraryError(f"'{key}' is a law key; it has no parent group")
    head = split_context(key)[0]
    return 'two_rotor' if head in ('two_rotor_cos', 'two_rotor') else head


def chain_problems(chain):
    out = []
    if not isinstance(chain, list) or not chain:
        return ['fallback_chain must be a non-empty list']
    unknown = [c for c in chain if c not in CHAIN_LINKS]
    if unknown:
        out.append(f'fallback_chain has unknown links {unknown}')
    if chain[0] != 'specific':
        out.append("fallback_chain must start with 'specific'")
    if chain[-1] != 'R':
        out.append("fallback_chain must end with 'R'")
    if (len(set(chain)) != len(chain) or
            [c for c in CHAIN_LINKS if c in chain] != list(chain)):
        out.append(f'fallback_chain must list its links once each, in the '
                   f'order {list(CHAIN_LINKS)}')
    return out


# ------------------------------------------------------------------ validation

def _number(x):
    return (isinstance(x, (int, float)) and not isinstance(x, bool) and
            math.isfinite(x))


class _Problems(list):

    def add(self, where, text):
        self.append(f'{where}: {text}')

    def fields(self, where, obj, required, optional=()):
        if not isinstance(obj, dict):
            self.add(where, f'must be an object, not {type(obj).__name__}')
            return False
        missing = sorted(set(required) - set(obj))
        unknown = sorted(set(obj) - set(required) - set(optional))
        if missing:
            self.add(where, f'missing fields {missing}')
        if unknown:
            self.add(where, f'unknown fields {unknown}')
        return not missing

    def numbers(self, where, mapping, names):
        if not isinstance(mapping, dict):
            self.add(where, 'must be an object of numbers')
            return
        if sorted(mapping) != sorted(names):
            self.add(where,
                     f'constants {sorted(mapping)} do not match {sorted(names)}')
        for k, v in mapping.items():
            if not _number(v):
                self.add(where, f'{k} = {v!r} is not a finite number')

    def class_key(self, where, key, scheme):
        try:
            kind, types = split_class_key(key)
        except LibraryError as exc:
            self.add(where, str(exc))
            return None
        if class_key(kind, types) != key:
            self.add(where, f"'{key}' is not in canonical order")
        if scheme == 'merged' and merged_key(key) != key:
            self.add(where, f"'{key}' is not a merged key")
        return kind

    def context(self, where, key, kind):
        try:
            head, classes, _ = split_context(key)
        except LibraryError as exc:
            self.add(where, str(exc))
            return
        if head not in HEADS.get(kind, ()):
            self.add(where,
                     f"context '{key}' does not belong to the kind {kind}")
        for c in classes:
            k, types = split_class_key(c)
            if class_key(k, types) != c:
                self.add(where, f"class key '{c}' is not in canonical order")


def _walk_floats(obj, path='$'):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk_floats(v, f'{path}.{k}')
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _walk_floats(v, f'{path}[{i}]')
    elif isinstance(obj, float):
        yield path, obj


def library_problems(library):
    """
    Every problem of a library against the format (an empty list: valid):
    the schema, the content sha256, missing and unknown fields, names outside
    the closed lists, constants that do not fit their family or form, the
    chain, non-canonical keys and contexts, non-finite numbers, two members
    with one identity. (The project that writes libraries also refuses names
    of sealed test molecules; that check is not repeated here.)
    """

    p = _Problems()
    if not isinstance(library, dict):
        return ['$: a library is a JSON object']
    for key, kind in TOP_FIELDS.items():
        if key not in library:
            p.add('$', f'missing field {key}')
        elif not isinstance(library[key], kind):
            p.add(f'$.{key}', f'must be a {kind.__name__}')
    for key, kind in OPTIONAL_FIELDS.items():
        if key in library and not isinstance(library[key], kind):
            p.add(f'$.{key}', f'must be a {kind.__name__}')
    unknown = sorted(set(library) - set(TOP_FIELDS) - set(OPTIONAL_FIELDS))
    if unknown:
        p.add('$', f'unknown fields {unknown}')
    if p:
        return list(p)
    if library['schema'] != SCHEMA:
        p.add('$.schema', f"'{library['schema']}' is not {SCHEMA}")
    if library['content_sha256'] != content_sha256(library):
        p.add('$.content_sha256', 'does not match the canonical JSON of the '
              'content')
    if library['status'] not in LIBRARY_STATUS:
        p.add('$.status', f'must be one of {LIBRARY_STATUS}')
    key_scheme = library['key_scheme']
    if key_scheme not in SCHEMES:
        p.add('$.key_scheme', f'must be one of {SCHEMES}')
    chain = library['fallback_chain']
    for text in chain_problems(chain):
        p.add('$.fallback_chain', text)
    if p:
        return list(p)
    scheme = 'merged' if 'merged' in chain else 'gaff'
    if key_scheme == 'merged' and scheme != 'merged':
        p.add('$.fallback_chain', "a library with merged keys needs the "
              "link 'merged'")
    p.fields('$.units', library['units'], ('length', 'angle', 'energy'))
    prov = library['provenance']
    if p.fields('$.provenance', prov, ('study', 'theta', 'fit_set'),
                ('claims',)):
        theta = prov['theta']
        if p.fields('$.provenance.theta', theta, tuple(THETA_FIELDS)):
            for k, t in THETA_FIELDS.items():
                if not isinstance(theta[k], t):
                    p.add(f'$.provenance.theta.{k}', 'wrong type')
            for k in ('sha256', 'description_sha256'):
                if isinstance(theta[k], str) and not HEX64.match(theta[k]):
                    p.add(f'$.provenance.theta.{k}', 'is not a sha256')
            if theta['key_scheme'] != key_scheme:
                p.add('$.provenance.theta.key_scheme', 'differs from '
                      '$.key_scheme')
    for name, item in library['families'].items():
        if name not in FAMILIES:
            p.add(f'$.families.{name}', 'unknown family (closed list: ' +
                  ', '.join(FAMILIES) + ')')
        elif item != {k: FAMILIES[name][k] for k in ('kind', 'constants', 'd')}:
            p.add(f'$.families.{name}', 'differs from the closed list')
    for key, item in library['classes'].items():
        where = f'$.classes.{key}'
        kind = p.class_key(where, key, key_scheme)
        if not p.fields(where, item, CLASS_FIELDS) or kind is None:
            continue
        family = FAMILIES.get(item['family'])
        if family is None:
            p.add(where, f"unknown family '{item['family']}' (closed list: " +
                  ', '.join(FAMILIES) + ')')
            continue
        if family['kind'] != kind:
            p.add(where, f"family {item['family']} is for {family['kind']} "
                  f'rows, not {kind}')
        if item['family'] not in library['families']:
            p.add(where, f"family {item['family']} is not listed in "
                  '$.families')
        p.numbers(where + '.constants', item['constants'], family['constants'])
        if not _number(item['log_weight']):
            p.add(where, 'log_weight is not a finite number')
        if item['weight_base'] not in WEIGHT_BASES:
            p.add(where, f"unknown weight base '{item['weight_base']}'")
        if not (isinstance(item['support'], int) and item['support'] >= 1):
            p.add(where, 'support must be an integer >= 1')
        p.fields(where + '.fit', item['fit'], (), CLASS_FIT_FIELDS)
    parents = library['parents']
    if p.fields('$.parents', parents, ('source', 'groups')):
        if parents['source'] not in (None, 'theta.parents'):
            p.add('$.parents.source', "must be null or 'theta.parents'")
        if 'parent' in chain and (parents['source'] is None or
                                  not parents['groups']):
            p.add('$.parents', "the chain has the link 'parent' but the "
                  'library has no parents block')
        for group, item in parents['groups'].items():
            where = f'$.parents.groups.{group}'
            if p.fields(where, item, ('constants', 'log_weight', 'members')):
                for k, v in item['constants'].items():
                    if not _number(v):
                        p.add(where, f'constant {k} is not a finite number')
                if (item['log_weight'] is not None and
                        not _number(item['log_weight'])):
                    p.add(where, 'log_weight must be a number or null')
    for key, item in library['class_features'].items():
        p.class_key(f'$.class_features.{key}', key, 'gaff')
        if (not isinstance(item, dict) or set(item) - set(FEATURE_FLAGS) or
                not all(_number(v) for v in item.values())):
            p.add(f'$.class_features.{key}', f'must map {FEATURE_FLAGS} to '
                  'numbers')
    rotors = library['rotors']
    if p.fields('$.rotors', rotors, ROTOR_BLOCK):
        _rotor_form(p, '$.rotors', rotors)
        if rotors['periodicity'] != 'lcm':
            p.add('$.rotors.periodicity', "format v1 knows the rule 'lcm' only")
        if not _number(rotors['log_weight_new']):
            p.add('$.rotors.log_weight_new', 'is not a finite number')
    members = library['members']
    if p.fields('$.members', members, ('rule', 'molecules')):
        if members['rule'] not in MEMBER_RULES:
            p.add('$.members.rule', 'unknown rule (closed list: ' +
                  ', '.join(MEMBER_RULES) + ')')
        seen = {}
        for name, item in members['molecules'].items():
            where = f'$.members.molecules.{name}'
            if not p.fields(where, item, ('identity', 'rotors')):
                continue
            ident = item['identity']
            if p.fields(where + '.identity', ident, IDENTITY):
                if not HEX64.match(str(ident['ordered_graph_sha256'])):
                    p.add(where, 'ordered_graph_sha256 is not a sha256')
                if not isinstance(ident['stereo_smiles'], str):
                    p.add(where, 'a member needs a stereo SMILES')
                pair = (ident['ordered_graph_sha256'], ident['stereo_smiles'])
                if pair in seen:
                    p.add(where, f'has the identity of the member {seen[pair]}')
                seen[pair] = name
            for i, rotor in enumerate(item['rotors']):
                w = f'{where}.rotors[{i}]'
                if p.fields(w, rotor, MEMBER_ROTOR):
                    _rotor_form(p, w, rotor)
                    if not (isinstance(rotor['m'], int) and rotor['m'] >= 1):
                        p.add(w, 'm must be an integer >= 1')
                    if rotor['reference_row'] not in rotor['rows']:
                        p.add(w, 'reference_row is not one of the rows')
                    if not _number(rotor['log_weight']):
                        p.add(w, 'log_weight is not a finite number')
    _coupling_problems(p, library['couplings'], scheme)
    if 'twist_energy' in library:
        _twist_problems(p, library['twist_energy'])
    if CONTACT_BLOCK in library:
        block_problems(p, library[CONTACT_BLOCK], _number)
    p.fields('$.guards', library['guards'], GUARDS)
    for where, value in _walk_floats(library):
        if not math.isfinite(value):
            p.add(where, 'a non-finite number')
    return list(p)


def _rotor_form(p, where, item):
    if item['family'] not in ROTOR_FAMILIES:
        p.add(where, f"unknown rotor family '{item['family']}'")
    fallback = item['fallback']
    if fallback is not None:
        if p.fields(where + '.fallback', fallback, ('family', 'threshold')):
            if fallback['family'] not in ROTOR_FAMILIES:
                p.add(where, f"unknown fall-back rotor family "
                      f"'{fallback['family']}'")
            if not (_number(fallback['threshold']) and
                    0.0 < fallback['threshold'] <= 1.0):
                p.add(where, 'the fall-back threshold must lie in (0, 1]')
    if item['deviation'] not in DEVIATIONS:
        p.add(where, f'deviation must be one of {DEVIATIONS}')
    if not isinstance(item['unwrap'], bool):
        p.add(where, 'unwrap must be true or false')


def twist_context(bond_class, crowding):
    """The context of the block 'twist_energy' for a rotor: the merged class
    of its bond row and its crowding (imtwistenergy.rotor_records)."""

    return f'{merged_key(bond_class)}|crowding:{int(crowding)}'


def _twist_problems(p, block):
    if not p.fields('$.twist_energy', block, ('unit', 'contexts')):
        return
    if block['unit'] != TWIST_UNIT:
        p.add('$.twist_energy.unit', f"must be '{TWIST_UNIT}'")
    if not isinstance(block['contexts'], dict):
        p.add('$.twist_energy.contexts', 'must be a dict')
        return
    for context, item in block['contexts'].items():
        where = f'$.twist_energy.contexts.{context}'
        key, _, crowding = str(context).partition('|crowding:')
        kind = p.class_key(where, key, 'merged')
        if kind not in (None, 'bond') or not crowding.isdigit():
            p.add(where, "a context is '<bond class>|crowding:<number>'")
        if not p.fields(where, item, ('support', 'terms')):
            continue
        if not (isinstance(item['support'], int) and item['support'] >= 1):
            p.add(where, 'support must be an integer >= 1')
        if not isinstance(item['terms'], dict):
            p.add(where, 'terms must be a dict')
            continue
        for k, value in item['terms'].items():
            here = f'{where}.terms.{k}'
            if not (str(k).isdigit() and int(k) >= 1):
                p.add(here, 'k must be a positive integer')
                continue
            if not p.fields(here, value, (), TWIST_VALUES):
                continue
            if ('mean' in value) != ('width' in value):
                p.add(here, "'mean' and 'width' belong together")
            if 'width_no_side' in value and int(k) % 2 == 0:
                p.add(here, "'width_no_side' is for an odd k")
            for name, number in value.items():
                if not _number(number) or (name != 'mean' and number <= 0.0):
                    p.add(here, f'{name} must be a finite number'
                          + ('' if name == 'mean' else ' above 0'))


def _coupling_problems(p, block, scheme):
    if not p.fields('$.couplings', block, ('order', 'kinds')):
        return
    order, kinds = block['order'], block['kinds']
    if (not isinstance(order, list) or len(set(order)) != len(order) or
            set(order) != set(kinds)):
        p.add('$.couplings.order', 'must list every coupling kind once')
    law_keys = {}
    for kind, item in kinds.items():
        where = f'$.couplings.kinds.{kind}'
        if kind not in COUPLING_KINDS:
            p.add(where, 'unknown coupling kind (closed list: ' +
                  ', '.join(COUPLING_KINDS) + ')')
            continue
        status = item.get('status') if isinstance(item, dict) else None
        if status not in STATUSES:
            p.add(where, f'status must be one of {STATUSES}')
            continue
        required = {'status', 'contexts'} | ({'unseen'} if status == 'constant'
                                             else {'law'})
        if kind == 'two_rotor':
            required |= {'two_rotor_fallback'}
        if kind == 'rotor_shift':
            required |= set(SHIFT_FIELDS)
        if not p.fields(where, item, tuple(required)):
            continue
        if (kind == 'two_rotor' and
                item['two_rotor_fallback'] not in TWO_ROTOR_FALLBACK):
            p.add(where, f'two_rotor_fallback must be one of '
                  f'{TWO_ROTOR_FALLBACK}')
        if kind == 'rotor_shift':
            _shift_problems(p, where, item)
        if kind in ROTATION_KINDS + METHYL_KINDS and status != 'constant':
            p.add(where, f"{kind} holds constants per context (status "
                  "'constant')")
        if status == 'constant':
            if item['unseen'] != 0.0:
                p.add(where, 'format v1: an unseen context gets 0')
            for key, ctx in item['contexts'].items():
                w = f'{where}.contexts.{key}'
                p.context(w, key, kind)
                if not p.fields(w, ctx, ('form', 'constants', 'support',
                                         'fit')):
                    continue
                form = LAW_FORMS.get(ctx['form'])
                if form is None:
                    p.add(w, f"unknown law form '{ctx['form']}'")
                    continue
                if kind not in form['kinds']:
                    p.add(w, f"the form {ctx['form']} is not a form of {kind}")
                p.numbers(w + '.constants', ctx['constants'],
                          form['constants'])
                if not (isinstance(ctx['support'], int) and
                        ctx['support'] >= 1):
                    p.add(w, 'support must be an integer >= 1')
                p.fields(w + '.fit', ctx['fit'], (), CONTEXT_FIT_FIELDS)
            continue
        law = item['law']
        lw = where + '.law'
        if not p.fields(lw, law, ('key', 'form', 'constants', 'entry_features',
                                  'n_forms', 'new_context_form', 'fit',
                                  'pysr')):
            continue
        if not str(law['key']).startswith(LAW_PREFIX):
            p.add(lw, "a law key starts with 'law:'")
        if law['key'] in law_keys:
            p.add(lw, f"the law key {law['key']} is also the law of "
                  f"{law_keys[law['key']]}")
        law_keys[law['key']] = kind
        form = LAW_FORMS.get(law['form'])
        if form is None:
            p.add(lw, f"unknown law form '{law['form']}'")
            continue
        if kind not in form['kinds']:
            p.add(lw, f"the form {law['form']} is not a form of {kind}")
        p.numbers(lw + '.constants', law['constants'], form['constants'])
        if set(law['entry_features']) - set(form['class_features']):
            p.add(lw, f"entry features {law['entry_features']} are not class "
                  f"features of {law['form']}")
        if (law['new_context_form'] is not None and
                law['new_context_form'] not in LAW_FORMS):
            p.add(lw, f"unknown law form '{law['new_context_form']}'")
        if law['pysr'] is not None and (not isinstance(law['pysr'], dict) or
                                        set(law['pysr']) - set(PYSR_FIELDS)):
            p.add(lw, f'pysr holds the fields {list(PYSR_FIELDS)}')
        for key, ctx in item['contexts'].items():
            w = f'{where}.contexts.{key}'
            p.context(w, key, kind)
            if scheme == 'merged' and key_of(key, 'merged') != key:
                p.add(w, 'a law context of a merged-scheme library is written '
                      'under its merged key')
            if kind.startswith('pair:'):
                if not isinstance(ctx, dict) or set(ctx) - {'features'}:
                    p.add(w, "a pair-law context holds only 'features'")
            elif (not isinstance(ctx, dict) or set(ctx) != {'form'} or
                  ctx['form'] not in LAW_FORMS):
                p.add(w, "a rotor-law context holds its 'form'")
            elif kind == 'rotor_shift' and ctx['form'] != law['form']:
                p.add(w, f"a rotor_shift law context holds the law's form "
                      f"{law['form']}, not {ctx['form']}")
        if kind == 'rotor_shift':
            if law['new_context_form'] not in (None, law['form']):
                p.add(lw, f"new_context_form of rotor_shift is the law's form "
                      f"{law['form']} or null")
            if (law['form'] == 'cos_h_feature' and
                    len(law['entry_features']) != 1):
                p.add(lw, 'cos_h_feature reads exactly one entry feature '
                      f"(one of {form['class_features']})")


def _shift_problems(p, where, item):
    """The fields of a rotor_shift block (K2): the harmonic h (an integer
    >= 1) and the window t in (0, 1] of its rotor form F_h (the forms of its
    contexts and law are checked with the other kinds')."""

    h = item['harmonic']
    if not (isinstance(h, int) and not isinstance(h, bool) and h >= 1):
        p.add(where, 'harmonic must be an integer >= 1')
    t = item['window']
    if not (_number(t) and 0.0 < t <= 1.0):
        p.add(where, 'window must lie in (0, 1]')


# ------------------------------------------------------------------ R

# R's angle rule divides by max(sin t0, R_ANGLE_SIN_FLOOR)
# (imrowdescription.RowDescription); a row on the R link gets exactly that
# where the floor does not act (S3 Verifier M-1) and the plain angle shape
# t - t0 where it would act (answer 2 (c) of 2026-11-26), a library class
# keeps the format's angle_mix (sin t0)
R_ANGLE_SIN_FLOOR = 0.2


def r_row_entries(assignment):
    """
    R's entry of every row: VeloxChem's RowDescription with bond_rule,
    angle_rule and exo_sat_lever, written in the families of the format.

    :return:
        A list (one per row) of {'family', 'constants', 'log_weight',
        'weight_base'}.
    """

    from .imrowdescription import RowDescription

    installed = RowDescription(assignment.z_matrix, assignment.labels,
                               bond_rule=True, angle_rule=True,
                               exo_sat_lever=True)
    out = []
    for row in assignment.rows:
        r = row.index
        log_weight = math.log(float(installed.const_weight[r]))
        if row.kind == 'bond':
            entry = {'family': 'bond_power',
                     'constants': {'n': float(installed.n[r])},
                     'weight_base': ('inv_r0_sq' if installed.native_weight[r]
                                     else 'one')}
        elif row.kind == 'angle':
            entry = {'family': 'angle_mix',
                     'constants': {'a': 1.0 if installed._cos[r] else 0.0},
                     'weight_base': 'one'}
        elif row.kind == 'proper':
            entry = {'family': 'proper_2sin', 'constants': {},
                     'weight_base': 'one'}
        else:
            entry = {'family': 'improper_2tan', 'constants': {},
                     'weight_base': 'one'}
        entry['log_weight'] = log_weight
        entry['rule'] = str(installed.cls[r])
        out.append(entry)
    return out


# ------------------------------------------------------------------ the library

def _typed_at(molecule, typing_xyz):
    """S5e (L-d4): the molecule at the typing geometry (bohr, (N, 3)), with
    its labels, charge and multiplicity (as the driver's typing geometry,
    imlibraryworkflow.typing_geometry_for)."""

    import numpy as np
    from .molecule import Molecule

    labels = list(molecule.get_labels())
    coordinates = np.asarray(typing_xyz, dtype=float)
    assert_msg_critical(
        coordinates.size == 3 * len(labels),
        f'MSIClassLibrary.describe: typing_xyz has {coordinates.size} values, '
        f'the molecule {len(labels)} atoms (bohr, (N, 3))')
    reference = Molecule(labels, coordinates.reshape(-1, 3), 'bohr')
    reference.set_charge(molecule.get_charge())
    reference.set_multiplicity(molecule.get_multiplicity())
    return reference


class MSIClassLibrary:
    """
    An MSI class library (module docstring).

    Instance variables
        - path: the file (None for a library given as a dict).
        - data: the library (dict).
        - library_id, status, content_sha256, chain.
        - scheme: 'merged' if the chain has the link 'merged', else 'gaff'.
        - file_sha256: the sha256 of the file's bytes (None for a dict).
    """

    def __init__(self, library, ostream=None):
        """
        Loads and validates a library (schema, closed lists, content sha256).

        :param library:
            The path of a library file, or the library as a dict.
        :param ostream:
            The output stream (default: standard output).
        """

        if ostream is None:
            ostream = OutputStream()
        self.ostream = ostream

        if isinstance(library, dict):
            self.path, self.file_sha256 = None, None
            data = json.loads(json.dumps(library))
        else:
            self.path = Path(library)
            assert_msg_critical(self.path.is_file(),
                                f'MSIClassLibrary: {self.path} does not exist')
            raw = self.path.read_bytes()
            self.file_sha256 = hashlib.sha256(raw).hexdigest()
            data = json.loads(raw)
        problems = library_problems(data)
        assert_msg_critical(
            not problems,
            f'MSIClassLibrary: {self.path or "the library"} is not a valid '
            f'{SCHEMA} library ({len(problems)} problems; first: '
            f'{problems[0] if problems else ""})')
        self.data = data
        self.library_id = data['library_id']
        self.status = data['status']
        self.content_sha256 = data['content_sha256']
        self.chain = list(data['fallback_chain'])
        self.scheme = 'merged' if 'merged' in self.chain else 'gaff'
        self.trusted_min = int(data['support'].get('trusted_min', 3))

        classes = data['classes']
        self._support = {k: int(v['support']) for k, v in classes.items()}
        self._class_index = self._index(classes)
        kinds = data['couplings']['kinds']
        self._context_index = {
            kind: self._index(item['contexts'])
            for kind, item in kinds.items() if item['status'] == 'constant'
        }
        self._parents = None

    # -------------------------------------------------------------- lookups

    def _index(self, keys):
        out = {}
        for key in keys:
            out.setdefault(key_of(key, self.scheme), []).append(key)
        return out

    @staticmethod
    def _pick(wanted, candidates, weight):
        if wanted in candidates:
            return wanted
        return sorted(candidates, key=lambda k: (-weight(k), k))[0]

    @staticmethod
    def _family_of(item):
        # ordered as the format orders families: by the expression text of
        # the family and of the weight base, then the constant names
        return (FAMILY_TEXT[item['family']], WEIGHT_BASE_TEXT[item['weight_base']],
                tuple(sorted(item['constants'])), item['family'],
                item['weight_base'])

    def with_fallback_chain(self, chain=None):
        """
        S5d: this library with another lookup chain at run time, within the
        library's own (design section 3: a configurable fall-back chain
        ending in R). The chain must start with 'specific', end with 'R',
        keep the order of the library's chain, use only its links, and keep
        'merged' if the library has it (it sets the key scheme): in v1 the
        only choice is to leave out 'parent' (E0-mp: ['specific', 'merged',
        'R']). A class whose link is left out falls to the next one (R).

        :param chain:
            The list of links, or None (the library's own chain).

        :return:
            self for None or the library's own chain; else a copy that shares
            the data and differs only in its chain.
        """

        own = list(self.data['fallback_chain'])
        if chain is None or list(chain) == own:
            return self
        chain = [str(c) for c in chain]
        problems = chain_problems(chain)
        extra = [c for c in chain if c not in own]
        if extra:
            problems.append(f'links {extra} are not in the library\'s chain')
        if 'merged' in own and 'merged' not in chain:
            problems.append("the link 'merged' sets the key scheme of the "
                            'library and must stay')
        assert_msg_critical(
            not problems,
            f'MSIClassLibrary: the fallback_chain {chain} is not a run-time '
            f"choice of {self.library_id} (its chain {own}): "
            + '; '.join(problems))
        view = copy.copy(self)
        view.chain = chain
        return view

    def parent_values(self):
        """
        {group: {'constants', 'log_weight', 'family' (name, weight base,
        representative class) or None}} of the parents block; the family of a
        class group is the most common family of the library's classes in
        the group (ties to the smallest), its representative the first such
        class in string order.
        """

        if self._parents is not None:
            return self._parents
        classes = self.data['classes']
        groups = {}
        for key in sorted(classes):
            groups.setdefault(parent_group(key, self.scheme), []).append(key)
        families = {}
        for group, keys in groups.items():
            counts = collections.Counter(self._family_of(classes[k])
                                         for k in keys)
            best = max(counts.values())
            family = min(f for f, n in counts.items() if n == best)
            of_family = [k for k in keys if self._family_of(classes[k]) == family]
            families[group] = {'family': family[3], 'weight_base': family[4],
                               'constants': list(family[2]),
                               'representative': of_family[0]}
        out = {}
        for group, item in sorted(self.data['parents']['groups'].items()):
            family = families.get(group)
            constants = {str(k): float(v)
                         for k, v in sorted(item['constants'].items())}
            if family is not None and sorted(constants) != sorted(
                    family['constants']):
                raise LibraryError(f'parents, group {group}: the constants do '
                                   "not fit the group's family")
            log_weight = item.get('log_weight')
            out[group] = {'constants': constants,
                          'log_weight': (None if log_weight is None else
                                         float(log_weight)),
                          'family': family}
        self._parents = out
        return out

    def lookup_class(self, key):
        """
        The library's entry of a class key by the chain, or None (then R).

        :return:
            None, or {'source': 'specific' | 'merged' | 'parent', 'served_by'
            (the library key or the parent group), 'family', 'constants',
            'log_weight', 'weight_base', 'support' (None for a parent)}.
        """

        classes = self.data['classes']
        if self.scheme == 'merged':
            candidates = self._class_index.get(key_of(key, 'merged'), [])
        else:
            candidates = [key] if key in classes else []
        if candidates:
            found = self._pick(key, candidates, lambda k: self._support[k])
            item = classes[found]
            return {'source': 'specific' if found == key else 'merged',
                    'served_by': found, 'family': item['family'],
                    'constants': {k: float(v)
                                  for k, v in item['constants'].items()},
                    'log_weight': float(item['log_weight']),
                    'weight_base': item['weight_base'],
                    'support': int(item['support'])}
        if 'parent' in self.chain:
            group = parent_group(key, self.scheme)
            parent = self.parent_values().get(group)
            if parent is not None and parent['family'] is not None:
                family = parent['family']
                return {'source': 'parent', 'served_by': group,
                        'family': family['family'],
                        'constants': dict(parent['constants']),
                        'log_weight': float(parent['log_weight']),
                        'weight_base': family['weight_base'],
                        'support': None}
        return None

    def lookup_coupling(self, kind, context):
        """
        The strength source of a coupling entry of a kind with a context.

        :return:
            {'source': 'law' | 'specific' | 'merged' | 'parent' | 'unseen',
            'served_by', 'constants', and for a law 'law_form' and
            'context_known'}.
        """

        item = self.data['couplings']['kinds'][kind]
        if item['status'] == 'law':
            law = item['law']
            seen = item['contexts'].get(key_of(context, self.scheme))
            if kind.startswith('pair:'):
                form = law['form']
            else:
                # a rotor law: the form the fit fixed for the context, or the
                # law's form for a new context
                form = (seen['form'] if seen is not None else
                        law['new_context_form'])
            return {'source': 'law', 'served_by': law['key'], 'form': form,
                    'constants': {k: float(v)
                                  for k, v in law['constants'].items()},
                    'entry_features': list(law['entry_features']),
                    'context_known': seen is not None}
        candidates = list(self._context_index[kind].get(
            key_of(context, self.scheme), []))
        if self.scheme == 'gaff':
            candidates = [k for k in candidates if k == context]
        if candidates:
            found = self._pick(context, candidates,
                               lambda k: int(item['contexts'][k]['support']))
            model = item['contexts'][found]
            return {'source': 'specific' if found == context else 'merged',
                    'served_by': found, 'form': model['form'],
                    'constants': {k: float(v)
                                  for k, v in model['constants'].items()},
                    'support': int(model['support'])}
        if kind in ROTATION_KINDS:
            # no parent value: a shift belongs to its own rotor and row class
            return {'source': 'unseen', 'served_by': None,
                    'form': 'cos_series',
                    'constants': {'a1': float(item['unseen']),
                                  'a2': float(item['unseen'])}}
        if kind in METHYL_KINDS:
            return {'source': 'unseen', 'served_by': None,
                    'form': 'cos_series_3',
                    'constants': {k: float(item['unseen'])
                                  for k in ('c1', 'c2', 'c3')}}
        if 'parent' in self.chain:
            group = parent_group(context, self.scheme)
            parent = self.parent_values().get(group)
            if parent is not None and 'k' in parent['constants']:
                return {'source': 'parent', 'served_by': group,
                        'form': 'constant',
                        'constants': {'k': float(parent['constants']['k'])}}
        return {'source': 'unseen', 'served_by': None, 'form': 'constant',
                'constants': {'k': float(item['unseen'])}}

    # -------------------------------------------------------------- members

    def lookup_twist_energy(self, bond_class, crowding):
        """
        The starting guess of the twist energy of a rotor (module docstring).

        :param bond_class:
            The class key of the rotor's bond row.
        :param crowding:
            Its crowding (imtwistenergy.rotor_records).

        :return:
            {'support', 'terms': {'<k>': {...}}}, or None if the library does
            not hold it.
        """

        block = self.data.get('twist_energy')
        if block is None:
            return None
        return block['contexts'].get(twist_context(bond_class, crowding))

    def recognise_member(self, assignment):
        """
        The member rule ordered_graph_stereo on an assignment.

        A molecule with a member's identity whose rows differ from the fit
        (rows_differ_from_fit) is read as new, with a warning that names the
        cause and the member.

        :return:
            (member name or None, info) with info {'rule', 'member',
            'status' ('member' | 'new'), 'identity', 'identity_member' (the
            member whose identity the molecule has, or None),
            'rows_differ_from_fit' (the cause, or None),
            'same_ordered_graph' (members), 'same_graph_key' (members),
            'warnings'}.
        """

        members = self.data['members']
        if members['rule'] != 'ordered_graph_stereo':
            raise LibraryError(f"unknown member rule {members['rule']}")
        ident = assignment.identity
        stored = members['molecules']
        same_graph = sorted(
            name for name, item in stored.items()
            if item['identity']['ordered_graph_sha256'] ==
            ident['ordered_graph_sha256'])
        found = [
            name for name in same_graph if ident['stereo_smiles'] is not None
            and stored[name]['identity']['stereo_smiles'] ==
            ident['stereo_smiles']
        ]
        if len(found) > 1:
            raise LibraryError(f'two members have the identity: {found}')
        member = found[0] if found else None
        same_key = sorted(
            name for name, item in stored.items()
            if ident['graph_key'] is not None and
            item['identity']['graph_key'] == ident['graph_key'])
        warnings = []
        if not ident.get('rdkit', True):
            warnings.append('RDKit is not available: the member rule cannot '
                            'be applied, the molecule is read as new (rotor '
                            'log-weights 0)')
        if member is None and same_graph:
            warnings.append(
                f'the molecule has the ordered bond graph of {same_graph} but '
                f"another stereo SMILES ({ident['stereo_smiles']}): it is "
                'read as new (rotor log-weights 0)')
        permuted = [name for name in same_key if name not in same_graph]
        if member is None and permuted:
            warnings.append(
                f'the molecule matches dev molecule(s) {permuted} up to atom '
                'order: it is read as new, their fitted rotor weights are not '
                'used (give the atoms in the order of the library member to '
                'use them)')
        identity_member, cause, rows_r = member, None, []
        if member is not None:
            cause = self.rows_differ_from_fit(assignment, member)
            if cause is not None:
                warnings.append(
                    f'the molecule matches dev molecule {member}, but its '
                    f'rows differ from the fit ({cause}): it is read as new, '
                    'its fitted rotor weights are not used (rotor log-weights '
                    '0)')
                member = None
        if member is not None:
            # S5d (the user's answer A2): a dev molecule has no row on R at
            # the geometry of its fit (all 30, both libraries); a row on R
            # means it was typed otherwise (VeloxChem's MM typing perceives
            # bond orders from the coordinates)
            rows_r = [row for row in assignment.rows
                      if self.lookup_class(row.class_key) is None]
            if rows_r:
                classes = sorted({row.class_key for row in rows_r})
                index = [int(row.index) for row in rows_r]
                shown = (str(index) if len(index) <= 12 else
                         f'{index[:12]} and {len(index) - 12} more')
                chain = ('' if self.chain == list(self.data['fallback_chain'])
                         else f', or the run-time fall-back chain {self.chain} '
                         f"(the library's own: {self.data['fallback_chain']})")
                warnings.append(
                    f'the molecule matches dev molecule {member}, but '
                    f'{len(rows_r)} of its rows fall to R (rows {shown}; '
                    f'classes the library does not hold: {classes}); at the '
                    'geometry of the fit none does. The likely cause is the '
                    "typing geometry (VeloxChem's MM typing perceives bond "
                    'orders from the coordinates; type the molecule at its '
                    'start geometry: description_typing_xyz, typing_xyz)'
                    f'{chain}. It is read as new, its fitted rotor weights '
                    'are not used (rotor log-weights 0)')
                member = None
        info = {'rule': 'ordered_graph_stereo', 'member': member,
                'status': 'member' if member else 'new',
                'identity': dict(ident), 'identity_member': identity_member,
                'rows_differ_from_fit': cause,
                'rows_on_R': [int(row.index) for row in rows_r],
                'same_ordered_graph': same_graph,
                'same_graph_key': same_key, 'warnings': warnings}
        return member, info

    def rows_differ_from_fit(self, assignment, member):
        """
        Why the rows of a molecule with a member's identity are not the rows
        its fitted rotor entries belong to, or None if they are. The fit's
        rows are those assign_classes builds without a z-matrix
        (set_up_the_system's with drop_improper_h_dihedrals off). They differ
        if the assignment was made with a given z-matrix other than that one
        (settings 'z_matrix' 'given' without 'z_matrix_is_default' True),
        if a rotor group has other rows or another reference row than the
        member's fitted entry for its bond, or (stage S3, L-d) if the rotor
        groups are not the fitted rotors: a fitted rotor whose bond has no
        rotor group (a bond left out of the given rotatable bonds, e.g. by
        the generator's exclude_rot_bonds) or a rotor group without a fitted
        entry. An Assignment made without these settings is judged by its
        rotor groups only.

        :return:
            The cause (text) or None.
        """

        settings = assignment.settings
        if (settings.get('z_matrix') == 'given' and
                settings.get('z_matrix_is_default') is not True):
            if settings.get('drop_improper_h_dihedrals'):
                return ('a given z-matrix with the drop rule on, not the '
                        'z-matrix of the fit: set_up_the_system with the drop '
                        'rule off')
            return ('a given z-matrix that is not the z-matrix of the fit: '
                    'set_up_the_system with the drop rule off')
        stored = {
            tuple(sorted(int(a) for a in item['bond'])): item
            for item in self.data['members']['molecules'][member]['rotors']
        }
        for group in assignment.rotors:
            item = stored.get(group.bond)
            if item is None:
                continue
            rows = sorted(int(r) for r in item['rows'])
            if (rows != sorted(group.rows) or
                    int(item['reference_row']) != group.reference_row):
                return (f'the rotor rows of bond {list(group.bond)} are '
                        f'{sorted(group.rows)}, the fitted rows {rows}')
        # L-d (stage S3): the rotor groups follow the driver's rotatable
        # bonds; a fitted rotor left out, or a group the fit did not have
        groups = {group.bond for group in assignment.rotors}
        missing = sorted(set(stored) - groups)
        extra = sorted(groups - set(stored))
        if missing or extra:
            given = (' (rotatable bonds given'
                     + ('' if settings.get('rotatable_bonds_are_mm', True) else
                        ', not those of the MM force field') + ')'
                     if settings.get('rotatable_bonds') == 'given' else '')
            parts = []
            if missing:
                parts.append('the fitted rotors of bonds '
                             f'{[list(b) for b in missing]} are not rotor '
                             'groups of the molecule' + given)
            if extra:
                parts.append('the rotor groups of bonds '
                             f'{[list(b) for b in extra]} have no fitted '
                             'entry')
            return '; '.join(parts)
        return None

    def _check_overrides(self, assignment):
        # S2b Verifier L-c: the overrides as they are used (the rotor groups),
        # not only the Assignment's attribute
        if assignment.rotor_overrides or any(
                g.m_source == 'override' for g in assignment.rotors):
            self._check_overrides_allowed()

    def rotor_entries(self, assignment, member):
        """
        The rotor entries of the molecule: a member's fitted entries (its
        rotor groups must equal them: bond, rows, m, reference row), else
        one entry per rotor group in the library's rotor form with
        log_weight_new. Refused if a rotor group's m is an override and the
        library does not allow overrides.
        """

        self._check_overrides(assignment)
        template = self.data['rotors']
        groups = {g.bond: g for g in assignment.rotors}
        out = []
        if member is not None:
            stored = self.data['members']['molecules'][member]['rotors']
            by_bond = {tuple(sorted(int(a) for a in r['bond'])): r
                       for r in stored}
            for bond, group in groups.items():
                item = by_bond.get(bond)
                assert_msg_critical(
                    item is not None,
                    f'MSIClassLibrary: the library has no rotor entry of the '
                    f'member {member} for the rotor group {bond}')
                same = (sorted(int(r) for r in item['rows']) == sorted(
                    group.rows) and int(item['m']) == group.m and
                        int(item['reference_row']) == group.reference_row)
                assert_msg_critical(
                    same,
                    f'MSIClassLibrary: the rotor entry of the member {member} '
                    f'for bond {bond} has other rows, m or reference row than '
                    'the rotor group of the molecule (recognise_member reads '
                    'a molecule whose rows differ from the fit as new; with '
                    'the fit\'s rows, another m is refused)')
            for item in stored:
                bond = tuple(sorted(int(a) for a in item['bond']))
                group = groups.get(bond)
                out.append({
                    'bond': list(bond), 'rows': [int(r) for r in item['rows']],
                    'm': int(item['m']),
                    'reference_row': int(item['reference_row']),
                    'family': item['family'], 'fallback': item['fallback'],
                    'deviation': item['deviation'], 'unwrap': item['unwrap'],
                    'log_weight': float(item['log_weight']),
                    'source': 'member',
                    'm_source': None if group is None else group.m_source,
                    'm_rule': None if group is None else group.m_rule,
                    'ends': None if group is None else list(group.ends)})
            return out
        for group in assignment.rotors:
            out.append({
                'bond': list(group.bond), 'rows': sorted(group.rows),
                'm': group.m, 'reference_row': group.reference_row,
                'family': template['family'], 'fallback': template['fallback'],
                'deviation': template['deviation'],
                'unwrap': template['unwrap'],
                'log_weight': float(template['log_weight_new']),
                'source': 'new', 'm_source': group.m_source,
                'm_rule': group.m_rule, 'ends': list(group.ends)})
        return out

    # -------------------------------------------------------------- resolve

    def assign(self, molecule, rotor_overrides=None, z_matrix=None,
               drop_improper_h_dihedrals=False, rotatable_bonds=None):
        """
        The class assignment of a molecule (imclassassignment.assign_classes),
        refused if it has rotor overrides and the library does not allow them.
        rotatable_bonds: optional, the driver's rotatable bonds (0-based; the
        generator's all_rotatable_bonds after set_up_the_system).
        """

        if rotor_overrides:
            self._check_overrides_allowed()
        return assign_classes(molecule, rotor_overrides, z_matrix,
                              drop_improper_h_dihedrals, rotatable_bonds)

    def _check_overrides_allowed(self):
        assert_msg_critical(
            self.data['rotors']['overrides_allowed'],
            f'MSIClassLibrary: {self.library_id} does not allow '
            'periodicity overrides')

    def coupling_entries(self, assignment):
        """
        The coupling entries of the molecule for the kinds the library holds,
        in the study's order (rotor kinds, then pair relations), each with
        the source of its strength.

        Each entry also carries (stage S4) 'key': the key its strength is
        shared and guarded by (G7): the library key that serves a constant
        context (specific, merged), the context under the lookup scheme for
        a parent or unseen context, the law key for a law; 'label': the
        study's label of the entry (imlibrarycouplings.entry_label); and for
        a pair law with class features (entry_features) 'features' with
        'features_source' per feature: 'context' (the library's context
        holds them), 'library' (class_features of the library) or
        'molecule' (the molecule's own, imlibrarycouplings.class_features;
        msi_family.transfer._fill_law and _Flags).

        K2 (rotor_shift, after the other rotor kinds and before the pair
        relations): the entries of Assignment.shift_entries with the kind's
        harmonic, each with the kind's 'window'; a cos_h_feature entry
        carries its feature x in 'features' (the row's own value,
        'features_source' 'row': Assignment.shift_row_features, as the
        study's junction entries carry class_features(...)['hd_lo_b']).

        rotation_shift (after rotor_shift): the entries of
        Assignment.rotation_entries, each with its row feature side in
        'features' ('features_source' 'row').

        methyl_shift (after rotation_shift): the entries of
        Assignment.methyl_entries. If the library lacks one context of a CH3
        group, all entries of the group are 'unseen' (constants 0).
        """

        from .imlibrarycouplings import entry_label

        kinds = self.data['couplings']['kinds']
        rotor_kinds = tuple(k for k in ROTOR_KINDS if k in kinds)
        entries = []
        if rotor_kinds and assignment.rotors:
            mode = (kinds['two_rotor']['two_rotor_fallback']
                    if 'two_rotor' in kinds else 'off')
            entries += assignment.rotor_entries(rotor_kinds, mode)
        if 'rotor_shift' in kinds and assignment.rotors:
            shift = kinds['rotor_shift']
            entries += [dict(e, window=float(shift['window'])) for e in
                        assignment.shift_entries(shift['harmonic'])]
        if 'rotation_shift' in kinds and assignment.rotors:
            entries += assignment.rotation_entries()
        incomplete = set()
        if 'methyl_shift' in kinds and assignment.rotors:
            methyl = assignment.methyl_entries()
            incomplete = {e['carbon'] for e in methyl if self.lookup_coupling(
                'methyl_shift', e['context'])['source'] == 'unseen'}
            entries += methyl
        relations = tuple(r for r in RELATIONS if f'pair:{r}' in kinds)
        if relations:
            entries += assignment.pair_entries(relations)
        out = []
        own = {}
        for entry in entries:
            kind = (f"pair:{entry['relation']}" if entry['kind'] == 'pair'
                    else entry['kind'])
            item = {**entry, 'library_kind': kind,
                    **self.lookup_coupling(kind, entry['context'])}
            if kind == 'methyl_shift' and entry['carbon'] in incomplete:
                item.update(source='unseen', served_by=None,
                            constants={k: 0.0 for k in item['constants']})
                item.pop('support', None)
            if item['source'] in ('specific', 'merged', 'law'):
                item['key'] = item['served_by']
            else:
                item['key'] = key_of(entry['context'], self.scheme)
            item['label'] = entry_label(item)
            if kind == 'rotor_shift':
                names = (item.get('entry_features') or LAW_FORMS.get(
                    item['form'], {}).get('class_features', []))
                if item['form'] == 'cos_h_feature':
                    item['features'] = {n: float(entry['row_features'][n])
                                        for n in names}
                    item['features_source'] = {n: 'row' for n in names}
            elif kind == 'rotation_shift':
                item['features'] = {
                    'side': float(entry['row_features']['side'])}
                item['features_source'] = {'side': 'row'}
            elif kind == 'methyl_shift':
                item['features'] = {k: float(v) for k, v in
                                    entry['row_features'].items()}
                item['features_source'] = {k: 'row' for k in item['features']}
            elif item['source'] == 'law' and item['entry_features']:
                item['features'], item['features_source'] = (
                    self._law_features(kind, entry['context'],
                                       item['entry_features'], assignment,
                                       own))
            out.append(item)
        return out

    def methyl_report(self, assignment, couplings):
        """
        ([one dict per CH3 group], warnings) of the kind methyl_shift; ([],
        []) for a library without it. Each dict: 'carbon', 'neighbour',
        'types' (the angle classes C-X-Y), 'missing' (those the library lacks),
        'problem' (Assignment.methyl_groups, or None), 'applied' and
        'crowded_by'. Atoms are 0-based here, 1-based in the warnings.

        :param assignment:
            The Assignment.
        :param couplings:
            Its coupling entries (coupling_entries with 'applied').
        """

        if 'methyl_shift' not in self.data['couplings']['kinds']:
            return [], []
        acts, missing = set(), {}
        for c in couplings:
            if c['library_kind'] != 'methyl_shift':
                continue
            if c['source'] != 'unseen' and c['applied']:
                acts.add(c['carbon'])
            elif self.lookup_coupling('methyl_shift', c['context'])[
                    'source'] == 'unseen':
                missing.setdefault(c['carbon'], set()).add(
                    c['context'].split(':', 2)[2])
        groups, warnings = [], []
        for g in assignment.methyl_groups():
            item = {'carbon': g['carbon'], 'neighbour': g['neighbour'],
                    'types': g['types'],
                    'missing': sorted(missing.get(g['carbon'], ())),
                    'problem': g['problem'], 'applied': g['carbon'] in acts,
                    'crowded_by': g['crowded_by']}
            groups.append(item)
            name = f"methyl_shift: the CH3 group at atom {g['carbon'] + 1}"
            if g['problem']:
                warnings.append(f"{name} gets no shift: {g['problem']}")
            elif item['missing']:
                warnings.append(
                    f'{name} gets no shift: the library holds no numbers for '
                    + ', '.join(k.partition(':')[2] for k in item['missing']))
            elif item['applied'] and g['crowded_by']:
                warnings.append(
                    f'{name} is crowded by the atoms '
                    f"{[a + 1 for a in g['crowded_by']]}: its shift depends on "
                    'more than the torsions of its own bond (in the scans of '
                    'cis-2-butene and o-xylene three quarters of the change '
                    'of the angles were left)')
        return groups, warnings

    def _class_feature(self, class_key, name, assignment, own):
        """
        (value, source) of a class feature (n_h, in_ring) of a class for a
        law entry whose context the library does not hold: the library's
        class_features (under the merged scheme the image with the largest
        support), else the molecule's own (msi_family.transfer._Flags).
        """

        flags = self.data['class_features']
        have = {}
        if self.scheme == 'gaff':
            have = flags.get(class_key, {})
        else:
            candidates = [k for k in flags if key_of(k, 'merged') ==
                          key_of(class_key, 'merged') and name in flags[k]]
            if candidates:
                have = flags[self._pick(class_key, candidates,
                                        lambda k: self._support.get(k, 0))]
        if name in have:
            return float(have[name]), 'library'
        if 'features' not in own:
            from .imlibrarycouplings import class_features
            own['features'] = class_features(assignment)
        return float(own['features'][class_key][name]), 'molecule'

    def _law_features(self, kind, context, names, assignment, own):
        """
        The class features of a pair-law entry ({name: value}, {name:
        source}): those of the library's context when it holds them,
        else per feature from the class of its slot (_class_feature).
        """

        names = sorted(names)
        item = self.data['couplings']['kinds'][kind]
        seen = item['contexts'].get(key_of(context, self.scheme))
        if seen is not None and sorted(seen.get('features') or {}) == names:
            return ({n: float(seen['features'][n]) for n in names},
                    {n: 'context' for n in names})
        classes = split_context(context)[1]
        values, sources = {}, {}
        for name in names:
            base, _, slot = name.rpartition('_')
            values[name], sources[name] = self._class_feature(
                classes[0 if slot == 'a' else 1], base, assignment, own)
        return values, sources

    def _couplings_off(self, couplings_off):
        """S5e: couplings_off as a sorted list of kinds of the library (a
        str is one kind); an unknown kind is refused."""

        if couplings_off is None:
            return []
        if isinstance(couplings_off, str):
            couplings_off = [couplings_off]
        off = sorted({str(k) for k in couplings_off})
        kinds = list(self.data['couplings']['order'])
        unknown = [k for k in off if k not in kinds]
        assert_msg_critical(
            not unknown,
            f'MSIClassLibrary: couplings_off {unknown} are not coupling kinds '
            f'of {self.library_id} ({kinds})')
        return off

    def resolve(self, assignment, g7='scale', couplings=True,
                couplings_off=None, contact_energy=False):
        """
        Everything the library gives a molecule: per row the chain's entry or
        R's, the member status and rotor entries, the coupling entries with
        their sources, the guard G7 (stage S4), the coverage and the
        warnings.

        :param assignment:
            The Assignment of the molecule.
        :param g7:
            'scale' (default, decision Q8: a constant rotor strength whose
            worst case over all torsion values exceeds its limit is scaled
            back) or 'record' (the same record, no strength changed). Every
            coupling entry keeps the library's 'constants' and gains
            'constants_g7', the constants after G7 (imlibrarycouplings.
            worst_case_g7).
        :param couplings:
            S5e (M-d2): True (default) or False, as the setting
            description_couplings: with False no coupling entry is applied.
        :param couplings_off:
            S5e (M-d2): coupling kinds not applied (a kind or a list of
            kinds of the library), as the setting description_couplings_off.
            Every entry is still listed, with 'applied' False for these
            (LibraryRowDescription leaves them out);
            report['couplings_applied'] counts what is applied.
        :param contact_energy:
            True: the rotors as a description with the contact energy uses
            them (the library must hold it), and report['contact_energy'].

        :return:
            A dict (see describe).
        """

        assert_msg_critical(isinstance(assignment, Assignment),
                            'MSIClassLibrary.resolve: an Assignment is needed')
        assert_msg_critical(isinstance(couplings, bool),
                            'MSIClassLibrary.resolve: couplings must be True '
                            'or False')
        couplings_on = couplings
        off = self._couplings_off(couplings_off)
        # an assignment made with overrides elsewhere (assign_msi_classes):
        # refused before any work if the library does not allow them
        self._check_overrides(assignment)
        r_entries = None
        rows, by_class = [], {}
        for row in assignment.rows:
            if row.class_key not in by_class:
                by_class[row.class_key] = self.lookup_class(row.class_key)
            found = by_class[row.class_key]
            if found is None:
                if r_entries is None:
                    r_entries = r_row_entries(assignment)
                entry = dict(r_entries[row.index])
                entry.update(source='R', served_by=None, support=None)
            else:
                entry = dict(found)
            entry['weight'] = math.exp(entry['log_weight'])
            rows.append({'index': row.index, 'kind': row.kind,
                         'atoms': list(row.atoms), 'class_key': row.class_key,
                         **entry})

        member, member_info = self.recognise_member(assignment)
        rotors = self.rotor_entries(assignment, member)
        couplings = self.coupling_entries(assignment)

        # stage S4: guard G7 once per molecule (decision Q8), at the geometry
        # of the assignment for the bond and angle values of pair laws
        from .imlibrarycouplings import bond_angle_values, worst_case_g7
        p_ref = bond_angle_values(assignment.z_matrix,
                                  assignment.coordinates_bohr)
        constants_g7, g7_record = worst_case_g7(
            couplings, rotors, [row.kind for row in assignment.rows], p_ref,
            self.data['guards'], g7)
        for entry, constants in zip(couplings, constants_g7):
            entry['constants_g7'] = constants
        # S5e (M-d2): what LibraryRowDescription applies (couplings,
        # couplings_off)
        for entry in couplings:
            entry['applied'] = bool(couplings_on and
                                    entry['library_kind'] not in off)
        # after G7, whose limits are those of the fitted periodicity
        contact = {}
        if contact_energy:
            pairs = ContactEnergy(self, assignment)
            rotors = pairs.rotors(rotors)
            contact['contact_energy'] = pairs.report()
        kinds_order = list(self.data['couplings']['order'])
        couplings_applied = {
            'couplings': bool(couplings_on), 'couplings_off': off or None,
            'n_entries': len(couplings),
            'n_applied': sum(1 for c in couplings if c['applied']),
            'applied_by_kind': {
                kind: dict(sorted(collections.Counter(
                    c['source'] for c in couplings
                    if c['library_kind'] == kind and c['applied']).items()))
                for kind in kinds_order},
            'kinds_not_applied': (list(kinds_order) if not couplings_on else
                                  [k for k in kinds_order if k in off]),
        }

        # S3 Verifier M-1: angle rows near linear (sin t0 below R's floor) at
        # the geometry of the assignment; a library class keeps the format's
        # angle_mix (it divides by sin t0), an R row gets R's floor
        angle_guard, angle_floor = [], []
        for r in rows:
            if r['family'] != 'angle_mix' or float(r['constants']['a']) == 0.0:
                continue
            sin_t0 = math.sin(float(p_ref[r['index']]))
            if sin_t0 >= R_ANGLE_SIN_FLOOR:
                continue
            item = {'row': r['index'], 'class_key': r['class_key'],
                    'source': r['source'], 'sin_t0': sin_t0,
                    't0_deg': math.degrees(float(p_ref[r['index']]))}
            (angle_floor if r['source'] == 'R' else angle_guard).append(item)

        support = [r['support'] if r['source'] in ('specific', 'merged') else 0
                   for r in rows]
        n_rows = len(rows)
        trusted = sum(1 for s in support if s >= self.trusted_min)
        coverage = {
            'score': (trusted / n_rows) if n_rows else float('nan'),
            'trusted_min': self.trusted_min, 'rows': n_rows,
            'rows_trusted': trusted,
            'rows_low_support': sum(1 for s in support
                                    if 0 < s < self.trusted_min),
            'rows_not_in_library': sum(1 for s in support if s == 0),
            'classes': len(by_class),
            'classes_not_in_library': sorted(
                k for k, v in by_class.items()
                if v is None or v['source'] == 'parent'),
        }

        warnings = list(member_info['warnings'])
        for key, found in by_class.items():
            kind, _, body = key.partition(':')
            if found is None:
                warnings.append(f'{kind} class {body} unseen: R used')
            elif found['source'] == 'parent':
                warnings.append(f"{kind} class {body} unseen: parent group "
                                f"{found['served_by']} used")
        low = sorted(k for k, v in by_class.items()
                     if v is not None and v['support'] is not None and
                     v['support'] < self.trusted_min)
        if low:
            warnings.append(
                f'{len(low)} classes are held by fewer than '
                f'{self.trusted_min} fit molecules (little support): '
                + ', '.join(low))
        # the CH3 groups have their own report and warnings
        methyl_groups, methyl_warnings = self.methyl_report(assignment,
                                                            couplings)
        warnings.extend(methyl_warnings)
        unseen = [c for c in couplings if c['source'] == 'unseen' and
                  c['library_kind'] != 'methyl_shift']
        if unseen:
            warnings.append(
                f'{len(unseen)} coupling entries have a context the library '
                'does not hold: strength 0')
        new_law = collections.Counter(
            c['served_by'] for c in couplings
            if c['source'] == 'law' and not c['context_known'])
        for key, n in sorted(new_law.items()):
            warnings.append(f'{n} entries of {key} have a context the fit did '
                            'not hold (law evaluated on new features)')
        for group in assignment.rotors:
            if group.m_source == 'override':
                warnings.append(
                    f'rotor {list(group.bond)}: m = {group.m} by override '
                    f'(the rule gives {group.m_rule})')
        shift = self.data['couplings']['kinds'].get('rotor_shift')
        if shift is not None:
            skipped = assignment.shift_skipped(shift['harmonic'])
            if skipped:
                warnings.append(
                    f"rotor_shift: the rotors {skipped} have a periodicity m "
                    f"that does not divide the harmonic {shift['harmonic']}: "
                    'no rotor_shift entry at them')
        if 'rotation_shift' in self.data['couplings']['kinds']:
            methyl_bonds = {tuple(sorted((g['carbon'], g['neighbour'])))
                            for g in methyl_groups if g['applied']}
            skipped = [b for b in assignment.rotation_skipped()
                       if tuple(b) not in methyl_bonds]
            if skipped:
                warnings.append(
                    f'rotation_shift: the rotors {skipped} have an end with '
                    'more than two substituents or a periodicity other than '
                    '1 and 2: no rotation_shift entry at them')
            both = [c['library_kind'] for c in couplings if c['applied'] and
                    c['library_kind'] in ROTATION_REPLACES]
            if both and any(c['applied'] and c['source'] != 'unseen'
                            and c['library_kind'] == 'rotation_shift'
                            for c in couplings):
                warnings.append(
                    f'rotation_shift acts together with {sorted(set(both))}: '
                    'the shift of a row may be counted twice')
        for item in angle_guard:
            kind, _, body = item['class_key'].partition(':')
            warnings.append(
                f"{kind} class {body} (row {item['row']}): t0 = "
                f"{item['t0_deg']:.4f} deg, sin t0 = {item['sin_t0']:.3g} is "
                f'below R\'s floor {R_ANGLE_SIN_FLOOR}: the library\'s angle_mix '
                'divides by sin t0 (its curvature a cos t0/sin t0 grows '
                'without bound near a linear angle); R would divide by '
                f'{R_ANGLE_SIN_FLOOR}')
        # the user's answer 2 (c) (2026-11-26): an R angle row where R's
        # floor would act takes the plain angle shape t - t0
        for item in angle_floor:
            kind, _, body = item['class_key'].partition(':')
            warnings.append(
                f"{kind} class {body} (row {item['row']}, R link): t0 = "
                f"{item['t0_deg']:.4f} deg, sin t0 = {item['sin_t0']:.3g} is "
                f'below R\'s floor {R_ANGLE_SIN_FLOOR}: the plain angle shape '
                't - t0 is used at such a datapoint (unit slope, zero '
                f'curvature, R\'s weight); R would divide by {R_ANGLE_SIN_FLOOR}')
        warnings.extend(getattr(assignment, 'warnings', []))
        warnings.extend(g7_record['warnings'])

        return {
            'library': {'library_id': self.library_id, 'status': self.status,
                        'content_sha256': self.content_sha256,
                        'file_sha256': self.file_sha256,
                        'path': None if self.path is None else str(self.path),
                        'chain': list(self.chain),
                        'chain_of_file': list(self.data['fallback_chain']),
                        'scheme': self.scheme},
            'assignment_sha256': assignment.sha256,
            'molecule': {'n_atoms': assignment.n_atoms,
                         'n_rows': assignment.n_rows,
                         'rows_by_kind': assignment.counts(),
                         'gaff_types': dict(sorted(collections.Counter(
                             assignment.gaff_types).items()))},
            'rows': rows,
            'rows_by_source': dict(sorted(collections.Counter(
                r['source'] for r in rows).items())),
            'member': member_info,
            'rotors': rotors,
            **contact,
            'couplings': couplings,
            'couplings_by_source': {
                kind: dict(sorted(collections.Counter(
                    c['source'] for c in couplings
                    if c['library_kind'] == kind).items()))
                for kind in self.data['couplings']['order']
            },
            # S5e (M-d2): what is applied (couplings_by_source lists the
            # library's entries, applied or not)
            'couplings_applied': couplings_applied,
            'g7': g7_record,
            # stage S5: the rotatable bonds of the rotor groups and their
            # source (describe(..., rotatable_bonds_source=) may name it)
            'rotatable_bonds': {
                'bonds': [list(b) for b in assignment.rotatable_bonds],
                'source': ('given' if assignment.settings.get(
                    'rotatable_bonds') == 'given' else
                    'MM force field rule (MMForceFieldGenerator)'),
                'are_mm': bool(assignment.settings.get(
                    'rotatable_bonds_are_mm', True))},
            **({'methyl_groups': methyl_groups} if 'methyl_shift' in
               self.data['couplings']['kinds'] else {}),
            'r_angle_guard_rows': angle_guard,
            'r_angle_floor_rows': angle_floor,
            'coverage': coverage,
            'warnings': warnings,
        }

    # -------------------------------------------------------------- describe

    def describe(self, molecule, rotor_overrides=None, z_matrix=None,
                 drop_improper_h_dihedrals=False, print_report=True,
                 rotatable_bonds=None, g7='scale', rotatable_bonds_source=None,
                 fallback_chain=None, couplings=True, couplings_off=None,
                 typing_xyz=None, contact_energy=True):
        """
        Describes what the library gives a molecule, before any QM: one line
        per internal row (kind, atoms, class key, source, family, weight), the
        rotors with m, the couplings by source, the coverage score, the
        member status and the warnings.

        :param molecule:
            The molecule, or its Assignment. An Assignment already fixes its
            rows and rotors: with one, rotor_overrides, z_matrix and
            drop_improper_h_dihedrals must keep their defaults (they are
            given when the assignment is made); otherwise describe refuses.
        :param rotor_overrides:
            Optional {bond (0-based pair): m}.
        :param z_matrix:
            Optional z-matrix, used as given (the generator's
            roots_z_matrix[0] after set_up_the_system, or a database's). A
            library member given with another z-matrix than the fit's is
            read as new, with a warning (recognise_member).
        :param drop_improper_h_dihedrals:
            The z-matrix setting of IMForceFieldGenerator (default False);
            on only with a z_matrix (imclassassignment.assign_classes).
        :param print_report:
            Print the report to the output stream.
        :param rotatable_bonds:
            Optional 0-based atom pairs: the driver's rotatable bonds (the
            generator's all_rotatable_bonds after set_up_the_system, i.e.
            without those of exclude_rot_bonds); the rotor groups follow
            them. Default: the MM force field's.
        :param g7:
            'scale' (default, decision Q8) or 'record' (resolve).
        :param rotatable_bonds_source:
            Optional text that names where given rotatable bonds come from
            (stage S5: the driver's setting, a database's library record);
            default 'given' or the MM force field rule.
        :param fallback_chain:
            S5d: the lookup chain at run time (with_fallback_chain; default
            None: the library's own).
        :param couplings:
            S5e (M-d2): True (default) or False, as the option couplings of
            use_msi_library: with False no coupling entry is applied.
        :param couplings_off:
            S5e (M-d2): coupling kinds not applied, as the option
            couplings_off of use_msi_library. Every entry is listed, with
            'applied' (resolve); the text and report_tables show the kinds
            switched off as not applied.
        :param typing_xyz:
            S5e (L-d4): the coordinates (bohr, (N, 3)) at which the molecule
            is typed, as the option typing_xyz of use_msi_library (GAFF types
            and the member identity depend on the geometry); default: the
            molecule's own. Not with an Assignment (it was typed already).
        :param contact_energy:
            True (default) or False, as the option of use_msi_library: with
            the contact energy, if the library holds one.

        :return:
            The report dict; report['text'] holds the printed lines;
            MSIClassLibrary.report_tables(report) gives its rows, rotors and
            couplings as flat tables (S5d).

        vlx.msi_library_summary(target, molecule) describes the rows a
        generator, driver or settings dict will use with all its settings.
        """

        if fallback_chain is not None:
            view = self.with_fallback_chain(fallback_chain)
            if view is not self:
                return view.describe(
                    molecule, rotor_overrides=rotor_overrides,
                    z_matrix=z_matrix,
                    drop_improper_h_dihedrals=drop_improper_h_dihedrals,
                    print_report=print_report,
                    rotatable_bonds=rotatable_bonds, g7=g7,
                    rotatable_bonds_source=rotatable_bonds_source,
                    couplings=couplings, couplings_off=couplings_off,
                    typing_xyz=typing_xyz, contact_energy=contact_energy)

        if isinstance(molecule, Assignment):
            given = [name for name, unused in (
                ('rotor_overrides', not rotor_overrides),
                ('z_matrix', z_matrix is None),
                ('drop_improper_h_dihedrals',
                 not drop_rule_on(drop_improper_h_dihedrals)),
                ('rotatable_bonds', rotatable_bonds is None),
                ('typing_xyz', typing_xyz is None)) if not unused]
            assert_msg_critical(
                not given,
                f'MSIClassLibrary.describe: {", ".join(given)} cannot be '
                'applied to an Assignment (it fixes its rows and rotors); '
                'give them to MSIClassLibrary.assign or assign_msi_classes, '
                'or describe the molecule')
            assignment = molecule
        else:
            if typing_xyz is not None:
                molecule = _typed_at(molecule, typing_xyz)
            assignment = self.assign(molecule, rotor_overrides, z_matrix,
                                     drop_improper_h_dihedrals,
                                     rotatable_bonds)
        report = self.resolve(assignment, g7=g7, couplings=couplings,
                              couplings_off=couplings_off,
                              contact_energy=(contact_energy and
                                              CONTACT_BLOCK in self.data))
        report['typing_geometry'] = ('the Assignment' if isinstance(
            molecule, Assignment) else 'typing_xyz' if typing_xyz is not None
            else 'the molecule')
        if rotatable_bonds_source is not None:
            report['rotatable_bonds']['source'] = str(rotatable_bonds_source)
        report['text'] = self.report_lines(report)
        if print_report:
            for line in report['text']:
                self.ostream.print_info(line)
            self.ostream.flush()
        return report

    def attach(self, target, **options):
        """
        Sets this library on an IMForceFieldGenerator, an InterpolationDriver,
        an InterpolationDatapoint or an interpolation settings dict, and
        switches the library wiring on (imlibrarywiring.use_msi_library; the
        library must come from its file, unchanged).

        :param target:
            The generator, driver, datapoint or settings dict.
        :param options:
            Every option of imlibrarywiring.use_msi_library (S5e, L-d4):
            g7 ('scale' or 'record'), couplings (True or False),
            rotatable_bonds (0-based pairs; not for a generator),
            rotor_overrides ([[i, j, m], ...]), override (a database of
            another library), typing_xyz (bohr, (N, 3)), fallback_chain (a
            chain within the library's own), couplings_off (coupling kinds
            not applied), twist_energy (True or False: the twist-energy
            correction, imtwistenergy), methyl_law (True or False: the
            shift and the symmetric copies of CH3 groups) and contact_energy
            (True or False: the contact energy of a library that holds it,
            imcontactenergy).

        :return:
            The target.
        """

        from .imlibrarywiring import use_msi_library

        return use_msi_library(target, self, **options)

    @staticmethod
    def report_tables(report):
        """
        S5d: a describe() report as flat tables (lists of dicts whose values
        are numbers, strings, booleans or None), e.g. for
        pandas.DataFrame(tables['rows']) or a CSV file. Atoms and bonds are
        written 1-based as in the text ('1-2-3'); constants as their names
        (n, a) for rows and as 'name=value;...' for couplings.

        :param report:
            The report of describe() or resolve().

        :return:
            {'rows': [...], 'rotors': [...], 'couplings': [...]}.
        """

        def atoms(seq):
            return '-'.join(str(int(a) + 1) for a in seq)

        def text(constants):
            return ';'.join(f'{k}={float(v):.12g}'
                            for k, v in sorted((constants or {}).items()))

        rows = []
        for r in report['rows']:
            constants = r.get('constants') or {}
            rows.append({
                'index': int(r['index']), 'kind': r['kind'],
                'atoms': atoms(r['atoms']), 'class_key': r['class_key'],
                'source': r['source'], 'served_by': r.get('served_by'),
                'family': r['family'],
                'n': None if 'n' not in constants else float(constants['n']),
                'a': None if 'a' not in constants else float(constants['a']),
                'log_weight': float(r['log_weight']),
                'weight': float(r['weight']),
                'weight_base': r['weight_base'],
                'support': None if r.get('support') is None else
                int(r['support'])})
        rotors = []
        for r in report['rotors']:
            rotors.append({
                'bond': atoms(r['bond']), 'm': int(r['m']),
                'm_source': r.get('m_source'), 'm_rule': r.get('m_rule'),
                'n_rows': len(r['rows']), 'reference_row': int(
                    r['reference_row']), 'family': r['family'],
                'log_weight': float(r['log_weight']), 'source': r['source']})
        couplings = []
        for c in report['couplings']:
            couplings.append({
                'kind': c['library_kind'], 'label': c.get('label'),
                'context': c['context'], 'source': c['source'],
                'served_by': c.get('served_by'), 'form': c.get('form'),
                'constants': text(c.get('constants')),
                'constants_g7': text(c.get('constants_g7')),
                'key': c.get('key'),
                # S5e (M-d2): False for a kind switched off (couplings_off)
                # or with couplings False
                'applied': bool(c.get('applied', True))})
        return {'rows': rows, 'rotors': rotors, 'couplings': couplings}

    @staticmethod
    def report_lines(report):
        """The text of a report (atoms are printed 1-based)."""

        lib = report['library']
        mol = report['molecule']
        member = report['member']
        cov = report['coverage']
        own = lib.get('chain_of_file', lib['chain'])
        lines = [
            f"MSI class library {lib['library_id']} ({lib['status']}), content "
            f"sha256 {lib['content_sha256'][:16]}..., chain "
            f"{' -> '.join(lib['chain'])}"
            + ('' if own == lib['chain'] else
               f" (run-time choice; the library's own: {' -> '.join(own)})")
            + f", keys {lib['scheme']}",
            f"molecule: {mol['n_atoms']} atoms, {mol['n_rows']} rows "
            f"{mol['rows_by_kind']}, GAFF types {mol['gaff_types']}",
            f"member: {member['member'] or 'none'} ({member['status']}; rule "
            f"{member['rule']})" + (
                f"; identity of {member['identity_member']}, rows differ "
                'from the fit' if member.get('rows_differ_from_fit') else '')
            + (f"; identity of {member['identity_member']}, "
               f"{len(member['rows_on_R'])} rows on R (typing geometry?)"
               if member.get('rows_on_R') else ''),
            f"coverage score {cov['score']:.3f} (rows whose class at least "
            f"{cov['trusted_min']} fit molecules hold: {cov['rows_trusted']} "
            f"of {cov['rows']}); rows by source {report['rows_by_source']}",
            'rows (atoms 1-based): index kind atoms class source family '
            'constants weight',
        ]
        for r in report['rows']:
            atoms = '-'.join(str(a + 1) for a in r['atoms'])
            source = r['source'] + (f"({r['served_by']})" if r['source'] in (
                'merged', 'parent') else '')
            constants = ','.join(f'{k}={v:.4g}' for k, v in
                                 sorted(r['constants'].items())) or '-'
            base = WEIGHT_BASES[r['weight_base']]
            lines.append(f"{r['index']:5d} {r['kind']:8s} {atoms:15s} "
                         f"{r['class_key']:28s} {source:10s} {r['family']:13s} "
                         f"{constants:12s} {r['weight']:.4g} x {base}")
        bonds = report.get('rotatable_bonds')
        if bonds is not None:
            lines.append('rotatable bonds (1-based): ' + (', '.join(
                '-'.join(str(a + 1) for a in b) for b in bonds['bonds'])
                or 'none') + f"; source: {bonds['source']}")
        lines.append(f"rotors: {len(report['rotors'])}")
        for r in report['rotors']:
            bond = '-'.join(str(a + 1) for a in r['bond'])
            how = r['m_source'] or 'member'
            ends = '' if r['ends'] is None else f", ends {r['ends']}"
            lines.append(f"  bond {bond}: m = {r['m']} ({how}{ends}), "
                         f"{len(r['rows'])} rows, {r['family']}, log-weight "
                         f"{r['log_weight']:.4g} ({r['source']})")
        if report.get('contact_energy') is not None:
            lines.extend(report_text(report['contact_energy'],
                                     report['rotors']))
        # S5e (M-d2): the kinds that are not applied are marked
        applied = report.get('couplings_applied')
        off = [] if applied is None else (applied['couplings_off'] or [])
        if applied is None:
            lines.append('couplings by source:')
        else:
            lines.append(
                f"couplings by source ({applied['n_applied']} of "
                f"{applied['n_entries']} entries applied; "
                + ('couplings False: none applied' if not applied['couplings']
                   else f'kinds off (couplings_off): {off}' if off else
                   'every kind applied') + '):')
        for kind, counts in report['couplings_by_source'].items():
            note = ''
            if applied is not None and counts:
                if not applied['couplings']:
                    note = ' -- not applied (couplings False)'
                elif kind in off:
                    note = ' -- not applied (couplings_off)'
            lines.append(f'  {kind}: {counts or "no entries"}{note}')
        for g in report.get('methyl_groups', ()):
            lines.append(
                f"  CH3 group at atom {g['carbon'] + 1}: "
                + ', '.join(k.partition(':')[2] for k in g['types'])
                + (', shift applied' if g['applied'] else ', no shift')
                + (', crowded' if g['crowded_by'] else ''))
        kind_of_key = {c.get('key'): c.get('library_kind')
                       for c in report['couplings']}
        g7 = report.get('g7')
        if g7 is not None:
            lines.append(
                f"G7 (worst case over all torsion values, once per molecule; "
                f"mode {g7['mode']}): {len(g7['entries'])} entries, "
                f"{len(g7['changes'])} constants scaled"
                + ('' if g7['mode'] == 'scale' else ' (not applied)') +
                f", largest ratio after {g7['ratio_max_after']:.3g}, "
                f"{g7['n_fail_after']} entries above their limit"
                + ('' if applied is None or applied['couplings'] else
                   ' (couplings False: no coupling term is applied)'))
            for change in g7['changes']:
                kind = kind_of_key.get(change['key'])
                unused = applied is not None and (
                    not applied['couplings'] or kind in off)
                lines.append(f"  {change['key']}: {change['before']:.6g} -> "
                             f"{change['after']:.6g} (worst case "
                             f"{change['ratio_before']:.3g} x limit)"
                             + (f' (kind {kind} not applied)' if unused
                                else ''))
        lines.append(f"warnings: {len(report['warnings'])}")
        lines.extend(f'  {w}' for w in report['warnings'])
        return lines
