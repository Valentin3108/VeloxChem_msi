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
The MSI class library in VeloxChem's own workflow (stages S5 and S5b): the
settings that make InterpolationDriver, IMForceFieldGenerator and
OpenMMIMDynamics use a library, the library record of a database and its
check, and the comparison of descriptions on frames (compare_descriptions).

How the settings reach VeloxChem (stage S5b): nothing in VeloxChem's own
files reads them. The wiring of imlibrarywiring wraps seven methods of
InterpolationDriver, InterpolationDatapoint and IMForceFieldGenerator at run
time, and only after an explicit call; the entry points set a library and
switch the wiring on in one step:

    vlx.use_msi_library(generator_or_driver_or_settings, 'lib.json')
    vlx.MSIClassLibrary('lib.json').attach(generator)
    im_settings.update(vlx.msi_library_settings('lib.json'))

With the wiring off a description_* key is never read (imlibrarywiring
gives the rules and the residual risk). The functions of this module are
what the wrappers call.

Settings (keys of InterpolationDriver.update_settings and of the
interpolation settings dicts that IMForceFieldGenerator and
OpenMMIMDynamics pass to their drivers and datapoints; attributes of
IMForceFieldGenerator with the same names, set by the entry points):

    description_library           path of a library file; default None:
                                  VeloxChem's own description, nothing of
                                  this module runs
    description_g7                'scale' (default, decision Q8) or 'record'
    description_couplings         True (default) or False
    description_rotatable_bonds   None (default) or 0-based atom pairs: the
                                  rotor groups follow them (IMForceField-
                                  Generator passes its rotatable bonds after
                                  exclude_rot_bonds)
    description_rotor_overrides   None or [[i, j, m], ...] (0-based bond,
                                  periodicity m of its rotor group)
    description_library_override  False (default); True uses a database
                                  built with another library
    description_typing_xyz        None or the coordinates (bohr, (N, 3)) at
                                  which the molecule is typed (GAFF types and
                                  member identity; IMForceFieldGenerator
                                  passes its input molecule's)
    description_fallback_chain    S5d: None (default: the library's chain)
                                  or a chain within it, e.g. ['specific',
                                  'merged', 'R'] for E0-mp (MSIClassLibrary.
                                  with_fallback_chain); recorded, and in the
                                  description key
    description_couplings_off     S5d: None (default) or coupling kinds of
                                  the library not applied, e.g. ['two_rotor'];
                                  recorded, and in the description key
    description_twist_energy      False (default) or True: the twist-energy
                                  correction (imtwistenergy), fitted to the
                                  datapoints of each driver, again whenever
                                  they change; recorded if True. At every QM
                                  check of a construction the errors with and
                                  without it are printed and written to
                                  <database>_twist_energy_checks.jsonl
                                  (twist_energy_check)
    description_methyl_law        True (default) or False: with a library that
                                  holds the kind methyl_shift, its shift of
                                  the rows at CH3 groups and, together with
                                  it, the symmetric copies of these groups
                                  (permutation_symmetry 'methyl',
                                  copies_after). False: neither. Without
                                  effect for a library without the kind;
                                  recorded if the library holds it
    description_contact_energy    True (default) or False: with a library that
                                  holds the block contact_energy, the energy
                                  of the contacts between atoms that are not
                                  bonded (imcontactenergy) is taken off the
                                  datapoints when they are described and added
                                  at the geometry; the database keeps the QM
                                  data. Without effect for a library without
                                  the block; recorded if the library holds it

S5e (the S5d Verifier's findings, records/S5/verifier_S5d.md): describe_driver
and library_summary describe with the target's couplings and couplings_off,
so their reports and tables mark the kinds switched off as not applied
(M-d2); library_summary says whether its assignment is the target's own or a
preview, and which metadata of a preview differ (L-d1); driver_report
(vlx.msi_library_driver_report) is the public report of the description a
driver uses (L-d7). The library path is a LibraryPath on objects and a plain
str in settings dicts, records and reports; h5py writes only an exact str
(write str(value), imlibrarywiring.LibraryPath; L-d3).

S5d also: database_frames and compare_descriptions read with their own
override (the user's answer A1), so they run on the database of a live
generator with a library; library_summary (vlx.msi_library_summary) shows
what a generator, driver, datapoint or settings dict will apply, before any
QM; read_library_record is vlx.read_msi_library_record.

    vlx.use_msi_library(driver, 'lib.json', g7='record')
    vlx.use_msi_library(generator, 'lib.json')      # before set_up_the_system
    vlx.use_msi_library(im_settings[0], 'lib.json')  # OpenMMIMDynamics

A library is refused together with R's switches (bond_scale other than 1,
bond_rule, angle_rule, exo_sat_lever, rotor_form other than 'none') and with
use_eq_bond_length: the library gives every row its shape and weight, R
being its fall-back for unseen classes, so the switches would describe the
same rows twice; the library path needs inverse or plain bonds.

With a library set, InterpolationDriver.uses_row_description() is true and
_get_row_description() returns a LibraryRowDescription (driver_row_
description), built once per driver from:

    rows                 the driver's own z-matrix (option (b), decision of
                         2025-11-25 12:11: used as given, never rebuilt)
    typing geometry      the GAFF types and the member identity of the
                         assignment depend on the geometry (VeloxChem's MM
                         typing perceives bond orders from it: phenanthrene's
                         C9=C10 atoms are ca at the study's start geometry
                         and cc/cd at its seed datapoint): the setting
                         description_typing_xyz if given (IMForceField-
                         Generator: its input molecule), else the geometry
                         the database's library record holds, else the
                         molecule of the driver's first compute (the start
                         of an MD run, the molecule of compare_descriptions)
    rotatable bonds      the setting description_rotatable_bonds if given
                         (IMForceFieldGenerator: its list after
                         exclude_rot_bonds), else the rotatable bonds the
                         database's library record holds, else VeloxChem's
                         MM rule (MMForceFieldGenerator.rotatable_bonds);
                         the source is recorded (driver_report) and printed
    g7, couplings,       the settings
    rotor overrides

The datapoints re-derive g and H from their stored Cartesian gradient and
Hessian when the description's key differs from theirs (InterpolationDatapoint.
apply_row_description), so any database can be used with a library.

The database record (HDF5 file attribute RECORD_ATTR, a JSON text): a
datapoint written with a library set (InterpolationDatapoint.write_hdf5; the
record is checked before the write, prepare_library_record, and written
after it, commit_library_record) records the library id, its content sha256 (S1 Verifier L-4: the sha256 of
the library itself, not only its internal consistency), its file sha256 and
path, the G7 mode, the couplings state, the rotatable bonds and rotor
overrides of the settings, the typing geometry of the settings, and how many
datapoints the file held before the record. With no library set nothing is
written. Reading a datapoint (InterpolationDatapoint.read_hdf5, before the
read: check_library_record_file):

    record of library X, library Y set     refused unless
                                           description_library_override
                                           (then a warning)
    record of library X, X set             allowed; a warning if the G7 mode
                                           or the couplings state differ
    record of library X, no library set    allowed, with a warning that the
                                           database was built with X
    no record, a library set               allowed, with a note that it was
                                           built without one (its QM data are
                                           re-described from the Cartesian
                                           data, as the key rule does)

Each warning is printed once per process, file and case (S5c, L-2: the case
holds the libraries' content sha256 and the settings that differ; a warning
sent to a muted output stream does not count). A mixed database (datapoints
written before the record, with other libraries, or without a library after
it) is reported when read, in the driver's report (database_mixed) and by
describe_driver (S5c, L-1). With the wiring on, a datapoint without a library
is not written into a database with a record unless
description_library_override (then the record counts it,
writes_without_library).

compare_descriptions(database, frames, descriptions, molecule): energy and
force errors per description ('native', 'R', a library file) on frames
with reference energies and gradients, and the coverage of each frame;
database_frames(database, molecule) makes frames from the database's own
datapoints (each held out of the interpolation for its own frame: leave one
out, or not held out).

Units: bohr, hartree, radian. No QM anywhere in this module.
"""

import contextlib
import copy
import hashlib
import json
import math
import os
import time
import weakref
from pathlib import Path

import numpy as np

from .errorhandler import assert_msg_critical
from .imcontactenergy import BLOCK as CONTACT_BLOCK, report_text
from .imtwistenergy import effective_couplings_off, twist_energy_problems

LIBRARY_KEYS = ('description_library', 'description_g7',
                'description_couplings', 'description_rotatable_bonds',
                'description_rotor_overrides', 'description_library_override',
                'description_typing_xyz', 'description_fallback_chain',
                'description_couplings_off', 'description_twist_energy',
                'description_methyl_law', 'description_contact_energy')
DEFAULTS = {'description_library': None, 'description_g7': 'scale',
            'description_couplings': True, 'description_rotatable_bonds': None,
            'description_rotor_overrides': None,
            'description_library_override': False,
            'description_typing_xyz': None,
            'description_fallback_chain': None,
            'description_couplings_off': None,
            'description_twist_energy': False,
            'description_methyl_law': True,
            'description_contact_energy': True}
METHYL_KIND = 'methyl_shift'
MANY_COPIES = 81  # evaluations per energy (4 CH3 groups) worth a warning
# the copies of imseedsymmetry (its PERMUTATIONS_KEY)
SYMMETRY_KEY = 'symmetry_permutations'
R_SWITCHES = ('bond_scale', 'bond_rule', 'angle_rule', 'exo_sat_lever',
              'rotor_form')
RECORD_ATTR = 'msi_description_library'
RECORD_SCHEMA = 'msi-description-library-record/1'
# VeloxChem's R in compare_descriptions: the study's arm A1 (the switches of
# the S0 baseline outputs)
R_DESCRIPTION = {'bond_rule': True, 'angle_rule': True, 'exo_sat_lever': True,
                 'rotor_form': 'b1'}
MM_RULE = 'MM force field rule (MMForceFieldGenerator.rotatable_bonds)'
# S5e (L-d1): what a preview of library_summary leaves open
PREVIEW_GENERATOR = (
    "before set_up_the_system. After it the generator's assignment records "
    "settings z_matrix 'given' (its roots_z_matrix; with z_matrix_is_default) "
    "instead of 'set_up_the_system', and rotatable_bonds 'given' (its "
    'all_rotatable_bonds after exclude_rot_bonds; with rotatable_bonds_mm and '
    'rotatable_bonds_are_mm), so the sha256 differs. The rows, classes, '
    'rotors, couplings and G7 are the same if drop_improper_h_dihedrals is '
    'off and exclude_rot_bonds excludes nothing. Call msi_library_summary '
    "after set_up_the_system for the construction's assignment sha256")
PREVIEW_OTHER = (
    "the target's own assignment is made at its first compute: its z-matrix "
    '(the database\'s if the target has none), its rotatable bonds and its '
    'typing geometry may then come from the database\'s library record or '
    'the first compute, and its settings metadata differ. Call '
    'msi_library_summary (or vlx.msi_library_driver_report) on the driver '
    'after its first compute for its own')

_LIBRARIES = {}
_WARNED = set()


# ------------------------------------------------------------------ settings

def has_library_keys(settings):
    """True if a settings dict holds a key of this module."""

    return any(key in LIBRARY_KEYS for key in (settings or {}))


def library_settings_of(obj):
    """The library settings of a driver, datapoint or generator (defaults
    for the ones never set)."""

    return {key: getattr(obj, key, DEFAULTS[key]) for key in LIBRARY_KEYS}


def _bool(value, name):
    from .inputparser import parse_bool

    assert_msg_critical(isinstance(value, (bool, np.bool_, str)),
                        f'{name} must be True or False, not {value!r}')
    return bool(parse_bool(value if isinstance(value, (bool, str)) else
                           bool(value)))


def _bonds(value, name):
    if value is None:
        return None
    out = []
    try:
        for bond in value:
            pair = [int(a) for a in bond]
            assert_msg_critical(
                len(pair) == 2 and pair[0] != pair[1] and min(pair) >= 0,
                f'{name}: {bond!r} is not a pair of two 0-based atom indices')
            out.append(tuple(sorted(pair)))
    except TypeError:
        assert_msg_critical(False, f'{name} must be a list of 0-based atom '
                            f'pairs, not {value!r}')
    return sorted(set(out))


def _overrides(value, name):
    if value is None:
        return None
    if isinstance(value, dict):
        value = [[*bond, m] for bond, m in value.items()]
    out = []
    try:
        for item in value:
            i, j, m = (int(x) for x in item)
            assert_msg_critical(i != j and min(i, j) >= 0 and m >= 1,
                                f'{name}: {item!r} is not [i, j, m] with a '
                                '0-based bond and m >= 1')
            out.append([min(i, j), max(i, j), m])
    except (TypeError, ValueError):
        assert_msg_critical(False, f'{name} must be a list of [i, j, m] '
                            f'(0-based bond, periodicity), not {value!r}')
    return sorted(out)


def _xyz(value, name):
    if value is None:
        return None
    try:
        array = np.array(value, dtype=float)
    except (TypeError, ValueError):
        array = None
    assert_msg_critical(
        array is not None and array.ndim == 2 and array.shape[1] == 3 and
        array.shape[0] > 0 and np.all(np.isfinite(array)),
        f'{name} must be the coordinates of the atoms in bohr, (N, 3)')
    return [[float(x) for x in row] for row in array]


def _links(value, name):
    """S5d: a fall-back chain setting (a list of link names) or None."""

    if value is None:
        return None
    assert_msg_critical(
        isinstance(value, (list, tuple)) and value and
        all(isinstance(x, str) for x in value),
        f'{name} must be a list of link names (e.g. [\'specific\', '
        f'\'merged\', \'R\']), not {value!r}')
    return [str(x) for x in value]


def _kinds(value, name):
    """S5d: the coupling kinds switched off (a sorted list) or None."""

    if value is None:
        return None
    if isinstance(value, str):
        value = [value]
    assert_msg_critical(
        isinstance(value, (list, tuple, set)) and
        all(isinstance(x, str) for x in value),
        f'{name} must be a list of coupling kinds (e.g. [\'two_rotor\']), '
        f'not {value!r}')
    out = sorted({str(x) for x in value})
    return out or None


def update_library_settings(obj, settings):
    """
    Sets the library settings of a driver or datapoint from a settings dict
    (only the keys it holds; the others keep their values), normalised.

    :param obj:
        The InterpolationDriver or InterpolationDatapoint.
    :param settings:
        The interpolation settings dict.
    """

    from .imlibrarycouplings import G7_MODES
    from .imlibrarywiring import as_library_path

    for key in LIBRARY_KEYS:
        if key not in (settings or {}):
            continue
        value = settings[key]
        if key == 'description_library':
            # S5c (H-2): a LibraryPath (a str that switches the wiring on in
            # the process where it is unpickled)
            value = as_library_path(value)
        elif key == 'description_g7':
            value = str(value).lower()
            assert_msg_critical(value in G7_MODES,
                                f'description_g7 must be one of {G7_MODES}, '
                                f'not {settings[key]!r}')
        elif key in ('description_couplings', 'description_library_override',
                     'description_twist_energy', 'description_methyl_law',
                     'description_contact_energy'):
            value = _bool(value, key)
        elif key == 'description_rotatable_bonds':
            value = _bonds(value, key)
        elif key == 'description_rotor_overrides':
            value = _overrides(value, key)
        elif key == 'description_typing_xyz':
            value = _xyz(value, key)
        elif key == 'description_fallback_chain':
            value = _links(value, key)
        elif key == 'description_couplings_off':
            value = _kinds(value, key)
        setattr(obj, key, value)


def check_library_options(library, obj):
    """
    S5d: the options that depend on the library, checked: the run-time
    fall-back chain (MSIClassLibrary.with_fallback_chain) and the coupling
    kinds switched off (they must be kinds of the library).

    :return:
        The library with the chain of the settings.
    """

    view = library.with_fallback_chain(
        getattr(obj, 'description_fallback_chain', None))
    off = getattr(obj, 'description_couplings_off', None) or []
    kinds = list(library.data['couplings']['order'])
    unknown = [k for k in off if k not in kinds]
    assert_msg_critical(
        not unknown,
        f'description_couplings_off: {unknown} are not coupling kinds of '
        f'{library.library_id}; its kinds are {kinds} (couplings_off)')
    return view


def kinds_off(library, settings):
    """The coupling kinds not applied: description_couplings_off, and
    methyl_shift with description_methyl_law False (a sorted list or None)."""

    off = set(settings['description_couplings_off'] or [])
    if (not settings['description_methyl_law'] and
            METHYL_KIND in library.data['couplings']['kinds']):
        off.add(METHYL_KIND)
    return sorted(off) or None


def uses_contact_energy(library, settings):
    """True if the library holds a contact energy and the settings do not
    switch it off."""

    return (CONTACT_BLOCK in library.data and
            bool(settings['description_contact_energy']))


def wants_methyl_copies(target):
    """
    True if the library settings of a target (a settings dict, driver or
    generator) ask for the symmetric copies of the CH3 groups: a library that
    holds methyl_shift, and description_methyl_law on.
    """

    get = (target.get if isinstance(target, dict) else
           lambda key, default: getattr(target, key, default))
    path = get('description_library', None)
    return (path is not None and
            _bool(get('description_methyl_law', True),
                  'description_methyl_law') and
            METHYL_KIND in load_library(path).data['couplings']['kinds'])


def copies_after(value, wanted, wanted_before=False):
    """
    permutation_symmetry after the library settings changed: 'none' becomes
    'methyl' when they begin to ask for the copies of the CH3 groups
    (wants_methyl_copies), 'methyl' becomes 'none' when they stop. Every other
    value stays, and so does a value set after the library was.
    """

    value = str(value or 'none').lower()
    if wanted and not wanted_before and value == 'none':
        return 'methyl'
    if wanted_before and not wanted and value == 'methyl':
        return 'none'
    return value


def add_methyl_copies(settings, wanted_before=False):
    """copies_after on a settings dict (in place); not with the copies of
    imseedsymmetry ('symmetry_permutations'), which hold them already."""

    if settings.get(SYMMETRY_KEY) is None:
        value = settings.get('permutation_symmetry')
        new = copies_after(value, wants_methyl_copies(settings), wanted_before)
        if new != str(value or 'none').lower():
            settings['permutation_symmetry'] = new


def driver_copies(driver, settings, wanted_before):
    """
    The same for a driver after update_settings(settings): a value that these
    settings give stays.
    """

    if (settings.get('permutation_symmetry') is None and
            settings.get(SYMMETRY_KEY) is None):
        driver.permutation_symmetry = copies_after(
            driver.permutation_symmetry, wants_methyl_copies(driver),
            wanted_before)


def methyl_copies_possible(driver):
    """
    False, with a warning, if a molecule has too many CH3 groups for the copies
    that came with its library (InterpolationDriver._get_permutations; the
    shift of the library still acts). Without such a library too many copies
    stay an error. From MANY_COPIES on, their cost is a warning.
    """

    from .impermutations import MAX_PERMUTATIONS, methyl_rotations

    if driver.permutation_symmetry != 'methyl' or not wants_methyl_copies(
            driver):
        return True
    n = len(methyl_rotations(driver.impes_coordinate.z_matrix_dict['bonds'],
                             driver.molecule.get_labels()))
    if 3**n <= MAX_PERMUTATIONS:
        if 3**n >= MANY_COPIES:
            driver.ostream.print_warning(
                f'MSI class library: the symmetric copies of the {n} CH3 '
                f'groups take {3**n} evaluations per energy. Set '
                "permutation_symmetry = 'none' after use_msi_library to leave "
                'them out; the shift of the library still acts.')
            driver.ostream.flush()
        return True
    driver.ostream.print_warning(
        f'MSI class library: the molecule has {n} CH3 groups; their {3**n} '
        f'symmetric copies exceed {MAX_PERMUTATIONS} and are left out. The '
        'shift of the library still acts.')
    driver.ostream.flush()
    return False


def yield_methyl_copies(generator):
    """
    The copies that came with a generator's library are given up for those of
    imseedsymmetry with relabel='sum', which hold the turns of the CH3 groups
    already (both would count them twice): permutation_symmetry 'methyl'
    becomes 'none' in its interpolation settings.
    """

    changed = (str(generator.permutation_symmetry).lower() == 'methyl' and
               wants_methyl_copies(generator))
    for name in ('states_interpolation_settings',
                 'sampling_states_interpolation_settings'):
        for settings in (getattr(generator, name, None) or {}).values():
            if (isinstance(settings, dict) and
                    str(settings.get('permutation_symmetry')).lower() ==
                    'methyl' and wants_methyl_copies(settings)):
                settings['permutation_symmetry'] = 'none'
                changed = True
    if changed:
        generator.permutation_symmetry = 'none'
        generator.ostream.print_info(
            "MSI class library: permutation_symmetry 'methyl' is not used; the "
            'symmetric database holds the copies of the CH3 groups already.')
        generator.ostream.flush()


def _copies_text(target):
    """The copies a generator, driver or settings dict has now."""

    if isinstance(target, dict):
        if target.get(SYMMETRY_KEY) is not None:
            return f'; copies: {SYMMETRY_KEY}'
        value = target.get('permutation_symmetry')
        if value is None and wants_methyl_copies(target):
            value = 'methyl'
    else:
        value = getattr(target, 'permutation_symmetry', None)
    return f"; permutation_symmetry '{value or 'none'}'"


def _refuse_switches(owner, values):
    """Refuses a library together with R's switches or eq bond lengths."""

    on = [name for name in R_SWITCHES if (
        (name == 'bond_scale' and float(values.get(name, 1.0)) != 1.0) or
        (name == 'rotor_form' and str(values.get(name, 'none')).lower() !=
         'none') or
        (name not in ('bond_scale', 'rotor_form') and bool(values.get(name))))]
    assert_msg_critical(
        not on,
        f'{owner}: description_library cannot be combined with R\'s switches '
        f'({", ".join(on)}): the library gives every row its shape and weight '
        '(R is its fall-back for unseen classes). Set them to their defaults '
        '(bond_scale 1.0, bond_rule, angle_rule, exo_sat_lever False, '
        "rotor_form 'none') or unset description_library.")
    assert_msg_critical(
        not bool(values.get('use_eq_bond_length')),
        f'{owner}: description_library needs inverse or plain bond lengths; '
        'set use_eq_bond_length = False.')


def check_driver_settings(driver):
    """
    The checks of a driver with a library set: R's switches and eq bonds are
    refused, the library file must load (schema and content sha256).
    """

    if getattr(driver, 'description_library', None) is None:
        assert_msg_critical(
            not getattr(driver, 'description_twist_energy', False),
            'InterpolationDriver: description_twist_energy needs a library '
            '(description_library)')
        return
    _refuse_switches('InterpolationDriver',
                     {name: getattr(driver, name, None) for name in
                      R_SWITCHES + ('use_eq_bond_length',)})
    check_library_options(load_library(driver.description_library), driver)


def check_generator_settings(generator):
    """
    IMForceFieldGenerator.set_up_the_system with a library set: the same
    checks as the driver's, before any QM.
    """

    settings = {key: getattr(generator, key, DEFAULTS[key])
                for key in LIBRARY_KEYS}
    probe = type('LibrarySettings', (), {})()
    update_library_settings(probe, settings)
    _refuse_switches('IMForceFieldGenerator',
                     {name: getattr(generator, name, None) for name in
                      R_SWITCHES + ('use_eq_bond_length',)})
    check_library_options(load_library(probe.description_library), probe)


def generator_library_settings(generator, rotatable_bonds_zero_based):
    """
    The library keys IMForceFieldGenerator adds to its interpolation settings
    dict (set_up_the_system): the library settings and its rotatable bonds
    after exclude_rot_bonds (description_rotatable_bonds), so that every
    driver and datapoint of the construction uses them.
    """

    probe = type('LibrarySettings', (), {})()
    update_library_settings(probe, {key: getattr(generator, key,
                                                 DEFAULTS[key])
                                    for key in LIBRARY_KEYS})
    out = library_settings_of(probe)
    out['description_rotatable_bonds'] = [
        [int(a), int(b)] for a, b in sorted(
            tuple(sorted((int(i), int(j))))
            for i, j in rotatable_bonds_zero_based)]
    if out['description_typing_xyz'] is None:
        # the molecule given to set_up_the_system types the rows
        out['description_typing_xyz'] = _xyz(
            generator.molecule.get_coordinates_in_bohr(),
            'description_typing_xyz')
    if out['description_rotor_overrides'] is not None:
        out['description_rotor_overrides'] = [
            list(x) for x in out['description_rotor_overrides']]
    return out


def apply_generator_settings(generator):
    """
    After IMForceFieldGenerator.set_up_the_system (the wiring's wrapper, or
    an entry point on a generator that is set up): the library keys
    (generator_library_settings, with the generator's rotatable bonds after
    exclude_rot_bonds, all_rotatable_bonds) are added to its interpolation
    settings dict and to the sampling dict, which set_up_the_system made as a
    copy of it (its own imforcefield_file is kept).
    """

    from .imlibrarywiring import put_library_settings

    root = generator.roots_to_follow[0]
    extra = generator_library_settings(generator,
                                       generator.all_rotatable_bonds or [])
    for name in ('states_interpolation_settings',
                 'sampling_states_interpolation_settings'):
        settings = getattr(generator, name).get(root)
        assert_msg_critical(
            isinstance(settings, dict),
            f'IMForceFieldGenerator.{name}[{root}] is not a dict after '
            'set_up_the_system')
        # S5d (L-n1): the library key a LibraryKey, its value a plain str
        put_library_settings(settings, extra)
    return extra


# ------------------------------------------------------------------ libraries

def load_library(path):
    """
    The MSIClassLibrary of a file, loaded and validated once per process
    while the file is unchanged (path, size, mtime).
    """

    from .imclasslibrary import MSIClassLibrary
    from .outputstream import OutputStream

    assert_msg_critical(path is not None, 'description_library is not set')
    resolved = Path(path).resolve()
    assert_msg_critical(resolved.is_file(),
                        f'description_library: {path} does not exist')
    stat = resolved.stat()
    key = (str(resolved), stat.st_size, stat.st_mtime_ns)
    if key not in _LIBRARIES:
        _LIBRARIES[key] = MSIClassLibrary(str(resolved),
                                          ostream=OutputStream(None))
    return _LIBRARIES[key]


# ------------------------------------------------------------------ the driver

def _z_key(z_matrix):
    return tuple(tuple(tuple(int(a) for a in row) for row in z_matrix.get(k, []))
                 for k in ('bonds', 'angles', 'dihedrals', 'impropers'))


def rotatable_bonds_for(driver):
    """
    (bonds, source) of the rotor groups of a driver with a library: the
    setting, the database's library record, or None (VeloxChem's MM rule).
    """

    given = getattr(driver, 'description_rotatable_bonds', None)
    if given is not None:
        return [tuple(b) for b in given], ('setting description_rotatable_'
                                           'bonds')
    database = getattr(driver, 'imforcefield_file', None)
    if database is not None and Path(database).is_file():
        record = read_library_record(database)
        if record is not None and record.get('rotatable_bonds') is not None:
            return ([tuple(b) for b in record['rotatable_bonds']],
                    f'library record of the database {database}')
    return None, MM_RULE


def _database_mixed(driver):
    """mixed_of the library record of the driver's database (S5c, L-1), or
    None (no database file, no record, not mixed)."""

    database = getattr(driver, 'imforcefield_file', None)
    if database is None or not Path(database).is_file():
        return None
    return mixed_of(read_library_record(database))


def typing_geometry_for(driver):
    """
    (coordinates in bohr, source) at which a driver with a library types its
    molecule: the setting description_typing_xyz, the geometry of the
    database's library record, or the molecule of the first compute.
    """

    n_atoms = len(driver.molecule.get_labels())
    given = getattr(driver, 'description_typing_xyz', None)
    if given is not None:
        coordinates = np.asarray(given, dtype=float)
        source = 'setting description_typing_xyz'
    else:
        coordinates, source = None, None
        database = getattr(driver, 'imforcefield_file', None)
        if database is not None and Path(database).is_file():
            record = read_library_record(database)
            if record is not None and record.get('typing_xyz') is not None:
                coordinates = np.asarray(record['typing_xyz'], dtype=float)
                source = f'library record of the database {database}'
        if coordinates is None:
            coordinates = np.asarray(driver.molecule.get_coordinates_in_bohr(),
                                     dtype=float)
            source = 'the molecule of the first compute'
    assert_msg_critical(
        coordinates.shape == (n_atoms, 3),
        f'InterpolationDriver: the typing geometry ({source}) has '
        f'{coordinates.shape[0]} atoms, the molecule {n_atoms}')
    return coordinates, source


def driver_row_description(driver):
    """
    The LibraryRowDescription of a driver with description_library set,
    built once per driver (and again after update_settings or for another
    molecule): the driver's z-matrix, the geometry of its first datapoint,
    its rotatable bonds (rotatable_bonds_for) and the library settings.
    """

    from .imlibraryrowdescription import LibraryRowDescription
    from .molecule import Molecule

    molecule = getattr(driver, 'molecule', None)
    assert_msg_critical(
        molecule is not None,
        'InterpolationDriver: the library description needs the molecule; '
        'call compute first.')
    z_matrix = driver.impes_coordinate.z_matrix_dict
    labels = tuple(str(x) for x in molecule.get_labels())
    settings = library_settings_of(driver)
    inputs = (labels, _z_key(z_matrix),
              tuple((k, repr(v)) for k, v in sorted(settings.items())))
    cached = driver.row_description
    if (isinstance(cached, LibraryRowDescription) and
            getattr(cached, '_driver_inputs', None) == inputs):
        update_twist_energy(driver, cached)
        return cached

    check_driver_settings(driver)
    # S5d: the library with the run-time fall-back chain of the settings
    library = check_library_options(
        load_library(settings['description_library']), driver)
    coordinates, geometry = typing_geometry_for(driver)
    reference = Molecule(list(labels), coordinates.reshape(-1, 3), 'bohr')
    reference.set_charge(molecule.get_charge())
    reference.set_multiplicity(molecule.get_multiplicity())
    bonds, source = rotatable_bonds_for(driver)
    overrides = settings['description_rotor_overrides']
    overrides = (None if not overrides else
                 {(int(i), int(j)): int(m) for i, j, m in overrides})
    assignment = library.assign(reference, overrides, z_matrix, False, bonds)
    desc = LibraryRowDescription(
        library, assignment, z_matrix, list(labels),
        couplings=settings['description_couplings'],
        g7=settings['description_g7'],
        couplings_off=kinds_off(library, settings),
        twist_energy=settings['description_twist_energy'],
        contact_energy=uses_contact_energy(library, settings))
    used = [list(b) for b in assignment.rotatable_bonds]
    desc._driver_inputs = inputs
    desc.assignment = assignment
    desc.rotatable_bonds_source = source
    desc.driver_report = {
        'library_id': library.library_id,
        'content_sha256': library.content_sha256,
        'file_sha256': library.file_sha256,
        'path': str(library.path),
        'key': list(desc.key),
        'g7': settings['description_g7'],
        'couplings': bool(settings['description_couplings']),
        # with the twist energy also two_rotor, which it replaces, and
        # methyl_shift with description_methyl_law False
        'couplings_off': desc.couplings_off,
        'twist_energy': None,
        'contact_energy': (None if desc.contact_energy is None else
                           desc.contact_energy.report()),
        'fallback_chain': list(library.chain),
        'fallback_chain_of_file': list(library.data['fallback_chain']),
        'rotatable_bonds': used,
        'rotatable_bonds_source': source,
        'rotor_groups': [{'bond': list(r.bond), 'm': r.m,
                          'rows': [int(x) for x in r.rows]}
                         for r in desc.rotors],
        'rotor_overrides': settings['description_rotor_overrides'],
        'typing_geometry': geometry,
        'member': desc.member,
        'rows_by_source': {s: int(np.sum(desc.sources == s))
                           for s in sorted(set(desc.sources))},
        'n_warnings': len(desc.warnings),
        'database_mixed': _database_mixed(driver),
    }
    driver.row_description = desc
    ostream = getattr(driver, 'ostream', None)
    if ostream is not None:
        report = desc.driver_report
        mixed = report['database_mixed']
        ostream.print_info(
            f"MSI class library {report['library_id']} (content sha256 "
            f"{report['content_sha256'][:16]}...): {desc.n_rows} rows, by "
            f"source {report['rows_by_source']}; member {desc.member or 'none'};"
            f" G7 {report['g7']}, couplings {report['couplings']}"
            + ('' if not report['couplings_off'] else
               f" (kinds off: {report['couplings_off']})")
            + f"; fall-back chain {' -> '.join(report['fallback_chain'])}"
            + ('' if report['fallback_chain'] ==
               report['fallback_chain_of_file'] else ' (run-time choice)')
            + f"; rotatable bonds {used} from the {source}; typing geometry: "
            f"{geometry}."
            + ('' if mixed is None else f' The database is mixed: {mixed}.'))
        if desc.twist_energy is not None:
            ostream.print_info('MSI class library: twist-energy correction on '
                               '(fitted to the datapoints)')
        for line in contact_lines(desc):
            ostream.print_info(f'MSI class library: {line}')
        for line in desc.warnings:
            ostream.print_info(f'  library warning: {line}')
        ostream.flush()
    update_twist_energy(driver, desc)
    return desc


def contact_lines(desc):
    """The text of the contact energy of a description (none without it)."""

    if desc.contact_energy is None:
        return []
    return report_text(desc.contact_energy.report(), desc.rotor_entries)


# ------------------------------------------------------------ the twist energy

def update_twist_energy(driver, desc):
    """
    Fits the twist energy of a driver's description to its datapoints if they
    changed since the last fit; a warning of the fit is printed once per
    process, database and case.
    """

    twist = desc.twist_energy
    if twist is None or not twist.update(driver.qm_data_points):
        return
    desc.driver_report['twist_energy'] = twist.report()
    ostream = getattr(driver, 'ostream', None)
    database = getattr(driver, 'imforcefield_file', None) or 'no database'
    for text in twist.warnings():
        case = 'left-out' if 'do not inform' in text else 'misfit'
        _warn_once(ostream, database,
                   ('twist-energy', case, desc.library_sha256, twist.n_points),
                   f'{database}: {text}')


# the driver without the correction of every driver that was compared
_WITHOUT_TWIST = weakref.WeakKeyDictionary()
_DESCRIBED = ('described_key', 'described_p0', 'described_gradient',
              'described_hessian', 'described_sums',
              'described_contact_energy')


def compute_without_twist_energy(driver, molecule):
    """
    (energy, gradient (N, 3)) in hartree and bohr at a molecule of the driver
    with description_twist_energy False and nothing else changed (for two
    rotors the library's two_rotor acts again). It is computed on shallow
    copies: the driver, its datapoints and its last results stay as they are.
    No QM.
    """

    from .outputstream import OutputStream

    row_description, described = _WITHOUT_TWIST.get(driver, (None, {}))
    points = []
    for point in driver.qm_data_points:
        new = copy.copy(point)
        if id(point) in described and described[id(point)][0] is point:
            for name in _DESCRIBED:
                setattr(new, name, getattr(described[id(point)][1], name))
        points.append(new)
    twin = copy.copy(driver)
    twin.ostream = OutputStream(None)
    twin.impes_coordinate = copy.copy(driver.impes_coordinate)
    twin._z_matrix_checked_datapoints = weakref.WeakKeyDictionary()
    twin.pair_term_records = None
    twin.qm_data_points = points
    twin.description_twist_energy = False
    twin.row_description = row_description
    twin.compute(molecule)
    _WITHOUT_TWIST[driver] = (twin.row_description, {
        id(a): (a, b) for a, b in zip(driver.qm_data_points, points)})
    return (float(twin.impes_coordinate.energy),
            np.array(twin.impes_coordinate.gradient, dtype=float))


def twist_energy_check_file(database):
    """The file of the QM-check log of a database."""

    path = Path(os.fspath(database))
    return path.with_name(path.stem + '_twist_energy_checks.jsonl')


def twist_energy_check(driver, molecule, qm_energy, qm_gradient, root=0):
    """
    The log of a QM check of a construction (IMDatabasePointCollecter.
    point_correlation_check): the errors of the interpolation at the molecule
    of the driver's last compute, with the twist-energy correction and without
    it, printed and added as one JSON line to twist_energy_check_file. Does
    nothing without the correction. The datapoint decision and the driver are
    not touched.

    :param driver:
        The InterpolationDriver of the running dynamics.
    :param molecule:
        The molecule of its last compute.
    :param qm_energy, qm_gradient:
        The QM energy (hartree) and gradient (hartree/bohr) there.
    :param root:
        The root (written to the log).

    :return:
        The logged dict, or None.
    """

    from .veloxchemlib import bohr_in_angstrom, hartree_in_kcalpermol

    twist = getattr(getattr(driver, 'row_description', None), 'twist_energy',
                    None)
    if twist is None or twist.coefficients is None:
        return None
    to_kcal = hartree_in_kcalpermol()
    target = np.asarray(qm_gradient, dtype=float).reshape(-1)

    def errors(energy, gradient):
        off = np.asarray(gradient, dtype=float).reshape(-1) - target
        return {'energy_error_kcal_per_mol':
                (float(energy) - float(qm_energy)) * to_kcal,
                'gradient_rmsd_kcal_per_mol_per_angstrom':
                float(np.sqrt(np.mean(off**2))) * to_kcal / bohr_in_angstrom()}

    coordinate = driver.impes_coordinate
    entry = {
        'written_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'root': int(root), 'n_datapoints': len(driver.qm_data_points),
        'twists_deg': [float(x) for x in np.degrees(twist.twists(
            coordinate.internal_coordinates_values))],
        'misfit': twist.misfit,
        'with_correction': errors(coordinate.energy, coordinate.gradient),
        'without_correction': errors(*compute_without_twist_energy(driver,
                                                                   molecule))}
    on, off = entry['with_correction'], entry['without_correction']
    ostream = getattr(driver, 'ostream', None)
    if ostream is not None:
        ostream.print_line(
            '  Twist-energy correction:  energy error '
            f"{on['energy_error_kcal_per_mol']: .4f} kcal/mol with, "
            f"{off['energy_error_kcal_per_mol']: .4f} without")
        ostream.print_line(
            '                            gradient RMSD '
            f"{on['gradient_rmsd_kcal_per_mol_per_angstrom']: .4f} "
            'kcal/mol/angstrom with, '
            f"{off['gradient_rmsd_kcal_per_mol_per_angstrom']: .4f} without")
        ostream.flush()
    database = getattr(driver, 'imforcefield_file', None)
    if database is not None:
        fname = twist_energy_check_file(database)
        try:
            with open(fname, 'a') as log:
                log.write(json.dumps(entry) + '\n')
        except OSError as error:
            # a log that can not be written does not stop a construction
            _warn_once(ostream, fname, ('twist-energy-log',),
                       f'{fname}: the twist-energy log was not written '
                       f'({error})')
    return entry


def couplings_line(couplings, couplings_off):
    """S5d: the text line of the couplings a description applies."""

    if not couplings:
        return 'couplings: off (couplings False): no coupling term applied'
    if couplings_off:
        return (f'couplings: on, except the kinds {list(couplings_off)} '
                '(couplings_off)')
    return 'couplings: on (every kind of the library)'


def describe_driver(driver, print_report=True):
    """
    describe() of the library description a driver uses (U-A for a driver,
    a generator's or a dynamics' driver): the report of
    MSIClassLibrary.describe on the driver's assignment, with the source of
    its rotatable bonds, plus the driver's report ('driver').
    """

    assert_msg_critical(
        getattr(driver, 'description_library', None) is not None,
        'describe_driver: the driver has no description_library')
    desc = driver_row_description(driver)
    library = check_library_options(load_library(driver.description_library),
                                    driver)
    # S5e (M-d2): the coupling entries marked as the driver applies them
    report = library.describe(desc.assignment, print_report=False,
                              g7=desc.g7_mode,
                              rotatable_bonds_source=desc.rotatable_bonds_source,
                              couplings=desc.driver_report['couplings'],
                              couplings_off=desc.driver_report['couplings_off'],
                              contact_energy=desc.contact_energy is not None)
    report['driver'] = desc.driver_report
    report['text'].append(f"typing geometry: "
                          f"{desc.driver_report['typing_geometry']}")
    report['text'].append(f"assignment sha256 {desc.assignment.sha256} (this "
                          "driver's description; its key holds it)")
    report['text'].append(couplings_line(desc.driver_report['couplings'],
                                         desc.driver_report['couplings_off']))
    if desc.twist_energy is not None:
        report['text'].extend(desc.twist_energy.text())
    # S5c (L-1): a mixed database (its record, now)
    mixed = _database_mixed(driver)
    report['driver']['database_mixed'] = mixed
    if mixed is not None:
        line = (f'warning: the database {driver.imforcefield_file} is mixed '
                f'(library record): {mixed}')
        report['warnings'] = list(report.get('warnings', [])) + [line]
        report['text'].append(line)
    from .imlibrarywiring import is_switched_on
    report['wiring_switched_on'] = is_switched_on()
    if not report['wiring_switched_on']:
        line = ('warning: the MSI class library wiring is switched off: this '
                "driver's compute uses VeloxChem's own description "
                '(vlx.use_msi_library switches it on)')
        report['warnings'] = list(report.get('warnings', [])) + [line]
        report['text'].append(line)
    ostream = getattr(driver, 'ostream', None)
    if print_report and ostream is not None:
        for line in report['text']:
            ostream.print_info(line)
        ostream.flush()
    return report


def driver_report(driver, print_report=False):
    """
    The report of the library description a driver uses
    (vlx.msi_library_driver_report; stage S5e, L-d7): the library (id,
    content and file sha256, path), the description key, the assignment
    sha256, G7, couplings and the kinds switched off, the number of coupling
    terms applied, the fall-back chain (and the library's own), the rotatable
    bonds and their source, the rotor groups, the rotor overrides, the typing
    geometry, the member, the rows by source, the number of warnings, a mixed
    database, and whether the wiring is on. A copy: changing it changes
    nothing. For a generator's or a dynamics' driver (e.g.
    OpenMMIMDynamics.im_drivers[0]) after its first compute.

    :param driver:
        An InterpolationDriver with a library set (vlx.use_msi_library) whose
        compute ran (the description is made from its molecule).
    :param print_report:
        Print it to the driver's output stream.

    :return:
        The dict.
    """

    from .imlibrarywiring import is_switched_on

    assert_msg_critical(
        getattr(driver, 'description_library', None) is not None,
        'msi_library_driver_report: the driver has no description_library '
        '(vlx.use_msi_library sets one)')
    desc = driver_row_description(driver)
    report = copy.deepcopy(desc.driver_report)
    report['key'] = [str(k) for k in report['key']]
    report['assignment_sha256'] = desc.assignment.sha256
    report['n_coupling_terms'] = (0 if desc.couplings is None else
                                  len(desc.couplings.terms))
    report['database_mixed'] = _database_mixed(driver)
    report['wiring_switched_on'] = is_switched_on()
    report['warnings'] = list(desc.warnings)
    if desc.twist_energy is not None:
        report['warnings'].extend(desc.twist_energy.warnings())
    if not report['wiring_switched_on']:
        report['warnings'].append(
            'the MSI class library wiring is switched off: this driver\'s '
            "compute uses VeloxChem's own description (vlx.use_msi_library "
            'switches it on)')
    ostream = getattr(driver, 'ostream', None)
    if print_report and ostream is not None:
        for name in ('library_id', 'key', 'assignment_sha256', 'member',
                     'rows_by_source', 'g7', 'couplings', 'couplings_off',
                     'n_coupling_terms', 'fallback_chain',
                     'rotatable_bonds', 'rotatable_bonds_source',
                     'typing_geometry', 'wiring_switched_on'):
            ostream.print_info(f'{name}: {report[name]}')
        if desc.twist_energy is not None:
            for line in desc.twist_energy.text():
                ostream.print_info(line)
        for line in contact_lines(desc):
            ostream.print_info(line)
        ostream.flush()
    return report


# ------------------------------------------------------------------ the database record

def _decode(raw):
    return json.loads(raw.decode() if isinstance(raw, bytes) else str(raw))


def read_library_record(database):
    """The library record of a database file (dict), or None."""

    import h5py

    with h5py.File(os.fspath(database), 'r') as h5f:
        raw = h5f.attrs.get(RECORD_ATTR)
    return None if raw is None else _decode(raw)


def _prints(ostream):
    """True if a warning sent to ostream is printed (not None, not muted)."""

    if ostream is None:
        return False
    state = getattr(ostream, 'get_state', None)
    return bool(state()) if callable(state) else True


def _warn_once(ostream, fname, case, text):
    """
    Prints a warning once per process, file and case (S5c, L-2): case is a
    tuple of what decides the situation (its kind, the libraries' content
    sha256, the settings that differ), so that a warning never hides a later,
    different case for the same file. A warning sent to a muted or absent
    output stream does not count as printed.
    """

    key = (str(Path(fname).resolve()), tuple(case))
    if key in _WARNED:
        return
    if not _prints(ostream):
        return
    _WARNED.add(key)
    ostream.print_warning(text)
    ostream.flush()


def mixed_of(record):
    """
    What makes a database with a library record mixed (S5c, L-1), or None:
    datapoints written before the record (without a library), datapoints of
    other libraries (description_library_override), datapoints written
    without a library after the record (override).
    """

    if record is None:
        return None
    before = int(record.get('datapoints_before_record') or 0)
    others = [o.get('library_id') for o in record.get('other_libraries') or []]
    without = int((record.get('writes_without_library') or {}).get('n') or 0)
    if not (before or others or without):
        return None
    return {'datapoints_before_record': before, 'other_libraries': others,
            'writes_without_library': without}


def _mixed_text(fname, record, mixed):
    parts = []
    if mixed['datapoints_before_record']:
        parts.append(f"{mixed['datapoints_before_record']} datapoint(s) written "
                     'before the record (without a library)')
    if mixed['other_libraries']:
        parts.append('datapoints described with other libraries '
                     f"({', '.join(map(str, mixed['other_libraries']))}, "
                     'override)')
    if mixed['writes_without_library']:
        parts.append(f"{mixed['writes_without_library']} datapoint(s) written "
                     'without a library after the record (override)')
    return (f"{fname} is a mixed database: built with the MSI class library "
            f"{record.get('library_id')}, but it holds " + '; '.join(parts)
            + '. Its datapoints are all described with the library a driver '
            'uses (from their Cartesian data), but the database was not built '
            'with one library only.')


def _report_mixed(ostream, fname, record):
    mixed = mixed_of(record)
    if mixed is not None:
        _warn_once(ostream, fname,
                   ('mixed', record.get('content_sha256'),
                    mixed['datapoints_before_record'],
                    tuple(map(str, mixed['other_libraries'])),
                    mixed['writes_without_library']),
                   _mixed_text(fname, record, mixed))
    return mixed


def _record_of(point, library, n_before):
    settings = library_settings_of(point)
    bonds = settings['description_rotatable_bonds']
    overrides = settings['description_rotor_overrides']
    typing = settings['description_typing_xyz']
    from ._version import __version__
    return {
        # only if on: a record without the key was made without it
        **({'twist_energy': True} if settings['description_twist_energy']
           else {}),
        # only for a library with the kind methyl_shift
        **({'methyl_law': bool(settings['description_methyl_law'])}
           if METHYL_KIND in library.data['couplings']['kinds'] else {}),
        # only for a library with the block contact_energy
        **({'contact_energy': bool(settings['description_contact_energy'])}
           if CONTACT_BLOCK in library.data else {}),
        'schema': RECORD_SCHEMA,
        'library_id': library.library_id,
        'content_sha256': library.content_sha256,
        'file_sha256': library.file_sha256,
        'path': str(library.path),
        'g7': settings['description_g7'],
        'couplings': bool(settings['description_couplings']),
        'rotatable_bonds': None if bonds is None else [list(b) for b in bonds],
        'rotor_overrides': None if overrides is None else [list(x) for x in
                                                           overrides],
        'typing_xyz': None if typing is None else [list(x) for x in typing],
        'fallback_chain': settings['description_fallback_chain'],
        'couplings_off': settings['description_couplings_off'],
        'datapoints_before_record': int(n_before),
        'written_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'veloxchem_version': __version__,
    }


def _n_datapoints(h5f):
    return sum(1 for key in h5f.keys() if str(key).endswith('_energy'))


def _refused_write(fname, record, library):
    return (f'InterpolationDatapoint.write_hdf5: {fname} was built with the MSI '
            f"class library {record.get('library_id')} (content sha256 "
            f"{str(record.get('content_sha256'))[:16]}...), not with "
            f'{library.library_id} ({library.content_sha256[:16]}...): '
            'refused. Use the library of the database, or set '
            'description_library_override = True.')


def prepare_library_record(fname, point):
    """
    Before InterpolationDatapoint.write_hdf5 writes a datapoint with a
    library set (the wiring): the database's record, if the file exists, is
    checked against the library; a record of another library refuses the
    write before anything is written, unless description_library_override.

    :return:
        {'n_before': datapoints in the file before the write} for
        commit_library_record.
    """

    import h5py

    library = load_library(point.description_library)
    record, n_before = None, 0
    if Path(fname).is_file():
        with h5py.File(fname, 'r') as h5f:
            raw = h5f.attrs.get(RECORD_ATTR)
            n_before = _n_datapoints(h5f)
        record = None if raw is None else _decode(raw)
    if record is not None and record.get('content_sha256') != library.content_sha256:
        assert_msg_critical(
            bool(getattr(point, 'description_library_override', False)),
            _refused_write(fname, record, library))
    return {'n_before': n_before}


def commit_library_record(fname, point, prepared):
    """
    After InterpolationDatapoint.write_hdf5 wrote a datapoint with a library
    set (the wiring): write_library_record in the file, with the number of
    datapoints before the write.
    """

    import h5py

    with h5py.File(fname, 'a') as h5f:
        write_library_record(h5f, fname, point,
                             n_before=prepared.get('n_before'))


def write_library_record(h5f, fname, point, n_before=None):
    """
    Writes or checks the library record of a database when a datapoint with
    a library set is written (the open file; commit_library_record): a file
    without a record gets one; a record of another library refuses the write
    unless description_library_override (then the other library is added to
    the record's 'other_libraries'); other G7 or couplings settings give a
    warning.

    :param n_before:
        The datapoints the file held before the datapoint (default: counted
        now).
    """

    library = load_library(point.description_library)
    raw = h5f.attrs.get(RECORD_ATTR)
    n_now = _n_datapoints(h5f) if n_before is None else int(n_before)
    if raw is None:
        h5f.attrs[RECORD_ATTR] = json.dumps(
            _record_of(point, library, n_now), sort_keys=True)
        return
    record = _decode(raw)
    if record.get('content_sha256') != library.content_sha256:
        assert_msg_critical(
            bool(getattr(point, 'description_library_override', False)),
            _refused_write(fname, record, library))
        others = record.setdefault('other_libraries', [])
        if library.content_sha256 not in [o['content_sha256'] for o in others]:
            others.append({'library_id': library.library_id,
                           'content_sha256': library.content_sha256,
                           'path': str(library.path),
                           'first_written_utc': time.strftime(
                               '%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                           'datapoints_before': n_now})
            h5f.attrs[RECORD_ATTR] = json.dumps(record, sort_keys=True)
        _warn_once(getattr(point, 'ostream', None), fname,
                   ('write-override', record.get('content_sha256'),
                    library.content_sha256),
                   f'{fname}: datapoints described with the library '
                   f'{library.library_id} are added to a database built with '
                   f"{record.get('library_id')} (description_library_override)")
        return
    new = _record_of(point, library, 0)
    record.setdefault('twist_energy', False)
    new.setdefault('twist_energy', False)
    differ = [k for k in ('g7', 'couplings', 'rotatable_bonds',
                          'rotor_overrides', 'fallback_chain',
                          'couplings_off', 'twist_energy')
              if record.get(k) != new[k]]
    if differ:
        _warn_once(getattr(point, 'ostream', None), fname,
                   ('write-settings', library.content_sha256,
                    tuple((k, repr(record.get(k)), repr(new[k]))
                          for k in differ)),
                   f'{fname}: the database was built with the library '
                   f"{record.get('library_id')} and other settings "
                   f'({", ".join(f"{k} {record.get(k)!r}" for k in differ)}) '
                   'than the datapoint written now ('
                   f'{", ".join(f"{k} {new[k]!r}" for k in differ)})')


_HAS_RECORD = {}


def _has_record_cached(fname):
    """True if the database has a library record; cached per file state
    (path, size, mtime), for the reads of a datapoint without a library."""

    resolved = Path(fname).resolve()
    stat = resolved.stat()
    key = (str(resolved), stat.st_size, stat.st_mtime_ns)
    if key not in _HAS_RECORD:
        import h5py

        if len(_HAS_RECORD) > 4096:
            _HAS_RECORD.clear()
        with h5py.File(str(resolved), 'r') as h5f:
            _HAS_RECORD[key] = RECORD_ATTR in h5f.attrs
    return _HAS_RECORD[key]


def check_library_record_file(fname, point,
                              owner='InterpolationDatapoint.read_hdf5'):
    """
    Before InterpolationDatapoint.read_hdf5 reads a datapoint (the wiring):
    check_library_record on the database file. Without a library set, the
    file is opened only if it has a record (the warning that names its
    library). owner names the caller in a refusal (S5c: also
    InterpolationDriver.update_settings and the entry points).
    """

    import h5py

    if getattr(point, 'description_library', None) is None and not \
            _has_record_cached(fname):
        return
    with h5py.File(fname, 'r') as h5f:
        check_library_record(h5f, fname, point, owner)


def check_library_record(h5f, fname, point,
                         owner='InterpolationDatapoint.read_hdf5'):
    """
    The check of a database's library record when a datapoint is read
    (the open file; check_library_record_file; the module docstring gives the
    rules).
    """

    raw = h5f.attrs.get(RECORD_ATTR)
    path = getattr(point, 'description_library', None)
    ostream = getattr(point, 'ostream', None)
    if raw is None:
        if path is not None:
            library = load_library(path)
            _warn_once(ostream, fname, ('no-record', library.content_sha256),
                       f'{fname} has no MSI class library record: it was built '
                       'without a library; its datapoints are described with '
                       f'{library.library_id} from their stored Cartesian '
                       'gradients and Hessians.')
        return
    record = _decode(raw)
    if path is None:
        # S5c (H-1, L-2): what is known here is that this datapoint is read
        # without a library; the description is the reading driver's
        _warn_once(ostream, fname, ('no-library', record.get('content_sha256')),
                   f"{fname} was built with the MSI class library "
                   f"{record.get('library_id')} (content sha256 "
                   f"{str(record.get('content_sha256'))[:16]}...); this "
                   'datapoint is read without a library (description_library '
                   "not set): a driver without a library uses VeloxChem's own "
                   'description. Set description_library to that library to '
                   'use it.')
        _report_mixed(ostream, fname, record)
        return
    library = load_library(path)
    if record.get('content_sha256') != library.content_sha256:
        assert_msg_critical(
            bool(getattr(point, 'description_library_override', False)),
            f'{owner}: {fname} was built with the MSI '
            f"class library {record.get('library_id')} (content sha256 "
            f"{str(record.get('content_sha256'))[:16]}...), not with "
            f'{library.library_id} ({library.content_sha256[:16]}...): '
            'refused. Set description_library to the library of the database, '
            'or description_library_override = True to use it anyway.')
        _warn_once(ostream, fname, ('read-override',
                                    record.get('content_sha256'),
                                    library.content_sha256),
                   f"{fname} was built with {record.get('library_id')}; it is "
                   f'used with {library.library_id} '
                   '(description_library_override).')
        _report_mixed(ostream, fname, record)
        return
    settings = library_settings_of(point)
    record = dict({'twist_energy': False}, **record)
    differ = [(k, record.get(k), v) for k, v in (
        ('g7', settings['description_g7']),
        ('couplings', bool(settings['description_couplings'])),
        ('fallback_chain', settings['description_fallback_chain']),
        ('couplings_off', settings['description_couplings_off']),
        ('twist_energy', bool(settings['description_twist_energy'])),
        ('methyl_law', bool(settings['description_methyl_law'])
         if METHYL_KIND in library.data['couplings']['kinds'] else None),
        ('contact_energy', bool(settings['description_contact_energy'])
         if CONTACT_BLOCK in library.data else None))
        if record.get(k) != v]
    if differ:
        _warn_once(ostream, fname,
                   ('read-settings', library.content_sha256,
                    tuple((k, repr(a), repr(b)) for k, a, b in differ)),
                   f'{fname} was built with {library.library_id} and other '
                   'settings: ' + ', '.join(f'{k} {a!r} (now {b!r})'
                                            for k, a, b in differ))
    _report_mixed(ostream, fname, record)


def warn_generator_database(fname, point, entry):
    """S5c (M-2): a datapoint without a library reads the database of an
    IMForceFieldGenerator that uses a library (in this process)."""

    _warn_once(getattr(point, 'ostream', None), fname,
               ('generator-database', entry.get('content_sha256')),
               f'{fname} is the database of an IMForceFieldGenerator that uses '
               f"the MSI class library {entry.get('library_id')} (set up in "
               'this process); this datapoint is read without a library: a '
               "driver without a library uses VeloxChem's own description "
               '(set description_library_override = True if that is meant).')


def prepare_write_without_library(fname, point):
    """
    S5c (L-1): before InterpolationDatapoint.write_hdf5 writes a datapoint
    without a library into a database with a library record (the wiring): the
    write is refused unless description_library_override, so that the
    database does not become mixed without a mark.

    :return:
        None (no record), or {'n_before'} for commit_write_without_library.
    """

    import h5py

    if not Path(fname).is_file() or not _has_record_cached(fname):
        return None
    with h5py.File(fname, 'r') as h5f:
        record = _decode(h5f.attrs[RECORD_ATTR])
        n_before = _n_datapoints(h5f)
    assert_msg_critical(
        bool(getattr(point, 'description_library_override', False)),
        f'InterpolationDatapoint.write_hdf5: {fname} was built with the MSI '
        f"class library {record.get('library_id')} (content sha256 "
        f"{str(record.get('content_sha256'))[:16]}...); this datapoint has no "
        'library: refused, so that the database does not become mixed without '
        'a mark. Set description_library to that library, or '
        'description_library_override = True (the write is then counted in '
        'the record, writes_without_library).')
    return {'n_before': n_before}


def commit_write_without_library(fname, point, prepared):
    """S5c (L-1): after a datapoint without a library was written into a
    database with a library record (override): the record counts it."""

    import h5py

    stamp = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    with h5py.File(fname, 'a') as h5f:
        record = _decode(h5f.attrs[RECORD_ATTR])
        entry = record.get('writes_without_library') or {
            'n': 0, 'first_written_utc': stamp,
            'datapoints_before_first': int(prepared['n_before'])}
        entry['n'] = int(entry.get('n', 0)) + 1
        entry['last_written_utc'] = stamp
        record['writes_without_library'] = entry
        h5f.attrs[RECORD_ATTR] = json.dumps(record, sort_keys=True)
    _warn_once(getattr(point, 'ostream', None), fname,
               ('write-without-library', record.get('content_sha256')),
               f"{fname}: a datapoint without a library is added to a database "
               f"built with {record.get('library_id')} "
               '(description_library_override); the record counts it '
               '(writes_without_library).')


# ------------------------------------------------------------------ compare_descriptions

def _database_settings(database, im_settings):
    """The interpolation settings of a database: the given ones, else the
    last entry of its construction history (IMForceFieldGenerator), else
    InterpolationDriver's defaults."""

    import h5py

    if im_settings is not None:
        settings = dict(im_settings)
        source = 'given'
    else:
        settings, source = {}, 'InterpolationDriver defaults'
        with h5py.File(os.fspath(database), 'r') as h5f:
            raw = h5f.attrs.get('msi_construction_history')
        if raw is not None:
            history = _decode(raw)
            if history:
                settings = dict(history[-1].get('interpolation_settings') or {})
                source = 'msi_construction_history (last entry)'
        settings.setdefault('exponent_p', 6)
    for key in LIBRARY_KEYS + R_SWITCHES + ('c5_window_deg',):
        settings.pop(key, None)
    settings['imforcefield_file'] = os.fspath(database)
    return settings, source


def _rigid_basis(coordinates, weights):
    """Orthonormal rigid-body basis (3 translations, 3 rotations) in the metric
    of weights (sqrt of the masses for mass-weighted coordinates, ones else)."""

    x = np.asarray(coordinates, dtype=float).reshape(-1, 3)
    centre = x.mean(axis=0)
    vectors = []
    for k in range(3):
        t = np.zeros_like(x)
        t[:, k] = 1.0
        vectors.append(weights * t.reshape(-1))
        axis = np.zeros(3)
        axis[k] = 1.0
        vectors.append(weights * np.cross(axis, x - centre).reshape(-1))
    q, r = np.linalg.qr(np.array(vectors).T)
    keep = np.abs(np.diag(r)) > 1e-10 * np.abs(np.diag(r)).max()
    return q[:, keep]


def rigid_free_gradient(gradient, coordinates, masses=None):
    """
    The Cartesian gradient without its rigid-body part (net force and
    torque), removed in the metric of the interpolation: mass-weighted with
    masses (the database's use_mass_weight), plain without. The
    interpolant reproduces exactly this at a datapoint that is not held out.
    """

    g = np.asarray(gradient, dtype=float).reshape(-1)
    if masses is None:
        weights = np.ones_like(g)
    else:
        weights = np.sqrt(np.repeat(np.asarray(masses, dtype=float), 3))
    basis = _rigid_basis(coordinates, weights)
    g_m = g / weights
    g_m = g_m - basis @ (basis.T @ g_m)
    return (g_m * weights).reshape(np.shape(gradient))


def database_frames(database, molecule, im_settings=None, leave_one_out=True):
    """
    Frames from a database's own datapoints (geometry, energy, Cartesian
    gradient not mass-weighted), for compare_descriptions: frame i holds out
    datapoint i (leave one out) or holds out nothing.

    :param database:
        The HDF5 database.
    :param molecule:
        The molecule (atom order of the database; its masses undo the mass
        weighting of the stored gradients).
    :param im_settings:
        The interpolation settings of the database (default: as
        compare_descriptions).
    :param leave_one_out:
        True: every frame excludes its own datapoint.

    :return:
        The list of frames (dicts: label, coordinates, energy, gradient,
        exclude).
    """

    import h5py
    from .interpolationdatapoint import InterpolationDatapoint
    from .interpolationdriver import InterpolationDriver

    settings, _ = _database_settings(database, im_settings)
    # S5d (N-1, the user's answer A1): read only; its own override, so that a
    # live generator with a library on this database does not refuse it
    settings['description_library_override'] = True
    driver = InterpolationDriver()
    driver.ostream.mute()
    driver.update_settings(settings)
    labels, z_matrix = driver.read_labels()
    masses = np.asarray(molecule.get_masses(), dtype=float)
    sqrt_m = np.sqrt(np.repeat(masses, 3))
    frames = []
    with h5py.File(os.fspath(database), 'r') as h5f:
        attrs = {}
        for label in labels:
            point = InterpolationDatapoint(z_matrix)
            point.update_settings(settings)
            name = point._full_point_label(label) + '_cartesian_gradient'
            attrs[label] = (dict(h5f[name].attrs) if name in h5f else {})
    for label in labels:
        point = InterpolationDatapoint(z_matrix)
        point.update_settings(settings)
        point.read_hdf5(os.fspath(database), label)
        weighted = attrs[label].get('mass_weighted')
        if weighted is None:
            weighted = bool(settings.get('use_mass_weight', False))
        gradient = np.asarray(point.gradient, dtype=float).reshape(-1)
        if bool(weighted):
            gradient = sqrt_m * gradient
        frames.append({
            'label': label,
            'coordinates': np.array(point.cartesian_coordinates, dtype=float),
            'energy': float(point.energy),
            'gradient': gradient.reshape(-1, 3),
            'exclude': [label] if leave_one_out else []})
    return frames


def _description_settings(item):
    """(label, kind, settings) of a description given to compare_descriptions."""

    if isinstance(item, dict):
        label = str(item.get('label') or item.get('settings', {}).get(
            'description_library') or 'custom')
        settings = dict(item.get('settings') or {})
        kind = 'library' if settings.get('description_library') else 'custom'
        return label, kind, settings
    text = os.fspath(item)
    if text == 'native':
        return 'native', 'native', {}
    if text == 'R':
        return 'R', 'R', dict(R_DESCRIPTION)
    assert_msg_critical(Path(text).is_file(),
                        f"compare_descriptions: {text!r} is not 'native', 'R' "
                        'or a library file')
    return text, 'library', {'description_library': text}


def _torsion_coverage_deg(driver, points, coordinates):
    """The coverage of a frame in degrees: the smallest, over the datapoints
    used, of the largest wrapped torsion difference (proper and improper
    rows) between the frame and the datapoint."""

    driver.define_impes_coordinate(coordinates)
    q = np.asarray(driver.impes_coordinate.internal_coordinates_values)
    parts = driver._get_internal_coordinate_partitions()
    start = parts['dihedral_start']
    best = math.inf
    for point in points:
        d = q[start:] - np.asarray(point.internal_coordinates_values)[start:]
        d = (d + np.pi) % (2.0 * np.pi) - np.pi
        largest = float(np.degrees(np.max(np.abs(d)))) if d.size else 0.0
        best = min(best, largest)
    return best


def compare_descriptions(database, frames, descriptions, molecule,
                         im_settings=None, project_rigid=True, ostream=None,
                         print_report=True):
    """
    Energy and force errors per description on frames with reference data,
    and the coverage of each frame (U-D). No QM: the frames carry their
    reference energies and gradients.

    :param database:
        The HDF5 database (its datapoints are read with the interpolation
        settings; every description re-describes them from their Cartesian
        data where it needs to).
    :param frames:
        A list of frames, each a dict with 'coordinates' ((N, 3) bohr),
        'energy' (hartree), 'gradient' ((N, 3) hartree/bohr, Cartesian, not
        mass-weighted), optional 'label' and 'exclude' (labels of datapoints
        held out of the interpolation for this frame). database_frames makes
        them from the database's own datapoints.
    :param descriptions:
        A list of 'native' (VeloxChem's own), 'R' (bond_rule, angle_rule,
        exo_sat_lever, rotor_form 'b1': the study's arm A1), a library file
        (default library settings), or dicts {'label', 'settings'} with
        interpolation settings (e.g. {'description_library': path,
        'description_g7': 'record'}).
    :param molecule:
        The molecule (labels, charge, masses; atom order of the database).
    :param im_settings:
        The interpolation settings of the database (default: the last entry of
        its construction history, else the driver defaults). Library keys
        and R's switches in it are ignored: the descriptions decide.
    :param project_rigid:
        Compare forces with the reference gradient without its rigid-body part
        (rigid_free_gradient; an interpolant has none). The raw errors are
        reported too.
    :param ostream:
        The output stream (default: standard output).
    :param print_report:
        Print the table.

    :return:
        A dict: 'descriptions' {label: {kind, key, energy and force RMSE,
        rows on R and on a parent group, per-frame errors}}, 'frames'
        (coverage per frame), 'library_record' of the database, 'settings',
        'text'.

    A library among the descriptions switches the wiring on for the run of
    this function (imlibrarywiring.msi_library_wiring: off again at its end
    if it was off before); 'native' and 'R' alone leave it as it is.
    """

    from .imlibrarywiring import msi_library_wiring

    descriptions = list(descriptions)
    needs_wiring = any(_description_settings(item)[2].get('description_library')
                       for item in descriptions)
    with (msi_library_wiring() if needs_wiring else contextlib.nullcontext()):
        return _compare_descriptions(database, frames, descriptions, molecule,
                                     im_settings, project_rigid, ostream,
                                     print_report)


def _compare_descriptions(database, frames, descriptions, molecule,
                          im_settings, project_rigid, ostream, print_report):
    """compare_descriptions with the wiring in the state it needs."""

    from .interpolationdatapoint import InterpolationDatapoint
    from .interpolationdriver import InterpolationDriver
    from .outputstream import OutputStream
    from .veloxchemlib import hartree_in_kcalpermol, bohr_in_angstrom

    if ostream is None:
        ostream = OutputStream()
    base, settings_source = _database_settings(database, im_settings)
    # S5d (N-1, the user's answer A1): the reading drivers and datapoints of
    # this read-only comparison carry their own override, so that a live
    # generator with a library on this database does not refuse them (the
    # record is reported, not enforced)
    internal = dict(base, description_library_override=True)
    record = read_library_record(database)
    labels = list(molecule.get_labels())
    masses = np.asarray(molecule.get_masses(), dtype=float)
    n_atoms = len(labels)
    probe = InterpolationDriver()
    probe.ostream.mute()
    probe.update_settings(internal)
    point_labels, z_matrix = probe.read_labels()
    inv_sqrt = 1.0 / np.sqrt(np.repeat(masses, 3))
    mass_weighted = bool(probe.use_mass_weight)
    stored = []
    for label in point_labels:
        point = InterpolationDatapoint(z_matrix)
        point.update_settings(internal)
        point.read_hdf5(os.fspath(database), label)
        point.inv_sqrt_masses = inv_sqrt if mass_weighted else None
        point.point_label = label
        stored.append(point)
    start = len(z_matrix['bonds']) + len(z_matrix['angles'])
    symmetry = [list(range(n_atoms)), [], [], list(range(n_atoms)), [], [], [],
                {}, [], [start, start + len(z_matrix['dihedrals'])]]
    frames = list(frames)
    for f in frames:
        unknown = [x for x in f.get('exclude', []) if x not in point_labels]
        assert_msg_critical(not unknown,
                            f'compare_descriptions: frame {f.get("label")} '
                            f'excludes unknown datapoints {unknown}')

    def fresh(points):
        out = []
        for p in points:
            q = copy.copy(p)
            q.described_key = None
            q.described_p0 = q.described_gradient = None
            q.described_hessian = q.described_sums = None
            out.append(q)
        return out

    to_kcal, to_angstrom = hartree_in_kcalpermol(), bohr_in_angstrom()
    references = []
    for f in frames:
        g_ref = np.asarray(f['gradient'], dtype=float).reshape(n_atoms, 3)
        g_free = rigid_free_gradient(g_ref, f['coordinates'],
                                     masses if mass_weighted else None)
        references.append((g_ref, g_free))
    result = {'database': os.fspath(database), 'n_frames': len(frames),
              'settings': {k: v for k, v in base.items()},
              'settings_source': settings_source, 'library_record': record,
              'project_rigid': bool(project_rigid),
              'frames': [], 'descriptions': {}}
    coverage_driver = InterpolationDriver(z_matrix)
    coverage_driver.ostream.mute()
    coverage_driver.update_settings(internal)
    for f, (g_ref, g_free) in zip(frames, references):
        used = [p for p in stored if p.point_label not in f.get('exclude', [])]
        result['frames'].append({
            'label': f.get('label'), 'exclude': list(f.get('exclude', [])),
            'n_datapoints_used': len(used),
            'torsion_coverage_deg': _torsion_coverage_deg(
                coverage_driver, used, np.asarray(f['coordinates'], dtype=float)),
            'rigid_part_relative': float(
                np.linalg.norm(g_ref - g_free) / max(np.linalg.norm(g_ref),
                                                     1e-300))})

    for item in descriptions:
        label, kind, extra = _description_settings(item)
        settings = dict(base, **extra)
        if 'permutation_symmetry' not in extra:
            add_methyl_copies(settings)
        # a comparison may use any library (or none) on any database: the
        # record is reported, not enforced (S5c: also for 'native' and 'R',
        # which the M-2 check would refuse on the database of a generator
        # with a library alive in this process)
        settings['description_library_override'] = True
        driver = InterpolationDriver(z_matrix)
        driver.ostream.mute()
        driver.update_settings(settings)
        driver.impes_coordinate.inv_sqrt_masses = (inv_sqrt if mass_weighted
                                                   else None)
        driver.symmetry_information = symmetry
        points = fresh(stored)
        driver.qm_data_points = points
        driver.labels = list(point_labels)
        driver.molecule = molecule
        desc = (driver._get_row_description() if driver.uses_row_description()
                else None)
        sources = ([] if desc is None or not hasattr(desc, 'sources') else
                   list(desc.sources))
        rows_r = [int(i) for i, s in enumerate(sources) if s == 'R']
        rows_parent = [int(i) for i, s in enumerate(sources) if s == 'parent']
        per_frame = []
        for f, (g_ref, g_free) in zip(frames, references):
            driver.qm_data_points = [p for p in points if p.point_label not in
                                     f.get('exclude', [])]
            assert_msg_critical(driver.qm_data_points,
                                'compare_descriptions: a frame excludes every '
                                'datapoint')
            from .molecule import Molecule
            frame_molecule = Molecule(labels, np.asarray(
                f['coordinates'], dtype=float).reshape(-1, 3), 'bohr')
            frame_molecule.set_charge(molecule.get_charge())
            frame_molecule.set_multiplicity(molecule.get_multiplicity())
            driver.compute(frame_molecule)
            energy = float(driver.impes_coordinate.energy)
            gradient = np.asarray(driver.impes_coordinate.gradient,
                                  dtype=float).reshape(n_atoms, 3)
            target = g_free if project_rigid else g_ref
            per_frame.append({
                'label': f.get('label'),
                'energy_error_hartree': energy - float(f['energy']),
                'force_rms_error_hartree_per_bohr': float(np.sqrt(np.mean(
                    (gradient - target)**2))),
                'force_rms_error_raw_hartree_per_bohr': float(np.sqrt(np.mean(
                    (gradient - g_ref)**2))),
                'force_max_abs_error_hartree_per_bohr': float(np.abs(
                    gradient - target).max())})
        e = np.array([x['energy_error_hartree'] for x in per_frame])
        fr = np.array([x['force_rms_error_hartree_per_bohr'] for x in per_frame])
        fraw = np.array([x['force_rms_error_raw_hartree_per_bohr']
                         for x in per_frame])
        entry = {
            'kind': kind, 'settings': extra,
            'key': None if desc is None else [str(k) for k in desc.key],
            'energy_rmse_hartree': float(np.sqrt(np.mean(e**2))) if len(e) else None,
            'energy_rmse_kcal_per_mol': (float(np.sqrt(np.mean(e**2))) * to_kcal
                                         if len(e) else None),
            'force_rmse_hartree_per_bohr': (float(np.sqrt(np.mean(fr**2)))
                                            if len(fr) else None),
            'force_rmse_kcal_per_mol_per_angstrom': (
                float(np.sqrt(np.mean(fr**2))) * to_kcal / to_angstrom
                if len(fr) else None),
            'force_rmse_raw_hartree_per_bohr': (float(np.sqrt(np.mean(fraw**2)))
                                                if len(fraw) else None),
            'rows_by_source': (None if desc is None or not sources else
                               {s: sources.count(s) for s in sorted(set(sources))}),
            'rows_on_R': rows_r, 'rows_on_parent': rows_parent,
            'classes_on_R': sorted({str(desc.cls[i]) for i in rows_r}) if rows_r else [],
            'classes_on_parent': (sorted({str(desc.cls[i]) for i in rows_parent})
                                  if rows_parent else []),
            'library': (None if desc is None or not hasattr(desc, 'driver_report')
                        else desc.driver_report),
            'frames': per_frame}
        result['descriptions'][label] = entry

    lines = [f"compare_descriptions: {result['database']}, {len(frames)} frames "
             f"(settings: {settings_source}; forces against the reference "
             f"{'without' if project_rigid else 'with'} its rigid-body part)"]
    lines.append(f"  {'description':40s} {'E RMSE kcal/mol':>16s} "
                 f"{'F RMSE kcal/mol/A':>18s} {'rows on R':>10s} "
                 f"{'on parent':>10s}")
    for label, entry in result['descriptions'].items():
        lines.append(
            f"  {label[-40:]:40s} {entry['energy_rmse_kcal_per_mol'] or 0.0:16.6f} "
            f"{entry['force_rmse_kcal_per_mol_per_angstrom'] or 0.0:18.6f} "
            f"{len(entry['rows_on_R']) if entry['kind'] == 'library' else '-':>10} "
            f"{len(entry['rows_on_parent']) if entry['kind'] == 'library' else '-':>10}")
    for f in result['frames']:
        lines.append(f"  frame {f['label']}: {f['n_datapoints_used']} datapoints, "
                     f"torsion coverage {f['torsion_coverage_deg']:.2f} deg")
    if record is not None:
        lines.append(f"  database library record: {record.get('library_id')} "
                     f"({str(record.get('content_sha256'))[:16]}...)")
    result['text'] = lines
    if print_report:
        for line in lines:
            ostream.print_info(line)
        ostream.flush()
    return result


# ------------------------------------------------------------------ the summary (S5d)

def _target_settings(target):
    """(kind, {library settings}, database) of a generator, driver, datapoint
    or settings dict (the settings normalised; defaults for the ones never
    set)."""

    from .imforcefieldgenerator import IMForceFieldGenerator
    from .interpolationdatapoint import InterpolationDatapoint
    from .interpolationdriver import InterpolationDriver

    probe = type('LibrarySettings', (), {})()
    if isinstance(target, dict):
        kind = 'settings dict'
        update_library_settings(probe, {k: v for k, v in target.items()
                                        if k in LIBRARY_KEYS})
        database = target.get('imforcefield_file')
    elif isinstance(target, (IMForceFieldGenerator, InterpolationDriver,
                             InterpolationDatapoint)):
        kind = type(target).__name__
        update_library_settings(probe, {
            k: getattr(target, k) for k in LIBRARY_KEYS if hasattr(target, k)})
        database = getattr(target, 'imforcefield_file', None)
        if isinstance(target, IMForceFieldGenerator):
            root = target.roots_to_follow[0]
            frozen = (getattr(target, 'states_interpolation_settings', {}) or
                      {}).get(root) or {}
            if getattr(target, '_system_is_set_up', False) and \
                    frozen.get('description_library') is not None:
                # after set_up_the_system: what its drivers get
                update_library_settings(probe, {
                    k: v for k, v in frozen.items() if k in LIBRARY_KEYS})
            database = frozen.get('imforcefield_file')
    else:
        assert_msg_critical(
            False, 'msi_library_summary: give an IMForceFieldGenerator, an '
            'InterpolationDriver, an InterpolationDatapoint or an '
            f'interpolation settings dict, not {type(target).__name__}')
    settings = library_settings_of(probe)
    if settings['description_library'] is not None:
        settings['description_library'] = str(settings['description_library'])
    for key in ('description_rotatable_bonds', 'description_rotor_overrides'):
        if settings[key] is not None:
            settings[key] = [list(x) for x in settings[key]]
    return kind, settings, database


def library_summary(target, molecule=None, print_report=True, ostream=None):
    """
    What an IMForceFieldGenerator, an InterpolationDriver, an
    InterpolationDatapoint or an interpolation settings dict will apply,
    before any QM (vlx.msi_library_summary; stage S5d): the library and its
    settings (G7, couplings and the kinds switched off, the fall-back chain,
    rotor overrides, typing geometry, override), the state of the wiring,
    the database and its library record, and with a molecule the describe()
    report on the rows the target uses: a generator after
    set_up_the_system its z-matrix and rotatable bonds, before it the rows
    assign_classes builds (set_up_the_system's with the drop rule off), a
    driver with a z-matrix that z-matrix, else the default rows. A driver
    whose compute ran is described as describe_msi_library does. Nothing is
    computed and nothing is changed.

    S5e: the describe report marks the coupling kinds the target does not
    apply (couplings, couplings_off; M-d2). Its assignment sha256 is printed
    (L-d1): it is the target's own for a generator after set_up_the_system
    (the construction's: its description key holds it) and for a driver whose
    compute ran; otherwise the summary is a preview ('preview' True), and the
    text names the metadata of the target's own assignment that will differ
    ('preview_differs_in').

    :param target:
        The generator, driver, datapoint or settings dict.
    :param molecule:
        Optional molecule (atom order of the target).
    :param print_report:
        Print the text.
    :param ostream:
        The output stream (default: standard output).

    :return:
        A dict: 'target', 'settings', 'library', 'wiring', 'database',
        'library_record', 'rows_from', 'describe' (or None), 'warnings',
        'text', and (S5e) 'assignment_sha256', 'preview' (None without a
        molecule), 'preview_differs_in'.
    """

    from .imforcefieldgenerator import IMForceFieldGenerator
    from .imlibrarywiring import wiring_status
    from .interpolationdriver import InterpolationDriver
    from .outputstream import OutputStream

    kind, settings, database = _target_settings(target)
    wiring = wiring_status(count_objects=True)
    out = {'target': kind, 'settings': settings, 'library': None,
           'wiring': wiring, 'database': None if database is None else
           os.fspath(database), 'library_record': None, 'rows_from': None,
           'describe': None, 'warnings': [], 'text': [],
           'assignment_sha256': None, 'preview': None,
           'preview_differs_in': None}
    if database is not None and Path(database).is_file():
        out['library_record'] = read_library_record(database)
    lines = [f'MSI class library summary of the {kind}']
    if settings['description_library'] is None:
        lines.append("no MSI class library set: VeloxChem's own description "
                     '(vlx.use_msi_library sets one)')
    else:
        probe = type('LibrarySettings', (), {})()
        update_library_settings(probe, settings)
        library = check_library_options(
            load_library(settings['description_library']), probe)
        out['library'] = {
            'library_id': library.library_id, 'status': library.status,
            'content_sha256': library.content_sha256,
            'file_sha256': library.file_sha256, 'path': str(library.path),
            'fallback_chain': list(library.chain),
            'fallback_chain_of_file': list(library.data['fallback_chain'])}
        lines.append(
            f"library {library.library_id} ({library.status}), content sha256 "
            f"{library.content_sha256[:16]}..., file {library.path}")
        lines.append(
            f"fall-back chain {' -> '.join(library.chain)}"
            + ('' if library.chain == library.data['fallback_chain'] else
               f" (run-time choice; the library's own: "
               f"{' -> '.join(library.data['fallback_chain'])})"))
        lines.append(f"G7 mode {settings['description_g7']}; "
                     + couplings_line(settings['description_couplings'],
                                      kinds_off(library, settings)))
        lines.append(
            f"rotor overrides {settings['description_rotor_overrides']}; "
            'rotatable bonds '
            + ('from the setting ' + str(settings['description_rotatable_bonds'])
               if settings['description_rotatable_bonds'] is not None else
               "the generator's after exclude_rot_bonds, the database record's"
               " or VeloxChem's MM rule")
            + '; typing geometry '
            + ('from the setting description_typing_xyz'
               if settings['description_typing_xyz'] is not None else
               "the generator's input molecule, the database record's or the "
               "molecule of the driver's first compute")
            + f"; override {settings['description_library_override']}")
        if settings['description_twist_energy']:
            lines.append(
                'twist energy: on, fitted to the datapoints of each driver; '
                + ("the library holds starting guesses"
                   if library.data.get('twist_energy') else
                   'the library holds no starting guess (block twist_energy)'))
        if METHYL_KIND in library.data['couplings']['kinds']:
            lines.append(
                'CH3 groups: '
                + ('shift of the library and symmetric copies on'
                   if settings['description_methyl_law'] else
                   'shift of the library and its automatic symmetric copies '
                   'off (description_methyl_law)')
                + _copies_text(target))
        if CONTACT_BLOCK in library.data:
            lines.append(
                'contact energy: '
                + ('on, taken off the datapoints when they are described and '
                   'added at the geometry'
                   if settings['description_contact_energy'] else
                   'off (description_contact_energy)'))
        if molecule is not None:
            report = None
            if (isinstance(target, InterpolationDriver) and
                    getattr(target, 'molecule', None) is not None):
                report = describe_driver(target, print_report=False)
                out['rows_from'] = "the driver's z-matrix (describe_msi_library)"
                out['preview'] = False
            else:
                out['preview'] = True
                out['preview_differs_in'] = PREVIEW_OTHER
                z_matrix, bonds = None, settings['description_rotatable_bonds']
                rows_from = ('the rows assign_classes builds (set_up_the_'
                             'system\'s with drop_improper_h_dihedrals off)')
                if isinstance(target, IMForceFieldGenerator):
                    root = target.roots_to_follow[0]
                    if getattr(target, '_system_is_set_up', False):
                        z_matrix = target.roots_z_matrix[root]
                        bonds = [list(b) for b in
                                 (target.all_rotatable_bonds or [])]
                        rows_from = ("the generator's z-matrix "
                                     '(roots_z_matrix) and its rotatable bonds '
                                     'after exclude_rot_bonds')
                        out['preview'] = False
                        out['preview_differs_in'] = None
                    else:
                        out['preview_differs_in'] = PREVIEW_GENERATOR
                        rows_from += (
                            '; set_up_the_system builds the generator\'s own '
                            '(drop rule '
                            f"{getattr(target, 'drop_improper_h_dihedrals', None)}"
                            ', exclude_rot_bonds given to it)')
                elif isinstance(target, InterpolationDriver):
                    given = target.impes_coordinate.z_matrix_dict
                    if given and given.get('bonds'):
                        z_matrix = given
                        rows_from = "the driver's z-matrix"
                from .molecule import Molecule
                typing = settings['description_typing_xyz']
                labels = list(molecule.get_labels())
                coordinates = (np.asarray(typing, dtype=float)
                               if typing is not None else
                               molecule.get_coordinates_in_bohr())
                reference = Molecule(labels, np.asarray(
                    coordinates, dtype=float).reshape(-1, 3), 'bohr')
                reference.set_charge(molecule.get_charge())
                reference.set_multiplicity(molecule.get_multiplicity())
                overrides = settings['description_rotor_overrides']
                overrides = (None if not overrides else
                             {(int(i), int(j)): int(m)
                              for i, j, m in overrides})
                assignment = library.assign(
                    reference, overrides, z_matrix, False,
                    None if bonds is None else [tuple(b) for b in bonds])
                # S5e (M-d2): the coupling entries marked as the target
                # applies them
                switched_off = kinds_off(library, settings)
                twist_warnings = []
                if settings['description_twist_energy']:
                    twist_warnings = ['twist energy: not applied, ' + x for x
                                      in twist_energy_problems(assignment)]
                    switched_off = effective_couplings_off(
                        library, assignment, switched_off)
                report = library.describe(
                    assignment, print_report=False,
                    g7=settings['description_g7'],
                    couplings=settings['description_couplings'],
                    couplings_off=switched_off,
                    contact_energy=settings['description_contact_energy'])
                report['warnings'] = (list(report.get('warnings', [])) +
                                      twist_warnings)
                report['text'].extend('warning: ' + x for x in twist_warnings)
                out['rows_from'] = rows_from
            out['describe'] = report
            out['warnings'] = list(report.get('warnings', []))
            out['assignment_sha256'] = report.get('assignment_sha256')
            lines.append(f"rows: {out['rows_from']}")
            # S5e (L-d1): the target's own assignment, or a preview
            if out['preview']:
                lines.append(
                    f"assignment sha256 {out['assignment_sha256']}: a preview, "
                    f"not the {kind}'s own assignment (its description key "
                    'will hold another sha256): ' + out['preview_differs_in'])
            else:
                lines.append(
                    f"assignment sha256 {out['assignment_sha256']}: the "
                    f"{kind}'s own"
                    + (' (the construction\'s: the description key of its '
                       'drivers and datapoints holds it)'
                       if isinstance(target, IMForceFieldGenerator) else ''))
            lines.extend(report['text'])
        else:
            lines.append('no molecule given: give one to see the rows, rotors, '
                         'couplings and warnings (describe)')
    if out['library_record'] is not None:
        rec = out['library_record']
        lines.append(f"database {database}: library record "
                     f"{rec.get('library_id')} "
                     f"({str(rec.get('content_sha256'))[:16]}...), G7 "
                     f"{rec.get('g7')}, couplings {rec.get('couplings')}")
    elif database is not None:
        lines.append(f'database {database}: '
                     + ('no library record' if Path(database).is_file() else
                        'not written yet'))
    lines.append(f"wiring {'on' if wiring['on'] else 'off'}; objects with a "
                 f"library alive: {wiring['objects_with_library']}")
    if settings['description_library'] is not None and not wiring['on']:
        line = ('warning: the wiring is off: VeloxChem ignores the library '
                'settings (vlx.use_msi_library switches it on)')
        out['warnings'].append(line)
        lines.append(line)
    out['text'] = lines
    if print_report:
        ostream = OutputStream() if ostream is None else ostream
        for line in lines:
            ostream.print_info(line)
        ostream.flush()
    return out


def sha256_of_file(path):
    """sha256 of a file (helper for records)."""

    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()
