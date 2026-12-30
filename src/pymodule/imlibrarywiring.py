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
The switch of the MSI class library wiring (stage S5b): the library reaches
InterpolationDriver, InterpolationDatapoint and IMForceFieldGenerator through
run-time wrappers of seven of their methods, installed only by an explicit
call. Importing veloxchem (or this module) changes nothing.

The entry points set a library AND switch the wiring on, in one step:

    vlx.use_msi_library(target, library, **options)
        target: an IMForceFieldGenerator (before or after set_up_the_system),
        an InterpolationDriver, an InterpolationDatapoint, or an
        interpolation settings dict (the dict of one root, e.g. the
        im_settings[0] given to OpenMMIMDynamics); returns the target
    MSIClassLibrary.attach(target, **options)
        the same with the library object (it must come from a file)
    vlx.msi_library_settings(library, **options)
        a new dict of the library settings, for driver.update_settings(...)
        or settings.update(...)
    vlx.compare_descriptions(...)
        switches the wiring on for its own run when a library is compared

    options: g7 ('scale' | 'record'), couplings (True), rotatable_bonds
    (0-based pairs; not for a generator, whose rotatable bonds are its MM
    rule after exclude_rot_bonds), rotor_overrides ([[i, j, m], ...]),
    override (False: a database built with another library is refused),
    typing_xyz (bohr, (N, 3)), fallback_chain (S5d; None: the library's),
    couplings_off (S5d; kinds switched off), twist_energy (False; the
    twist-energy correction), methyl_law (True; the shift and the symmetric
    copies of CH3 groups, for a library that holds methyl_shift),
    contact_energy (True; for a library that holds one); imlibraryworkflow
    gives their meaning.

Switching by hand: switch_on(), switch_off(), is_switched_on(),
wiring_status(), and the context manager msi_library_wiring() (switches on,
and back off at its end if it was off before).

The wrapped methods (each wrapper calls the original unchanged, with the
same arguments, when the object has no library set):

    InterpolationDriver.update_settings      original, then the library keys
                                             of the dict (description_*):
                                             set, checked (R's switches and
                                             eq bonds refused, the file must
                                             load); an unknown description_*
                                             key is refused
    InterpolationDriver.uses_row_description True with a library, else the
                                             original
    InterpolationDriver._get_row_description the LibraryRowDescription of the
                                             driver (imlibraryworkflow.
                                             driver_row_description) with a
                                             library, else the original
    InterpolationDatapoint.update_settings   original, then the library keys
    InterpolationDatapoint.write_hdf5        with a library: the database's
                                             record checked before the write
                                             (another library: refused before
                                             any dataset is written, unless
                                             override), the original write,
                                             then the record written (once) or
                                             extended (override)
    InterpolationDatapoint.read_hdf5         the database's record checked
                                             against the library (or a warning
                                             naming the library of a database
                                             read without one), then the
                                             original read
    IMForceFieldGenerator.set_up_the_system  with a library: the library
                                             checks before any QM, the
                                             original, then the library keys
                                             (with the generator's rotatable
                                             bonds after exclude_rot_bonds and
                                             its input geometry) added to its
                                             interpolation settings dicts, so
                                             every driver and datapoint of the
                                             construction gets them

switch_off() puts the original function objects back (identity). Both
switches refuse with a clear message instead of guessing:

    switch_on   a wrapped method is not the function of its own module (the
                study's class patch of msi_family/vlx_hooks.py, or another
                patch); or what the wrappers rely on has drifted in the
                user's files (check_drift: the methods and their leading
                parameters, the attributes the wrappers read, the lines of
                IMForceFieldGenerator that build and freeze its interpolation
                settings)
    switch_off  a wrapper is covered by a later patch (the study's plug-in
                installed after switch_on wins over the library, as a class
                patch does; removing it gives the library path back, and
                only then can the wiring be switched off)

With the wiring off, VeloxChem never reads a description_* key: a library
given in a settings dict is then ignored without a message (the residual
risk; an attribute set by hand on an IMForceFieldGenerator is reported by its
own check of unused settings). With the wiring on, a generator uses only a
library set through an entry point.

Stage S5c (the S5 Verifier's findings, records/S5/verifier_S5.md):

    H-1  InterpolationDriver.update_settings with a library set keeps it
         (VeloxChem's rule: a setting absent from the dict keeps its value):
         the library keys the dict does not hold are put back into
         driver.impes_dict, the dict handed to every datapoint it reads, and
         the database's record is checked against the library the driver
         uses before the original update (a refusal leaves the driver as it
         was).
    H-2  the library path the entry points and the wrappers set is a
         LibraryPath (a str; a plain string in JSON): unpickled in another
         process (a multiprocessing worker under spawn or forkserver) it
         switches the wiring on there, so a library set in a parent is used
         in its workers. Only an object made after an explicit call does
         this; importing veloxchem still changes nothing.
    H-3  switch_off() is refused while objects with a library are alive
         (they would silently fall back to VeloxChem's own description);
         switch_off(force=True) switches off with a RuntimeWarning and takes
         the library attributes out of each such generator's
         _known_attributes, so the generator's own check of unused settings
         reports them again.
    L-1  with the wiring on, a datapoint without a library is not written
         into a database with a library record unless
         description_library_override is set (the write is then counted in
         the record, writes_without_library); a mixed database (datapoints
         written before the record, without a library or with another
         library) is reported when read and in the driver's report.
    L-2  the once-per-process rule of the warnings is keyed by file and case,
         and a warning sent to a muted or absent output stream does not
         count as printed.
    M-2  the databases of every IMForceFieldGenerator set up with a library
         in this process are registered (while the generator is alive): an
         InterpolationDriver without a library whose settings name such a
         database is refused (a construction path that dropped the library
         keys), and so is a datapoint without a library written into it,
         unless description_library_override is set; a datapoint without a
         library that reads it gets a warning. The generator's own
         set_up_the_system is exempt (its z-matrix-only driver).

Stage S5d (the user's answers of 2026-11-26 17:55 UTC):

    A3    msi_library_wiring() leaves the wiring on, with a RuntimeWarning,
          when objects with a library are alive at the end of its block (no
          exception).
    L-n1  in a settings dict the library value is a plain str (h5py and JSON
          write it); its key is a LibraryKey, which switches the wiring on
          where the dict is unpickled (H-2); on objects the attribute is a
          LibraryPath (put_library_settings puts the key in).
    L-n2  the reason recorded when unpickling switches the wiring on says
          whether it happened in the process that made the setting or in
          another one (its pid).
    L-n4  set_up_the_system names a forced switch-off as the cause, not a
          library "set by hand".
    N-2   a refused switch-on at unpickling no longer raises there (a Pool
          worker died and Pool.map waited for ever): refusal shims make the
          first use of a library setting in that process raise the refusal,
          inside the task, so the parent gets it.
    new   the options fallback_chain (the lookup chain at run time, within
          the library's own) and couplings_off (coupling kinds switched
          off); msi_library_status() (wiring_status with the objects that
          have a library).

Stage S5e (the S5d Verifier's findings, records/S5/verifier_S5d.md):

    L-d2  an exception inside msi_library_wiring() ends the block as a
          normal end does (the user's answer A3): with objects with a library
          still alive the wiring stays on, with a RuntimeWarning that names
          them, and the exception propagates; it is never switched off with
          live objects. Without them it is switched off; if that is refused
          (a later patch), a RuntimeWarning says so and the block's exception
          propagates.
    L-d3  h5py writes only an exact str (its dtype guess uses type(value)),
          so a LibraryPath (the attribute description_library of a
          generator, driver or datapoint) is refused by h5py with "No
          conversion path for dtype"; write str(value). The project writes
          the library path only as a plain str: in settings dicts (L-n1), in
          the database record and in the construction history (JSON), and in
          every report a user exports (msi_library_summary,
          msi_library_driver_report, describe: 'path', settings).
"""

import collections
import contextlib
import gc
import importlib
import inspect
import os
import sys
import types
import warnings
import weakref
from pathlib import Path

from .errorhandler import assert_msg_critical

WRAPPER_FLAG = '_msi_library_wrapper'

# (module, class, method, the leading parameters the wrapper relies on)
TARGETS = (
    ('interpolationdriver', 'InterpolationDriver', 'update_settings',
     ('self', 'impes_dict')),
    ('interpolationdriver', 'InterpolationDriver', 'uses_row_description',
     ('self',)),
    ('interpolationdriver', 'InterpolationDriver', '_get_row_description',
     ('self',)),
    ('interpolationdatapoint', 'InterpolationDatapoint', 'update_settings',
     ('self', 'impes_dict')),
    ('interpolationdatapoint', 'InterpolationDatapoint', 'write_hdf5',
     ('self', 'fname', 'label')),
    ('interpolationdatapoint', 'InterpolationDatapoint', 'read_hdf5',
     ('self', 'fname', 'label')),
    ('imforcefieldgenerator', 'IMForceFieldGenerator', 'set_up_the_system',
     ('self', 'molecule', 'imforcefieldfiles', 'exclude_rot_bonds')),
)

# lines of the user's files that the wiring relies on (check_drift): the
# driver hands its settings dict to the datapoints it reads and resets its
# description at update_settings; the generator freezes its interpolation
# settings in set_up_the_system (the sampling dict is a copy of the main
# one), stores its rotatable bonds after exclude_rot_bonds and its molecule,
# calls set_up_the_system through self, and reports attributes it does not
# know (_known_attributes)
SOURCE_FACTS = (
    ('InterpolationDriver', 'update_settings', 'self.impes_dict = dict(impes_dict)'),
    ('InterpolationDriver', 'update_settings',
     'self.impes_coordinate.update_settings(impes_dict)'),
    ('InterpolationDriver', 'update_settings', 'self.row_description = None'),
    ('InterpolationDriver', 'read_qm_data_points',
     'data_point.update_settings(self.impes_dict)'),
    ('InterpolationDriver', 'read_qm_data_points',
     'data_point.read_hdf5(self.imforcefield_file, label)'),
    ('InterpolationDriver', '_compute_described_potential',
     'self._get_row_description()'),
    ('InterpolationDriver', 'compute_potential', 'self.uses_row_description()'),
    ('IMForceFieldGenerator', '__init__',
     'self.states_interpolation_settings = '),
    ('IMForceFieldGenerator', '__init__',
     'self.sampling_states_interpolation_settings = '),
    ('IMForceFieldGenerator', '__init__', 'self.all_rotatable_bonds = '),
    ('IMForceFieldGenerator', '__init__', 'self.roots_to_follow = '),
    ('IMForceFieldGenerator', '__init__',
     'self._known_attributes = set(vars(self))'),
    ('IMForceFieldGenerator', 'set_up_the_system', 'self.molecule = molecule'),
    ('IMForceFieldGenerator', 'set_up_the_system',
     'rotatable_bonds = filter_rotatable_bonds(rotatable_bonds, '
     'exclude_rot_bonds)'),
    ('IMForceFieldGenerator', 'set_up_the_system',
     'self.all_rotatable_bonds = rotatable_bonds_zero_based'),
    ('IMForceFieldGenerator', 'set_up_the_system',
     'self.states_interpolation_settings[self.roots_to_follow[0]] = {'),
    ('IMForceFieldGenerator', 'set_up_the_system',
     'self.sampling_states_interpolation_settings[self.roots_to_follow[0]] = '
     'self.states_interpolation_settings[self.roots_to_follow[0]].copy()'),
    ('IMForceFieldGenerator', 'set_up_the_system',
     'self._system_is_set_up = True'),
    ('IMForceFieldGenerator', 'compute', 'self._check_user_settings()'),
    ('IMForceFieldGenerator', 'compute', 'self.set_up_the_system(molecule)'),
    ('IMForceFieldGenerator', '_check_user_settings',
     "known = getattr(self, '_known_attributes', None)"),
)

# attributes of a new InterpolationDriver / InterpolationDatapoint that the
# wrappers and imlibraryworkflow read
DRIVER_ATTRIBUTES = ('impes_coordinate', 'impes_dict', 'row_description',
                     'imforcefield_file', 'ostream', 'bond_scale', 'bond_rule',
                     'angle_rule', 'exo_sat_lever', 'rotor_form',
                     'use_eq_bond_length', '_input_keywords')
DATAPOINT_ATTRIBUTES = ('use_inverse_bond_length', 'use_eq_bond_length',
                        'z_matrix_dict', 'ostream', '_input_keywords')
# the attributes an entry point sets on a generator (and registers as known)
GENERATOR_KEYS = ('description_library', 'description_g7',
                  'description_couplings', 'description_rotor_overrides',
                  'description_library_override',
                  'description_fallback_chain', 'description_couplings_off',
                  'description_twist_energy', 'description_methyl_law',
                  'description_contact_energy')

_STATE = {'on': False, 'originals': {}, 'wrappers': {}, 'n_switched_on': 0,
          'switched_on_by': [], 'refused': []}
_WITH_LIBRARY = weakref.WeakSet()
# S5d (L-n4): generators whose library left _known_attributes at a forced
# switch-off (switch_off(force=True))
_FORCED_OFF = weakref.WeakSet()
# S5c (M-2): the databases of the IMForceFieldGenerators set up with a
# library in this process, {resolved path: {'generator': weakref, ...}}, and
# the depth of set_up_the_system calls (its own drivers are exempt)
_GENERATOR_DATABASES = {}
_IN_SET_UP = [0]


# ------------------------------------------------------------------ the library value (S5c, H-2; S5d)

def _unpickled_reason(maker_pid):
    """S5d (L-n2): why unpickling a library setting switched the wiring on,
    as it happened: in the process that made the setting, or in another."""

    pid = os.getpid()
    if maker_pid is None:
        return (f'a library setting unpickled in process {pid} (the process '
                'that made it is not recorded)')
    if int(maker_pid) == pid:
        return (f'a library setting unpickled in the same process that made '
                f'it (process {pid}): a pickle round trip (pickle, a copy by '
                'pickling, an MPI broadcast) after the wiring was switched '
                'off')
    return (f'a library setting made by an entry point in process '
            f'{int(maker_pid)} and unpickled in another process, {pid} (a '
            'multiprocessing worker, or a later process that loads a pickle)')


def _switch_on_unpickled(maker_pid):
    """
    The wiring switched on where a library setting is unpickled (S5c, H-2).
    S5d (N-2): a refusal of switch_on is not raised here, where it would kill
    a multiprocessing.Pool worker while it unpickles a task (Pool.map would
    then wait for ever); refusal shims are installed instead
    (_install_refusal_shims), so that the first use of a library setting in
    this process raises the refusal inside the task, and the parent gets it.
    """

    from .errorhandler import VeloxChemError

    if _STATE['on']:
        return
    try:
        _switch_on(_unpickled_reason(maker_pid))
    except VeloxChemError as error:
        _install_refusal_shims(str(error))


def _library_path_unpickled(text, maker_pid=None):
    """
    Rebuilds a LibraryPath unpickled in this process. In a process where the
    wiring is off (a multiprocessing worker under spawn or forkserver) it
    switches the wiring on first (_switch_on_unpickled): the value was made
    by an explicit call (an entry point) in the process that pickled it.
    """

    _switch_on_unpickled(maker_pid)
    return LibraryPath(text)


def _library_key_unpickled(text, maker_pid=None):
    """Rebuilds a LibraryKey unpickled in this process (as
    _library_path_unpickled)."""

    _switch_on_unpickled(maker_pid)
    return LibraryKey(text)


class LibraryPath(str):
    """
    The path of a library file as the entry points and the wrappers set it on
    a generator, driver or datapoint (the attribute description_library). A
    str for comparisons, JSON and os.fspath; copies keep it. Pickled and
    unpickled in another process, it switches the wiring on there
    (_library_path_unpickled).

    S5e (L-d3): h5py does not write a str subclass (TypeError "No
    conversion path for dtype: dtype('<U...')"; numpy ignores __array__ on
    str subclasses, so this cannot be changed here): write str(value), which
    is a plain str. The project never hands a LibraryPath to h5py: settings
    dicts hold a plain str (LibraryKey), and the database record, the
    construction history and the reports (msi_library_summary, msi_library_
    driver_report, describe) hold plain strings.
    """

    __slots__ = ()

    def __reduce_ex__(self, protocol):
        return (_library_path_unpickled, (str(self), os.getpid()))

    def __reduce__(self):
        return self.__reduce_ex__(2)

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


class LibraryKey(str):
    """
    S5d (L-n1): the key 'description_library' of a settings dict made or
    updated by an entry point or a wrapper. Its value is a plain str, which
    JSON and h5py write as they are; the key carries what the value carried
    in S5c (H-2): unpickled in another process, it switches the wiring on
    there (_library_key_unpickled). A str in every respect (dict lookups,
    JSON, h5py attribute names); copies keep it. dict.update keeps the key
    object a dict already holds: use_msi_library(settings_dict, ...) puts the
    LibraryKey in (a plain key from a construction history is replaced).
    """

    __slots__ = ()

    def __reduce_ex__(self, protocol):
        return (_library_key_unpickled, (str(self), os.getpid()))

    def __reduce__(self):
        return self.__reduce_ex__(2)

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


def as_library_path(value):
    """value (a path or None) as a LibraryPath (None stays None)."""

    if value is None or isinstance(value, LibraryPath):
        return value
    return LibraryPath(os.fspath(value))


def put_library_settings(target, settings):
    """
    S5d (L-n1): the library settings put into a settings dict (in place):
    'description_library' under a LibraryKey with a plain str value (an old
    plain key is replaced), the other keys as given.

    :return:
        The dict.
    """

    for key, value in settings.items():
        if key == 'description_library':
            target.pop(key, None)
            target[LibraryKey(key)] = (None if value is None else
                                       str(os.fspath(value)))
        else:
            target[key] = value
    return target


# ------------------------------------------------------------------ refusal shims (S5d, N-2)

SHIM_FLAG = '_msi_library_refusal_shim'
SHIM_TARGETS = (('InterpolationDriver', 'update_settings'),
                ('InterpolationDatapoint', 'update_settings'))


def _unshim(func):
    """The function under a refusal shim (or func)."""

    while getattr(func, SHIM_FLAG, False):
        func = func.__wrapped__
    return func


def _make_shim(current, cls_name, name):
    def shim(self, *args, **kwargs):
        settings = args[0] if args else kwargs.get('impes_dict')
        if (isinstance(settings, dict) and
                settings.get('description_library') is not None):
            assert_msg_critical(
                False,
                f'{cls_name}.{name}: this process got an MSI class library '
                'setting by unpickling (a worker of a parent that used an '
                'entry point), but the library wiring could not be switched on '
                'here: ' + ' | '.join(_STATE['refused']) + ' Refused, so that '
                "VeloxChem's own description is not used in silence.")
        return current(self, *args, **kwargs)

    shim.__name__ = name
    shim.__doc__ = getattr(current, '__doc__', None)
    shim.__wrapped__ = current
    setattr(shim, SHIM_FLAG, True)
    return shim


def _install_refusal_shims(reason):
    """
    S5d (N-2): after a refused switch-on at unpickling, InterpolationDriver.
    update_settings and InterpolationDatapoint.update_settings refuse a
    settings dict with a library (the recorded reason); everything else is
    unchanged. A later successful switch_on removes the shims.
    """

    _STATE['refused'].append(str(reason))
    classes = _classes()
    for cls_name, name in SHIM_TARGETS:
        cls = classes[cls_name]
        current = cls.__dict__.get(name)
        if current is None or getattr(current, SHIM_FLAG, False):
            continue
        setattr(cls, name, _make_shim(current, cls_name, name))


def _remove_refusal_shims(classes):
    for cls_name, name in SHIM_TARGETS:
        cls = classes[cls_name]
        current = cls.__dict__.get(name)
        if getattr(current, SHIM_FLAG, False):
            setattr(cls, name, _unshim(current))


# ------------------------------------------------------------------ generator databases (S5c, M-2)

def _resolved(path):
    try:
        return str(Path(os.fspath(path)).resolve())
    except (TypeError, ValueError, OSError):
        return None


def _register_generator(generator):
    """Registers the databases of a generator with a library that is set up
    (its interpolation settings dict and the sampling dict)."""

    from . import imlibraryworkflow as wf

    if not _has_library(generator):
        return
    library = wf.load_library(generator.description_library)
    root = generator.roots_to_follow[0]
    for name in ('states_interpolation_settings',
                 'sampling_states_interpolation_settings'):
        settings = getattr(generator, name, {}).get(root) or {}
        resolved = _resolved(settings.get('imforcefield_file'))
        if resolved is not None:
            _GENERATOR_DATABASES[resolved] = {
                'generator': weakref.ref(generator),
                'library_id': library.library_id,
                'content_sha256': library.content_sha256}


def generator_database(path):
    """The registration of a database by a live generator that still has a
    library (dict), or None. Never while a set_up_the_system runs."""

    if not _GENERATOR_DATABASES or path is None or _IN_SET_UP[0]:
        return None
    resolved = _resolved(path)
    entry = _GENERATOR_DATABASES.get(resolved)
    if entry is None:
        return None
    generator = entry['generator']()
    if generator is None or not _has_library(generator):
        _GENERATOR_DATABASES.pop(resolved, None)
        return None
    return entry


def _refuse_without_library(owner, database, override):
    """M-2: an object without a library on the database of a generator that
    uses one (in this process) is refused unless override."""

    entry = generator_database(database)
    if entry is None or override:
        return
    assert_msg_critical(
        False,
        f'{owner}: {database} is the database of an IMForceFieldGenerator '
        f"that uses the MSI class library {entry['library_id']} (set up in "
        f'this process), but this {owner} has no library: a code path lost '
        'the description_* keys of the generator\'s settings. Refused, so '
        "that VeloxChem's own description is not used in silence. Give it the "
        "generator's settings dict, or set description_library_override = "
        'True to use it without a library.')


# ------------------------------------------------------------------ classes

def _module(name):
    return importlib.import_module(f'.{name}', __package__)


def _classes():
    """{class name: class} of the wrapped classes."""

    return {cls_name: getattr(_module(module), cls_name)
            for module, cls_name, _, _ in TARGETS}


def _is_wrapper(func):
    return bool(getattr(func, WRAPPER_FLAG, False))


def _is_module_function(cls, name, func):
    """True if func is the function defined for cls.name in cls's module."""

    if not isinstance(func, types.FunctionType) or _is_wrapper(func):
        return False
    module = sys.modules.get(cls.__module__)
    if module is None or getattr(module, '__file__', None) is None:
        return False
    return (func.__module__ == cls.__module__ and
            func.__qualname__ == f'{cls.__qualname__}.{name}' and
            Path(func.__code__.co_filename).resolve() == Path(
                module.__file__).resolve())


def _describe(func):
    return (f'{getattr(func, "__module__", "?")}.'
            f'{getattr(func, "__qualname__", repr(func))}')


def _study_patch_installed():
    hooks = sys.modules.get('msi_family.vlx_hooks')
    state = getattr(hooks, 'STATE', None) if hooks is not None else None
    return state is not None and getattr(state, 'class_patch', None) is not None


def _foreign_patches(classes):
    """[(class.method, what is installed)] of wrapped methods that are not the
    functions of their own modules (the wiring off)."""

    out = []
    for _, cls_name, name, _ in TARGETS:
        cls = classes[cls_name]
        func = _unshim(cls.__dict__.get(name))
        if not _is_module_function(cls, name, func):
            out.append((f'{cls_name}.{name}', _describe(func)))
    return out


# ------------------------------------------------------------------ drift

def check_drift(classes=None):
    """
    What the wiring relies on in the user's files, checked: every wrapped
    method exists with its leading parameters, the attributes the wrappers
    read exist on a new driver and datapoint, no description_* key is one of
    VeloxChem's own settings, and the source lines of SOURCE_FACTS are in the
    methods they name.

    :param classes:
        {class name: class} (default: the classes of VeloxChem).

    :return:
        The list of problems (empty: nothing has drifted).
    """

    from .imlibraryworkflow import LIBRARY_KEYS

    classes = _classes() if classes is None else classes
    problems = []
    for _, cls_name, name, params in TARGETS:
        cls = classes.get(cls_name)
        func = None if cls is None else _unshim(cls.__dict__.get(name))
        if _is_wrapper(func):
            func = func.__wrapped__
        if not isinstance(func, types.FunctionType):
            problems.append(f'{cls_name}.{name} is missing or not a plain '
                            f'method ({func!r})')
            continue
        have = tuple(inspect.signature(func).parameters)
        if have[:len(params)] != params:
            problems.append(f'{cls_name}.{name}{inspect.signature(func)}: the '
                            f'wiring needs the leading parameters {params}')
    for cls_name, name, text in SOURCE_FACTS:
        cls = classes.get(cls_name)
        func = None if cls is None else _unshim(cls.__dict__.get(name))
        if _is_wrapper(func):
            func = func.__wrapped__
        try:
            source = inspect.getsource(func)
        except (TypeError, OSError):
            problems.append(f'{cls_name}.{name}: no source to check')
            continue
        if text not in source:
            problems.append(f'{cls_name}.{name} no longer contains {text!r}')
    probes = []
    for cls_name, attributes in (('InterpolationDriver', DRIVER_ATTRIBUTES),
                                 ('InterpolationDatapoint',
                                  DATAPOINT_ATTRIBUTES)):
        cls = classes.get(cls_name)
        try:
            probe = cls()
        except Exception as error:      # noqa: BLE001 (reported, not raised)
            problems.append(f'{cls_name}(): a new instance can not be made '
                            f'({type(error).__name__}: {error})')
            continue
        probes.append((cls_name, probe))
        for attribute in attributes:
            if not hasattr(probe, attribute):
                problems.append(f'{cls_name} has no attribute {attribute!r}')
    for cls_name, probe in probes:
        native = (getattr(probe, '_input_keywords', None) or {}).get(
            'im_settings', {})
        clash = sorted(k for k in native if str(k).startswith('description_')
                       or k in LIBRARY_KEYS)
        if clash:
            problems.append(f'{cls_name} has settings of its own named '
                            f'{clash}: they clash with the library keys')
    return problems


# ------------------------------------------------------------------ wrappers

def _argument(signature, name, self, args, kwargs):
    """The bound value of a parameter, or None if the call does not bind (the
    original then raises its own error)."""

    try:
        bound = signature.bind(self, *args, **kwargs)
    except TypeError:
        return None
    bound.apply_defaults()
    return bound.arguments.get(name)


def _refuse_unknown_keys(settings, owner, native):
    from .imlibraryworkflow import LIBRARY_KEYS

    unknown = sorted(str(k) for k in settings
                     if str(k).startswith('description_') and
                     k not in LIBRARY_KEYS and k not in native)
    assert_msg_critical(
        not unknown,
        f'{owner}: unknown MSI class library setting(s) {unknown}; the '
        f'settings are {list(LIBRARY_KEYS)}')


def _has_library(obj):
    return getattr(obj, 'description_library', None) is not None


def _make_wrapper(cls_name, name, original):
    from . import imlibraryworkflow as wf

    signature = inspect.signature(original)
    key = (cls_name, name)

    if key == ('InterpolationDriver', 'update_settings'):

        def wrapper(self, *args, **kwargs):
            settings = _argument(signature, 'impes_dict', self, args,
                                 kwargs) or {}
            database = (settings['imforcefield_file'] if 'imforcefield_file'
                        in settings else getattr(self, 'imforcefield_file',
                                                 None))
            given = any(str(k).startswith('description_') for k in settings)
            if not given and not _has_library(self):
                # M-2: no library on the database of a generator that uses one
                _refuse_without_library(
                    'InterpolationDriver', database,
                    bool(getattr(self, 'description_library_override', False)))
                return original(self, *args, **kwargs)
            native = (getattr(self, '_input_keywords', None) or {}).get(
                'im_settings', {})
            _refuse_unknown_keys(settings, 'InterpolationDriver', native)
            # the library settings after this update (the dict's keys over
            # the driver's own; VeloxChem's rule: an absent key keeps its
            # value), checked before the original changes anything
            after = _record_probe(dict(
                wf.library_settings_of(self),
                **{k: settings[k] for k in wf.LIBRARY_KEYS if k in settings}),
                getattr(self, 'ostream', None))
            if after.description_library is None:
                _refuse_without_library('InterpolationDriver', database,
                                        after.description_library_override)
            elif (isinstance(database, (str, os.PathLike)) and
                  Path(database).is_file()):
                # H-1: the record against the library the driver uses
                wf.check_library_record_file(
                    os.fspath(database), after,
                    'InterpolationDriver.update_settings')
            before = wf.wants_methyl_copies(self)
            result = original(self, *args, **kwargs)
            wf.update_library_settings(self, settings)
            wf.check_driver_settings(self)
            wf.driver_copies(self, settings, before)
            if _has_library(self):
                # H-1: the dict the driver hands to every datapoint it reads
                # (read_qm_data_points) keeps the library keys the update did
                # not give
                kept = {k: v for k, v in wf.library_settings_of(self).items()
                        if k not in settings}
                if isinstance(self.impes_dict, dict):
                    # S5d (L-n1): the library key as a LibraryKey (H-2), its
                    # value a plain str
                    if 'description_library' not in kept:
                        kept['description_library'] = self.impes_dict.get(
                            'description_library')
                    put_library_settings(self.impes_dict, kept)
                _WITH_LIBRARY.add(self)
            return result

    elif key == ('InterpolationDriver', 'uses_row_description'):

        def wrapper(self, *args, **kwargs):
            if _has_library(self):
                return True
            return original(self, *args, **kwargs)

    elif key == ('InterpolationDriver', '_get_row_description'):

        def wrapper(self, *args, **kwargs):
            if _has_library(self):
                return wf.driver_row_description(self)
            return original(self, *args, **kwargs)

    elif key == ('InterpolationDatapoint', 'update_settings'):

        def wrapper(self, *args, **kwargs):
            result = original(self, *args, **kwargs)
            settings = _argument(signature, 'impes_dict', self, args,
                                 kwargs) or {}
            if any(str(k).startswith('description_') for k in settings):
                native = (getattr(self, '_input_keywords', None) or {}).get(
                    'im_settings', {})
                _refuse_unknown_keys(settings, 'InterpolationDatapoint',
                                     native)
                wf.update_library_settings(self, settings)
                if _has_library(self):
                    _WITH_LIBRARY.add(self)
            return result

    elif key == ('InterpolationDatapoint', 'write_hdf5'):

        def wrapper(self, *args, **kwargs):
            fname = _argument(signature, 'fname', self, args, kwargs)
            if not isinstance(fname, (str, os.PathLike)):
                return original(self, *args, **kwargs)
            fname = os.fspath(fname)
            if not _has_library(self):
                # L-1 (a database with a record) and M-2 (the database of a
                # generator with a library): refused unless override
                override = bool(getattr(self, 'description_library_override',
                                        False))
                _refuse_without_library('InterpolationDatapoint', fname,
                                        override)
                prepared = wf.prepare_write_without_library(fname, self)
                result = original(self, *args, **kwargs)
                if prepared is not None:
                    wf.commit_write_without_library(fname, self, prepared)
                return result
            prepared = wf.prepare_library_record(fname, self)
            result = original(self, *args, **kwargs)
            wf.commit_library_record(fname, self, prepared)
            return result

    elif key == ('InterpolationDatapoint', 'read_hdf5'):

        def wrapper(self, *args, **kwargs):
            fname = _argument(signature, 'fname', self, args, kwargs)
            if (isinstance(fname, (str, os.PathLike)) and
                    Path(fname).is_file()):
                wf.check_library_record_file(os.fspath(fname), self)
                if not _has_library(self):
                    # M-2: read without a library while a generator in this
                    # process builds the database with one
                    entry = generator_database(fname)
                    if entry is not None and not bool(getattr(
                            self, 'description_library_override', False)):
                        wf.warn_generator_database(os.fspath(fname), self,
                                                   entry)
            return original(self, *args, **kwargs)

    elif key == ('IMForceFieldGenerator', 'set_up_the_system'):

        def wrapper(self, *args, **kwargs):
            if not _has_library(self):
                # M-2: set_up_the_system's own (z-matrix only) driver is exempt
                _IN_SET_UP[0] += 1
                try:
                    return original(self, *args, **kwargs)
                finally:
                    _IN_SET_UP[0] -= 1
            known = getattr(self, '_known_attributes', None)
            # S5d (L-n4): a library set through an entry point whose
            # settings left _known_attributes at a forced switch-off
            assert_msg_critical(
                not (self in _FORCED_OFF and not (
                    isinstance(known, set) and
                    'description_library' in known)),
                'IMForceFieldGenerator: its library '
                f'({self.description_library}) was set through an entry '
                'point, but the wiring was switched off with '
                'switch_off(force=True) since then, and its library settings '
                'left _known_attributes; set the library again with '
                'vlx.use_msi_library(generator, library) or '
                'MSIClassLibrary.attach(generator).')
            assert_msg_critical(
                isinstance(known, set) and 'description_library' in known,
                'IMForceFieldGenerator: description_library was set by hand; '
                'set the library with vlx.use_msi_library(generator, library) '
                'or MSIClassLibrary.attach(generator).')
            wf.check_generator_settings(self)
            _IN_SET_UP[0] += 1
            try:
                result = original(self, *args, **kwargs)
            finally:
                _IN_SET_UP[0] -= 1
            wf.apply_generator_settings(self)
            _register_generator(self)
            return result

    else:
        raise KeyError(key)

    wrapper.__name__ = original.__name__
    wrapper.__doc__ = original.__doc__
    wrapper.__wrapped__ = original
    setattr(wrapper, WRAPPER_FLAG, True)
    return wrapper


# ------------------------------------------------------------------ the switch

def is_switched_on():
    """True while the wrappers are installed."""

    return bool(_STATE['on'])


def wiring_status(count_objects=False):
    """
    The state of the wiring: on, the wrapped methods and what each class
    attribute is now (wrapper, original, a refusal shim (S5d, N-2), or
    another function), how often and why it was switched on, the refused
    switch-ons at unpickling (S5d), and with count_objects the objects that
    have a library set (after a garbage collection; vlx.msi_library_status).
    """

    classes = _classes()
    methods = {}
    for _, cls_name, name, _ in TARGETS:
        cls = classes[cls_name]
        func = cls.__dict__.get(name)
        prefix = ''
        if getattr(func, SHIM_FLAG, False):
            prefix, func = 'refusal shim over ', _unshim(func)
        if _STATE['on'] and func is _STATE['wrappers'].get((cls_name, name)):
            state = 'wrapper'
        elif _is_module_function(cls, name, func):
            state = 'original'
        else:
            state = f'other: {_describe(func)}'
        methods[f'{cls_name}.{name}'] = prefix + state
    out = {'on': is_switched_on(), 'methods': methods,
           'n_switched_on': _STATE['n_switched_on'],
           'switched_on_by': list(_STATE['switched_on_by']),
           'refused_switch_on': list(_STATE['refused']),
           'study_patch_installed': _study_patch_installed()}
    if count_objects:
        alive = _alive_with_library()
        out['objects_with_library'] = len(alive)
        out['objects_with_library_by_class'] = dict(sorted(
            collections.Counter(type(obj).__name__ for obj in alive).items()))
    return out


def msi_library_status():
    """
    The state of the MSI class library wiring for a user (vlx.
    msi_library_status): wiring_status(count_objects=True).
    """

    return wiring_status(count_objects=True)


def switch_on():
    """
    Installs the wrappers (nothing happens if they are installed). Refused,
    with nothing changed, if a wrapped method is not the function of its own
    module (the study's class patch or another patch) or if what the wrappers
    rely on has drifted (check_drift).

    :return:
        wiring_status().
    """

    return _switch_on('an explicit call in this process (switch_on or an '
                      'entry point)')


def _switch_on(by):
    """switch_on, recording why (wiring_status()['switched_on_by'])."""

    if _STATE['on']:
        return wiring_status()
    classes = _classes()
    foreign = _foreign_patches(classes)
    if foreign:
        study = _study_patch_installed() or any(
            'msi_family' in what for _, what in foreign)
        assert_msg_critical(
            False,
            'MSI class library: the wiring can not be switched on, '
            + ("the study's class patch (msi_family/vlx_hooks.py, "
               'install_class_patch) is installed: ' if study else
               'methods it wraps are patched already: ')
            + '; '.join(f'{m} is {w}' for m, w in foreign)
            + '. Remove that patch first (a library and the study\'s '
            'description can not both describe the rows).')
    problems = check_drift(classes)
    assert_msg_critical(
        not problems,
        'MSI class library: the wiring can not be switched on, the VeloxChem '
        'code it wraps has changed: ' + '; '.join(problems)
        + '. The wiring (imlibrarywiring.py) must be updated to the new code.')
    # S5d (N-2): refusal shims of an earlier refused switch-on go
    _remove_refusal_shims(classes)
    originals, wrappers = {}, {}
    for _, cls_name, name, _ in TARGETS:
        original = classes[cls_name].__dict__[name]
        originals[(cls_name, name)] = original
        wrappers[(cls_name, name)] = _make_wrapper(cls_name, name, original)
    for (cls_name, name), wrapper in wrappers.items():
        setattr(classes[cls_name], name, wrapper)
    _STATE.update(on=True, originals=originals, wrappers=wrappers,
                  n_switched_on=_STATE['n_switched_on'] + 1)
    _STATE['switched_on_by'].append(str(by))
    return wiring_status()


def _alive_with_library():
    """The objects that still have a library set (after a garbage
    collection, so that objects nobody holds are not counted)."""

    if not len(_WITH_LIBRARY):
        return []
    gc.collect()
    return [obj for obj in list(_WITH_LIBRARY) if _has_library(obj)]


def _generator_names():
    return GENERATOR_KEYS + ('description_typing_xyz',)


def switch_off(force=False):
    """
    Puts the original function objects back (nothing happens if the wiring
    is off). Refused, with nothing changed, if a later patch covers a wrapper
    (remove it first), and (S5c, H-3) while objects with a library set are
    alive: with the wiring off VeloxChem would ignore their library and use
    its own description in silence. Delete them (or set their library to
    None) first, or pass force=True: the wiring is then switched off with a
    RuntimeWarning that names them, and each such IMForceFieldGenerator's
    library attributes leave its _known_attributes, so that its own check of
    unused settings reports them again.

    :param force:
        Switch off although objects with a library are alive.

    :return:
        wiring_status().
    """

    if not _STATE['on']:
        return wiring_status()
    classes = _classes()
    covered = [(f'{cls_name}.{name}', _describe(classes[cls_name].__dict__.get(
        name))) for (cls_name, name), wrapper in _STATE['wrappers'].items()
        if classes[cls_name].__dict__.get(name) is not wrapper]
    assert_msg_critical(
        not covered,
        'MSI class library: the wiring can not be switched off, a later patch '
        'covers it: ' + '; '.join(f'{m} is {w}' for m, w in covered)
        + '. Remove that patch first (the study\'s plug-in: restore the '
        'methods it saved).')
    alive = _alive_with_library()
    names = sorted({type(obj).__name__ for obj in alive})
    assert_msg_critical(
        not alive or force,
        f'MSI class library: the wiring can not be switched off, {len(alive)} '
        f'object(s) ({", ".join(names)}) have a library set: with the wiring '
        "off VeloxChem would ignore it and use its own description in silence. "
        'Delete them (or set their library to None) first, or call '
        'switch_off(force=True).')
    for (cls_name, name), original in _STATE['originals'].items():
        setattr(classes[cls_name], name, original)
    _STATE.update(on=False, originals={}, wrappers={})
    if alive:
        generator_cls = classes['IMForceFieldGenerator']
        for obj in alive:
            known = getattr(obj, '_known_attributes', None)
            if isinstance(obj, generator_cls) and isinstance(known, set):
                known.difference_update(_generator_names())
                # S5d (L-n4): its set_up_the_system names this cause
                _FORCED_OFF.add(obj)
        warnings.warn(
            f'MSI class library wiring switched off while {len(alive)} '
            f'object(s) ({", ".join(names)}) have a library set: VeloxChem '
            'now ignores it and uses its own description (an '
            "IMForceFieldGenerator's own check of unused settings reports it "
            'again).', RuntimeWarning, stacklevel=2)
    return wiring_status()


@contextlib.contextmanager
def msi_library_wiring():
    """
    The wiring switched on inside the block; at its end it is switched off
    again if it was off before (else it stays on). S5d (the user's answer A3,
    L-n3): while objects with a library set are still alive at the end of
    the block, the wiring stays on, with a RuntimeWarning that names them
    (switch_off() when they are gone, or switch_off(force=True)); no
    exception. S5e (L-d2): the same if the block raises: with objects with
    a library alive the wiring stays on, with the RuntimeWarning, and the
    block's exception propagates (never switched off with live objects);
    without them it is switched off (a refused switch-off then gives a
    RuntimeWarning, and the block's exception propagates).
    """

    from .errorhandler import VeloxChemError

    was_on = is_switched_on()
    switch_on()
    try:
        yield wiring_status()
    except BaseException as error:
        if not was_on:
            try:
                _end_of_block(f' (the block raised {type(error).__name__})')
            except VeloxChemError as refused:
                warnings.warn(
                    'msi_library_wiring: the block raised '
                    f'{type(error).__name__}, and the wiring could not be '
                    f'switched off: {refused}', RuntimeWarning, stacklevel=3)
        raise
    if not was_on:
        _end_of_block('')


def _end_of_block(why):
    """The end of an msi_library_wiring() block that switched the wiring on:
    off, unless objects with a library set are alive (then on, with a
    RuntimeWarning that names them; S5d A3, S5e L-d2). Nothing to do if the
    block switched it off itself."""

    if not is_switched_on():
        return
    alive = _alive_with_library()
    if alive:
        names = sorted({type(obj).__name__ for obj in alive})
        warnings.warn(
            f'msi_library_wiring: {len(alive)} object(s) '
            f'({", ".join(names)}) with a library set are still alive at '
            f'the end of the block{why}: the MSI class library wiring stays '
            'on, so that they keep their library (vlx.msi_library_status() '
            'shows it; imlibrarywiring.switch_off() when they are gone, or '
            'switch_off(force=True)).', RuntimeWarning, stacklevel=4)
        return
    switch_off()


# ------------------------------------------------------------------ entry points

def _library_path(library):
    """The resolved path of a library file or MSIClassLibrary (which must come
    from that file, unchanged)."""

    from .imclasslibrary import MSIClassLibrary
    from . import imlibraryworkflow as wf

    if isinstance(library, MSIClassLibrary):
        assert_msg_critical(
            library.path is not None,
            'MSI class library: a library given as a dict can not be used in '
            "VeloxChem's workflow; load it from its file")
        path = str(Path(library.path).resolve())
        loaded = wf.load_library(path)
        assert_msg_critical(
            loaded.content_sha256 == library.content_sha256,
            f'MSI class library: {path} has changed since the library object '
            'was loaded; load it again')
        return path
    assert_msg_critical(isinstance(library, (str, os.PathLike)),
                        'MSI class library: give a library file or an '
                        f'MSIClassLibrary, not {type(library).__name__}')
    return str(Path(os.fspath(library)).resolve())


def _settings(library, g7='scale', couplings=True, rotatable_bonds=None,
              rotor_overrides=None, override=False, typing_xyz=None,
              fallback_chain=None, couplings_off=None, twist_energy=False,
              methyl_law=True, contact_energy=True):
    """The normalised library settings (JSON-friendly; the key
    'description_library' a LibraryKey with a plain str value, S5d), checked:
    the file loads, the options are valid (also against the library: S5d's
    fallback_chain and couplings_off)."""

    from . import imlibraryworkflow as wf

    path = _library_path(library)
    probe = type('LibrarySettings', (), {})()
    wf.update_library_settings(probe, {
        'description_library': path, 'description_g7': g7,
        'description_couplings': couplings,
        'description_rotatable_bonds': rotatable_bonds,
        'description_rotor_overrides': rotor_overrides,
        'description_library_override': override,
        'description_typing_xyz': typing_xyz,
        'description_fallback_chain': fallback_chain,
        'description_couplings_off': couplings_off,
        'description_twist_energy': twist_energy,
        'description_methyl_law': methyl_law,
        'description_contact_energy': contact_energy})
    wf.check_library_options(wf.load_library(path), probe)
    out = wf.library_settings_of(probe)
    if out['description_rotatable_bonds'] is not None:
        out['description_rotatable_bonds'] = [
            list(b) for b in out['description_rotatable_bonds']]
    if out['description_rotor_overrides'] is not None:
        out['description_rotor_overrides'] = [
            list(x) for x in out['description_rotor_overrides']]
    # H-2 and S5d (L-n1): a plain str value under a LibraryKey, which
    # switches the wiring on where the dict is unpickled
    return put_library_settings({}, out)


def msi_library_settings(library, g7='scale', couplings=True,
                         rotatable_bonds=None, rotor_overrides=None,
                         override=False, typing_xyz=None,
                         fallback_chain=None, couplings_off=None,
                         twist_energy=False, methyl_law=True,
                         contact_energy=True):
    """
    The settings of a library (a new dict of the description_* keys) for an
    interpolation settings dict or InterpolationDriver.update_settings; the
    wiring is switched on. A dict that holds description_* keys already (a
    construction history) is best given to use_msi_library(settings, ...),
    which replaces them; dict.update keeps the old key objects (LibraryKey).

    :param library:
        A library file or MSIClassLibrary (loaded from its file).
    :param g7, couplings, rotatable_bonds, rotor_overrides, override,
        typing_xyz, fallback_chain, couplings_off, twist_energy, methyl_law,
        contact_energy:
        The library options (use_msi_library).

    :return:
        The dict.
    """

    settings = _settings(library, g7, couplings, rotatable_bonds,
                         rotor_overrides, override, typing_xyz,
                         fallback_chain, couplings_off, twist_energy,
                         methyl_law, contact_energy)
    from . import imlibraryworkflow as wf
    wf.add_methyl_copies(settings)
    switch_on()
    return settings


def _record_probe(settings, ostream):
    probe = type('LibraryRecordCheck', (), {})()
    from . import imlibraryworkflow as wf

    wf.update_library_settings(probe, settings)
    probe.ostream = ostream
    return probe


def _generator_copies(generator, wanted_before):
    """permutation_symmetry of a generator after its library was set
    (imlibraryworkflow.copies_after). With exclude_non_core the hydrogens are
    not in the weights and the copies are not possible: a message."""

    from . import imlibraryworkflow as wf

    value = generator.permutation_symmetry
    new = wf.copies_after(value, wf.wants_methyl_copies(generator),
                          wanted_before)
    if new == 'methyl' and value != new and generator.exclude_non_core:
        generator.ostream.print_warning(
            'MSI class library: the symmetric copies of the CH3 groups stay '
            'off because exclude_non_core leaves their hydrogens out of the '
            'weights; the shift of the library acts.')
        generator.ostream.flush()
        return value
    return new


def use_msi_library(target, library, g7='scale', couplings=True,
                    rotatable_bonds=None, rotor_overrides=None,
                    override=False, typing_xyz=None, fallback_chain=None,
                    couplings_off=None, twist_energy=False, methyl_law=True,
                    contact_energy=True):
    """
    Sets an MSI class library on a target and switches the wiring on (one
    step). Every check runs before anything is set; a refusal leaves the
    target as it was.

    :param target:
        An IMForceFieldGenerator (its interpolation settings get the library
        at set_up_the_system, or now if it was called already), an
        InterpolationDriver (its settings and the settings dict it hands to
        the datapoints it reads; the database's record is checked now if its
        file exists), an InterpolationDatapoint, or an interpolation settings
        dict of one root (updated in place; e.g. im_settings[0] of
        OpenMMIMDynamics).
    :param library:
        A library file or MSIClassLibrary (loaded from its file).
    :param g7:
        'scale' (default, decision Q8) or 'record': the guard G7.
    :param couplings:
        True (default): the library's couplings; False: none.
    :param rotatable_bonds:
        0-based atom pairs of the rotor groups (drivers and settings dicts;
        a generator's are its MM rule after exclude_rot_bonds).
    :param rotor_overrides:
        [[i, j, m], ...]: the periodicity m of the rotor group of bond i-j.
    :param override:
        True: a database built with another library is used anyway.
    :param typing_xyz:
        The coordinates (bohr, (N, 3)) at which the molecule is typed.
    :param fallback_chain:
        S5d: the lookup chain at run time, within the library's own (default
        None: the library's chain); it may leave out 'parent' (the link
        'merged' sets the key scheme and stays), e.g. ['specific', 'merged',
        'R'] for E0-mp.
    :param couplings_off:
        S5d: coupling kinds switched off (default None: every kind of the
        library), e.g. ['two_rotor'] or ['pair:ab', 'pair:aa'].
    :param twist_energy:
        True: the twist-energy correction (default False; imtwistenergy).
    :param methyl_law:
        True (default): with a library that holds methyl_shift, its shift of
        the rows at CH3 groups and the symmetric copies of these groups
        ('none' in permutation_symmetry becomes 'methyl', another value
        stays); for the shift without the copies set permutation_symmetry =
        'none' after this call. False: neither.
    :param contact_energy:
        True (default): with a library that holds the block contact_energy,
        the energy of the contacts between atoms that are not bonded
        (imcontactenergy). False: without it.

    :return:
        The target. On a generator, driver or datapoint the attribute
        description_library is a LibraryPath (S5e, L-d3: h5py refuses a str
        subclass; write str(target.description_library)); in a settings dict
        the value is a plain str.

    What the target will apply: vlx.msi_library_summary(target, molecule);
    a driver after its first compute: vlx.msi_library_driver_report(driver).
    """

    from . import imlibraryworkflow as wf

    settings = _settings(library, g7, couplings, rotatable_bonds,
                         rotor_overrides, override, typing_xyz,
                         fallback_chain, couplings_off, twist_energy,
                         methyl_law, contact_energy)
    classes = _classes()
    driver_cls = classes['InterpolationDriver']
    point_cls = classes['InterpolationDatapoint']
    generator_cls = classes['IMForceFieldGenerator']

    if isinstance(target, generator_cls):
        assert_msg_critical(
            rotatable_bonds is None,
            'IMForceFieldGenerator: its rotatable bonds are its MM rule after '
            'exclude_rot_bonds (set_up_the_system); rotatable_bonds is an '
            'option for drivers and settings dicts')
        wf._refuse_switches('IMForceFieldGenerator', {
            name: getattr(target, name, None)
            for name in wf.R_SWITCHES + ('use_eq_bond_length',)})
        names = list(GENERATOR_KEYS)
        if typing_xyz is not None or hasattr(target, 'description_typing_xyz'):
            names.append('description_typing_xyz')
        known = getattr(target, '_known_attributes', None)
        assert_msg_critical(isinstance(known, set),
                            'IMForceFieldGenerator has no _known_attributes')
        switch_on()
        before = wf.wants_methyl_copies(target)
        for name in names:
            value = settings[name]
            if name == 'description_library':
                value = as_library_path(value)
            setattr(target, name, value)
        known.update(names)
        _FORCED_OFF.discard(target)
        _WITH_LIBRARY.add(target)
        target.permutation_symmetry = _generator_copies(target, before)
        if getattr(target, '_system_is_set_up', False):
            wf.apply_generator_settings(target)
            for frozen in (target.states_interpolation_settings,
                           target.sampling_states_interpolation_settings):
                frozen[target.roots_to_follow[0]]['permutation_symmetry'] = (
                    target.permutation_symmetry)
            _register_generator(target)
        return target

    if isinstance(target, driver_cls):
        wf._refuse_switches('InterpolationDriver', {
            name: getattr(target, name, None)
            for name in wf.R_SWITCHES + ('use_eq_bond_length',)})
        database = getattr(target, 'imforcefield_file', None)
        if database is not None and Path(database).is_file():
            wf.check_library_record_file(
                os.fspath(database), _record_probe(settings, target.ostream),
                'use_msi_library')
        switch_on()
        before = wf.wants_methyl_copies(target)
        wf.update_library_settings(target, settings)
        wf.update_library_settings(target.impes_coordinate, settings)
        target.impes_dict = put_library_settings(
            dict(target.impes_dict or {}), settings)
        target.row_description = None
        if (target.impes_dict or {}).get(wf.SYMMETRY_KEY) is None:
            target.permutation_symmetry = wf.copies_after(
                target.permutation_symmetry, wf.wants_methyl_copies(target),
                before)
        target.permutations = None
        _WITH_LIBRARY.add(target)
        return target

    if isinstance(target, point_cls):
        switch_on()
        wf.update_library_settings(target, settings)
        _WITH_LIBRARY.add(target)
        return target

    if isinstance(target, dict):
        assert_msg_critical(
            not (target and all(isinstance(v, dict) for v in target.values())),
            'use_msi_library: give the interpolation settings dict of one root '
            '(e.g. im_settings[0]), not the dict of all roots')
        wf._refuse_switches('the interpolation settings', target)
        database = target.get('imforcefield_file')
        if database is not None and Path(database).is_file():
            wf.check_library_record_file(os.fspath(database),
                                         _record_probe(settings, None),
                                         'use_msi_library')
        switch_on()
        before = wf.wants_methyl_copies(target)
        put_library_settings(target, settings)
        wf.add_methyl_copies(target, before)
        return target

    assert_msg_critical(
        False,
        'use_msi_library: the target must be an IMForceFieldGenerator, an '
        'InterpolationDriver, an InterpolationDatapoint or an interpolation '
        f'settings dict, not {type(target).__name__} (OpenMMIMDynamics: pass '
        'its settings dict, im_settings[0])')
