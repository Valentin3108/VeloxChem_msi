"""
The class assignment (imclassassignment) and the MSI class library
(imclasslibrary): typing without QM, the z-matrix rows and class keys, the
rotor groups and their periodicity, the coupling enumeration, the member
identity, the loading and validation of a library, the lookup chain and
describe().

Everything is built in this file: small molecules from xyz strings and a
small library written here (no files are read). No QM: the partial charges
come from Molecule.get_partial_charges, and one test makes every RESP call
fail to show that none is made. The rows are compared with those of
IMForceFieldGenerator.set_up_the_system, run with QM driver stand-ins that
have no compute method (_NoQM), in pytest's tmp_path (the conformer
generator writes its files into the working folder). The tests of the member
rule need RDKit and are skipped without it.
"""

import copy
import math
import re

import numpy as np
import pytest

from veloxchem.molecule import Molecule
from veloxchem.outputstream import OutputStream
from veloxchem.errorhandler import VeloxChemError
from veloxchem.imrowdescription import RowDescription
from veloxchem.imclassassignment import (Assignment, assign_classes,
                                         build_z_matrix, class_key,
                                         end_group_order, gaff_topology,
                                         rdkit_available)
from veloxchem.imclasslibrary import (MSIClassLibrary, FAMILIES,
                                      content_sha256, library_problems,
                                      merged_key, parent_group, r_row_entries)
import veloxchem.imclassassignment as assignment_module

ETHANOL_XYZ = """9

C   -0.661535066309   1.128097375722   1.298956571720
C    0.160830459103  -0.078956848612   0.840928833654
O   -0.545706317697  -1.293534712398   0.947688936392
H   -1.201152069039   1.577440238953   0.467697680596
H   -0.006154222315   1.890329398828   1.712599756591
H   -1.363731740381   0.823716932687   2.070509517949
H    1.028694858953  -0.210814780197   1.491718794709
H    0.521388572669   0.070466580703  -0.186332296889
H   -1.346953592312  -1.233309727019   0.415095469234
"""

TOLUENE_XYZ = """15

C     -2.219065    -0.098822    -0.002928
C     -0.721143    -0.028335     0.023572
C      0.040895    -1.191202     0.191226
C      1.435500    -1.129780     0.184352
C      2.079660     0.092118    -0.000480
C      1.329889     1.252607    -0.182816
C     -0.064773     1.192469    -0.176140
H     -2.660564     0.831749     0.369007
H     -2.583391    -0.909122     0.637309
H     -2.567436    -0.271906    -1.025761
H     -0.448042    -2.152805     0.329165
H      2.019028    -2.036400     0.320436
H      3.165230     0.139291    -0.006645
H      1.831004     2.205097    -0.333253
H     -0.636792     2.105042    -0.327043
"""

STYRENE_ATOMS = [
    ('C', -2.764523, -0.745266, -0.287501),
    ('C', -1.901234, 0.271005, -0.157899),
    ('C', -0.436154, 0.171973, -0.030642),
    ('C', 0.261315, -1.043649, -0.029473),
    ('C', 1.654518, -1.071945, 0.094883),
    ('C', 2.370715, 0.115309, 0.219925),
    ('C', 1.694889, 1.331829, 0.220758),
    ('C', 0.302620, 1.358775, 0.096411),
    ('H', -3.828715, -0.545906, -0.373450),
    ('H', -2.463263, -1.785402, -0.313176),
    ('H', -2.308486, 1.280577, -0.143362),
    ('H', -0.261447, -1.990451, -0.124807),
    ('H', 2.177966, -2.024533, 0.093707),
    ('H', 3.452806, 0.091983, 0.316448),
    ('H', 2.248534, 2.261944, 0.318043),
    ('H', -0.199542, 2.323758, 0.100136),
]

ANILINE_XYZ = """14

N      2.272028    -0.356861     0.317152
C      0.914022    -0.118551     0.072683
C      0.307043     1.047485     0.546447
C     -1.070159     1.241474     0.410490
C     -1.860103     0.248732    -0.164316
C     -1.274360    -0.942992    -0.584612
C      0.103352    -1.131526    -0.446172
H      2.684834    -1.039365    -0.310450
H      2.827761     0.489613     0.386055
H      0.903562     1.818146     1.026774
H     -1.525551     2.161330     0.767029
H     -2.932061     0.394971    -0.265371
H     -1.889571    -1.732820    -1.006899
H      0.539203    -2.079636    -0.748811
"""

ACETAMIDE_XYZ = """9

C     -1.066410   -0.179157   -0.238537
C      0.167120    0.067588    0.582196
N      1.311331    0.275268   -0.126294
O      0.165797    0.087278    1.807079
H     -1.436209   -1.187391   -0.034333
H     -0.861581   -0.090188   -1.309059
H     -1.828409    0.557005    0.031131
H      2.166672    0.378864    0.404544
H      1.381689    0.090733   -1.116726
"""

ETHYLENE_XYZ = """6

C     -0.666703    -0.039580    -0.004712
C      0.666703     0.039580     0.004712
H     -1.281049     0.844090     0.136700
H     -1.170133    -0.989611    -0.154025
H      1.281049    -0.844090    -0.136700
H      1.170133     0.989611     0.154025
"""


def _xyz(atoms):
    lines = [str(len(atoms)), '']
    lines += [f'{e} {x:.6f} {y:.6f} {z:.6f}' for e, x, y, z in atoms]
    return '\n'.join(lines) + '\n'


def _molecule(xyz):
    molecule = Molecule.read_xyz_string(xyz)
    molecule.set_charge(0)
    molecule.set_multiplicity(1)
    return molecule


class _NoQM:
    """A stand-in for the QM drivers of IMForceFieldGenerator: no compute
    method, so the generator cannot run QM with it."""

    def __init__(self, *args, **kwargs):
        pass


# the z-matrix settings of a construction template (the conformer block on,
# so that the scanned dihedrals are put back into the z-matrix)
SETUP_SETTINGS = {'use_minimized_structures': [True, [], []],
                  'add_conformal_structures': True,
                  'seed_conformer_network': True,
                  'exclude_non_core': False,
                  'use_inverse_bond_length': True,
                  'use_eq_bond_length': False}


def _set_up_generator(molecule, folder, monkeypatch, exclude_rot_bonds=None,
                      **settings):
    """
    IMForceFieldGenerator after set_up_the_system for the molecule (no
    database), with _NoQM drivers and in the folder (the working folder of the
    conformer generator's files); exclude_rot_bonds (1-based pairs) as the
    generator takes it.
    """

    import veloxchem.imforcefieldgenerator as generator_module

    with monkeypatch.context() as patch:
        for name in ('XtbDriver', 'XtbGradientDriver', 'XtbHessianDriver'):
            patch.setattr(generator_module, name, _NoQM)
        generator = generator_module.IMForceFieldGenerator(_NoQM())
    generator.ostream.mute()
    for key, value in {**SETUP_SETTINGS, **settings}.items():
        setattr(generator, key, value)
    folder.mkdir(parents=True, exist_ok=True)
    with monkeypatch.context() as patch:
        patch.chdir(folder)
        generator.set_up_the_system(molecule, imforcefieldfiles=None,
                                    exclude_rot_bonds=exclude_rot_bonds)
    return generator


def _z_matrix_of(generator):
    return {
        key: [tuple(int(a) for a in row)
              for row in generator.roots_z_matrix[0][key]]
        for key in ('bonds', 'angles', 'dihedrals', 'impropers')
    }


def _set_up_the_system(molecule, folder, monkeypatch, **settings):
    """
    The z-matrix that IMForceFieldGenerator.set_up_the_system builds for the
    molecule (no database), with _NoQM drivers and in the folder (the working
    folder of the conformer generator's files).
    """

    return _z_matrix_of(_set_up_generator(molecule, folder, monkeypatch,
                                          **settings))


def _styrene(reverse=False):
    atoms = STYRENE_ATOMS[::-1] if reverse else STYRENE_ATOMS
    return _molecule(_xyz(atoms))


@pytest.fixture(scope='module')
def ethanol():
    return assign_classes(_molecule(ETHANOL_XYZ))


@pytest.fixture(scope='module')
def styrene():
    return assign_classes(_styrene())


def _library(**changes):
    """A small library of the format msi-class-library/1, written here."""

    def entry(family, constants, log_weight, base='one', support=5):
        return {'family': family, 'constants': constants,
                'log_weight': log_weight, 'weight_base': base,
                'support': support, 'fit': {}}

    def constant(k, support=4):
        return {'form': 'constant', 'constants': {'k': k},
                'support': support, 'fit': {}}

    def law(key, form, constants, features=()):
        return {'key': key, 'form': form, 'constants': constants,
                'entry_features': list(features), 'n_forms': 1,
                'new_context_form': form, 'fit': {}, 'pysr': None}

    library = {
        'schema': 'msi-class-library/1',
        'library_id': 'unit-test-v1',
        'status': 'experimental',
        'description': 'a small library for the unit tests',
        'content_sha256': '',
        'typing': {'scheme': 'GAFF types, no QM', 'rows': 'z-matrix',
                   'class_keys': 'canonical'},
        'units': {'length': 'bohr', 'angle': 'radian', 'energy': 'hartree'},
        'key_scheme': 'gaff',
        'fallback_chain': ['specific', 'R'],
        'provenance': {
            'study': 'unit test',
            'theta': {'file': 'none', 'sha256': '0' * 64, 'theta_id': 't',
                      'description_sha256': '1' * 64, 'schema_version': 1,
                      'arm': None, 'prior': None, 'parents_block': False,
                      'ties': False, 'key_scheme': 'gaff'},
            'fit_set': {'n_molecules': 1, 'reference': 'none'},
        },
        'families': {name: {k: FAMILIES[name][k]
                            for k in ('kind', 'constants', 'd')}
                     for name in FAMILIES},
        'classes': {
            'bond:c2-ce': entry('bond_power', {'n': -1.8}, 1.1, 'inv_r0_sq'),
            'bond:ca-ca': entry('bond_power', {'n': -2.0}, 0.7, 'one'),
            'bond:ca-ce': entry('bond_power', {'n': -1.5}, 0.2, 'inv_r0_sq'),
            'bond:ca-ha': entry('bond_power', {'n': -1.2}, 0.1, 'inv_r0_sq',
                                support=1),
            'bond:cf-ha': entry('bond_power', {'n': -1.3}, 0.4, 'inv_r0_sq'),
            'angle:ca-ca-ca': entry('angle_mix', {'a': 0.2}, 0.3),
            'proper:ca-ca-ca-ca': entry('proper_2sin', {}, -0.5),
            'improper:ca;ca,ca,ha': entry('improper_2tan', {}, 0.6),
        },
        'parents': {'source': None, 'groups': {}},
        'class_features': {},
        'rotors': {'family': 'rotor_qm',
                   'fallback': {'family': 'rotor_b1', 'threshold': 0.5},
                   'deviation': 'difference', 'unwrap': True,
                   'log_weight_new': 0.0, 'source_new': 'incumbent',
                   'periodicity': 'lcm', 'overrides_allowed': True},
        'members': {'rule': 'ordered_graph_stereo', 'molecules': {}},
        'couplings': {
            'order': ['two_rotor', 'rotor_bond', 'rotor_angle', 'pair:ab',
                      'pair:bb'],
            'kinds': {
                'two_rotor': {'status': 'constant', 'unseen': 0.0,
                              'two_rotor_fallback': 'cos', 'contexts': {}},
                'rotor_bond': {'status': 'constant', 'unseen': 0.0,
                               'contexts': {'rotor_bond:bond:ca-ce':
                                            constant(0.01)}},
                'rotor_angle': {'status': 'law', 'contexts': {},
                                'law': law('law:rotor_angle', 'linear_abs_sin',
                                           {'c1': 0.1, 'c2': -0.2})},
                'pair:ab': {'status': 'constant', 'unseen': 0.0,
                            'contexts': {'pair:ab:angle:ca-ca-ca|bond:ca-ca':
                                         constant(0.05)}},
                'pair:bb': {'status': 'law', 'contexts': {},
                            'law': law('law:pair:bb', 'linear_in_ring_p0',
                                       {'c1': 0.01, 'c2': -0.01},
                                       ['in_ring_a'])},
            },
        },
        'guards': {'g7_bond_bohr': 0.3, 'g7_angle_deg': 20.0,
                   'g7_rotor_deg': 20.0,
                   'g7_mode': 'worst_case_once_per_molecule',
                   'g7_margin': 1e-6, 'inverse': 'the rank guard'},
        'support': {'trusted_min': 3},
    }
    library.update(copy.deepcopy(changes))
    library['content_sha256'] = content_sha256(library)
    return library


def _lib(library):
    ostream = OutputStream(None)
    return MSIClassLibrary(library, ostream=ostream)


GENERIC = {'bond': ('bond_power', {'n': -2.0}, 'inv_r0_sq'),
           'angle': ('angle_mix', {'a': 0.0}, 'one'),
           'proper': ('proper_2sin', {}, 'one'),
           'improper': ('improper_2tan', {}, 'one')}


def _covered_classes(*assignments):
    """The classes of _library() plus a plain entry for every class of the
    assignments that it lacks (S5d: a member with a row on R is read as new,
    so a member library of these tests covers its member's rows)."""

    classes = copy.deepcopy(_library()['classes'])
    for assignment in assignments:
        for row in assignment.rows:
            if row.class_key not in classes:
                family, constants, base = GENERIC[row.kind]
                classes[row.class_key] = {
                    'family': family, 'constants': dict(constants),
                    'log_weight': 0.0, 'weight_base': base, 'support': 5,
                    'fit': {}}
    return classes


class TestKeys:

    def test_class_keys_are_canonical(self):
        assert class_key('bond', ['ha', 'ca']) == 'bond:ca-ha'
        assert class_key('angle', ['ha', 'ca', 'c2']) == 'angle:c2-ca-ha'
        assert class_key('proper', ['ha', 'ca', 'ca', 'c2']) == \
            'proper:c2-ca-ca-ha'
        assert class_key('improper', ['ca', 'ha', 'ca', 'cp']) == \
            'improper:ca;ca,cp,ha'

    def test_merged_keys_and_parent_groups(self):
        assert merged_key('bond:cf-ha') == 'bond:ce-ha'
        assert merged_key('proper:ca-cq-cq-ca') == 'proper:ca-cp-cp-ca'
        assert parent_group('angle:ca-cf-ha', 'merged') == 'angle:ce'
        assert parent_group('angle:ca-cf-ha', 'gaff') == 'angle:cf'
        assert parent_group('proper:ca-cq-cq-ca', 'merged') == 'proper:cp-cp'
        assert parent_group('proper:ca-cp-cq-ca', 'merged') == 'proper:cp-cq'
        assert parent_group('pair:ab:angle:ca-ca-ca|bond:ca-ca', 'gaff') == \
            'pair:ab'
        assert parent_group('two_rotor_cos:bond:ca-ce|bond:ca-ce',
                            'gaff') == 'two_rotor'


class TestAssignment:

    def test_rows_are_the_z_matrix_of_set_up_the_system(
            self, ethanol, tmp_path, monkeypatch):
        molecule = _molecule(ETHANOL_XYZ)
        ff = gaff_topology(molecule)
        z_matrix = _set_up_the_system(molecule, tmp_path / 'ethanol',
                                      monkeypatch)
        assert ethanol.z_matrix == z_matrix
        assert [r.kind for r in ethanol.rows] == (
            ['bond'] * 8 + ['angle'] * 13 + ['proper'] * 12 +
            ['improper'] * len(z_matrix['impropers']))
        # acetamide has MM impropers (at C and at the amide N)
        acetamide = _molecule(ACETAMIDE_XYZ)
        assert assign_classes(acetamide).z_matrix == _set_up_the_system(
            acetamide, tmp_path / 'acetamide', monkeypatch)
        types = [str(ff.atoms[i]['type']) for i in range(len(ff.atoms))]
        assert ethanol.gaff_types == types
        for row in ethanol.rows:
            assert row.class_key == class_key(row.kind,
                                              [types[a] for a in row.atoms])
        assert ethanol.class_keys[0] == ethanol.rows[0].class_key

    def test_the_drop_rule_needs_the_z_matrix_of_the_generator(
            self, tmp_path, monkeypatch):
        molecule = _molecule(ACETAMIDE_XYZ)
        # without a z-matrix, every setting that switches the rule on is
        # refused (the generator's rows then depend on its conformer block)
        for flag in (True, ['N'], 'N', np.bool_(True)):
            with pytest.raises(VeloxChemError,
                               match='drop_improper_h_dihedrals on'):
                assign_classes(molecule, drop_improper_h_dihedrals=flag)
        with pytest.raises(VeloxChemError, match='drop_improper_h_dihedrals'):
            build_z_matrix(molecule, gaff_topology(molecule), True)
        with pytest.raises(VeloxChemError):
            assign_classes(molecule, drop_improper_h_dihedrals=[1])
        # with a given z-matrix the setting is checked for its form too (it
        # is recorded, not checked against the z-matrix)
        rows = build_z_matrix(molecule, gaff_topology(molecule))
        for flag in ([1], 0, b'N'):
            with pytest.raises(VeloxChemError,
                               match='drop_improper_h_dihedrals must be'):
                assign_classes(molecule, z_matrix=rows,
                               drop_improper_h_dihedrals=flag)
        # off values build the rows of the default setting
        default = assign_classes(molecule)
        for flag in (False, None, []):
            assert assign_classes(
                molecule, drop_improper_h_dihedrals=flag).sha256 == \
                default.sha256
        # with the generator's z-matrix the rows are exactly its rows
        z_matrix = _set_up_the_system(molecule, tmp_path / 'drop_on',
                                      monkeypatch,
                                      drop_improper_h_dihedrals=True)
        given = assign_classes(molecule, z_matrix=z_matrix,
                               drop_improper_h_dihedrals=True)
        assert given.z_matrix == z_matrix
        assert given.settings['z_matrix'] == 'given'
        assert given.settings['drop_improper_h_dihedrals'] is True
        assert given.settings['z_matrix_is_default'] is False
        # the default rows given as a z-matrix are recognised as the default
        same = assign_classes(molecule, z_matrix=default.z_matrix)
        assert same.settings['z_matrix_is_default'] is True
        assert same.settings['drop_improper_h_dihedrals'] is False
        assert same.z_matrix == default.z_matrix
        assert [r.atoms for r in given.rows] == [
            row for key in ('bonds', 'angles', 'dihedrals', 'impropers')
            for row in z_matrix[key]]
        # the rotor groups follow the given rows
        start = len(z_matrix['bonds']) + len(z_matrix['angles'])
        for group in given.rotors:
            assert list(group.rows) == [
                start + r for r, d in enumerate(z_matrix['dihedrals'])
                if tuple(sorted(d[1:3])) == group.bond]
        lib = _lib(_library())
        with pytest.raises(VeloxChemError, match='drop_improper_h_dihedrals'):
            lib.describe(molecule, drop_improper_h_dihedrals=True,
                         print_report=False)
        report = lib.describe(molecule, z_matrix=z_matrix,
                              drop_improper_h_dihedrals=True,
                              print_report=False)
        assert report['assignment_sha256'] == given.sha256

    def test_typing_runs_no_resp(self, monkeypatch):
        import veloxchem.respchargesdriver as resp

        def no_qm(*args, **kwargs):
            raise RuntimeError('RESP (QM) was called')

        monkeypatch.setattr(resp.RespChargesDriver, 'compute', no_qm)
        assignment = assign_classes(_molecule(ETHYLENE_XYZ))
        assert assignment.gaff_types == ['c2', 'c2', 'ha', 'ha', 'ha', 'ha']
        assert assignment.rotors == []

    def test_end_group_order_on_graphs(self):
        # ethane: both ends methyl
        labels = ['C', 'C'] + ['H'] * 6
        bonds = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 5), (1, 6), (1, 7)]
        assert end_group_order(bonds, labels, 0, 1) == 3
        # CH2F end
        labels_f = ['C', 'C', 'H', 'H', 'F', 'H', 'H', 'H']
        assert end_group_order(bonds, labels_f, 0, 1) == 1
        # phenyl on a CH3 (toluene): the ring end has a 2-fold axis
        ring = [(1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 1)]
        tol = [(0, 1)] + ring + [(0, 7), (0, 8), (0, 9), (2, 10), (3, 11),
                                 (4, 12), (5, 13), (6, 14)]
        labels_t = ['C'] * 7 + ['H'] * 8
        assert end_group_order(tol, labels_t, 1, 0) == 2
        assert end_group_order(tol, labels_t, 0, 1) == 3
        # an ortho substituent breaks the axis, a para one keeps it
        ortho = [(0, 1)] + ring + [(0, 7), (0, 8), (0, 9), (2, 10), (3, 11),
                                   (4, 12), (5, 13), (6, 14)]
        labels_o = ['C'] * 7 + ['H'] * 3 + ['F'] + ['H'] * 4
        assert end_group_order(ortho, labels_o, 1, 0) == 1
        labels_p = ['C'] * 7 + ['H'] * 5 + ['F'] + ['H'] * 2
        assert end_group_order(ortho, labels_p, 1, 0) == 2
        # a vinyl end (=CH- with H and =CH2) has no axis
        vinyl = [(0, 1), (1, 2), (1, 3), (2, 4), (2, 5), (0, 6), (0, 7),
                 (0, 8)]
        assert end_group_order(vinyl, ['C', 'C', 'C'] + ['H'] * 6, 1, 0) == 1
        # NH2: two-fold only on a trigonal (sp2-like) nitrogen
        amine = [(0, 1), (0, 2), (0, 3), (1, 4), (1, 5), (1, 6)]
        labels_n = ['N', 'C', 'H', 'H', 'H', 'H', 'H']
        assert end_group_order(amine, labels_n, 0, 1,
                               sp2={0: True}) == 2
        assert end_group_order(amine, labels_n, 0, 1,
                               sp2={0: False}) == 1
        # a ring bond has no end group
        assert end_group_order(tol, labels_t, 1, 2) == 1

    def test_rotor_groups_and_periodicity(self, ethanol, styrene):
        groups = {g.bond: g for g in ethanol.rotors}
        assert sorted(groups) == [(0, 1), (1, 2)]
        assert groups[(0, 1)].m == 3 and groups[(0, 1)].ends == (3, 1)
        assert groups[(1, 2)].m == 1 and groups[(1, 2)].ends == (1, 1)
        start = len(ethanol.z_matrix['bonds']) + len(ethanol.z_matrix['angles'])
        for group in ethanol.rotors:
            rows = [start + r for r, d in
                    enumerate(ethanol.z_matrix['dihedrals'])
                    if tuple(sorted(d[1:3])) == group.bond]
            assert list(group.rows) == rows
            assert group.reference_row == rows[0]
            assert group.m_source == 'lcm'
        toluene = assign_classes(_molecule(TOLUENE_XYZ))
        assert [(g.bond, g.m, g.ends) for g in toluene.rotors] == [
            ((0, 1), 6, (3, 2))]
        assert [(g.bond, g.m, g.ends) for g in styrene.rotors] == [
            ((1, 2), 2, (1, 2))]
        aniline = assign_classes(_molecule(ANILINE_XYZ))
        assert [(g.bond, g.m) for g in aniline.rotors] == [((0, 1), 2)]
        # the ring bonds and the vinyl C=C are no rotor groups
        assert all(g.bond == (1, 2) for g in styrene.rotors)

    def test_rotor_overrides(self, ethanol):
        molecule = _molecule(ETHANOL_XYZ)
        changed = assign_classes(molecule, rotor_overrides={(2, 1): 3})
        group = {g.bond: g for g in changed.rotors}[(1, 2)]
        assert (group.m, group.m_rule, group.m_source) == (3, 1, 'override')
        assert changed.sha256 != ethanol.sha256
        with pytest.raises(VeloxChemError):
            assign_classes(molecule, rotor_overrides={(0, 3): 2})
        with pytest.raises(VeloxChemError):
            assign_classes(molecule, rotor_overrides={(0, 1): 0})

    def test_rotor_groups_follow_the_given_rotatable_bonds(
            self, ethanol, tmp_path, monkeypatch):
        # S3, L-d: the rotor groups are the driver's (the generator's
        # rotatable bonds after exclude_rot_bonds), not always the MM list
        molecule = _molecule(ETHANOL_XYZ)
        assert [g.bond for g in ethanol.rotors] == [(0, 1), (1, 2)]
        assert 'rotatable_bonds' not in ethanol.settings
        same = assign_classes(molecule, rotatable_bonds=[(1, 0), [2, 1]])
        assert [g.bond for g in same.rotors] == [(0, 1), (1, 2)]
        assert same.settings['rotatable_bonds'] == 'given'
        assert same.settings['rotatable_bonds_are_mm'] is True
        assert same.settings['rotatable_bonds_mm'] == [[0, 1], [1, 2]]
        fewer = assign_classes(molecule, rotatable_bonds=[(0, 1)])
        assert [g.bond for g in fewer.rotors] == [(0, 1)]
        assert fewer.rotatable_bonds == [(0, 1)]
        assert fewer.settings['rotatable_bonds_are_mm'] is False
        # the rows are unchanged: a bond left out has no rotor group, its
        # proper rows stay rows of their class
        assert fewer.rows == ethanol.rows
        assert fewer.sha256 != ethanol.sha256 != same.sha256
        none = assign_classes(molecule, rotatable_bonds=[])
        assert none.rotors == []
        assert assign_classes(molecule).sha256 == ethanol.sha256
        for bad in ([(0, 0)], [(0, 9)], [(0, 1, 2)], [('a', 'b')], [(0.5, 1)],
                    [3]):
            with pytest.raises(VeloxChemError, match='rotatable bond'):
                assign_classes(molecule, rotatable_bonds=bad)
        # the generator: exclude_rot_bonds (1-based) removes the bond from
        # all_rotatable_bonds (0-based), and the assignment follows it
        generator = _set_up_generator(molecule, tmp_path / 'gen', monkeypatch,
                                      exclude_rot_bonds=[(2, 3)])
        rotatable = [tuple(b) for b in generator.all_rotatable_bonds]
        assert rotatable == [(0, 1)]
        given = assign_classes(molecule, z_matrix=_z_matrix_of(generator),
                               rotatable_bonds=generator.all_rotatable_bonds)
        assert [g.bond for g in given.rotors] == [(0, 1)]
        full = _set_up_generator(molecule, tmp_path / 'full', monkeypatch)
        assert sorted(tuple(b) for b in full.all_rotatable_bonds) == [
            (0, 1), (1, 2)]
        assert [g.bond for g in assign_classes(
            molecule, z_matrix=_z_matrix_of(full),
            rotatable_bonds=full.all_rotatable_bonds).rotors] == [(0, 1),
                                                                  (1, 2)]

    def test_coupling_enumeration(self, ethanol):
        rows = ethanol.rows
        bonds = [r for r in rows if r.kind == 'bond']
        angles = [r for r in rows if r.kind == 'angle']
        expected = []
        for a in bonds:
            for b in bonds:
                if a.index != b.index and len(set(a.atoms) & set(b.atoms)) == 1:
                    expected.append(('bb', a.index, b.index))
        arms = [(a, b) for a in angles for b in bonds
                if set(b.atoms) in ({a.atoms[0], a.atoms[1]},
                                    {a.atoms[1], a.atoms[2]})]
        expected += sorted(('ab', a.index, b.index) for a, b in arms)
        expected += sorted(('ba', b.index, a.index) for a, b in arms)
        for a in angles:
            for b in angles:
                common = {a.atoms[0], a.atoms[2]} & {b.atoms[0], b.atoms[2]}
                if (a.index != b.index and a.atoms[1] == b.atoms[1] and
                        len(common) == 1):
                    expected.append(('aa', a.index, b.index))
        got = [(e['relation'], *e['row_indices'])
               for e in ethanol.pair_entries()]
        assert got == expected
        entry = ethanol.pair_entries(('ab',))[0]
        a, b = (rows[i] for i in entry['row_indices'])
        assert entry['context'] == f'pair:ab:{a.class_key}|{b.class_key}'
        directed = ethanol.rotor_entries(('two_rotor',), 'cos')
        assert [e['rotors'] for e in directed] == [[[0, 1], [1, 2]],
                                                   [[1, 2], [0, 1]]]
        assert directed[0]['context'].startswith('two_rotor_cos:bond:')
        assert len(ethanol.rotor_entries(('two_rotor',), 'off')) == 1
        bond_entries = ethanol.rotor_entries(('rotor_bond',))
        assert [e['context'] for e in bond_entries] == [
            f'rotor_bond:{ethanol.rotor_class(g)}' for g in ethanol.rotors]
        for e in ethanol.rotor_entries(('rotor_angle',)):
            centre = e['row'][1]
            assert centre in e['rotor'] and set(e['rotor']) <= set(e['row'])

    def test_sha256_is_stable(self, ethanol):
        again = assign_classes(_molecule(ETHANOL_XYZ))
        assert again.sha256 == ethanol.sha256
        assert len(ethanol.sha256) == 64


class TestLibrary:

    def test_a_valid_library_loads(self):
        lib = _lib(_library())
        assert lib.library_id == 'unit-test-v1' and lib.scheme == 'gaff'
        assert library_problems(_library()) == []

    def test_defects_are_refused(self):
        tampered = _library()
        tampered['classes']['bond:ca-ca']['log_weight'] = 2.0
        assert any('content_sha256' in p for p in library_problems(tampered))
        with pytest.raises(VeloxChemError):
            _lib(tampered)
        bad_family = _library()
        bad_family['classes']['bond:ca-ca']['family'] = 'bond_spline'
        bad_family['content_sha256'] = content_sha256(bad_family)
        assert any('unknown family' in p for p in library_problems(bad_family))
        for chain in (['specific'], ['R'], ['specific', 'parent', 'R'],
                      ['specific', 'R', 'merged']):
            assert library_problems(_library(fallback_chain=chain))
        unseen = _library()
        unseen['couplings']['kinds']['pair:ab']['unseen'] = 0.1
        unseen['content_sha256'] = content_sha256(unseen)
        assert any('unseen' in p for p in library_problems(unseen))
        assert library_problems(_library(schema='msi-class-library/2'))

    def test_lookup_chain(self, styrene):
        lib = _lib(_library())
        found = lib.lookup_class('bond:ca-ca')
        assert found['source'] == 'specific' and found['constants'] == {
            'n': -2.0}
        assert lib.lookup_class('bond:ce-ha') is None
        merged = _lib(_library(fallback_chain=['specific', 'merged', 'R']))
        found = merged.lookup_class('bond:ce-ha')
        assert (found['source'], found['served_by']) == ('merged', 'bond:cf-ha')
        parents = {'source': 'theta.parents', 'groups': {
            'bond': {'constants': {'n': -1.6}, 'log_weight': 0.25,
                     'members': ['bond:c2-ce']}}}
        parent = _lib(_library(fallback_chain=['specific', 'parent', 'R'],
                               parents=parents))
        found = parent.lookup_class('bond:ce-ha')
        assert (found['source'], found['served_by'], found['family'],
                found['log_weight']) == ('parent', 'bond', 'bond_power', 0.25)
        # bond_power with 1/r0^2 is the most common family of the bond group
        assert found['weight_base'] == 'inv_r0_sq'
        assert parent.lookup_class('angle:c2-ce-ha') is None
        coupling = lib.lookup_coupling('pair:ab',
                                       'pair:ab:angle:ca-ca-ca|bond:ca-ca')
        assert coupling['source'] == 'specific' and coupling['constants'] == {
            'k': 0.05}
        assert lib.lookup_coupling('pair:ab', 'pair:ab:angle:ca-ca-ha|'
                                   'bond:ca-ha')['source'] == 'unseen'
        law = lib.lookup_coupling('pair:bb', 'pair:bb:bond:ca-ca|bond:ca-ha')
        assert (law['source'], law['served_by'], law['form'],
                law['context_known']) == ('law', 'law:pair:bb',
                                          'linear_in_ring_p0', False)

    def test_r_entries_are_the_row_description_rules(self, ethanol):
        installed = RowDescription(ethanol.z_matrix, ethanol.labels,
                                   bond_rule=True, angle_rule=True,
                                   exo_sat_lever=True)
        for row, entry in zip(ethanol.rows, r_row_entries(ethanol)):
            assert math.isclose(math.exp(entry['log_weight']),
                                installed.const_weight[row.index])
            if row.kind == 'bond':
                assert entry['constants']['n'] == installed.n[row.index]
                heavy = 'H' not in [ethanol.labels[a] for a in row.atoms]
                assert entry['constants']['n'] == (-2.0 if heavy else -1.0)
            if row.kind == 'angle':
                assert entry['constants']['a'] == (
                    1.0 if installed._cos[row.index] else 0.0)

    def test_describe(self, styrene):
        lib = _lib(_library())
        report = lib.describe(styrene, print_report=False)
        rows = report['rows']
        assert len(rows) == styrene.n_rows
        assert [r['class_key'] for r in rows] == [r.class_key
                                                  for r in styrene.rows]
        assert {r['source'] for r in rows} == {'specific', 'R'}
        assert any(w == 'bond class ce-ha unseen: R used'
                   for w in report['warnings'])
        assert any('little support' in w and 'bond:ca-ha' in w
                   for w in report['warnings'])
        trusted = sum(1 for r in rows if r['source'] == 'specific' and
                      r['support'] >= 3)
        assert report['coverage']['score'] == trusted / len(rows)
        assert report['member']['status'] == 'new'
        assert [(r['bond'], r['m'], r['log_weight'], r['source'])
                for r in report['rotors']] == [([1, 2], 2, 0.0, 'new')]
        assert list(report['couplings_by_source']) == lib.data['couplings'][
            'order']
        assert report['couplings_by_source']['rotor_bond'] == {'specific': 1}
        assert report['couplings_by_source']['two_rotor'] == {}
        # one text line per row, plus the header, rotors, couplings, warnings
        row_lines = [line for line in report['text'] if re.match(
            r'^ *[0-9]+ (bond|angle|proper|improper) ', line)]
        assert len(row_lines) == styrene.n_rows
        # describe types the molecule itself and leaves it unchanged
        molecule = _styrene()
        before = molecule.get_coordinates_in_bohr().copy()
        again = lib.describe(molecule, print_report=False)
        assert again['assignment_sha256'] == styrene.sha256
        assert np.array_equal(before, molecule.get_coordinates_in_bohr())

    def test_rotor_overrides_need_the_library_to_allow_them(self):
        library = _library()
        library['rotors']['overrides_allowed'] = False
        library['content_sha256'] = content_sha256(library)
        strict = _lib(library)
        with pytest.raises(VeloxChemError, match='overrides'):
            strict.describe(_styrene(), rotor_overrides={(1, 2): 1},
                            print_report=False)
        # an assignment made with overrides elsewhere is checked too
        overridden = assign_classes(_styrene(), rotor_overrides={(1, 2): 1})
        with pytest.raises(VeloxChemError, match='overrides'):
            strict.describe(overridden, print_report=False)
        with pytest.raises(VeloxChemError, match='overrides'):
            strict.resolve(overridden)
        report = _lib(_library()).describe(overridden, print_report=False)
        assert [(r['bond'], r['m'], r['m_source'])
                for r in report['rotors']] == [([1, 2], 1, 'override')]
        assert any('by override' in w for w in report['warnings'])
        # the check reads the rotor groups, where the overrides are used: an
        # emptied attribute and a direct call of rotor_entries are refused
        emptied = assign_classes(_styrene(), rotor_overrides={(1, 2): 1})
        emptied.rotor_overrides = {}
        with pytest.raises(VeloxChemError, match='overrides'):
            strict.describe(emptied, print_report=False)
        with pytest.raises(VeloxChemError, match='overrides'):
            strict.rotor_entries(overridden, None)
        plain = assign_classes(_styrene())
        assert [r['source'] for r in strict.rotor_entries(plain, None)] == [
            'new']

    def test_describe_passes_the_rotatable_bonds(self, ethanol):
        # S3, L-d
        lib = _lib(_library())
        molecule = _molecule(ETHANOL_XYZ)
        report = lib.describe(molecule, rotatable_bonds=[(0, 1)],
                              print_report=False)
        assert [r['bond'] for r in report['rotors']] == [[0, 1]]
        with pytest.raises(VeloxChemError, match='rotatable_bonds cannot be'):
            lib.describe(ethanol, rotatable_bonds=[(0, 1)],
                         print_report=False)

    def test_describe_applies_no_setting_to_an_assignment(self, styrene):
        lib = _lib(_library())
        for settings in ({'rotor_overrides': {(1, 2): 1}},
                         {'z_matrix': styrene.z_matrix},
                         {'drop_improper_h_dihedrals': True}):
            with pytest.raises(VeloxChemError,
                               match='cannot be applied to an Assignment'):
                lib.describe(styrene, print_report=False, **settings)
        # the defaults are accepted
        report = lib.describe(styrene, rotor_overrides=None, z_matrix=None,
                              drop_improper_h_dihedrals=False,
                              print_report=False)
        assert report['assignment_sha256'] == styrene.sha256


@pytest.mark.skipif(not rdkit_available(), reason='the member rule needs RDKit')
class TestMembers:

    def _member_library(self, styrene, m=2, log_weight=0.25):
        group = styrene.rotors[0]
        ident = {k: styrene.identity[k] for k in (
            'ordered_graph_sha256', 'stereo_smiles', 'n_atoms', 'n_bonds',
            'graph_key')}
        rotor = {'bond': list(group.bond), 'rows': list(group.rows), 'm': m,
                 'reference_row': group.reference_row, 'family': 'rotor_qm',
                 'fallback': {'family': 'rotor_b1', 'threshold': 0.5},
                 'deviation': 'difference', 'unwrap': True, 'constants': {},
                 'log_weight': log_weight, 'fit': {}}
        members = {'rule': 'ordered_graph_stereo',
                   'molecules': {'my-styrene': {'identity': ident,
                                                'rotors': [rotor]}}}
        return _lib(_library(members=members,
                             classes=_covered_classes(styrene)))

    def test_identity(self, styrene):
        ident = styrene.identity
        assert ident['n_atoms'] == 16 and ident['n_bonds'] == 16
        assert ident['stereo_smiles'] is not None
        assert ident['graph_key'] is not None and ident['rdkit']

    def test_a_member_keeps_its_rotor_weights(self, styrene):
        lib = self._member_library(styrene)
        report = lib.describe(styrene, print_report=False)
        assert report['member']['member'] == 'my-styrene'
        assert report['member']['status'] == 'member'
        assert [(r['log_weight'], r['source']) for r in report['rotors']] == [
            (0.25, 'member')]
        assert report['member']['warnings'] == []

    def test_another_atom_order_is_read_as_new_with_a_warning(self, styrene):
        lib = self._member_library(styrene)
        permuted = assign_classes(_styrene(reverse=True))
        assert permuted.identity['graph_key'] == styrene.identity['graph_key']
        assert (permuted.identity['ordered_graph_sha256'] !=
                styrene.identity['ordered_graph_sha256'])
        report = lib.describe(permuted, print_report=False)
        assert report['member']['member'] is None
        assert any('up to atom order' in w and 'my-styrene' in w
                   for w in report['warnings'])
        assert [r['log_weight'] for r in report['rotors']] == [0.0]

    def test_a_member_with_other_rotor_groups_is_refused(self, styrene):
        # the fit's rows with another m (an override, or a library that does
        # not fit the rule) are refused, not read as new
        lib = self._member_library(styrene, m=3)
        with pytest.raises(VeloxChemError, match='other rows, m or reference'):
            lib.describe(styrene, print_report=False)

    def test_a_member_whose_rows_differ_from_the_fit_is_read_as_new(
            self, styrene, tmp_path, monkeypatch):
        # S2b Verifier M-1: the drop rule on, with the generator's z-matrix
        # (the remedy that the refusal of the drop rule names); the member's
        # fitted entries belong to the rows of the fit (drop rule off)
        lib = self._member_library(styrene)
        molecule = _styrene()
        z_on = _set_up_the_system(molecule, tmp_path / 'on', monkeypatch,
                                  drop_improper_h_dihedrals=True)
        z_off = _set_up_the_system(molecule, tmp_path / 'off', monkeypatch,
                                   drop_improper_h_dihedrals=False)
        assert z_off == styrene.z_matrix and z_on != z_off
        report = lib.describe(molecule, z_matrix=z_on,
                              drop_improper_h_dihedrals=True,
                              print_report=False)
        member = report['member']
        assert member['member'] is None and member['status'] == 'new'
        assert member['identity_member'] == 'my-styrene'
        assert 'drop rule on' in member['rows_differ_from_fit']
        warning = [w for w in report['warnings']
                   if 'matches dev molecule my-styrene' in w]
        assert len(warning) == 1
        assert 'rows differ from the fit' in warning[0]
        assert 'drop rule on' in warning[0] and 'read as new' in warning[0]
        assert any('identity of my-styrene, rows differ from the fit' in line
                   for line in report['text'])
        # the rows are the given rows; the class entries apply row by row, as
        # for any new molecule; the rotor entries are the new-rotor entries
        assert [tuple(r['atoms']) for r in report['rows']] == [
            row for key in ('bonds', 'angles', 'dihedrals', 'impropers')
            for row in z_on[key]]
        plain = _lib(_library(classes=_covered_classes(styrene))).describe(
            molecule, z_matrix=z_on, drop_improper_h_dihedrals=True,
            print_report=False)
        assert report['rows'] == plain['rows']
        assert report['couplings'] == plain['couplings']
        given = assign_classes(molecule, z_matrix=z_on,
                               drop_improper_h_dihedrals=True)
        assert [(r['bond'], r['rows'], r['m'], r['log_weight'], r['source'])
                for r in report['rotors']] == [
                    (list(g.bond), sorted(g.rows), g.m, 0.0, 'new')
                    for g in given.rotors]
        assert given.rotors[0].rows != styrene.rotors[0].rows
        # control: the generator's z-matrix with the drop rule off is the
        # fit's z-matrix, and the member keeps its fitted rotor weights
        kept = lib.describe(molecule, z_matrix=z_off, print_report=False)
        assert kept['member']['member'] == 'my-styrene'
        assert kept['member']['rows_differ_from_fit'] is None
        assert [r['log_weight'] for r in kept['rotors']] == [0.25]
        # an Assignment made without settings is judged by its rotor rows
        bare = Assignment(given.labels, given.gaff_types, z_on,
                          given.rotatable_bonds, given.coordinates_bohr)
        found, info = lib.recognise_member(bare)
        assert found is None and info['identity_member'] == 'my-styrene'
        assert 'rotor rows of bond [1, 2]' in info['rows_differ_from_fit']
        # a member without rotor groups is read as new by its z-matrix
        ethylene_molecule = _molecule(ETHYLENE_XYZ)
        ethylene = assign_classes(ethylene_molecule)
        ident = {k: ethylene.identity[k] for k in (
            'ordered_graph_sha256', 'stereo_smiles', 'n_atoms', 'n_bonds',
            'graph_key')}
        members = {'rule': 'ordered_graph_stereo', 'molecules': {
            'my-ethylene': {'identity': ident, 'rotors': []}}}
        lib = _lib(_library(members=members,
                            classes=_covered_classes(ethylene)))
        assert lib.describe(ethylene, print_report=False)['member'][
            'member'] == 'my-ethylene'
        z_on = _set_up_the_system(ethylene_molecule, tmp_path / 'ethylene',
                                  monkeypatch, drop_improper_h_dihedrals=True)
        assert z_on != ethylene.z_matrix
        report = lib.describe(ethylene_molecule, z_matrix=z_on,
                              drop_improper_h_dihedrals=True,
                              print_report=False)
        assert report['member']['status'] == 'new'
        assert any('matches dev molecule my-ethylene' in w and
                   'rows differ from the fit' in w for w in report['warnings'])

    def test_a_member_with_an_excluded_rotor_bond_is_read_as_new(
            self, styrene, tmp_path, monkeypatch):
        # S3, L-d: the member's fitted rotor (bond 1-2) is left out of the
        # driver's rotatable bonds: the default "read as new, never guessed"
        lib = self._member_library(styrene)
        molecule = _styrene()
        generator = _set_up_generator(molecule, tmp_path / 'excl',
                                      monkeypatch, exclude_rot_bonds=[(2, 3)])
        assert [tuple(b) for b in generator.all_rotatable_bonds] == []
        z_matrix = _z_matrix_of(generator)
        assert z_matrix == styrene.z_matrix          # the fit's rows
        report = lib.describe(molecule, z_matrix=z_matrix,
                              rotatable_bonds=generator.all_rotatable_bonds,
                              print_report=False)
        member = report['member']
        assert member['member'] is None and member['status'] == 'new'
        assert member['identity_member'] == 'my-styrene'
        cause = member['rows_differ_from_fit']
        assert 'fitted rotors of bonds [[1, 2]]' in cause
        assert 'rotatable bonds given' in cause
        assert report['rotors'] == []
        assert any('matches dev molecule my-styrene' in w and 'read as new'
                   in w for w in report['warnings'])
        # its proper rows around the bond are plain rows of their class
        assert report['rows'] == lib.describe(molecule, print_report=False)[
            'rows']
        # control: the same generator without the exclusion keeps the member
        kept = _set_up_generator(molecule, tmp_path / 'kept', monkeypatch)
        report = lib.describe(molecule, z_matrix=_z_matrix_of(kept),
                              rotatable_bonds=kept.all_rotatable_bonds,
                              print_report=False)
        assert report['member']['member'] == 'my-styrene'
        assert [r['log_weight'] for r in report['rotors']] == [0.25]
        # a rotor group that the fit does not have (an extra rotatable bond)
        found, info = lib.recognise_member(assign_classes(
            molecule, rotatable_bonds=[(1, 2), (0, 1)]))
        assert found is None and info['identity_member'] == 'my-styrene'
        assert info['rows_differ_from_fit'] == (
            'the rotor groups of bonds [[0, 1]] have no fitted entry')

    def test_without_rdkit_no_molecule_is_a_member(self, styrene,
                                                   monkeypatch):
        lib = self._member_library(styrene)
        monkeypatch.setattr(assignment_module, 'rdkit_available',
                            lambda: False)
        report = lib.describe(_styrene(), print_report=False)
        assert report['member']['status'] == 'new'
        assert any('RDKit is not available' in w for w in report['warnings'])


class TestS5dUserControl:
    """Stage S5d: the member rule for rows on R (the user's answer A2), the
    run-time fall-back chain, the describe tables, couplings_off."""

    def _member(self, styrene, classes=None):
        group = styrene.rotors[0]
        ident = {k: styrene.identity[k] for k in (
            'ordered_graph_sha256', 'stereo_smiles', 'n_atoms', 'n_bonds',
            'graph_key')}
        rotor = {'bond': list(group.bond), 'rows': list(group.rows), 'm': 2,
                 'reference_row': group.reference_row, 'family': 'rotor_qm',
                 'fallback': {'family': 'rotor_b1', 'threshold': 0.5},
                 'deviation': 'difference', 'unwrap': True, 'constants': {},
                 'log_weight': 0.25, 'fit': {}}
        members = {'rule': 'ordered_graph_stereo',
                   'molecules': {'my-styrene': {'identity': ident,
                                                'rotors': [rotor]}}}
        changes = {'members': members}
        if classes is not None:
            changes['classes'] = classes
        return _lib(_library(**changes))

    def test_a_member_with_rows_on_r_is_read_as_new(self, styrene):
        # A2: the library of this test lacks classes of styrene
        lib = self._member(styrene)
        report = lib.describe(styrene, print_report=False)
        member = report['member']
        assert member['member'] is None and member['status'] == 'new'
        assert member['identity_member'] == 'my-styrene'
        assert member['rows_differ_from_fit'] is None
        on_r = [r['index'] for r in report['rows'] if r['source'] == 'R']
        assert on_r and member['rows_on_R'] == on_r
        warning = [w for w in report['warnings'] if 'my-styrene' in w]
        assert len(warning) == 1 and 'fall to R' in warning[0]
        assert 'typing geometry' in warning[0] and 'read as new' in warning[0]
        assert [(r['log_weight'], r['source']) for r in report['rotors']] == [
            (0.0, 'new')]
        assert any('rows on R' in line for line in report['text'])
        # covered: a member again, no row on R
        covered = self._member(styrene, _covered_classes(styrene))
        report = covered.describe(styrene, print_report=False)
        assert report['member']['member'] == 'my-styrene'
        assert report['member']['rows_on_R'] == []

    def test_the_fall_back_chain_at_run_time(self, styrene):
        parents = {'source': 'theta.parents', 'groups': {
            'bond': {'constants': {'n': -1.6}, 'log_weight': 0.25,
                     'members': ['bond:c2-ce']}}}
        lib = _lib(_library(fallback_chain=['specific', 'parent', 'R'],
                            parents=parents))
        assert lib.with_fallback_chain(None) is lib
        assert lib.with_fallback_chain(['specific', 'parent', 'R']) is lib
        view = lib.with_fallback_chain(['specific', 'R'])
        assert view is not lib and view.chain == ['specific', 'R']
        assert lib.chain == ['specific', 'parent', 'R']
        assert lib.lookup_class('bond:ce-ha')['source'] == 'parent'
        assert view.lookup_class('bond:ce-ha') is None
        full = lib.describe(styrene, print_report=False)
        short = lib.describe(styrene, print_report=False,
                             fallback_chain=['specific', 'R'])
        assert full['rows_by_source'].get('parent', 0) > 0
        assert 'parent' not in short['rows_by_source']
        assert short['rows_by_source']['R'] == (
            full['rows_by_source']['R'] + full['rows_by_source']['parent'])
        assert short['library']['chain'] == ['specific', 'R']
        assert short['library']['chain_of_file'] == ['specific', 'parent',
                                                     'R']
        assert 'run-time choice' in short['text'][0]
        for chain in (['specific', 'merged', 'R'], ['parent', 'R'],
                      ['specific', 'parent']):
            with pytest.raises(VeloxChemError, match='fallback_chain'):
                lib.with_fallback_chain(chain)
        merged = _lib(_library(fallback_chain=['specific', 'merged', 'R']))
        with pytest.raises(VeloxChemError, match="'merged'"):
            merged.with_fallback_chain(['specific', 'R'])

    def test_the_describe_tables(self, styrene):
        report = _lib(_library()).describe(styrene, print_report=False)
        tables = MSIClassLibrary.report_tables(report)
        assert sorted(tables) == ['couplings', 'rotors', 'rows']
        assert len(tables['rows']) == len(report['rows'])
        assert len(tables['rotors']) == len(report['rotors'])
        assert len(tables['couplings']) == len(report['couplings'])
        for part in tables.values():
            for item in part:
                assert all(not isinstance(v, (dict, list, tuple))
                           for v in item.values())
        first = tables['rows'][0]
        row = report['rows'][0]
        assert first['atoms'] == '-'.join(str(a + 1) for a in row['atoms'])
        assert first['class_key'] == row['class_key']
        assert first['weight'] == row['weight']

    def test_couplings_off_and_the_key(self, styrene):
        from veloxchem.imlibraryrowdescription import LibraryRowDescription

        lib = _lib(_library())
        molecule = _styrene()
        z = styrene.z_matrix
        every = LibraryRowDescription.from_molecule(lib, molecule, z)
        kinds = {t.kind for t in every.couplings.terms}
        assert 'rotor_bond' in kinds
        off = LibraryRowDescription.from_molecule(lib, molecule, z,
                                                  couplings_off=['rotor_bond'])
        assert 'rotor_bond' not in {t.kind for t in off.couplings.terms}
        assert len(off.couplings.terms) == len(every.couplings.terms) - sum(
            1 for t in every.couplings.terms if t.kind == 'rotor_bond')
        assert off.key != every.key and 'off=rotor_bond' in off.key[4]
        assert off.couplings_off == ['rotor_bond']
        none = LibraryRowDescription.from_molecule(lib, molecule, z,
                                                   couplings=False)
        assert len({every.key, off.key, none.key}) == 3
        with pytest.raises(VeloxChemError, match='couplings_off'):
            LibraryRowDescription.from_molecule(lib, molecule, z,
                                                couplings_off=['torsion'])
        # a run-time chain other than the library's own is in the key
        parents = {'source': 'theta.parents', 'groups': {
            'bond': {'constants': {'n': -1.6}, 'log_weight': 0.25,
                     'members': ['bond:c2-ce']}}}
        plib = _lib(_library(fallback_chain=['specific', 'parent', 'R'],
                             parents=parents))
        own = LibraryRowDescription.from_molecule(plib, molecule, z)
        short = LibraryRowDescription.from_molecule(
            plib.with_fallback_chain(['specific', 'R']), molecule, z)
        assert len(own.key) == 5 and short.key[5] == 'chain:specific>R'


class TestS5eDescribe:
    """Stage S5e (records/S5/verifier_S5d.md): describe and report_tables show
    the coupling kinds that are not applied (M-d2); describe takes
    couplings_off, couplings and typing_xyz, and attach's docstring lists
    every option (L-d4)."""

    def test_switched_off_kinds_are_shown_as_not_applied(self, styrene):
        from veloxchem.imlibraryrowdescription import LibraryRowDescription

        lib = _lib(_library())
        every = lib.describe(styrene, print_report=False)
        assert all(c['applied'] for c in every['couplings'])
        applied = every['couplings_applied']
        assert applied['n_applied'] == applied['n_entries'] == len(
            every['couplings'])
        assert applied['kinds_not_applied'] == []
        off = lib.describe(styrene, print_report=False,
                           couplings_off=['rotor_bond'])
        n_rb = sum(1 for c in off['couplings']
                   if c['library_kind'] == 'rotor_bond')
        assert n_rb > 0
        assert [c['applied'] for c in off['couplings']] == [
            c['library_kind'] != 'rotor_bond' for c in off['couplings']]
        assert off['couplings_applied']['n_applied'] == len(
            off['couplings']) - n_rb
        assert off['couplings_applied']['kinds_not_applied'] == ['rotor_bond']
        assert off['couplings_applied']['applied_by_kind']['rotor_bond'] == {}
        line = [x for x in off['text'] if x.strip().startswith('rotor_bond:')]
        assert len(line) == 1 and 'not applied (couplings_off)' in line[0]
        assert any(f"{len(off['couplings']) - n_rb} of "
                   f"{len(off['couplings'])} entries applied" in x
                   for x in off['text'])
        tables = MSIClassLibrary.report_tables(off)
        assert [t['applied'] for t in tables['couplings']] == [
            c['applied'] for c in off['couplings']]
        # the same count as the row description applies
        molecule = _styrene()
        desc = LibraryRowDescription.from_molecule(
            lib, molecule, styrene.z_matrix, couplings_off=['rotor_bond'])
        assert len(desc.couplings.terms) == off['couplings_applied'][
            'n_applied']
        # a str is one kind; an unknown kind is refused
        one = lib.describe(styrene, print_report=False,
                           couplings_off='rotor_bond')
        assert one['couplings_applied'] == off['couplings_applied']
        with pytest.raises(VeloxChemError, match='couplings_off'):
            lib.describe(styrene, print_report=False,
                         couplings_off=['torsion'])
        # couplings False: nothing applied
        none = lib.describe(styrene, print_report=False, couplings=False)
        assert not any(c['applied'] for c in none['couplings'])
        assert none['couplings_applied']['n_applied'] == 0
        assert any('none applied' in x for x in none['text'])
        assert not any(t['applied'] for t in MSIClassLibrary.report_tables(
            none)['couplings'])
        # rows, rotors and G7 do not change
        assert off['rows'] == every['rows'] and none['rows'] == every['rows']
        assert off['g7']['changes'] == every['g7']['changes']

    def test_describe_takes_the_typing_geometry(self, styrene):
        lib = _lib(_library())
        molecule = _styrene()
        plain = lib.describe(molecule, print_report=False)
        coordinates = molecule.get_coordinates_in_bohr()
        same = lib.describe(molecule, print_report=False,
                            typing_xyz=coordinates)
        assert same['assignment_sha256'] == plain['assignment_sha256']
        assert same['typing_geometry'] == 'typing_xyz'
        assert plain['typing_geometry'] == 'the molecule'
        moved = np.array(coordinates, dtype=float) + 0.01
        other = lib.describe(molecule, print_report=False,
                             typing_xyz=moved)
        assert other['rows'] == plain['rows']
        with pytest.raises(VeloxChemError, match='typing_xyz'):
            lib.describe(molecule, print_report=False,
                         typing_xyz=moved[:-1])
        with pytest.raises(VeloxChemError, match='typing_xyz'):
            lib.describe(styrene, print_report=False, typing_xyz=moved)

    def test_attach_lists_every_option(self):
        import inspect
        from veloxchem.imlibrarywiring import use_msi_library

        names = [n for n in inspect.signature(use_msi_library).parameters
                 if n not in ('target', 'library')]
        doc = MSIClassLibrary.attach.__doc__
        assert len(names) == 11
        assert all(name in doc for name in names)
