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
The class assignment of a molecule for an MSI class library
(imclasslibrary.MSIClassLibrary): what the library needs to know about the
molecule, made without QM and without a library.

    GAFF types       MMForceFieldGenerator.create_topology with the partial
                     charges of molecule.get_partial_charges (no RESP, no QM),
                     as IMForceFieldGenerator.set_up_the_system types it.
    rows             a given z-matrix (the generator's roots_z_matrix[0]
                     after set_up_the_system, or a database's), used as
                     given; without one, the z-matrix that set_up_the_system
                     builds without a database with the generator's default
                     drop_improper_h_dihedrals = False: define_z_matrix_dict
                     (geomeTRIC bonds, angles, proper dihedrals) and the
                     impropers of the MM force field. With the drop rule on,
                     set_up_the_system's rows depend on the generator (its
                     conformer block puts the scanned dihedrals back, and
                     constraint dihedrals are kept), so a z-matrix is needed
                     and the assignment refuses without one. Row order:
                     bonds, angles, propers, impropers. For a given
                     z-matrix the settings record whether it equals the one
                     built here (z_matrix_is_default): the rows a library's
                     members were fitted on (imclasslibrary reads a member
                     with other rows as new).
    class keys       the row kind and the GAFF types of its atoms in
                     canonical order:
                         bond      bond:ca-ha           types sorted
                         angle     angle:ca-ca-ha       ends sorted
                         proper    proper:c2-ce-ca-ca   the smaller of the
                                                        tuple and its reverse
                         improper  improper:ca;ca,ca,ha centre, then the
                                                        three others sorted
    rotor groups     every proper row around one rotatable bond that is not
                     a ring bond of the z-matrix (RowDescription's ring
                     test); the reference row is the first of these rows;
                     the periodicity is m = lcm(n_A, n_B), where n_X is the
                     order of the rotation axis of the end group X about the
                     bond (end_group_order), unless the user gives m for the
                     bond (rotor_overrides). The rotatable bonds are the
                     driver's: given (rotatable_bonds), the generator's
                     all_rotatable_bonds after set_up_the_system, i.e. the
                     MM force field's rotatable bonds without those of
                     exclude_rot_bonds; without them, the rotatable bonds of
                     the MM force field (equal to the generator's when no
                     bond is excluded). A bond left out of the rotatable
                     bonds has no rotor group: its proper rows are plain
                     rows of their class.
    couplings        which rows couple, and their contexts: two rotor groups
                     (directed, two_rotor_cos:<bond class I>|<bond class J>;
                     or undirected, two_rotor:<sorted bond classes>), the
                     angle rows at a rotor bond (rotor_angle:<bond class>|
                     <angle class>), the bond row of a rotor
                     (rotor_bond:<bond class>), and pairs of rows
                     (pair:<relation>:<class a>|<class b>; relations bb: two
                     bonds that share an atom, ab: an angle and one of its arm
                     bonds, ba: the reverse, aa: two angles with the same
                     centre and one common arm). The K2 kind rotor_shift
                     (shift_entries): the bond rows next to a rotor bond
                     (another bond of either end atom; rotor_shift:<bond
                     class of the rotor>|<bond class of the row>), each with
                     the row feature hd_lo_b (the smaller heavy degree of
                     the row's two atoms; heavy degree: the number of
                     non-hydrogen neighbours in the z-matrix bonds). Not part
                     of ROTOR_KINDS and not of to_dict (the sha256 of an
                     assignment does not change): the entries follow from
                     the rows and rotor groups, which to_dict holds.
                     The rotation-shift kind rotation_shift
                     (rotation_entries; not part of ROTOR_KINDS and to_dict
                     either): every bond and angle row next to a rotor bond,
                     in four roles: axis (the rotor bond), bond (another bond
                     of an end atom), angle (an angle at an end atom that
                     holds the rotor bond), opposite (the angle at an end
                     atom between its two substituents);
                     rotation_shift:<role>:<bond class of the rotor>|<row
                     class>, with the row feature side (+1, -1 or 0).
                     The methyl kind methyl_shift (methyl_entries; not part
                     of them either): every bond and angle row at a rotating
                     CH3 group and its neighbour X, in the seven roles
                     METHYL_ROLES; methyl_shift:<role>:<angle class C-X-Y>,
                     one entry per row and type of the atoms Y on X.
    identity         the member identity of the rule ordered_graph_stereo:
                     the sha256 of the element of every atom in atom order
                     and the z-matrix bonds, the stereo SMILES (RDKit: bond
                     orders from the bonds, stereo from the 3D coordinates)
                     and the unordered bond-graph key (RDKit; heavy atoms with
                     their hydrogen counts). Without RDKit the last two are
                     None, and no molecule can be a member of a library.

The assignment is a plain object with a sha256 of its canonical content
(Assignment.sha256). No QM anywhere in this module.
"""

import hashlib
import json
import math
from dataclasses import dataclass

import numpy as np

from .errorhandler import assert_msg_critical

KINDS = ('bond', 'angle', 'proper', 'improper')
Z_KEYS = ('bonds', 'angles', 'dihedrals', 'impropers')
KIND_OF_Z_KEY = dict(zip(Z_KEYS, KINDS))
RELATIONS = ('bb', 'ab', 'ba', 'aa')
ROTOR_KINDS = ('two_rotor', 'rotor_angle', 'rotor_bond')
# the K2 kind (shift on the bond rows next to a rotor, with its own
# harmonic); kept out of ROTOR_KINDS so that to_dict and the sha256 of an
# assignment stay as they were
JUNCTION_KINDS = ('rotor_shift',)
SHIFT_ROW_FEATURES = ('hd_lo_b',)
# the rotation-shift kind and the roles of its rows (also not in to_dict)
ROTATION_KINDS = ('rotation_shift',)
ROTATION_ROLES = ('axis', 'bond', 'angle', 'opposite')
# the same for CH3 groups. Roles by the atoms of the row: C the methyl
# carbon, H its hydrogens, X its neighbour, Y the other neighbours of X
METHYL_KINDS = ('methyl_shift',)
METHYL_ROLES = ('CH', 'XCH', 'HCH', 'CX', 'XY', 'CXY', 'YXY')
METHYL_STEP_DEG = 60.0
# a heavy atom Z with |torsion C-X-Y-Z| below this stands cis to the CH3 group
METHYL_CIS_DEG = 40.0
TWO_ROTOR_MODES = ('off', 'sin', 'cos')
BOHR_IN_ANGSTROM = 0.529177210903


# ------------------------------------------------------------------ keys

def class_key(kind, types):
    """
    The class key of a row of a kind whose atoms have the GAFF types types
    (in the order of the row's atoms).

    :param kind:
        'bond', 'angle', 'proper' or 'improper'.
    :param types:
        The GAFF types of the row's atoms.

    :return:
        The class key, e.g. 'bond:ca-ha'.
    """

    t = [str(x) for x in types]
    if kind == 'bond':
        return 'bond:' + '-'.join(sorted(t))
    if kind == 'angle':
        ends = sorted((t[0], t[2]))
        return f'angle:{ends[0]}-{t[1]}-{ends[1]}'
    if kind == 'proper':
        return 'proper:' + '-'.join(min(tuple(t), tuple(t[::-1])))
    if kind == 'improper':
        return f'improper:{t[0]};' + ','.join(sorted(t[1:]))
    assert_msg_critical(False, f'class_key: unknown row kind {kind}')


def canonical_json(obj):
    """Sorted keys, no spaces, ASCII."""

    return json.dumps(obj, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=True)


# ------------------------------------------------------------------ rows

@dataclass(frozen=True)
class Row:
    """One row of the z-matrix: index, kind, atoms (0-based), GAFF types and
    class key."""

    index: int
    kind: str
    atoms: tuple
    types: tuple
    class_key: str


@dataclass(frozen=True)
class RotorGroup:
    """
    A rotor group: the central bond (0-based, sorted), the rows of every
    proper dihedral around it, the periodicity m, the reference row (the
    first row), the end-group orders (n_A, n_B) of the rule and the source of
    m ('lcm' or 'override').
    """

    bond: tuple
    rows: tuple
    m: int
    reference_row: int
    ends: tuple
    m_rule: int
    m_source: str


def _as_tuples(z_matrix):
    return {
        key: [tuple(int(x) for x in row) for row in z_matrix.get(key, [])]
        for key in Z_KEYS
    }


def gaff_topology(molecule):
    """
    The MM force field (GAFF) of the molecule as set_up_the_system builds it:
    partial charges from molecule.get_partial_charges, so no RESP (no QM).

    :param molecule:
        The molecule.

    :return:
        The MMForceFieldGenerator after create_topology.
    """

    from .mmforcefieldgenerator import MMForceFieldGenerator

    ff = MMForceFieldGenerator()
    ff.ostream.mute()
    ff.partial_charges = molecule.get_partial_charges(molecule.get_charge())
    ff.create_topology(molecule)
    return ff


DROP_RULE_NEEDS_Z_MATRIX = (
    'with drop_improper_h_dihedrals on, the rows of '
    'IMForceFieldGenerator.set_up_the_system depend on the generator (its '
    'conformer block puts the scanned dihedrals back into the z-matrix, and '
    'constraint dihedrals are kept), so they are not built here. Give the '
    'z-matrix that the database will use: run '
    'generator.set_up_the_system(molecule) and pass '
    'z_matrix=generator.roots_z_matrix[0] (or the z-matrix of the database). '
    'A given z-matrix is used as given: the setting is checked for its form '
    'only, not against the z-matrix; a library member given with other rows '
    'than its fit (drop rule off) is read as new.')


def drop_rule_on(drop_improper_h_dihedrals):
    """
    Whether a drop_improper_h_dihedrals setting switches the rule on, with
    the generator's reading (IMForceFieldGenerator._drop_rule_centre_elements):
    False or None off, True on, an element symbol or a non-empty list of them
    on, an empty list off.
    """

    flag = drop_improper_h_dihedrals
    if flag is None or isinstance(flag, (bool, np.bool_)):
        return bool(flag)
    if isinstance(flag, str):
        return True
    assert_msg_critical(
        isinstance(flag, (list, tuple, set)) and
        all(isinstance(e, str) for e in flag),
        'drop_improper_h_dihedrals must be False, True or a list of element '
        f'symbols (got {flag!r}).')
    return len(flag) > 0


def build_z_matrix(molecule, ff, drop_improper_h_dihedrals=False):
    """
    The z-matrix of a molecule without a database, as set_up_the_system
    builds it with drop_improper_h_dihedrals off (the generator's default):
    IMForceFieldGenerator.define_z_matrix_dict and the impropers of the MM
    force field. With the drop rule on it refuses (DROP_RULE_NEEDS_Z_MATRIX):
    set_up_the_system's rows then depend on the generator.

    :param molecule:
        The molecule.
    :param ff:
        The MM force field of the molecule (gaff_topology).
    :param drop_improper_h_dihedrals:
        The generator setting; only an off value is accepted.

    :return:
        The z-matrix dict of 0-based tuples.
    """

    from .imforcefieldgenerator import IMForceFieldGenerator

    assert_msg_critical(not drop_rule_on(drop_improper_h_dihedrals),
                        'build_z_matrix: ' + DROP_RULE_NEEDS_Z_MATRIX)
    # define_z_matrix_dict uses the molecule only (no generator state)
    z_matrix = IMForceFieldGenerator.define_z_matrix_dict(None, molecule)
    z_matrix['impropers'] = list(ff.impropers.keys())
    return _as_tuples(z_matrix)


def ring_bond_flags(bonds):
    """RowDescription's ring test: {sorted bond: True if it is a ring bond}."""

    from .imrowdescription import RowDescription

    bonds = [tuple(int(a) for a in b) for b in bonds]
    flags = RowDescription._ring_bond_flags(bonds) if bonds else []
    return {tuple(sorted(b)): bool(f) for b, f in zip(bonds, flags)}


# ------------------------------------------------------------------ periodicity

def end_group_order(bonds, labels, a, b, sp2=None):
    """
    The order n of the rotation axis of the end group on the side of atom a
    of the bond (a, b), from the bond graph (a topological rule):

        - k = the number of neighbours of a other than b;
        - n = 3 if k = 3 and the three branches of a are equivalent under a
          rotation (an automorphism of the end group that fixes a and permutes
          the three neighbours cyclically): methyl, CF3, tert-butyl;
        - n = 2 if k = 2, a is sp2-like (RowDescription._atom_types: trigonal)
          and the two branches are equivalent: phenyl, a para-substituted
          ring, NO2, a planar NH2;
        - n = 1 otherwise: vinyl, an ortho- or meta-substituted ring, a lone
          hydrogen, a linear end, a pyramidal NH2.

    :param bonds:
        The bonds (0-based atom pairs) of the z-matrix.
    :param labels:
        The element labels of the atoms.
    :param a, b:
        The atoms of the bond; the end group is on the side of a.
    :param sp2:
        Optional {atom: bool} of sp2-like atoms (default:
        RowDescription._atom_types).

    :return:
        The order n (1, 2 or 3).
    """

    import networkx as nx
    from networkx.algorithms import isomorphism

    labels = [str(x) for x in labels]
    neighbours = {i: set() for i in range(len(labels))}
    for i, j in bonds:
        neighbours[int(i)].add(int(j))
        neighbours[int(j)].add(int(i))
    others = sorted(neighbours[a] - {b})
    k = len(others)
    if k not in (2, 3):
        return 1
    if k == 2:
        if sp2 is None:
            from .imrowdescription import RowDescription
            sp2 = RowDescription._atom_types(
                [tuple(int(x) for x in bd) for bd in bonds], labels)['sp2']
        if not sp2[a]:
            return 1

    # the end group: every atom reached from a without crossing a-b
    group, front = {a}, {a}
    while front:
        front = {y for x in front for y in neighbours[x]
                 if not (x == a and y == b)} - group
        group |= front
    if b in group:
        # a ring bond: no end group of its own
        return 1

    def graph(shift):
        g = nx.Graph()
        for x in group:
            role = 'axis' if x == a else 'none'
            if x in others:
                role = f'slot{(others.index(x) - shift) % k}'
            g.add_node(x, element=labels[x], role=role)
        for x in group:
            for y in neighbours[x]:
                if y in group and x < y:
                    g.add_edge(x, y)
        return g

    # an isomorphism g0 -> g1 maps others[i] (slot i in g0) to the atom with
    # slot i in g1, which is others[i + 1]: a cyclic rotation fixing a
    matcher = isomorphism.GraphMatcher(
        graph(0), graph(1),
        node_match=lambda x, y: (x['element'] == y['element'] and
                                 x['role'] == y['role']))
    return k if matcher.is_isomorphic() else 1


# ------------------------------------------------------------------ identity

def _rdkit_graph(labels, bonds, coordinates_angstrom=None):
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    mol = Chem.RWMol()
    for label in labels:
        atom = Chem.Atom(str(label).strip().capitalize())
        atom.SetNoImplicit(True)
        mol.AddAtom(atom)
    for i, j in bonds:
        mol.AddBond(int(i), int(j), Chem.BondType.SINGLE)
    if coordinates_angstrom is not None:
        conf = Chem.Conformer(len(labels))
        for i, xyz in enumerate(coordinates_angstrom):
            conf.SetAtomPosition(i, Point3D(*(float(x) for x in xyz)))
        mol.AddConformer(conf, assignId=True)
    out = mol.GetMol()
    out.UpdatePropertyCache(strict=False)
    return out


def rdkit_available():
    """True if RDKit can be imported (the member rule needs it)."""

    try:
        import rdkit  # noqa: F401
    except ImportError:
        return False
    return True


def ordered_identity(labels, bonds):
    """
    The ordered bond graph of the member rule ordered_graph_stereo: the
    sha256 of the canonical JSON of the element of every atom in atom order
    and the sorted set of bonds (0-based pairs).

    :return:
        {'ordered_graph_sha256', 'n_atoms', 'n_bonds'}.
    """

    pairs = sorted({tuple(sorted((int(i), int(j)))) for i, j in bonds})
    text = canonical_json({'labels': [str(x) for x in labels],
                           'bonds': [list(p) for p in pairs]})
    return {
        'ordered_graph_sha256': hashlib.sha256(text.encode('ascii')).hexdigest(),
        'n_atoms': len(labels),
        'n_bonds': len(pairs),
    }


def stereo_smiles(labels, bonds, coordinates_bohr, charge=0):
    """
    The stereo part of the member identity: RDKit's canonical isomeric
    SMILES of the molecule with the given bonds, the bond orders from
    rdDetermineBonds.DetermineBondOrders and the stereo from the 3D
    coordinates. None if RDKit is missing or cannot assign bond orders.
    """

    if not rdkit_available():
        return None
    from rdkit import Chem
    from rdkit.Chem import rdDetermineBonds

    angstrom = [[float(x) * BOHR_IN_ANGSTROM for x in xyz]
                for xyz in coordinates_bohr]
    mol = _rdkit_graph(labels, bonds, angstrom)
    try:
        rdDetermineBonds.DetermineBondOrders(mol, charge=int(charge))
        Chem.AssignStereochemistryFrom3D(mol)
        return Chem.MolToSmiles(mol, isomericSmiles=True)
    except Exception:  # noqa: BLE001 - RDKit raises several types
        return None


def graph_key(labels, bonds):
    """
    The unordered bond-graph key: RDKit's canonical SMILES (no stereo) of the
    heavy atoms with their hydrogen counts and single bonds. Equal for the
    same molecule in any atom order. None without RDKit.
    """

    if not rdkit_available():
        return None
    from rdkit import Chem

    mol = _rdkit_graph(labels, bonds)
    graph = Chem.RWMol()
    index = {}
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1:
            continue
        new = Chem.Atom(atom.GetAtomicNum())
        new.SetNoImplicit(True)
        new.SetNumExplicitHs(
            sum(1 for n in atom.GetNeighbors() if n.GetAtomicNum() == 1))
        index[atom.GetIdx()] = graph.AddAtom(new)
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if i in index and j in index:
            graph.AddBond(index[i], index[j], Chem.BondType.SINGLE)
    out = graph.GetMol()
    out.UpdatePropertyCache(strict=False)
    return Chem.MolToSmiles(out, isomericSmiles=False)


# ------------------------------------------------------------------ assignment

class Assignment:
    """
    The class assignment of one molecule (module docstring).

    Instance variables
        - labels, gaff_types: per atom.
        - z_matrix: {'bonds', 'angles', 'dihedrals', 'impropers'} of 0-based
          tuples, VeloxChem's row order.
        - rows: one Row per z-matrix row.
        - rotatable_bonds: the rotatable bonds of the rotor groups (0-based,
          sorted pairs): the given ones (assign_classes(...,
          rotatable_bonds=...)) or those of the MM force field.
        - rotors: the RotorGroup list, sorted by bond.
        - identity: the member identity (ordered_graph_sha256, n_atoms,
          n_bonds, stereo_smiles, graph_key).
        - coordinates_bohr: the geometry the identity was made from.
        - charge: the molecular charge.
        - settings: the settings that decided the rows and rotors
          (assign_classes: 'z_matrix' 'set_up_the_system' or 'given', for a
          given one 'z_matrix_is_default', 'drop_improper_h_dihedrals',
          'rotor_overrides'; with given rotatable bonds also
          'rotatable_bonds' 'given', 'rotatable_bonds_mm' (the MM force
          field's) and 'rotatable_bonds_are_mm').
        - warnings: warnings of the assignment (given rotatable bonds that
          are not rotatable in the MM force field, or without proper rows);
          not part of the sha256.
        - sha256: the sha256 of the canonical content (to_dict without the
          coordinates).
    """

    def __init__(self, labels, gaff_types, z_matrix, rotatable_bonds,
                 coordinates_bohr, charge=0, rotor_overrides=None,
                 settings=None, warnings=None):
        """
        Initializes the assignment from the typing and the z-matrix. Use
        assign_classes(molecule) to type a molecule.

        :param labels:
            The element labels.
        :param gaff_types:
            The GAFF type of every atom.
        :param z_matrix:
            The z-matrix dict.
        :param rotatable_bonds:
            The rotatable bonds (0-based pairs): those of the MM force field,
            or the driver's (the generator's after exclude_rot_bonds).
        :param coordinates_bohr:
            The coordinates (bohr), used by the member identity only.
        :param charge:
            The molecular charge (for the bond orders of the stereo SMILES).
        :param rotor_overrides:
            Optional {bond (0-based pair): m} that replaces the periodicity
            rule for these rotor bonds.
        :param settings:
            Optional dict of the settings that made the z-matrix (recorded).
        :param warnings:
            Optional warnings of the assignment (stage S4, S3 Verifier L-a:
            given rotatable bonds that are not rotatable in the MM force
            field or have no proper rows); reported by the library, not part
            of the sha256.
        """

        self.labels = [str(x) for x in labels]
        self.gaff_types = [str(x) for x in gaff_types]
        assert_msg_critical(
            len(self.labels) == len(self.gaff_types),
            'Assignment: one GAFF type per atom is needed.')
        self.z_matrix = _as_tuples(z_matrix)
        self.rotatable_bonds = sorted(
            {tuple(sorted((int(i), int(j)))) for i, j in rotatable_bonds})
        self.coordinates_bohr = np.array(coordinates_bohr,
                                         dtype=float).reshape(-1, 3)
        self.charge = int(round(float(charge)))
        self.settings = dict(settings or {})
        self.warnings = [str(w) for w in (warnings or [])]

        self.rows = []
        for key in Z_KEYS:
            kind = KIND_OF_Z_KEY[key]
            for atoms in self.z_matrix[key]:
                types = tuple(self.gaff_types[a] for a in atoms)
                self.rows.append(Row(len(self.rows), kind, tuple(atoms), types,
                                     class_key(kind, types)))

        self._bond_rows = {
            tuple(sorted(r.atoms)): r.index for r in self.rows
            if r.kind == 'bond'
        }
        self.rotor_overrides = self._check_overrides(rotor_overrides)
        self.rotors = self._rotor_groups()

        bonds = [list(b) for b in self.z_matrix['bonds']]
        self.identity = ordered_identity(self.labels, bonds)
        self.identity['stereo_smiles'] = stereo_smiles(
            self.labels, bonds, self.coordinates_bohr, self.charge)
        self.identity['graph_key'] = graph_key(self.labels, bonds)
        self.identity['rdkit'] = rdkit_available()

        self.sha256 = hashlib.sha256(
            canonical_json(self.to_dict()).encode('ascii')).hexdigest()

    # -------------------------------------------------------------- counts

    @property
    def n_rows(self):
        return len(self.rows)

    @property
    def n_atoms(self):
        return len(self.labels)

    @property
    def class_keys(self):
        """The class keys in the order of first appearance."""

        seen = []
        for row in self.rows:
            if row.class_key not in seen:
                seen.append(row.class_key)
        return seen

    def counts(self):
        return {kind: sum(r.kind == kind for r in self.rows) for kind in KINDS}

    def rows_of(self, key):
        return [r.index for r in self.rows if r.class_key == key]

    def bond_row(self, bond):
        """The row index of a bond (0-based pair)."""

        want = tuple(sorted(int(a) for a in bond))
        assert_msg_critical(want in self._bond_rows,
                            f'Assignment: {want} is not a bond row.')
        return self._bond_rows[want]

    # -------------------------------------------------------------- rotors

    def _check_overrides(self, overrides):
        out = {}
        for bond, m in (overrides or {}).items():
            pair = tuple(sorted(int(a) for a in bond))
            assert_msg_critical(
                len(pair) == 2 and pair[0] != pair[1],
                f'Assignment: rotor override {bond} is not an atom pair.')
            assert_msg_critical(
                int(m) == m and int(m) >= 1,
                f'Assignment: the periodicity of rotor {pair} must be an '
                f'integer >= 1, not {m}.')
            out[pair] = int(m)
        return out

    def _rotor_groups(self):
        start = len(self.z_matrix['bonds']) + len(self.z_matrix['angles'])
        ring = ring_bond_flags(self.z_matrix['bonds'])
        from .imrowdescription import RowDescription
        sp2 = RowDescription._atom_types(self.z_matrix['bonds'],
                                         self.labels)['sp2']
        groups = []
        skipped = []
        for bond in self.rotatable_bonds:
            rows = tuple(
                start + r for r, d in enumerate(self.z_matrix['dihedrals'])
                if tuple(sorted((d[1], d[2]))) == bond)
            if not rows or ring.get(bond, True):
                skipped.append(list(bond))
                continue
            a, b = bond
            ends = (end_group_order(self.z_matrix['bonds'], self.labels, a, b,
                                    sp2),
                    end_group_order(self.z_matrix['bonds'], self.labels, b, a,
                                    sp2))
            m_rule = math.lcm(*ends)
            if bond in self.rotor_overrides:
                m, source = self.rotor_overrides[bond], 'override'
            else:
                m, source = m_rule, 'lcm'
            groups.append(
                RotorGroup(bond, rows, int(m), int(rows[0]), ends, int(m_rule),
                           source))
        # S3 Verifier L-a (stage S4): never skipped silently (given bonds are
        # checked before, check_given_rotatable_bonds)
        if skipped and self.settings.get('rotatable_bonds') != 'given':
            self.warnings.append(
                f'rotatable bonds {skipped} of the MM force field are ring '
                'bonds, not bond rows, or have no proper dihedral rows: they '
                'get no rotor group')
        unknown = sorted(set(self.rotor_overrides) - {g.bond for g in groups})
        assert_msg_critical(
            not unknown,
            f'Assignment: rotor overrides {unknown} are not rotor groups '
            '(rotatable non-ring bonds with proper dihedral rows) of the '
            'molecule.')
        return groups

    # -------------------------------------------------------------- couplings

    def candidate_angle_rows(self, group):
        """The angle rows at an end of the rotor bond that contain it."""

        a, b = group.bond
        return [
            r.index for r in self.rows if r.kind == 'angle' and
            r.atoms[1] in (a, b) and {a, b} <= set(r.atoms)
        ]

    def rotor_class(self, group):
        """The class key of the bond row of a rotor group."""

        return self.rows[self.bond_row(group.bond)].class_key

    def rotor_entries(self, kinds=ROTOR_KINDS, two_rotor_mode='cos'):
        """
        The rotor coupling entries in the study's order: with two_rotor_mode
        'cos' first one directed two_rotor entry per ordered pair of rotor
        groups; otherwise one per unordered pair (i < j); then per rotor
        group its rotor_angle entries and its rotor_bond entry.

        :return:
            A list of dicts {'kind', 'rotors' | 'rotor' (+ 'row'),
            'context'}.
        """

        assert_msg_critical(two_rotor_mode in TWO_ROTOR_MODES,
                            f'Assignment: unknown two-rotor mode {two_rotor_mode}')
        groups = list(self.rotors)
        out = []
        if 'two_rotor' in kinds:
            if two_rotor_mode == 'cos':
                for first in groups:
                    for second in groups:
                        if first is second:
                            continue
                        out.append({
                            'kind': 'two_rotor',
                            'rotors': [list(first.bond), list(second.bond)],
                            'context': (f'two_rotor_cos:{self.rotor_class(first)}'
                                        f'|{self.rotor_class(second)}'),
                            'mode': 'cos',
                        })
            else:
                for i in range(len(groups)):
                    for j in range(i + 1, len(groups)):
                        keys = sorted((self.rotor_class(groups[i]),
                                       self.rotor_class(groups[j])))
                        out.append({
                            'kind': 'two_rotor',
                            'rotors': [list(groups[i].bond),
                                       list(groups[j].bond)],
                            'context': 'two_rotor:' + '|'.join(keys),
                            'mode': two_rotor_mode,
                        })
        for group in groups:
            if 'rotor_angle' in kinds:
                for r in self.candidate_angle_rows(group):
                    out.append({
                        'kind': 'rotor_angle',
                        'rotor': list(group.bond),
                        'row': list(self.rows[r].atoms),
                        'context': (f'rotor_angle:{self.rotor_class(group)}|'
                                    f'{self.rows[r].class_key}'),
                    })
            if 'rotor_bond' in kinds:
                out.append({
                    'kind': 'rotor_bond',
                    'rotor': list(group.bond),
                    'context': f'rotor_bond:{self.rotor_class(group)}',
                })
        return out

    def adjacent_bond_rows(self, group):
        """
        The bond rows next to the rotor bond of a group: every other bond of
        either end atom, in row order (the role adj_bond of the study's
        msi_family.junction_i5.junction_rows).
        """

        a, b = group.bond
        return [
            r.index for r in self.rows if r.kind == 'bond' and
            set(r.atoms) != {a, b} and (a in r.atoms or b in r.atoms)
        ]

    def heavy_degrees(self):
        """The number of non-hydrogen neighbours of every atom (z-matrix
        bonds; msi_family.features_i5.MolGraph.heavy_degree)."""

        out = [0] * len(self.labels)
        for i, j in self.z_matrix['bonds']:
            i, j = int(i), int(j)
            out[i] += int(self.labels[j] != 'H')
            out[j] += int(self.labels[i] != 'H')
        return out

    def shift_row_features(self, row):
        """
        The row features of a bond row that a rotor_shift strength may read
        (SHIFT_ROW_FEATURES): hd_lo_b, the smaller heavy degree of its two
        atoms (msi_family.features_i5.row_features 'hd_lo').
        """

        degrees = self.heavy_degrees()
        atoms = self.rows[row].atoms
        return {'hd_lo_b': float(min(degrees[int(a)] for a in atoms))}

    def shift_entries(self, harmonic):
        """
        The rotor_shift (K2) entries: per rotor group whose periodicity m
        divides the harmonic h, one entry per bond row next to the rotor bond
        (adjacent_bond_rows), in the order of the groups and then of the
        rows. A group whose m does not divide h gets none (at such a rotor a
        model with h would tell apart tau and tau + 2 pi/m, which are one
        structure; the study's junction_i5.check_harmonic refuses it):
        shift_skipped names those groups.

        :param harmonic:
            The harmonic h of the kind (an integer >= 1).

        :return:
            A list of dicts {'kind', 'rotor', 'row' (the atoms of the bond
            row), 'harmonic', 'context', 'row_features'}.
        """

        h = int(harmonic)
        assert_msg_critical(h >= 1 and h == harmonic,
                            f'Assignment: the harmonic {harmonic} of '
                            'rotor_shift must be an integer >= 1')
        out = []
        for group in self.rotors:
            if h % int(group.m):
                continue
            for r in self.adjacent_bond_rows(group):
                out.append({
                    'kind': 'rotor_shift',
                    'rotor': list(group.bond),
                    'row': list(self.rows[r].atoms),
                    'harmonic': h,
                    'context': (f'rotor_shift:{self.rotor_class(group)}|'
                                f'{self.rows[r].class_key}'),
                    'row_features': self.shift_row_features(r),
                })
        return out

    def shift_skipped(self, harmonic):
        """The rotor bonds whose periodicity m does not divide the harmonic
        of rotor_shift (they get no entry; shift_entries)."""

        return [list(g.bond) for g in self.rotors if int(harmonic) % int(g.m)]

    def rotor_substituents(self, group):
        """
        ({a: atoms, b: atoms}) the neighbours of either end atom of the rotor
        bond (a, b) without the bond itself, sorted (z-matrix bonds).
        """

        a, b = (int(x) for x in group.bond)
        out = {a: set(), b: set()}
        for i, j in self.z_matrix['bonds']:
            for p, q in ((int(i), int(j)), (int(j), int(i))):
                if p in out and {p, q} != {a, b}:
                    out[p].add(q)
        return {end: sorted(atoms) for end, atoms in out.items()}

    def rotation_group_ok(self, group):
        """
        True if the rotation-shift law s = A cos(phi) + B cos(2 phi) has the
        symmetry of the rotor: m is 1 or 2 and either end has one or two
        substituents (planar ends: torsions to the two substituents of an end
        differ by pi).
        """

        return (int(group.m) in (1, 2) and all(
            len(atoms) in (1, 2)
            for atoms in self.rotor_substituents(group).values()))

    def rotation_entries(self):
        """
        The rotation_shift entries: per rotor group that rotation_group_ok
        accepts, one entry per bond and angle row next to the rotor bond (the
        roles ROTATION_ROLES), in the order of the groups and then of the
        rows. rotation_skipped names the other groups.

        The feature side relates the row to the group's reference torsion
        phi: the row's own torsion is phi (+1) or phi + pi (-1), so that
        cos(own torsion) = side cos(phi). The own torsion of a row runs
        between two atoms, one per end: the row's substituent at its end
        (roles bond and angle) or that end's main substituent (roles axis and
        opposite), and the main substituent of the other end. The main
        substituent of an end is its only one, or the only heavy one of two;
        an end with two heavy or two light substituents has none, and side is
        0 (the two torsions differ by pi: cos(phi) does not tell them apart,
        cos(2 phi) is the same for both).

        :return:
            A list of dicts {'kind', 'rotor', 'row' (the atoms of the row),
            'role', 'context', 'row_features' {'side'}}.
        """

        out = []
        for group in self.rotors:
            if not self.rotation_group_ok(group):
                continue
            a, b = (int(x) for x in group.bond)
            subs = self.rotor_substituents(group)
            reference = [int(x) for x in self.rows[group.reference_row].atoms]
            if reference[1] != a:
                reference = reference[::-1]
            first = {a: reference[0], b: reference[3]}

            def main(end):
                if len(subs[end]) == 1:
                    return subs[end][0]
                heavy = [x for x in subs[end] if self.labels[x] != 'H']
                return heavy[0] if len(heavy) == 1 else None

            def side(at_a, at_b):
                if at_a is None or at_b is None:
                    return 0.0
                same = (at_a == first[a]) == (at_b == first[b])
                return 1.0 if same else -1.0

            for row in self.rows:
                atoms = [int(x) for x in row.atoms]
                own = {a: main(a), b: main(b)}
                if row.kind == 'bond':
                    shared = [x for x in atoms if x in (a, b)]
                    if len(shared) == 2:
                        role = 'axis'
                    elif len(shared) == 1:
                        role = 'bond'
                        own[shared[0]] = [x for x in atoms
                                          if x != shared[0]][0]
                    else:
                        continue
                elif row.kind == 'angle' and atoms[1] in (a, b):
                    end = atoms[1]
                    arms = [x for x in (atoms[0], atoms[2])
                            if x not in (a, b)]
                    if len(arms) == 1:
                        role = 'angle'
                        own[end] = arms[0]
                    else:
                        role = 'opposite'
                else:
                    continue
                out.append({
                    'kind': 'rotation_shift',
                    'rotor': [a, b],
                    'row': atoms,
                    'role': role,
                    'context': (f'rotation_shift:{role}:'
                                f'{self.rotor_class(group)}|{row.class_key}'),
                    'row_features': {'side': side(own[a], own[b])},
                })
        return out

    def rotation_skipped(self):
        """The rotor bonds without rotation_shift entries
        (rotation_group_ok)."""

        return [list(g.bond) for g in self.rotors
                if not self.rotation_group_ok(g)]

    # -------------------------------------------------------------- CH3 groups

    def _torsion(self, *atoms):
        """The torsion (radian) of four atoms at the typing geometry."""

        x = np.asarray(self.coordinates_bohr, dtype=float).reshape(-1, 3)
        i, j, k, l = (x[int(a)] for a in atoms)
        axis = (k - j) / np.linalg.norm(k - j)
        v, w = (u - (u @ axis) * axis for u in (i - j, l - k))
        return math.atan2(float(np.cross(axis, v) @ w), float(v @ w))

    def methyl_groups(self):
        """
        The CH3 groups whose neighbour X has further neighbours Y, in the
        order of the carbon atoms.

        :return:
            A list of dicts: 'carbon', 'hydrogens' (3), 'neighbour' (X),
            'others' (the atoms Y), 'types' (the angle classes C-X-Y,
            sorted), 'rotor' (the RotorGroup of the bond C-X, or None),
            'steps' ({(H, Y): the ideal offset of the torsion H-C-X-Y from
            the group's reference torsion in steps of 60 deg, 0 to 5}, or
            None), 'problem' (why the group can not get a law, or None) and
            'crowded_by' (the heavy atoms that crowd it, methyl_crowding).
        """

        near = [[] for _ in self.labels]
        for i, j in self.z_matrix['bonds']:
            near[int(i)].append(int(j))
            near[int(j)].append(int(i))
        rotors = {tuple(g.bond): g for g in self.rotors}
        out = []
        for carbon, atoms in enumerate(near):
            hydrogens = sorted(a for a in atoms if self.labels[a] == 'H')
            if (self.labels[carbon] != 'C' or len(atoms) != 4 or
                    len(hydrogens) != 3):
                continue
            x = [a for a in atoms if a not in hydrogens][0]
            others = sorted(a for a in near[x] if a != carbon)
            if not others:
                continue
            group = rotors.get(tuple(sorted((carbon, x))))
            steps, problem = None, None
            if group is None:
                problem = 'its bond has no rotor group'
            elif int(group.m) % 3:
                problem = (f'its rotor has the periodicity {group.m}, not a '
                           'multiple of 3')
            else:
                start = self._torsion(*self.rows[group.reference_row].atoms)
                steps = {(h, y): round(math.degrees(
                    self._torsion(h, carbon, x, y) - start) /
                    METHYL_STEP_DEG) % 6 for h in hydrogens for y in others}
                if (any(sorted((steps[h, y] - steps[hydrogens[0], y]) % 6
                               for h in hydrogens) != [0, 2, 4]
                        for y in others) or
                        len({steps[hydrogens[0], y] for y in others}) !=
                        len(others)):
                    steps = None
                    problem = ('the typing geometry is too distorted to '
                               'order its torsions')
            out.append({
                'carbon': carbon, 'hydrogens': hydrogens, 'neighbour': x,
                'others': others,
                'types': sorted({self._methyl_type(carbon, x, y)
                                 for y in others}),
                'rotor': group, 'steps': steps, 'problem': problem,
                'crowded_by': self.methyl_crowding(carbon, x, near)})
        return out

    def _methyl_type(self, carbon, x, y):
        return class_key('angle', [self.gaff_types[a] for a in (carbon, x, y)])

    def methyl_crowding(self, carbon, x, near):
        """
        The heavy atoms Z three bonds from the carbon of a CH3 group (C-X-Y-Z)
        that stand cis to it at the typing geometry (|torsion| below
        METHYL_CIS_DEG) and are close to its hydrogens: Z has four neighbours
        (CH3 against CH3 or CH2R, as in cis-2-butene and o-xylene), or X and Y
        have three neighbours each and Z is not terminal, or Z is heavier than
        fluorine. The turn of such a group depends on more than the torsions
        about its own bond.
        """

        out = set()
        for y in near[x]:
            if y == carbon:
                continue
            for z in near[y]:
                if (z in (x, carbon) or self.labels[z] == 'H' or
                        abs(self._torsion(carbon, x, y, z)) >=
                        math.radians(METHYL_CIS_DEG)):
                    continue
                if (len(near[z]) >= 4 or
                        (len(near[x]) == len(near[y]) == 3 and
                         len(near[z]) > 1) or
                        self.labels[z] not in ('B', 'C', 'N', 'O', 'F')):
                    out.add(z)
        return sorted(out)

    def methyl_entries(self):
        """
        The methyl_shift entries: per CH3 group (methyl_groups, without those
        with a problem), row at it and angle class C-X-Y one entry, in the
        order of the groups, then of the rows, then of the classes.

        The shift of a row is the sum over its torsions H-C-X-Y of one
        function f of the entry's role and angle class. A row with H or Y
        among its atoms has the torsions of these atoms only (CH, XCH, HCH:
        its own hydrogens and every Y; XY, CXY, YXY: every hydrogen and its
        own Y), CX has all. Each torsion is the group's reference torsion phi
        plus an ideal offset theta (a multiple of 60 deg), so the sum is

            sum_k c_k [cos_k cos(k phi) - sin_k sin(k phi)],  k = 1, 2, 3

        with the row features cos_k = sum cos(k theta), sin_k = sum
        sin(k theta).

        Two CH3 groups on one bond (ethane): the rows of X are those of the
        other group's hydrogens and get their entries from it; the bond C-X
        gets them from the first group only.

        :return:
            A list of dicts {'kind', 'rotor', 'carbon', 'row' (the atoms of
            the row), 'role', 'context', 'row_features'}.
        """

        out = []
        groups = [g for g in self.methyl_groups() if g['problem'] is None]
        carbons = {g['carbon'] for g in groups}
        for item in groups:
            carbon, x = item['carbon'], item['neighbour']
            hydrogens, others = set(item['hydrogens']), set(item['others'])
            pair = x in carbons
            for row in self.rows:
                if row.kind not in ('bond', 'angle'):
                    continue
                atoms = [int(a) for a in row.atoms]
                role = self._methyl_role(atoms, carbon, x, hydrogens, others)
                if role is None or (pair and (
                        role in ('XY', 'CXY', 'YXY') or
                        (role == 'CX' and x < carbon))):
                    continue
                own_h = sorted(hydrogens & set(atoms)) or item['hydrogens']
                own_y = sorted(others & set(atoms)) or item['others']
                by_type = {}
                for y in own_y:
                    by_type.setdefault(self._methyl_type(carbon, x, y),
                                       []).append(y)
                for key, ys in sorted(by_type.items()):
                    theta = [math.radians(METHYL_STEP_DEG *
                                          item['steps'][h, y])
                             for h in own_h for y in ys]
                    features = {}
                    for name, function in (('cos', math.cos),
                                           ('sin', math.sin)):
                        for k in (1, 2, 3):
                            # + 0.0: no negative zero in the key
                            features[f'{name}{k}'] = round(
                                sum(function(k * t) for t in theta), 12) + 0.0
                    out.append({
                        'kind': 'methyl_shift',
                        'rotor': sorted((carbon, x)),
                        'carbon': carbon,
                        'row': atoms,
                        'role': role,
                        'context': f'methyl_shift:{role}:{key}',
                        'row_features': features,
                    })
        return out

    @staticmethod
    def _methyl_role(atoms, carbon, x, hydrogens, others):
        """The role of a bond or angle row at a CH3 group, or None."""

        n_h, n_y = (sum(a in s for a in atoms) for s in (hydrogens, others))
        if len(atoms) == 2:
            if carbon in atoms:
                return 'CH' if n_h else 'CX'
            return 'XY' if x in atoms and n_y else None
        if atoms[1] == carbon:
            return 'HCH' if n_h == 2 else 'XCH'
        if atoms[1] == x:
            return 'YXY' if n_y == 2 else 'CXY'
        return None

    def pair_rows(self, relations=RELATIONS):
        """
        [(relation, target Row, partner Row)] of every pair of rows for the
        relations, in the order of relations, then of the target row, then of
        the partner row.
        """

        unknown = sorted(set(relations) - set(RELATIONS))
        assert_msg_critical(not unknown,
                            f'Assignment: unknown pair relations {unknown}')
        bonds = [r for r in self.rows if r.kind == 'bond']
        angles = [r for r in self.rows if r.kind == 'angle']
        bonds_of_atom, angles_of_centre, bond_of = {}, {}, {}
        for row in bonds:
            bond_of[frozenset(row.atoms)] = row
            for atom in row.atoms:
                bonds_of_atom.setdefault(atom, []).append(row)
        for row in angles:
            angles_of_centre.setdefault(row.atoms[1], []).append(row)
        arms = []
        for row in angles:
            i, j, k = row.atoms
            for arm in (frozenset((i, j)), frozenset((j, k))):
                if arm in bond_of:
                    arms.append((row, bond_of[arm]))

        def same_centre_one_arm(a, b):
            if a.index == b.index or a.atoms[1] != b.atoms[1]:
                return False
            common = {a.atoms[0], a.atoms[2]} & {b.atoms[0], b.atoms[2]}
            return len(common) == 1

        out = []
        for relation in relations:
            if relation == 'bb':
                found = [(a, b) for a in bonds for atom in a.atoms
                         for b in bonds_of_atom[atom] if b.index != a.index]
            elif relation == 'ab':
                found = list(arms)
            elif relation == 'ba':
                found = [(bond, angle) for angle, bond in arms]
            else:
                found = [(a, b) for a in angles
                         for b in angles_of_centre[a.atoms[1]]
                         if same_centre_one_arm(a, b)]
            unique = {(a.index, b.index): (a, b) for a, b in found}
            out += [(relation, a, b) for _, (a, b) in sorted(unique.items())]
        return out

    def pair_entries(self, relations=RELATIONS):
        """
        The pair coupling entries: {'kind': 'pair', 'relation', 'rows' (atoms
        of the target and the partner row), 'row_indices', 'context'}.
        """

        return [{
            'kind': 'pair',
            'relation': relation,
            'rows': [list(a.atoms), list(b.atoms)],
            'row_indices': [a.index, b.index],
            'context': f'pair:{relation}:{a.class_key}|{b.class_key}',
        } for relation, a, b in self.pair_rows(relations)]

    # -------------------------------------------------------------- content

    def to_dict(self):
        """The canonical content (the sha256 is taken over it)."""

        return {
            'labels': list(self.labels),
            'gaff_types': list(self.gaff_types),
            'charge': self.charge,
            'z_matrix': {k: [list(r) for r in v]
                         for k, v in self.z_matrix.items()},
            'class_keys': [r.class_key for r in self.rows],
            'rotatable_bonds': [list(b) for b in self.rotatable_bonds],
            'rotors': [{
                'bond': list(g.bond),
                'rows': list(g.rows),
                'm': g.m,
                'reference_row': g.reference_row,
                'ends': list(g.ends),
                'm_rule': g.m_rule,
                'm_source': g.m_source,
            } for g in self.rotors],
            'couplings': {
                'rotor_cos': self.rotor_entries(ROTOR_KINDS, 'cos'),
                'two_rotor_pairs': self.rotor_entries(('two_rotor',), 'off'),
                'pair': self.pair_entries(RELATIONS),
            },
            'identity': dict(self.identity),
            'settings': dict(self.settings),
        }


def check_given_rotatable_bonds(bonds, z_matrix, mm_bonds):
    """
    Checks given rotatable bonds against the rows (S3 Verifier L-a): refused
    if a bond is not a bond row of the z-matrix (for example 1-based indices
    by mistake) or is a ring bond (it cannot be a rotor group); a warning
    for a bond that is not rotatable in the MM force field (a double bond
    becomes a free rotor group) and for a bond without proper rows (no rotor
    group). Never ignored silently.

    :param bonds:
        The given bonds (sorted 0-based pairs, given_rotatable_bonds).
    :param z_matrix:
        The z-matrix (0-based tuples).
    :param mm_bonds:
        The rotatable bonds of the MM force field (sorted 0-based pairs).

    :return:
        The warnings (list of text).
    """

    rows = {tuple(sorted(b)) for b in z_matrix['bonds']}
    ring = ring_bond_flags(z_matrix['bonds'])
    central = {tuple(sorted((d[1], d[2]))) for d in z_matrix['dihedrals']}
    not_rows = [list(b) for b in bonds if tuple(b) not in rows]
    assert_msg_critical(
        not not_rows,
        f'assign_classes: the rotatable bonds {not_rows} are not bond rows of '
        'the z-matrix (0-based atom pairs are needed; the MM force field '
        'lists them 1-based)')
    in_ring = [list(b) for b in bonds if ring.get(tuple(b), False)]
    assert_msg_critical(
        not in_ring,
        f'assign_classes: the rotatable bonds {in_ring} are ring bonds; a '
        'ring bond cannot be a rotor group')
    warnings = []
    mm = {tuple(sorted(b)) for b in mm_bonds}
    extra = [list(b) for b in bonds if tuple(b) not in mm]
    if extra:
        warnings.append(
            f'rotatable bonds {extra} were given that the MM force field '
            'does not count as rotatable: they become rotor groups (free '
            'rotors)')
    no_rows = [list(b) for b in bonds if tuple(b) not in central]
    if no_rows:
        warnings.append(
            f'rotatable bonds {no_rows} have no proper dihedral rows in the '
            'z-matrix: they get no rotor group')
    return warnings


def given_rotatable_bonds(rotatable_bonds, n_atoms):
    """
    The given rotatable bonds as sorted 0-based pairs (sorted, no
    duplicates); refused unless every entry is a pair of two different atom
    indices of the molecule (check_given_rotatable_bonds then checks them
    against the rows).

    :param rotatable_bonds:
        0-based atom pairs, e.g. IMForceFieldGenerator.all_rotatable_bonds
        after set_up_the_system (the MM force field's rotatable bonds without
        those of exclude_rot_bonds).
    :param n_atoms:
        The number of atoms.

    :return:
        The list of sorted pairs (tuples).
    """

    out = set()
    for bond in rotatable_bonds:
        try:
            atoms = [a for a in bond]
            ok = (len(atoms) == 2 and
                  all(isinstance(a, (int, np.integer)) for a in atoms))
        except TypeError:
            ok = False
        pair = tuple(sorted(int(a) for a in atoms)) if ok else ()
        assert_msg_critical(
            ok and pair[0] != pair[1] and pair[0] >= 0 and pair[1] < n_atoms,
            f'assign_classes: the rotatable bond {bond!r} is not a pair of '
            f'two 0-based atom indices of the molecule ({n_atoms} atoms).')
        out.add(pair)
    return sorted(out)


def assign_classes(molecule, rotor_overrides=None, z_matrix=None,
                   drop_improper_h_dihedrals=False, rotatable_bonds=None):
    """
    Types a molecule and returns its class assignment (module docstring).
    No QM: the partial charges come from molecule.get_partial_charges.

    :param molecule:
        The molecule.
    :param rotor_overrides:
        Optional {bond (0-based pair): m}.
    :param z_matrix:
        Optional z-matrix dict, used as given: the generator's
        roots_z_matrix[0] after set_up_the_system, or a database's. Default:
        the z-matrix that set_up_the_system builds without a database with
        drop_improper_h_dihedrals off. A given z-matrix is compared with that
        default (settings['z_matrix_is_default']): only with the default rows
        does a library keep a member's fitted rotor entries.
    :param drop_improper_h_dihedrals:
        The setting of IMForceFieldGenerator (default False). Its form is
        always checked (drop_rule_on: False, None, True, an element symbol or
        a list of them; anything else is refused). Without a z_matrix, a
        setting that switches the rule on is refused
        (DROP_RULE_NEEDS_Z_MATRIX). With a z_matrix it is recorded as on or
        off (settings['drop_improper_h_dihedrals']) but not checked against
        the z-matrix, which is used as given.
    :param rotatable_bonds:
        Optional 0-based atom pairs: the driver's rotatable bonds, i.e. the
        generator's all_rotatable_bonds after set_up_the_system (the MM
        force field's rotatable bonds without those of exclude_rot_bonds).
        The rotor groups follow them: a bond left out has no rotor group.
        Default: the rotatable bonds of the MM force field (the generator's
        when nothing is excluded). Given ones are checked against the rows
        (check_given_rotatable_bonds: a bond that is not a bond row or is a
        ring bond is refused; one that the MM force field does not count as
        rotatable, or without proper rows, gives a warning in
        Assignment.warnings). Given ones are recorded in the settings
        ('rotatable_bonds' 'given', 'rotatable_bonds_mm',
        'rotatable_bonds_are_mm'); a library member whose rotor groups then
        differ from its fitted rotors is read as new
        (imclasslibrary.MSIClassLibrary.rows_differ_from_fit).

    :return:
        The Assignment.
    """

    drop_on = drop_rule_on(drop_improper_h_dihedrals)
    if z_matrix is None:
        assert_msg_critical(not drop_on,
                            'assign_classes: ' + DROP_RULE_NEEDS_Z_MATRIX)
    ff = gaff_topology(molecule)
    types = [str(ff.atoms[i]['type']) for i in range(len(ff.atoms))]
    default = build_z_matrix(molecule, ff, False)
    if z_matrix is None:
        z_matrix = default
        settings = {'z_matrix': 'set_up_the_system',
                    'drop_improper_h_dihedrals': False}
    else:
        z_matrix = _as_tuples(z_matrix)
        settings = {'z_matrix': 'given',
                    'z_matrix_is_default': z_matrix == default,
                    'drop_improper_h_dihedrals': drop_on}
    rotatable = [(int(i) - 1, int(j) - 1) for i, j in ff.rotatable_bonds]
    warnings = []
    if rotatable_bonds is not None:
        # L-d (stage S3): the rotor groups follow the driver's rotatable bonds
        mm = sorted({tuple(sorted(b)) for b in rotatable})
        rotatable = given_rotatable_bonds(rotatable_bonds,
                                          len(molecule.get_labels()))
        # S3 Verifier L-a (stage S4): checked against the rows
        warnings = check_given_rotatable_bonds(rotatable, z_matrix, mm)
        settings.update({
            'rotatable_bonds': 'given',
            'rotatable_bonds_mm': [list(b) for b in mm],
            'rotatable_bonds_are_mm': rotatable == mm,
        })
    settings.update({
        'rotor_overrides': {
            f'{a}-{b}': int(m)
            for (a, b), m in sorted(
                (tuple(sorted(int(x) for x in bond)), m)
                for bond, m in (rotor_overrides or {}).items())
        },
    })
    return Assignment(molecule.get_labels(), types, z_matrix, rotatable,
                      molecule.get_coordinates_in_bohr(),
                      molecule.get_charge(), rotor_overrides, settings,
                      warnings)
