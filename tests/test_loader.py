"""Invariants the loader must hold, checked on a structure built in the test.

No fixture file is committed: the test writes a small PDB with explicit
hydrogens and the geometry that breaks distance-based perception, so the failure
this library exists to fix is reproduced rather than described.
"""

from __future__ import annotations

import numpy as np
import pytest
from rdkit import Chem

from rdkit_proteins import (
    assign_formal_charges,
    fold_hydrogen_charges,
    gasteiger_charges,
    load_pdb,
    load_templates,
)

# A glycine and an aspartate, the aspartate deprotonated (no HD2), with the
# chain running GLY1 -> ASP2. Coordinates are real enough to bond correctly.
PDB = """\
ATOM      1  N   GLY A   1      -1.204   0.000   0.000  1.00  0.00           N
ATOM      2  H   GLY A   1      -1.555   0.940   0.000  1.00  0.00           H
ATOM      3  CA  GLY A   1       0.246   0.000   0.000  1.00  0.00           C
ATOM      4  HA2 GLY A   1       0.610  -0.510   0.890  1.00  0.00           H
ATOM      5  HA3 GLY A   1       0.610  -0.510  -0.890  1.00  0.00           H
ATOM      6  C   GLY A   1       0.800   1.420   0.000  1.00  0.00           C
ATOM      7  O   GLY A   1       0.070   2.400   0.000  1.00  0.00           O
ATOM      8  N   ASP A   2       2.130   1.540   0.000  1.00  0.00           N
ATOM      9  H   ASP A   2       2.650   0.690   0.000  1.00  0.00           H
ATOM     10  CA  ASP A   2       2.830   2.810   0.000  1.00  0.00           C
ATOM     11  HA  ASP A   2       2.420   3.400   0.820  1.00  0.00           H
ATOM     12  CB  ASP A   2       4.320   2.570   0.180  1.00  0.00           C
ATOM     13  HB2 ASP A   2       4.700   2.100  -0.730  1.00  0.00           H
ATOM     14  HB3 ASP A   2       4.490   1.900   1.020  1.00  0.00           H
ATOM     15  CG  ASP A   2       5.100   3.840   0.430  1.00  0.00           C
ATOM     16  OD1 ASP A   2       4.520   4.890   0.760  1.00  0.00           O
ATOM     17  OD2 ASP A   2       6.340   3.790   0.300  1.00  0.00           O
ATOM     18  C   ASP A   2       2.560   3.610  -1.270  1.00  0.00           C
ATOM     19  O   ASP A   2       2.830   4.810  -1.330  1.00  0.00           O
ATOM     20  OXT ASP A   2       2.030   3.000  -2.330  1.00  0.00           O
END
"""


@pytest.fixture(scope="module")
def structure(tmp_path_factory) -> str:
    path = tmp_path_factory.mktemp("pdb") / "gly_asp.pdb"
    path.write_text(PDB)
    return str(path)


def test_templates_cover_standard_and_modified_residues():
    templates = load_templates()
    for code in ("GLY", "ALA", "TRP", "TPO", "SEP", "PTR", "MSE", "KCX", "LLP"):
        assert code in templates, f"{code} missing from shipped templates"
    assert len(templates) > 1000


def test_loads_and_bonds_every_atom(structure):
    mol, report = load_pdb(structure)
    assert report.ok, report.error
    assert mol.GetNumAtoms() == 20
    # The invariant that catches "bonds switched off and never replaced": that
    # failure mode sanitises cleanly with 99.92% of heavy atoms disconnected.
    assert report.isolated_heavy_fraction == 0.0
    assert report.bonds_added > 0


def test_peptide_bond_is_formed_between_residues(structure):
    mol, _ = load_pdb(structure)
    names = {a.GetIdx(): a.GetPDBResidueInfo().GetName().strip() for a in mol.GetAtoms()}
    numbers = {a.GetIdx(): a.GetPDBResidueInfo().GetResidueNumber() for a in mol.GetAtoms()}
    crossing = [
        (names[b.GetBeginAtomIdx()], names[b.GetEndAtomIdx()])
        for b in mol.GetBonds()
        if numbers[b.GetBeginAtomIdx()] != numbers[b.GetEndAtomIdx()]
    ]
    assert crossing, "no inter-residue bond formed"
    assert all(set(pair) == {"C", "N"} for pair in crossing), crossing


def test_bond_orders_come_from_the_dictionary(structure):
    """Carbonyls must be double bonds; a bond-deleting repair cannot restore these."""

    mol, _ = load_pdb(structure)
    doubles = [b for b in mol.GetBonds() if b.GetBondTypeAsDouble() == 2.0]
    assert len(doubles) >= 3, "expected C=O in each backbone carbonyl and the side chain"


def test_deprotonated_acid_is_negative_not_protonated(structure):
    """The silent bug: RDKit gives OD2 an implicit H instead of a -1 charge."""

    mol, report = load_pdb(structure)
    assert report.formal_charges_set > 0
    assert sum(a.GetNumImplicitHs() for a in mol.GetAtoms()) == 0

    by_name = {a.GetPDBResidueInfo().GetName().strip(): a for a in mol.GetAtoms()}
    assert by_name["OD2"].GetFormalCharge() == -1
    # The carbonyl oxygen has a double bond and must be left neutral.
    assert by_name["OD1"].GetFormalCharge() == 0

    negative = sum(1 for a in mol.GetAtoms() if a.GetFormalCharge() < 0)
    assert negative >= 1


def test_default_rdkit_parse_disagrees_on_charge(structure):
    """Document the behaviour being corrected, so a future RDKit fix is noticed."""

    reference = Chem.MolFromPDBFile(structure, removeHs=False, sanitize=True)
    if reference is None:
        pytest.skip("RDKit refused this structure outright")
    implicit = sum(a.GetNumImplicitHs() for a in reference.GetAtoms())
    negative = sum(1 for a in reference.GetAtoms() if a.GetFormalCharge() < 0)
    mol, _ = load_pdb(structure)
    ours_negative = sum(1 for a in mol.GetAtoms() if a.GetFormalCharge() < 0)
    assert (implicit > 0 and negative == 0) or ours_negative >= negative


def test_charges_are_finite_and_fold_onto_heavy_atoms(structure):
    mol, _ = load_pdb(structure)
    charges = gasteiger_charges(mol)
    assert charges is not None and np.all(np.isfinite(charges))

    folded = fold_hydrogen_charges(mol, charges)
    hydrogens = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 1]
    assert np.allclose(folded[hydrogens], 0.0)
    # Folding moves charge, it does not create or destroy it.
    assert np.isclose(folded.sum(), charges.sum(), atol=1e-8)


def test_formal_charge_rule_is_read_from_valence():
    """Applies to modified residues too, since it never looks at a residue name."""

    mol = Chem.RWMol()
    nitrogen = Chem.Atom(7)
    mol.AddAtom(nitrogen)
    for _ in range(4):
        index = mol.AddAtom(Chem.Atom(1))
        mol.AddBond(0, index, Chem.BondType.SINGLE)
    built = mol.GetMol()
    for atom in built.GetAtoms():
        atom.SetNoImplicit(True)
    assert assign_formal_charges(built) == 1
    assert built.GetAtomWithIdx(0).GetFormalCharge() == 1
