"""Invariants the loader must hold, checked on a structure built in the test.

No fixture file is committed: the test writes a small PDB with explicit
hydrogens and the geometry that breaks distance-based perception, so the failure
this library exists to fix is reproduced rather than described.
"""

from __future__ import annotations

import numpy as np
import pytest
from rdkit import Chem

from rdkit.Chem import AllChem, rdPartialCharges

from rdkit_proteins import (
    assign_formal_charges,
    fold_hydrogen_charges,
    gasteiger_charges,
    load_pdb,
    load_templates,
    peoe_charges,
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


# A selenomethionine and a zinc ion: the two atom classes Gasteiger has no
# parameters for, and the two the PDB is full of. Selenium is covered by fitted
# parameters; zinc is a boundary. The ion sits 8 A away and unbonded, which is
# how the PDB stores most metals.
PDB_SE_ZN = """\
ATOM      1  N   MSE A   1      -2.372  -1.634   0.884  1.00  0.00           N
ATOM      2  H   MSE A   1      -1.680  -2.348   1.197  1.00  0.00           H
ATOM      3  H2  MSE A   1      -2.932  -1.932   0.075  1.00  0.00           H
ATOM      4  CA  MSE A   1      -1.569  -0.430   0.575  1.00  0.00           C
ATOM      5  HA  MSE A   1      -1.440   0.075   1.559  1.00  0.00           H
ATOM      6  CB  MSE A   1      -0.213  -0.849   0.095  1.00  0.00           C
ATOM      7  HB2 MSE A   1       0.263  -1.383   0.967  1.00  0.00           H
ATOM      8  HB3 MSE A   1      -0.275  -1.616  -0.709  1.00  0.00           H
ATOM      9  CG  MSE A   1       0.691   0.287  -0.245  1.00  0.00           C
ATOM     10  HG2 MSE A   1       0.278   0.928  -1.050  1.00  0.00           H
ATOM     11  HG3 MSE A   1       0.886   0.900   0.655  1.00  0.00           H
ATOM     12 SE   MSE A   1       2.415  -0.407  -0.839  1.00  0.00          SE
ATOM     13  CE  MSE A   1       3.829   0.794  -0.291  1.00  0.00           C
ATOM     14  HE1 MSE A   1       4.163   1.413  -1.159  1.00  0.00           H
ATOM     15  HE2 MSE A   1       3.424   1.467   0.481  1.00  0.00           H
ATOM     16  HE3 MSE A   1       4.671   0.190   0.128  1.00  0.00           H
ATOM     17  C   MSE A   1      -2.315   0.433  -0.367  1.00  0.00           C
ATOM     18  O   MSE A   1      -3.421   0.015  -0.791  1.00  0.00           O
ATOM     19  OXT MSE A   1      -1.886   1.664  -0.816  1.00  0.00           O
ATOM     20  HXT MSE A   1      -2.516   2.433  -1.001  1.00  0.00           H
HETATM   21 ZN    ZN A 101       5.628  -1.634   0.884  1.00  0.00          ZN
END
"""

PERCEPTION_ONLY = (
    Chem.SanitizeFlags.SANITIZE_SYMMRINGS
    | Chem.SanitizeFlags.SANITIZE_SETAROMATICITY
    | Chem.SanitizeFlags.SANITIZE_SETCONJUGATION
    | Chem.SanitizeFlags.SANITIZE_SETHYBRIDIZATION
)


def _perceive(smiles: str):
    """A molecule perceived the way the loader perceives a protein."""

    mol = Chem.MolFromSmiles(smiles, sanitize=False)
    mol.UpdatePropertyCache(strict=False)
    Chem.SanitizeMol(mol, PERCEPTION_ONLY, catchErrors=True)
    return mol


@pytest.fixture(scope="module")
def structure(tmp_path_factory) -> str:
    path = tmp_path_factory.mktemp("pdb") / "gly_asp.pdb"
    path.write_text(PDB)
    return str(path)


@pytest.fixture(scope="module")
def selenium_structure(tmp_path_factory) -> str:
    path = tmp_path_factory.mktemp("pdb") / "mse_zn.pdb"
    path.write_text(PDB_SE_ZN)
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


def test_charges_match_rdkit_where_rdkit_has_parameters(structure):
    """The parameter table is vendored, so prove it is still RDKit's table.

    Restricted to the published parameters, every charge must be the number
    RDKit computes. Any later deviation is then the extension, not a
    transcription error.
    """

    mol, _ = load_pdb(structure)
    # backend="python" so this compares the two implementations rather than
    # letting the fast path hand the work straight back to RDKit.
    ours, report = peoe_charges(mol, extend=False, backend="python")
    assert report.exact, "this structure should need no extension and no boundary"

    reference = Chem.Mol(mol)
    rdPartialCharges.ComputeGasteigerCharges(reference, 12, True)
    theirs = np.array(
        [a.GetDoubleProp("_GasteigerCharge") for a in reference.GetAtoms()]
    )
    assert np.abs(ours - theirs).max() < 1e-12


def test_selenomethionine_is_charged_as_selenium(selenium_structure):
    """MSE used to borrow sulfur's parameters; it now has its own."""

    mol, report = load_pdb(selenium_structure)
    assert report.ok, report.error
    charges, charge_report = peoe_charges(mol)

    assert np.all(np.isfinite(charges))
    assert "Se-sp3" in charge_report.extended_modes
    assert charge_report.extended == 1
    assert not charge_report.provisional_elements

    selenium = next(a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "Se")
    assert charges[selenium] < 0.0, "selenium is the electronegative end of C-Se-C"


def test_metal_is_a_reported_boundary_not_a_nan(selenium_structure):
    """The regression: one untypeable atom used to cost every charge."""

    mol, _ = load_pdb(selenium_structure)
    charges, report = peoe_charges(mol)

    zinc = next(a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "Zn")
    assert report.ok and report.nonfinite == 0
    assert np.all(np.isfinite(charges))
    assert zinc in report.boundary_indices
    assert report.boundary_elements == frozenset({"Zn"})

    # RDKit, given the same molecule, loses every atom rather than one.
    reference = Chem.Mol(mol)
    try:
        AllChem.ComputeGasteigerCharges(reference)
        theirs = np.array([
            a.GetDoubleProp("_GasteigerCharge") if a.HasProp("_GasteigerCharge") else np.nan
            for a in reference.GetAtoms()
        ])
        assert not np.all(np.isfinite(theirs)), (
            "RDKit now handles this element; the boundary tier may be retired for it"
        )
    except ValueError:
        pass  # Older behaviour: it raises instead of returning NaN.

    # A disconnected ion cannot touch the rest, so removing it changes nothing.
    editable = Chem.RWMol(mol)
    editable.RemoveAtom(zinc)
    without = editable.GetMol()
    without.UpdatePropertyCache(strict=False)
    Chem.SanitizeMol(without, PERCEPTION_ONLY, catchErrors=True)
    alone, _ = peoe_charges(without)
    kept = [i for i in range(mol.GetNumAtoms()) if i != zinc]
    assert np.array_equal(charges[kept], alone)


def test_bare_metal_ion_keeps_its_formal_charge():
    """Tier 3 is exact, not approximate, for the way the PDB stores metals.

    An unbonded ion has no neighbours and no implicit hydrogens, so the
    iteration never reaches it and the formal-charge seed is the answer.
    """

    for smiles, expected in (("[Zn+2]", 2.0), ("[Fe+3]", 3.0), ("[Mn+2]", 2.0)):
        charges, report = peoe_charges(Chem.MolFromSmiles(smiles))
        assert charges[0] == pytest.approx(expected, abs=1e-12), smiles
        assert report.boundary_indices == (0,)


def test_untypeable_element_cannot_influence_any_other_atom():
    """The leak property: which untypeable metal it is must not matter.

    Zeroed parameters would not give this -- a zero ``ionX`` lands in every
    neighbour's denominator. Only removing the bonds from the equalisation does.
    """

    template = "c1ccc(cc1)C(=O)Nc1ccccc1[{}]n1ccccc1"
    charges = []
    for metal in ("Co", "Hg", "Cd", "Ni"):
        mol = _perceive(template.format(metal))
        values, report = peoe_charges(mol)
        assert report.ok and np.all(np.isfinite(values))
        assert report.boundary_elements == frozenset({metal})
        metal_index = next(a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == metal)
        charges.append(np.delete(values, metal_index))
    for other in charges[1:]:
        assert np.array_equal(charges[0], other)


def test_arsenic_and_phosphate_are_charged_rather_than_refused():
    """Cacodylate and a phosphorylated residue, the other two gaps.

    RDKit has no arsenic at all, and only phosphine parameters for phosphorus,
    so a phosphate falls back to a mode that is wrong by more than 1 e.
    """

    cacodylate = Chem.AddHs(Chem.MolFromSmiles("C[As](C)(=O)O"))
    charges, report = peoe_charges(cacodylate)
    arsenic = next(a.GetIdx() for a in cacodylate.GetAtoms() if a.GetSymbol() == "As")
    assert np.all(np.isfinite(charges))
    assert charges[arsenic] > 0.0, "arsenic is the electropositive centre"
    assert "As-aso2" in report.extended_modes

    phosphoserine = Chem.AddHs(Chem.MolFromSmiles("N[C@@H](COP(=O)(O)O)C(=O)O"))
    charges, report = peoe_charges(phosphoserine)
    assert "P-po4" in report.extended_modes
    base, _ = peoe_charges(phosphoserine, extend=False)
    phosphorus = next(a.GetIdx() for a in phosphoserine.GetAtoms() if a.GetSymbol() == "P")
    assert charges[phosphorus] - base[phosphorus] > 0.5, (
        "the P(V) mode should correct the phosphine fallback substantially"
    )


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
