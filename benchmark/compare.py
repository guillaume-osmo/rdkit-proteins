#!/usr/bin/env python3
"""Head-to-head: CCD template loader vs rdkit-custom-sanitization, same files.

The reference implementation (g-armstrong/rdkit-custom-sanitization) is ported
here with its chemistry logic intact and its MDAnalysis bookkeeping removed --
the `u` Universe updates are plumbing for that project's own pipeline, not part
of the repair, and requiring MDAnalysis would have meant benchmarking an install
rather than a method. Its rules are reproduced exactly: start from RDKit's
proximity-bonded molecule, read the offending atom index out of the exception,
delete bonds absent from `amino_acid_connectivity.json`, allow only N<->C across
residues, recurse to a depth of 25.

Being fair to it matters, so the comparison is on claims it actually makes. It
sets out to get proteins past sanitisation, and its README says it does not
recharacterise bond orders. The question is whether the approach can support
what a structure-based model needs downstream: correct bond orders, correct
formal charges, and coverage of the modified residues this archive contains.
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger

from rdkit_proteins import gasteiger_charges, load_pdb, load_templates

RDLogger.DisableLog("rdApp.*")

# The reference project's connectivity table. Clone it next to this repo:
#   git clone https://github.com/g-armstrong/rdkit-custom-sanitization
# or pass the path to its amino_acid_connectivity.json as the second argument.
DEFAULT_REFERENCE = (
    Path(__file__).resolve().parents[2]
    / "rdkit-custom-sanitization"
    / "amino_acid_connectivity.json"
)
REFERENCE_JSON = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_REFERENCE
if not REFERENCE_JSON.exists():
    raise SystemExit(
        f"reference connectivity table not found at {REFERENCE_JSON}\n"
        "clone https://github.com/g-armstrong/rdkit-custom-sanitization "
        "or pass its amino_acid_connectivity.json as the second argument"
    )
BOND_DICT = json.loads(REFERENCE_JSON.read_text())


def custom_sanitization(molecule, atom_index, depth=0, max_depth=25):
    """Port of the reference repair: remove bonds not in the connectivity table."""

    problematic = molecule.GetAtomWithIdx(atom_index)
    info = problematic.GetPDBResidueInfo()
    residue, res_id, chain = info.GetResidueName(), info.GetResidueNumber(), info.GetChainId()

    mapping = {}
    for bond in problematic.GetBonds():
        a1 = molecule.GetAtomWithIdx(bond.GetBeginAtomIdx())
        a2 = molecule.GetAtomWithIdx(bond.GetEndAtomIdx())
        key = f"{a1.GetPDBResidueInfo().GetName().strip()} <-> {a2.GetPDBResidueInfo().GetName().strip()}"
        mapping[key] = (a1.GetIdx(), a2.GetIdx())

    valid = BOND_DICT.get(residue, [])
    backbone = BOND_DICT.get("Backbone", [])
    residue_indices = {
        atom.GetIdx() for atom in molecule.GetAtoms()
        if atom.GetPDBResidueInfo()
        and atom.GetPDBResidueInfo().GetResidueName() == residue
        and atom.GetPDBResidueInfo().GetResidueNumber() == res_id
        and atom.GetPDBResidueInfo().GetChainId() == chain
    }

    editable = Chem.RWMol(molecule)
    for connection, (source, target) in mapping.items():
        inside = source in residue_indices and target in residue_indices
        if inside and connection not in valid:
            if connection in backbone:
                if connection in ("N <-> C", "C <-> N"):
                    editable.RemoveBond(source, target)
                continue
            editable.RemoveBond(source, target)
        elif not inside and connection not in ("N <-> C", "C <-> N"):
            editable.RemoveBond(source, target)
    molecule = editable.GetMol()

    try:
        Chem.SanitizeMol(molecule, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL)
        return molecule
    except Exception as exc:
        match = re.search(r"# (\d+)", str(exc))
        if depth >= max_depth or not match:
            return None
        return custom_sanitization(molecule, int(match.group(1)), depth + 1)


def reference_load(path: Path):
    mol = Chem.MolFromPDBFile(str(path), removeHs=False, sanitize=False)
    if mol is None:
        return None
    try:
        Chem.SanitizeMol(Chem.Mol(mol), sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL)
        return Chem.MolFromPDBFile(str(path), removeHs=False, sanitize=True)
    except Exception as exc:
        match = re.search(r"# (\d+)", str(exc))
        if not match:
            return None
        try:
            return custom_sanitization(mol, int(match.group(1)))
        except Exception:
            return None


def describe(mol) -> dict:
    if mol is None:
        return {}
    heavy = [a for a in mol.GetAtoms() if a.GetAtomicNum() != 1]
    charges = gasteiger_charges(mol)
    return {
        "net_charge": sum(a.GetFormalCharge() for a in mol.GetAtoms()),
        "negative_sites": sum(1 for a in mol.GetAtoms() if a.GetFormalCharge() < 0),
        "positive_sites": sum(1 for a in mol.GetAtoms() if a.GetFormalCharge() > 0),
        "double_bonds": sum(1 for b in mol.GetBonds() if b.GetBondTypeAsDouble() == 2.0),
        "aromatic_bonds": sum(1 for b in mol.GetBonds() if b.GetIsAromatic()),
        "implicit_h": sum(a.GetNumImplicitHs() for a in mol.GetAtoms()),
        "isolated_heavy": float(np.mean([a.GetDegree() == 0 for a in heavy])) if heavy else 1.0,
        "gasteiger_ok": charges is not None,
    }


if len(sys.argv) < 2:
    raise SystemExit(
        "usage: compare.py <directory of protein PDB files> "
        "[path to amino_acid_connectivity.json]"
    )
root = Path(sys.argv[1])
templates = load_templates()
directories = [p for p in root.glob("*/*") if p.is_dir()]
random.seed(0)
random.shuffle(directories)

rows = {"ccd": [], "reference": []}
ok = {"ccd": 0, "reference": 0}
total = 0
modified_residue_files = 0

for directory in directories[:250]:
    path = directory / f"{directory.name}_protein_refined.pdb"
    if not path.exists():
        continue
    total += 1

    codes = {line[17:20].strip() for line in path.read_text(errors="replace").splitlines()
             if line.startswith(("ATOM", "HETATM"))}
    if codes - set(BOND_DICT) - {"HOH", "WAT"}:
        modified_residue_files += 1

    mine, _ = load_pdb(path, templates)
    theirs = reference_load(path)
    if mine is not None:
        ok["ccd"] += 1
        rows["ccd"].append(describe(mine))
    if theirs is not None:
        ok["reference"] += 1
        rows["reference"].append(describe(theirs))

print(f"proteins: {total}   (containing residues outside their 20-residue table: "
      f"{modified_residue_files}, {modified_residue_files / max(total,1):.0%})\n")

print(f"{'metric':32s} {'CCD loader':>14s} {'reference':>14s}")
print("-" * 62)
print(f"{'molecules obtained':32s} {ok['ccd']:>13d}  {ok['reference']:>13d}")
print(f"{'success rate':32s} {ok['ccd']/max(total,1):>13.1%}  {ok['reference']/max(total,1):>13.1%}")

for key, label, fmt in [
    ("net_charge", "mean net formal charge", "{:+.2f}"),
    ("negative_sites", "negative sites per protein", "{:.0f}"),
    ("positive_sites", "positive sites per protein", "{:.0f}"),
    ("double_bonds", "double bonds", "{:.0f}"),
    ("aromatic_bonds", "aromatic bonds", "{:.0f}"),
    ("implicit_h", "implicit H added (must be 0)", "{:.0f}"),
    ("isolated_heavy", "isolated heavy atoms", "{:.4%}"),
]:
    values = {}
    for name in ("ccd", "reference"):
        series = [r[key] for r in rows[name] if key in r]
        values[name] = fmt.format(float(np.mean(series))) if series else "n/a"
    print(f"{label:32s} {values['ccd']:>14s} {values['reference']:>14s}")

for name in ("ccd", "reference"):
    series = [r["gasteiger_ok"] for r in rows[name] if "gasteiger_ok" in r]
    values = f"{np.mean(series):.1%}" if series else "n/a"
    print(f"{'Gasteiger finite' if name == 'ccd' else '':32s} {values:>14s}" if name == "ccd"
          else f"{'':32s} {'':14s} {values:>14s}")
