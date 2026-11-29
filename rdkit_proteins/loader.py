"""Load a protein PDB into RDKit with correct bonds, bond orders and charges.

The problem, in one sentence: **a PDB file does not say which atoms are bonded**,
so RDKit infers it from interatomic distance, and that inference is wrong often
enough to matter.

It goes wrong in two ways, and only one of them is visible.

*The loud failure.* `proximityBonding` turns a short non-bonded contact into a
covalent bond -- a side chain 1.9 A from its neighbour, a carbonyl oxygen 1.5 A
from a lysine CD. An atom exceeds its valence and sanitisation rejects the whole
protein. On a 16,756-structure benchmark this rejected **18.5%** of files.

*The silent failure, which is worse.* In the files that pass, a deprotonated
carboxylate oxygen -- Asp OD2, Glu OE2 -- has one single bond, so RDKit reads it
as under-valent and adds an **implicit hydrogen** rather than a -1 formal charge.
Protonated nitrogens do receive +1, because sanitisation would otherwise fail.
The result is a protein with every acid neutralised and every base charged:
**mean net charge +53.5 with zero negative sites**, on 100% of structures, with
nothing raised. Any electrostatic feature computed downstream inherits it.

This module removes the inference. Bonds come from the wwPDB Chemical Component
Dictionary, which defines the atoms and bonds -- *with bond orders* -- of every
component the PDB has ever used. Only two bonds genuinely cross residues, the
peptide C-N and the disulfide SG-SG, and those are distance-gated because
whether a particular pair is bonded is a property of the structure.

Three decisions make the charges correct:

1. `SetNoImplicit(True)` on every atom. These files carry explicit hydrogens, so
   RDKit must never invent one. This makes the carboxylate bug impossible rather
   than patched.
2. Formal charges assigned from valence -- nitrogen with four bonds is +1,
   oxygen with one single bond is -1 -- read off the structure rather than a
   residue name, so modified residues are handled identically.
3. Full sanitisation is skipped. Its valence check exists to catch bad bond
   perception, and there is no longer any perception to catch;
   `UpdatePropertyCache(strict=False)` with explicit ring, aromaticity and
   hybridisation perception gives everything Gasteiger needs without rejecting
   structures over bonds it invented itself.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

TEMPLATE_PATH = Path(__file__).parent / "templates" / "peptide_components.json"

PEPTIDE_MAX = 1.5    # C(i)-N(i+1) is ~1.33 A
DISULFIDE_MAX = 2.5  # SG-SG is ~2.05 A

BOND_TYPES = {
    1.0: Chem.BondType.SINGLE,
    1.5: Chem.BondType.AROMATIC,
    2.0: Chem.BondType.DOUBLE,
    3.0: Chem.BondType.TRIPLE,
    4.0: Chem.BondType.QUADRUPLE,
}

# Gasteiger has no parameters for these. Because the algorithm iterates over the
# whole molecule, one untypeable atom returns NaN for *every* atom -- so this is
# not a local problem. Selenomethionine is a methionine surrogate, so sulfur is
# a sound stand-in for the charge pass; the element the caller sees is untouched.
CHARGE_SUBSTITUTIONS = {34: 16}  # Se -> S


@dataclass(frozen=True)
class LoadReport:
    """What the loader did, so a caller can assert on it rather than hope."""

    bonds_added: int = 0
    formal_charges_set: int = 0
    isolated_heavy_fraction: float = 0.0
    missing_templates: frozenset[str] = frozenset()
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


@lru_cache(maxsize=1)
def load_templates(path: str | None = None) -> dict[str, tuple]:
    """Residue bond templates, read once. 2,483 components ship with the package."""

    source = Path(path) if path else TEMPLATE_PATH
    raw = json.loads(source.read_text())
    return {code: tuple(tuple(bond) for bond in bonds) for code, bonds in raw.items()}


def _info(atom):
    return atom.GetPDBResidueInfo()


def _residue_key(atom):
    info = _info(atom)
    if info is None:
        return None
    return (info.GetChainId(), info.GetResidueNumber(), info.GetInsertionCode())


def assign_formal_charges(mol) -> int:
    """Set formal charges from the valence the explicit hydrogens imply.

    Read off the structure, not off residue names, so a phosphothreonine is
    handled by the same rule as an aspartate.
    """

    changed = 0
    for atom in mol.GetAtoms():
        valence = sum(bond.GetBondTypeAsDouble() for bond in atom.GetBonds())
        if atom.GetAtomicNum() == 7 and valence == 4 and atom.GetFormalCharge() == 0:
            atom.SetFormalCharge(1)
            changed += 1
        elif atom.GetAtomicNum() == 8 and valence == 1 and atom.GetFormalCharge() == 0:
            # A carbonyl oxygen has one *double* bond and is left alone; this is
            # the deprotonated acid oxygen RDKit would otherwise protonate.
            atom.SetFormalCharge(-1)
            changed += 1
    return changed


def load_pdb(path: str | Path, templates: dict | None = None):
    """Return ``(mol, report)``. ``mol`` is ``None`` only if the file is unreadable."""

    templates = templates if templates is not None else load_templates()
    path = Path(path)

    raw = Chem.MolFromPDBFile(
        str(path), removeHs=False, sanitize=False, proximityBonding=False
    )
    if raw is None or raw.GetNumConformers() == 0:
        return None, LoadReport(error="unreadable")

    editable = Chem.RWMol(raw)
    conformer = raw.GetConformer()

    residues: dict[tuple, dict[str, int]] = {}
    residue_code: dict[tuple, str] = {}
    for atom in raw.GetAtoms():
        key = _residue_key(atom)
        if key is None:
            continue
        residues.setdefault(key, {})[_info(atom).GetName().strip()] = atom.GetIdx()
        residue_code[key] = _info(atom).GetResidueName().strip()

    added = 0
    missing: set[str] = set()
    for key, atoms in residues.items():
        template = templates.get(residue_code[key])
        if template is None:
            missing.add(residue_code[key])
            continue
        for name1, name2, order, aromatic in template:
            # Terminal atoms (OXT, HXT, H2) exist only at chain ends, so a
            # template bond is added exactly when both its atoms are present.
            i, j = atoms.get(name1), atoms.get(name2)
            if i is None or j is None or editable.GetBondBetweenAtoms(i, j) is not None:
                continue
            editable.AddBond(i, j, BOND_TYPES.get(order, Chem.BondType.SINGLE))
            if aromatic:
                editable.GetBondBetweenAtoms(i, j).SetIsAromatic(True)
                editable.GetAtomWithIdx(i).SetIsAromatic(True)
                editable.GetAtomWithIdx(j).SetIsAromatic(True)
            added += 1

    positions = np.asarray(conformer.GetPositions())

    def link(name_a: str, name_b: str, cutoff: float) -> int:
        candidates_a = [(k, a[name_a]) for k, a in residues.items() if name_a in a]
        candidates_b = [(k, a[name_b]) for k, a in residues.items() if name_b in a]
        if not candidates_a or not candidates_b:
            return 0
        index_a = np.asarray([i for _, i in candidates_a])
        index_b = np.asarray([i for _, i in candidates_b])
        distance = np.linalg.norm(
            positions[index_a][:, None, :] - positions[index_b][None, :, :], axis=-1
        )
        made = 0
        for a, b in zip(*np.where(distance <= cutoff)):
            i, j = int(index_a[a]), int(index_b[b])
            if i == j or candidates_a[a][0] == candidates_b[b][0]:
                continue
            if editable.GetBondBetweenAtoms(i, j) is not None:
                continue
            editable.AddBond(i, j, Chem.BondType.SINGLE)
            made += 1
        return made

    added += link("C", "N", PEPTIDE_MAX)
    added += link("SG", "SG", DISULFIDE_MAX)

    mol = editable.GetMol()
    for atom in mol.GetAtoms():
        atom.SetNoImplicit(True)
    charged = assign_formal_charges(mol)

    try:
        mol.UpdatePropertyCache(strict=False)
        failed = Chem.SanitizeMol(
            mol,
            sanitizeOps=(
                Chem.SanitizeFlags.SANITIZE_SYMMRINGS
                | Chem.SanitizeFlags.SANITIZE_SETAROMATICITY
                | Chem.SanitizeFlags.SANITIZE_SETCONJUGATION
                | Chem.SanitizeFlags.SANITIZE_SETHYBRIDIZATION
            ),
            catchErrors=True,
        )
    except Exception as exc:  # pragma: no cover - defensive
        return None, LoadReport(error=f"property cache: {exc}")
    if failed != Chem.SanitizeFlags.SANITIZE_NONE:
        # The flag is read rather than discarded: a silently skipped perception
        # step leaves hybridisation unset and Gasteiger charges wrong.
        return None, LoadReport(error=f"partial sanitize failed at {failed}")

    heavy = [a for a in mol.GetAtoms() if a.GetAtomicNum() != 1]
    isolated = float(np.mean([a.GetDegree() == 0 for a in heavy])) if heavy else 1.0
    return mol, LoadReport(
        bonds_added=added,
        formal_charges_set=charged,
        isolated_heavy_fraction=isolated,
        missing_templates=frozenset(missing),
    )


def gasteiger_charges(mol) -> np.ndarray | None:
    """Gasteiger partial charges, or ``None`` if any atom comes back non-finite."""

    working = mol
    if any(a.GetAtomicNum() in CHARGE_SUBSTITUTIONS for a in mol.GetAtoms()):
        working = Chem.Mol(mol)
        for atom in working.GetAtoms():
            replacement = CHARGE_SUBSTITUTIONS.get(atom.GetAtomicNum())
            if replacement is not None:
                atom.SetAtomicNum(replacement)
        try:
            working.UpdatePropertyCache(strict=False)
        except Exception:
            return None
    try:
        AllChem.ComputeGasteigerCharges(working)
    except Exception:
        return None
    values = np.array([
        a.GetDoubleProp("_GasteigerCharge") if a.HasProp("_GasteigerCharge") else np.nan
        for a in working.GetAtoms()
    ])
    return values if np.all(np.isfinite(values)) else None


def fold_hydrogen_charges(mol, charges: np.ndarray) -> np.ndarray:
    """Add each hydrogen's charge to its heavy neighbour, zeroing the hydrogen.

    For models that tokenise heavy atoms only: the hydrogens leave the graph but
    the protonation they encode stays visible through the charge channel.
    """

    folded = np.asarray(charges, dtype=np.float64).copy()
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 1:
            continue
        neighbors = atom.GetNeighbors()
        if not neighbors:
            continue
        folded[neighbors[0].GetIdx()] += charges[atom.GetIdx()]
        folded[atom.GetIdx()] = 0.0
    return folded
