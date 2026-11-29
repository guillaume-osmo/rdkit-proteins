#!/usr/bin/env python3
"""Extract peptide-component bond templates from the wwPDB CCD into one JSON.

Run once by a maintainer; the result is committed so that users need neither the
121 MB dictionary nor any CIF library. Every component whose `_chem_comp.type`
is a peptide-linking type is kept, which covers the standard twenty and the
modified residues that actually appear in deposited structures -- TPO, SEP, PTR,
MSE, KCX, LLP, CME and some fifteen hundred others -- plus water.

Download the source first:
    curl -L -O https://files.wwpdb.org/pub/pdb/data/monomers/components.cif.gz
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

BOND_ORDERS = {"SING": 1.0, "DOUB": 2.0, "TRIP": 3.0, "QUAD": 4.0, "AROM": 1.5}
KEEP_TYPES = ("PEPTIDE LINKING", "PEPTIDE-LIKE", "L-PEPTIDE", "D-PEPTIDE")
ALWAYS_KEEP = {"HOH", "WAT"}


def split_cif_row(line: str) -> list[str]:
    """Split a CIF row, honouring quotes: atom names like "C1'" must survive."""

    fields, current, quote = [], [], None
    for char in line.strip():
        if quote:
            if char == quote:
                fields.append("".join(current))
                current, quote = [], None
            else:
                current.append(char)
        elif char in "'\"":
            quote = char
        elif char.isspace():
            if current:
                fields.append("".join(current))
                current = []
        else:
            current.append(char)
    if current:
        fields.append("".join(current))
    return fields


def extract(source: Path) -> dict[str, list]:
    opener = gzip.open if source.suffix == ".gz" else open
    templates: dict[str, list] = {}
    code, comp_type, headers, collecting, rows = None, "", None, False, []

    def flush() -> None:
        nonlocal rows
        keep = code in ALWAYS_KEEP or any(t in comp_type.upper() for t in KEEP_TYPES)
        if code and rows and keep:
            templates[code] = rows
        rows = []

    with opener(source, "rt", errors="replace") as handle:
        for line in handle:
            if line.startswith("data_"):
                flush()
                code, comp_type = line.strip()[5:], ""
                headers, collecting = None, False
                continue
            stripped = line.strip()
            if stripped.startswith("_chem_comp.type"):
                comp_type = " ".join(split_cif_row(stripped)[1:])
                continue
            if stripped == "loop_":
                headers, collecting = [], False
                continue
            if headers is not None and stripped.startswith("_"):
                headers.append(stripped.split()[0])
                collecting = any(h.startswith("_chem_comp_bond.") for h in headers)
                continue
            if collecting:
                if not stripped or stripped.startswith(("#", "loop_", "_")):
                    collecting, headers = False, None
                    continue
                fields = split_cif_row(line)
                if len(fields) < len(headers):
                    continue
                row = dict(zip(headers, fields))
                first = row.get("_chem_comp_bond.atom_id_1")
                second = row.get("_chem_comp_bond.atom_id_2")
                if not first or not second:
                    continue
                rows.append([
                    first,
                    second,
                    BOND_ORDERS.get(row.get("_chem_comp_bond.value_order", "SING"), 1.0),
                    row.get("_chem_comp_bond.pdbx_aromatic_flag", "N") == "Y",
                ])
    flush()
    return templates


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="components.cif.gz from the wwPDB")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "rdkit_proteins/templates/peptide_components.json",
    )
    args = parser.parse_args()

    templates = extract(args.source)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(templates, separators=(",", ":"), sort_keys=True))
    bonds = sum(len(v) for v in templates.values())
    print(f"{len(templates)} components, {bonds} bonds -> {args.out} "
          f"({args.out.stat().st_size / 1e6:.1f} MB)")
    for code in ("GLY", "TRP", "TPO", "SEP", "MSE", "KCX", "LLP", "PTR", "HOH"):
        if code in templates:
            print(f"  {code:5s} {len(templates[code]):3d} bonds")
