# rdkit-proteins

Load protein PDB files into RDKit with **correct bonds, correct bond orders and
correct formal charges** — using the wwPDB Chemical Component Dictionary instead
of distance-based bond perception.

Two dependencies: `rdkit` and `numpy`. No MDAnalysis, no OpenMM, no CIF library,
no download — the residue templates ship with the package.

```python
from rdkit_proteins import load_pdb, gasteiger_charges

mol, report = load_pdb("protein.pdb")
assert report.ok and report.isolated_heavy_fraction == 0.0
charges = gasteiger_charges(mol)
```

## The problem

A PDB file does not record which atoms are bonded. RDKit therefore infers bonds
from interatomic distance, and that inference fails in two ways — only one of
which you can see.

**The loud failure.** `proximityBonding` turns a short non-bonded contact into a
covalent bond: a side chain 1.91 Å from its neighbour, a carbonyl oxygen 1.47 Å
from a lysine CD. An atom exceeds its valence, and sanitisation rejects the
protein:

```
Explicit valence for atom # 881 C, 5, is greater than permitted
```

On a 16,756-structure benchmark this rejects **18.5%** of files.

**The silent failure.** In the files that *pass*, a deprotonated carboxylate
oxygen (Asp OD2, Glu OE2) has one single bond. RDKit reads it as under-valent
and adds an **implicit hydrogen** rather than a −1 formal charge, while
protonated nitrogens do get +1 because sanitisation would otherwise fail.

Every acid is neutralised, every base stays charged, and nothing is raised:

| | mean net charge | positive sites | negative sites |
|---|---|---|---|
| `MolFromPDBFile(sanitize=True)` | **+53.5** | 54 | **0** |
| this library | **+2.9** | 53 | 50 |

A protein at pH 7 does not carry a net charge of +53. Any electrostatic
descriptor, force-field assignment or GNN charge channel built on that input is
wrong — not on the 18.5% that fail loudly, but on **100%** of structures.

## The approach

Stop inferring. The CCD defines the atoms and bonds, *with bond orders*, of every
component the PDB has ever used.

1. Parse with `proximityBonding=False` — RDKit contributes atoms, coordinates
   and residue labels, and invents nothing.
2. Add each residue's bonds from its CCD template, with CCD bond orders and
   aromatic flags. Only bonds whose two atoms are both present are added, so
   terminal atoms (OXT, HXT) are handled without special cases.
3. Add the two bonds that genuinely cross residues — peptide C–N (≤1.5 Å) and
   disulfide SG–SG (≤2.5 Å) — distance-gated, because whether a given pair is
   bonded is a property of the structure.
4. `SetNoImplicit(True)` everywhere. Explicit-hydrogen files must never gain an
   invented one; this makes the carboxylate bug impossible rather than patched.
5. Assign formal charges from valence: N with four bonds is +1, O with one single
   bond is −1. Read off the structure, not off residue names, so modified
   residues follow the same rule.
6. Skip full sanitisation. Its valence check exists to catch bad bond
   perception, and there is no perception left to catch.
   `UpdatePropertyCache(strict=False)` plus explicit ring, aromaticity and
   hybridisation perception gives Gasteiger what it needs. The `catchErrors`
   flag is **read**, not discarded — a silently skipped step leaves
   hybridisation unset and the charges wrong.

## Comparison

Prior art: [g-armstrong/rdkit-custom-sanitization](https://github.com/g-armstrong/rdkit-custom-sanitization),
which repairs the loud failure by deleting bonds absent from a hand-written
connectivity table for the 20 standard amino acids. This library was written
after reading it and takes the opposite approach — *construct* the right bonds
rather than delete the wrong ones.

Both run on the same 250 proteins, with that project's chemistry logic ported
faithfully (its MDAnalysis bookkeeping removed, as it is pipeline plumbing
rather than part of the repair):

| metric | **rdkit-proteins** | rdkit-custom-sanitization |
|---|---|---|
| molecules obtained | **250 / 250 (100%)** | 227 / 250 (90.8%) |
| mean net formal charge | **+2.86** | +53.52 |
| negative sites per protein | **50** | **0** |
| positive sites per protein | 53 | 54 |
| double bonds per protein | **532** | 509 |
| aromatic bonds per protein | 313 | 314 |
| implicit H added | **0** | 50 |
| isolated heavy atoms | 0.0000% | 0.0000% |
| residue coverage | **2,483 components** | 20 amino acids |

Being fair to it: that project sets out to get proteins past sanitisation, and
its README states plainly that it does not recharacterise bond orders. It does
what it claims, and its isolated-atom count is clean. The differences above are
a consequence of repairing versus reconstructing — bond orders cannot be
recovered by deleting bonds, and the 8% of files here containing residues
outside its 20-residue table (TPO, SEP, PTR, MSE, KCX, LLP, CME) have no entry
to check against.

One number favours it and is reported as measured: Gasteiger charges came back
finite on 100% of its molecules against 98.8% of ours — but over the 227 it
loaded, not the same set. Ours includes selenomethionine and cacodylate
structures it never reached. Gasteiger has no parameters for Se or As, and since
the algorithm iterates over the whole molecule a single untypeable atom returns
NaN for every atom. Se is mapped to S for the charge pass only; As is not
guessed at.

## Validation

Claims that a loader "works" because it stops raising are how the silent failure
survives. Three checks, run against the real archive:

- **Ligand round trip.** SDF files carry an explicit bond block, so RDKit reads
  rather than guesses them: 400/400 reproduced exactly against reference SMILES,
  stereochemistry included. This isolates the fault to the protein side.
- **Bond agreement.** Where RDKit's default parse succeeds, CCD-built bonds
  reproduce it: median Jaccard 0.9998, minimum 0.9986 over 204 proteins.
- **Isolated atoms.** Switching proximity bonding off *without* replacing the
  bonds yields a molecule of 99.92% disconnected atoms that sanitises cleanly
  and returns finite, wrong charges. Measured here: 0.0000% median **and
  maximum**. `LoadReport.isolated_heavy_fraction` exposes it so callers can
  assert on it.

## Regenerating the templates

The shipped templates cover 2,483 peptide-linking components (92,202 bonds,
2.1 MB). To rebuild:

```bash
curl -L -O https://files.wwpdb.org/pub/pdb/data/monomers/components.cif.gz
python tools/extract_templates.py components.cif.gz
```

## Licence

MIT. Residue templates are derived from the wwPDB Chemical Component Dictionary,
which is in the public domain.
