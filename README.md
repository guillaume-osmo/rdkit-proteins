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

One number used to favour it and was reported as measured: Gasteiger charges came
back finite on 100% of its molecules against 98.8% of ours — but over the 227 it
loaded, not the same set. Ours includes the selenomethionine and cacodylate
structures it never reached, and those were the 1.2%. That gap is now closed;
see below.

## Charges on the atoms a protein actually contains

Gasteiger has no parameters for selenium, arsenic or any transition metal, and
because PEOE equalises electronegativity across the whole molecule, one
untypeable atom does not fail locally — it returns NaN for **every** atom. On
COX-2 `5KIR`, the two cobalt atoms of a cobalt-protoporphyrin make 264 of 18,167
atoms non-finite, and `AllChem.ComputeGasteigerCharges` therefore gives nothing
usable for a structure that loaded perfectly.

The obvious fix does not work, and it is worth saying why. The iteration updates
each atom from its neighbours:

```
dq += dx / (sgn * (ionX[i] - ionX[j]) + ionX[j])
```

`ionX` is `a + b + c`, and an element with no parameters has `ionX == 0`. That
zero sits in the denominator for every *neighbour* of the untypeable atom, so
giving a metal zeroed parameters is not a neutral fallback — it is the thing that
produces the NaN. The atom's **bonds** have to leave the equalisation, not just
its parameters.

`rdkit_proteins.peoe` sorts every atom into one of three tiers and reports which:

| tier | atoms | charges |
|---|---|---|
| **parameterised** | the published Gasteiger-Marsili table | identical to RDKit |
| **extended** | Se, As, B, P(V) | parameters fitted to QM references |
| **boundary** | transition metals | formal charge; bonds cut from the equalisation |

```python
from rdkit_proteins import load_pdb, peoe_charges

mol, _ = load_pdb("5kir.pdb")
charges, report = peoe_charges(mol)
assert report.ok                               # all 18,167 finite
report.boundary_elements                       # frozenset({'Co'})
report.extended_modes                          # frozenset({'P-po4'})
```

Selenium is now charged as selenium rather than borrowing sulfur's parameters,
and phosphoserine, phosphothreonine and phosphotyrosine get P(V) parameters
instead of the phosphine fallback they shared with a phosphine. The extension
parameters were fitted against QM, not guessed: Se and As to Espaloma,
cross-checked against GFN2-xTB (r = 0.97 and 0.95, better than the covered-atom
baseline of 0.93 for C/N/O/S), held-out MAE 0.058 e and 0.059 e; boron to PM6,
corroborated by g-xTB, 0.048 e; P(V) five-fold held-out 0.093 e over 496
molecules against 1.18 e for the fallback it replaces. Four Se/As oxo modes rest
on a single training example each and are flagged in
`ChargeReport.provisional_elements` rather than presented as validated.

The parameter table is vendored in Python so the extra elements can be reached
at all, which puts the burden on it to still *be* RDKit's table. On `5KIR` with
the cobalt removed — 18,165 atoms — the Python implementation restricted to the
published parameters agrees with `ComputeGasteigerCharges` to a maximum absolute
difference of 1.11e-16, with no atom differing by more than 1e-12. With the
extension enabled, exactly 30 atoms move: the 6 phosphate phosphorus atoms and
their oxygens, by up to 0.698 e, which is the P(V) correction and nothing else.

Because that tier *is* RDKit's algorithm, a molecule needing nothing more is
handed to RDKit's C++ rather than looped in Python: 0.16 s against 2.23 s on
those 18,165 atoms, agreeing exactly. The Python path runs only where RDKit
would return NaN. `backend="python"` forces it, which is how the parity test
above compares the two implementations instead of comparing RDKit with itself.

No parameter is invented for a metal. A covalently bound metal — a cobalt in a
porphyrin, a tetrahedral catalytic zinc — is a boundary, which means the charge
flow *through* that atom is missing rather than wrong, and
`ChargeReport.boundary_indices` names the atoms so a caller can decide whether
that matters. For the disconnected monatomic ion the PDB usually stores, the
tier is not an approximation at all: the atom has no neighbours and no implicit
hydrogens, so the iteration never touches it and it keeps its formal charge. A
bare Zn(2+) comes out at exactly +2.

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
- **No charge leaks from an untypeable atom.** On `5KIR`, replacing the cobalt
  with mercury, cadmium or nickel leaves all 18,165 other charges bit-identical:
  which untypeable metal it is cannot be observed anywhere else in the
  structure. Zeroed parameters would not give this.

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
