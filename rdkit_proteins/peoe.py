"""Gasteiger-Marsili PEOE charges that survive the atoms a protein actually contains.

RDKit's Gasteiger implementation has no parameters for selenium, arsenic or any
transition metal. Because PEOE equalises electronegativity across the whole
molecule, one untypeable atom does not fail locally -- it returns NaN for
*every* atom. A cobalt-protoporphyrin costs you the other eighteen thousand
charges in the structure.

The mechanism is specific and worth naming, because the obvious fix does not
work. The iteration updates each atom from its neighbours::

    dq += dx / (sgn * (ionX[i] - ionX[j]) + ionX[j])

``ionX`` is ``a + b + c``, the cation electronegativity, and an element with no
parameters has ``ionX == 0``. That zero sits in the denominator for every
*neighbour* of the untypeable atom whenever ``sgn == 0``, so giving the metal
zeroed parameters is not a neutral fallback -- it is the thing that produces the
NaN, and twelve iterations then spread it across the conjugated system.

So the atom's *bonds* have to leave the equalisation, not just its parameters.
This module sorts every atom into one of three tiers:

1. **Parameterised.** The elements in the published Gasteiger-Marsili table.
   Byte-parity with ``AllChem.ComputeGasteigerCharges`` -- these charges are the
   same numbers RDKit would give, to ~1e-16.
2. **Extended.** Selenium, arsenic, boron and hypervalent P(V), whose parameters
   were fitted against QM references rather than guessed (provenance below).
   Selenomethionine is charged as selenium, not as a sulfur stand-in.
3. **Boundary.** Elements with no parameters from either source -- the
   transition metals. The atom takes its formal charge and its bonds are cut out
   of the equalisation, so no zero ``ionX`` ever reaches a denominator. The rest
   of the protein is charged correctly and the fallback is reported rather than
   hidden.

For a disconnected monatomic ion -- how the PDB stores most metals -- tier 3 is
not an approximation at all: the atom has no neighbours and no implicit
hydrogens, so the iteration never touches it, and it keeps the formal charge
it was seeded with. A bare Zn(2+) comes out at exactly +2.

Nothing here invents a parameter. A metal that is covalently bound (the cobalt
in a cobalt-porphyrin, a tetrahedral catalytic zinc) is a *boundary*, which
means the charge flow through that atom is missing, not wrong. The report says
which atoms those are so a caller can decide whether that matters.

The algorithm and the tier-1 parameter table are a faithful transcription of
RDKit's ``Code/GraphMol/PartialCharges/GasteigerCharges.cpp`` and
``GasteigerParams.cpp``: chi_i = a + b*q + c*q^2, twelve Jacobi iterations,
damping 0.5 halved each iteration, implicit hydrogens through IONXH = 20.02,
``splitChargeConjugated`` applied first. The transcription and the tier-2
parameters come from the ePEOP extension work in ``9add_challenge``
(``peoe_extended.py``), whose own self-test holds parity with RDKit to 1.11e-16.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdPartialCharges
from rdkit.Chem import HybridizationType as _Hybridization

IONXH = 20.02
DAMP = 0.5
DAMP_SCALE = 0.5
N_ITER = 12
EPS = 1e-8

# Transcribed from RDKit's GasteigerParams.cpp (default and additional blocks).
# (element, mode) -> (a, b, c).
PEOE_PARAMS: dict[tuple[str, str], tuple[float, float, float]] = {
    ("H", "*"): (7.17, 6.24, -0.56),
    ("C", "sp3"): (7.98, 9.18, 1.88),
    ("C", "sp2"): (8.79, 9.32, 1.51),
    ("C", "sp"): (10.39, 9.45, 0.73),
    ("N", "sp3"): (11.54, 10.82, 1.36),
    ("N", "sp2"): (12.87, 11.15, 0.85),
    ("N", "sp"): (15.68, 11.70, -0.27),
    ("O", "sp3"): (14.18, 12.92, 1.39),
    ("O", "sp2"): (17.07, 13.79, 0.47),
    ("F", "sp3"): (14.66, 13.85, 2.31),
    ("Cl", "sp3"): (11.00, 9.69, 1.35),
    ("Br", "sp3"): (10.08, 8.47, 1.16),
    ("I", "sp3"): (9.90, 7.96, 0.96),
    ("S", "sp3"): (10.14, 9.13, 1.38),
    ("S", "so"): (10.14, 9.13, 1.38),
    ("S", "so2"): (12.00, 10.81, 1.20),
    ("S", "sp2"): (10.88, 9.49, 1.33),
    ("P", "sp3"): (8.90, 8.24, 0.96),
    ("P", "sp2"): (9.665, 8.530, 0.735),
    ("Si", "sp3"): (7.300, 6.567, 0.657),
    ("Si", "sp2"): (7.905, 6.748, 0.443),
    ("Si", "sp"): (9.065, 7.027, -0.002),
    ("B", "sp3"): (5.980, 6.820, 1.605),
    ("B", "sp2"): (6.420, 6.807, 1.322),
    ("Be", "sp3"): (3.845, 6.755, 3.165),
    ("Be", "sp2"): (4.005, 6.725, 3.035),
    ("Mg", "sp2"): (3.565, 5.572, 2.197),
    ("Mg", "sp3"): (3.300, 5.587, 2.447),
    ("Mg", "sp"): (4.040, 5.472, 1.823),
    ("Al", "sp3"): (5.375, 4.953, 0.867),
    ("Al", "sp2"): (5.795, 5.020, 0.695),
}

# Tier 2. Selenium and arsenic are absent from RDKit entirely; these were fitted
# to Espaloma (an AM1-BCC surrogate) and cross-checked against GFN2-xTB, which
# agrees to r = 0.97 for Se and 0.95 for As -- better than the covered-atom
# baseline of 0.93 for C/N/O/S. Held-out MAE 0.058 e (Se, 119 molecules) and
# 0.059 e (As, 23 molecules). Selenomethionine and cacodylate, the two cases this
# library reaches that a 20-residue table never does, are both covered here.
SE_AS_FITTED: dict[tuple[str, str], tuple[float, float, float]] = {
    ("Se", "sp3"): (10.86, 15.22, 6.00),
    ("As", "sp3"): (9.77, 2.85, 6.00),
    ("As", "aso2"): (7.93, 7.55, 0.62),
    ("As", "aso3"): (11.02, 2.00, -3.00),
    # Single training example each: exact fits, not validated. Flagged in the
    # report as provisional so a caller is never silently relying on them.
    ("Se", "seo"): (8.43, 7.28, 0.26),
    ("Se", "seo2"): (7.42, 6.69, -0.12),
    ("Se", "seo3"): (6.99, 7.32, -1.65),
    ("As", "aso4"): (7.07, 6.59, -0.09),
}

PROVISIONAL_MODES = frozenset(
    {("Se", "seo"), ("Se", "seo2"), ("Se", "seo3"), ("As", "aso4")}
)

# Boron is present in RDKit but miscalibrated: against PM6 (d-orbital) its base
# parameters are off by 0.55 e for sp2. Refit to PM6, which g-xTB corroborates
# (both put a trigonal boronic-acid boron near +0.6); held-out MAE 0.048 e.
B_FITTED: dict[tuple[str, str], tuple[float, float, float]] = {
    ("B", "sp2"): (2.04, 17.88, -3.00),
    ("B", "sp3"): (10.90, 2.00, 1.03),
}

# P(V). RDKit has only P sp3/sp2, so a phosphate phosphorus falls back to the
# generic phosphine parameters and is wrong by more than 1 e -- which matters
# here, because phosphoserine, phosphothreonine and phosphotyrosine are all
# shipped residues. Mode is the element plus its oxygen count. Five-fold
# held-out MAE 0.093 e on 496 phosphorus molecules, against 1.18 e for the
# fallback it replaces.
PV_FITTED: dict[tuple[str, str], tuple[float, float, float]] = {
    ("P", "po"): (2.00, 2.00, 2.83),
    ("P", "po2"): (2.55, 2.00, 2.90),
    ("P", "po3"): (2.00, 2.00, 3.16),
    ("P", "po4"): (2.00, 2.00, 3.09),
}

EXTENDED_PARAMS: dict[tuple[str, str], tuple[float, float, float]] = {
    **PEOE_PARAMS,
    **SE_AS_FITTED,
    **B_FITTED,
    **PV_FITTED,
}

# ion_x is a + b + c and it is a denominator in the update. A parameter set
# summing to zero would reintroduce the division by zero that the boundary tier
# exists to prevent, so the tables are checked once, at import.
_DEGENERATE = sorted(k for k, v in EXTENDED_PARAMS.items() if abs(sum(v)) < EPS)
if _DEGENERATE:  # pragma: no cover - a parameter table edit would trip this
    raise ValueError(f"parameter sets with zero ion_x: {_DEGENERATE}")

# Oxidation-state-aware modes, by oxygen count. Restricted to the elements being
# added: sulfur already has RDKit's own so/so2 handling, and reclassifying it
# here silently broke parity on sulfonamides and sulfones.
_OXO_PREFIX = {15: "po", 33: "aso", 34: "seo"}

_HYBRIDIZATION = {
    _Hybridization.SP3: "sp3",
    _Hybridization.SP2: "sp2",
    _Hybridization.SP: "sp",
}


@dataclass(frozen=True)
class ChargeReport:
    """Which tier each atom was charged through, so a caller can assert on it."""

    atoms: int = 0
    parameterised: int = 0
    extended: int = 0
    boundary_indices: tuple[int, ...] = ()
    boundary_elements: frozenset[str] = frozenset()
    provisional_elements: frozenset[str] = frozenset()
    nonfinite: int = 0
    extended_modes: frozenset[str] = field(default_factory=frozenset)

    @property
    def ok(self) -> bool:
        """True when every charge is a finite number."""

        return self.nonfinite == 0

    @property
    def exact(self) -> bool:
        """True when no atom needed anything beyond the published table.

        When this holds, the charges are RDKit's to within float rounding.
        """

        return self.extended == 0 and not self.boundary_indices


def base_mode(atom) -> str | None:
    """RDKit's own mode assignment, reproduced for parity.

    Hybridisation for most elements; sulfur without hybridisation information
    falls back to its oxygen count, as RDKit does. ``None`` means RDKit would
    have no mode for this atom either.
    """

    hybridization = atom.GetHybridization()
    if hybridization in _HYBRIDIZATION:
        return _HYBRIDIZATION[hybridization]
    number = atom.GetAtomicNum()
    if number == 1:
        return "*"
    if number == 16:
        oxygens = sum(1 for n in atom.GetNeighbors() if n.GetAtomicNum() == 8)
        return "so2" if oxygens == 2 else ("so" if oxygens == 1 else "sp3")
    return None


def oxo_mode(atom, base: str | None) -> str | None:
    """Mode for a hypervalent oxo centre: element prefix plus oxygen count."""

    prefix = _OXO_PREFIX.get(atom.GetAtomicNum())
    if prefix is None:
        return base
    oxygens = sum(1 for n in atom.GetNeighbors() if n.GetAtomicNum() == 8)
    if oxygens >= 1:
        return f"{prefix}{oxygens}" if oxygens > 1 else prefix
    return base


def resolve_mode(atom, params: dict, extend: bool) -> tuple[str, str] | None:
    """Return the ``(element, mode)`` key to charge this atom through.

    ``None`` when no key exists -- the caller makes that atom a boundary rather
    than substituting zeroed parameters, which would poison its neighbours.
    """

    symbol = atom.GetSymbol()
    base = base_mode(atom)
    if extend:
        mode = oxo_mode(atom, base)
        if mode is not None and (symbol, mode) in params:
            return symbol, mode
    if base is not None and (symbol, base) in params:
        return symbol, base
    # An element may be parameterised while this atom's hybridisation was never
    # perceived; prefer the element's own modes over giving up on it.
    for mode in ("sp3", "sp2", "sp", "*"):
        if (symbol, mode) in params:
            return symbol, mode
    return None


def peoe_charges(
    mol,
    *,
    n_iter: int = N_ITER,
    extend: bool = True,
    params: dict | None = None,
    backend: str = "auto",
) -> tuple[np.ndarray, ChargeReport]:
    """Partial charges for every atom, and a report of how each was obtained.

    ``extend=False`` restricts the parameters to the published table, which makes
    every charge byte-identical to RDKit's; the extra elements then become
    boundaries instead. Returns an array that is always finite and always the
    full length of the molecule.

    ``backend="auto"`` hands a molecule that needs nothing beyond the published
    table to RDKit's C++ implementation, which is the same algorithm over the
    same parameters and much faster: on an 18,165-atom protein, 0.16 s including
    the classification pass, against 2.23 s for the Python loop, and agreeing to
    0.0. The Python path runs when an atom needs the extension or the boundary
    tier -- exactly the molecules where RDKit returns NaN instead of numbers.
    ``backend="python"`` forces it, which is how the parity test compares the
    two implementations rather than comparing RDKit with itself.
    """

    if backend not in ("auto", "python"):
        raise ValueError(f"backend must be 'auto' or 'python', not {backend!r}")
    default_table = params is None
    if default_table:
        params = EXTENDED_PARAMS if extend else PEOE_PARAMS

    atoms = list(mol.GetAtoms())
    n = len(atoms)
    if n == 0:
        return np.zeros(0), ChargeReport()

    abc = np.zeros((n, 3))
    active = np.zeros(n, dtype=bool)
    boundary: list[int] = []
    boundary_elements: set[str] = set()
    provisional_elements: set[str] = set()
    extended_modes: set[str] = set()
    extended_count = 0
    parameterised_count = 0

    for i, atom in enumerate(atoms):
        key = resolve_mode(atom, params, extend)
        if key is None:
            boundary.append(i)
            boundary_elements.add(atom.GetSymbol())
            continue
        abc[i] = params[key]
        active[i] = True
        if key in PEOE_PARAMS:
            parameterised_count += 1
        else:
            extended_count += 1
            extended_modes.add(f"{key[0]}-{key[1]}")
            if key in PROVISIONAL_MODES:
                provisional_elements.add(key[0])

    report = ChargeReport(
        atoms=n,
        parameterised=parameterised_count,
        extended=extended_count,
        boundary_indices=tuple(boundary),
        boundary_elements=frozenset(boundary_elements),
        provisional_elements=frozenset(provisional_elements),
        extended_modes=frozenset(extended_modes),
    )

    if backend == "auto" and report.exact and n_iter == N_ITER and default_table:
        native = _rdkit_charges(mol)
        if native is not None:
            return native, report

    ion_x = abc.sum(axis=1)
    hydrogens = np.array([a.GetAtomicNum() == 1 for a in atoms])
    ion_x[hydrogens & active] = IONXH

    charges = np.zeros(n)
    h_charges = np.zeros(n)
    # Formal charges are seeded before the iteration, exactly as RDKit does. It
    # is also what leaves a disconnected metal ion holding its formal charge:
    # the loop below never reaches it.
    split_charge_conjugated(mol, charges)

    # Edges, both directions, with every bond touching a boundary atom removed.
    begin: list[int] = []
    end: list[int] = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if not (active[i] and active[j]):
            continue
        begin.extend((i, j))
        end.extend((j, i))
    edge_i = np.asarray(begin, dtype=int)
    edge_j = np.asarray(end, dtype=int)

    n_hydrogens = np.array(
        [a.GetTotalNumHs() if active[i] else 0 for i, a in enumerate(atoms)],
        dtype=float,
    )
    with_hydrogens = np.flatnonzero(n_hydrogens > 0)
    h_a, h_b, h_c = params[("H", "*")]

    damp = DAMP
    for _ in range(n_iter):
        energy = abc[:, 0] + charges * (abc[:, 1] + abc[:, 2] * charges)

        delta = np.zeros(n)
        if edge_i.size:
            difference = energy[edge_j] - energy[edge_i]
            sign = (difference >= 0.0).astype(float)
            contribution = difference / (
                sign * (ion_x[edge_i] - ion_x[edge_j]) + ion_x[edge_j]
            )
            delta = np.bincount(edge_i, weights=contribution, minlength=n)

        if with_hydrogens.size:
            # Computed on the subset rather than masked afterwards. A boundary
            # atom has ion_x == 0, and sign_h == 1 makes ion_x the denominator,
            # so evaluating this for every atom would produce exactly the
            # division by zero this module exists to prevent -- masked out of
            # the result, but still a NaN that a later change could let escape.
            counts = n_hydrogens[with_hydrogens]
            per_hydrogen = h_charges[with_hydrogens] / counts
            energy_h = h_a + per_hydrogen * (h_b + h_c * per_hydrogen)
            difference_h = energy_h - energy[with_hydrogens]
            sign_h = (difference_h >= 0.0).astype(float)
            delta_h = difference_h / (
                sign_h * (ion_x[with_hydrogens] - IONXH) + IONXH
            )
            delta[with_hydrogens] += counts * delta_h
            h_charges[with_hydrogens] -= counts * delta_h * damp

        charges = np.where(active, charges + damp * delta, charges)
        damp *= DAMP_SCALE

    nonfinite = int(np.count_nonzero(~np.isfinite(charges)))
    return charges, replace(report, nonfinite=nonfinite)


def _rdkit_charges(mol) -> np.ndarray | None:
    """RDKit's own Gasteiger pass, or ``None`` if it declines the molecule.

    Only called for molecules every atom of which the published table covers, so
    it is the same algorithm over the same parameters. It can still refuse an
    atom whose hybridisation was never perceived, where the Python path falls
    back to the element's other modes -- hence the ``None``.
    """

    working = Chem.Mol(mol)
    try:
        rdPartialCharges.ComputeGasteigerCharges(working, N_ITER, True)
    except Exception:
        return None
    values = np.array([
        a.GetDoubleProp("_GasteigerCharge") if a.HasProp("_GasteigerCharge") else np.nan
        for a in working.GetAtoms()
    ])
    return values if np.all(np.isfinite(values)) else None


def split_charge_conjugated(mol, charges: np.ndarray) -> None:
    """Spread a formal charge over equivalent atoms of a conjugated system.

    RDKit's ``splitChargeConjugated``: a benzamidine's two nitrogens take +0.5
    each rather than one taking +1. Modifies ``charges`` in place.
    """

    for atom in mol.GetAtoms():
        index = atom.GetIdx()
        formal = atom.GetFormalCharge()
        if abs(formal) <= EPS or abs(charges[index]) >= EPS:
            continue
        shared = [index]
        for first in atom.GetBonds():
            if not first.GetIsConjugated():
                continue
            middle = first.GetOtherAtomIdx(index)
            for second in mol.GetAtomWithIdx(middle).GetBonds():
                if second.GetIdx() == first.GetIdx() or not second.GetIsConjugated():
                    continue
                far = second.GetOtherAtomIdx(middle)
                if mol.GetAtomWithIdx(far).GetAtomicNum() == atom.GetAtomicNum():
                    formal += mol.GetAtomWithIdx(far).GetFormalCharge()
                    shared.append(far)
        for member in shared:
            charges[member] = formal / len(shared)
