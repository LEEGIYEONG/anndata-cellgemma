"""RDKit SMILES canonicalization and Morgan-fingerprint OOD checks."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors

SMILES_ALLOW_RE = re.compile(r"^[A-Za-z0-9@+\-\[\]\(\)=#$%/\\.,]{1,300}$")


@dataclass(frozen=True)
class MoleculeCheckResult:
    """Validated chemical representation and applicability-domain check."""

    canonical_smiles: str
    num_heavy_atoms: int
    mol_weight: float
    num_rings: int
    max_tanimoto: float | None
    nearest_reference_smiles: str | None
    is_ood: bool | None


def canonicalize_smiles(
    smiles: str,
    max_atoms: int = 200,
    *,
    desalt: bool = False,
) -> str:
    """Validate and canonicalize a SMILES string via RDKit (preserving stereochemistry)."""
    cleaned = smiles.strip()
    if not cleaned or not SMILES_ALLOW_RE.match(cleaned):
        raise ValueError(f"Invalid characters or length in SMILES string: {smiles!r}")
    mol = Chem.MolFromSmiles(cleaned)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"Could not parse valid molecule from SMILES: {smiles!r}")
    if desalt and "." in cleaned:
        frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
        mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())
    if mol.GetNumAtoms() == 0 or mol.GetNumAtoms() > max_atoms:
        raise ValueError(f"Molecule atom count out of range (1..{max_atoms}): {smiles!r}")
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def morgan_fingerprint(smiles: str, radius: int = 2, n_bits: int = 2048):
    """Compute a binary Morgan fingerprint bit vector from a SMILES string."""
    canonical = canonicalize_smiles(smiles)
    mol = Chem.MolFromSmiles(canonical)
    assert mol is not None
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    return gen.GetFingerprint(mol)


def max_tanimoto_similarity(
    query_smiles: str,
    reference_smiles: Iterable[str],
    radius: int = 2,
    n_bits: int = 2048,
) -> tuple[float | None, str | None]:
    """Compute maximum Tanimoto similarity between a query SMILES and reference compounds."""
    q_fp = morgan_fingerprint(query_smiles, radius=radius, n_bits=n_bits)
    best_sim: float | None = None
    best_ref: str | None = None
    for ref in reference_smiles:
        try:
            ref_canon = canonicalize_smiles(ref)
            ref_fp = morgan_fingerprint(ref_canon, radius=radius, n_bits=n_bits)
        except ValueError:
            continue
        sim = float(DataStructs.TanimotoSimilarity(q_fp, ref_fp))
        if best_sim is None or sim > best_sim:
            best_sim = sim
            best_ref = ref_canon
    return best_sim, best_ref


def inspect_molecule(
    smiles: str,
    reference_smiles: Iterable[str] | None = None,
    ood_threshold: float = 0.35,
) -> MoleculeCheckResult:
    """Validate SMILES, extract descriptors, and optionally score OOD Tanimoto similarity."""
    canonical = canonicalize_smiles(smiles)
    mol = Chem.MolFromSmiles(canonical)
    assert mol is not None

    max_sim: float | None = None
    nearest_ref: str | None = None
    is_ood: bool | None = None
    if reference_smiles is not None:
        max_sim, nearest_ref = max_tanimoto_similarity(canonical, reference_smiles)
        if max_sim is not None:
            is_ood = max_sim < ood_threshold

    return MoleculeCheckResult(
        canonical_smiles=canonical,
        num_heavy_atoms=int(mol.GetNumHeavyAtoms()),
        mol_weight=round(float(Descriptors.MolWt(mol)), 2),
        num_rings=int(rdMolDescriptors.CalcNumRings(mol)),
        max_tanimoto=round(max_sim, 4) if max_sim is not None else None,
        nearest_reference_smiles=nearest_ref,
        is_ood=is_ood,
    )
