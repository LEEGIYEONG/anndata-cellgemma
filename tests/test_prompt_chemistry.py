"""Unit tests for RDKit chemistry checks and strict CellGemma prompt formatting."""

from __future__ import annotations

import numpy as np
import pytest

from anndata_cellgemma import (
    PREAMBLE,
    PerturbationSpec,
    build_prompt,
    canonicalize_smiles,
    format_perturbation_text,
    inspect_molecule,
    top_k_genes,
    validate_formatted_prompt,
    wrap_gemma4_turn,
)

PANOBINOSTAT_SMILES = "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1"
TRAMETINIB_SMILES = "CC(=O)Nc1cccc(-n2c(=O)n(C3CC3)c(=O)c3c(Nc4ccc(I)cc4F)n(C)c(=O)c(C)c32)c1"


def test_canonicalize_and_ood_similarity():
    canon = canonicalize_smiles("ONC(=O)/C=C/c1ccc(CNCCc2c(C)[nH]c3ccccc23)cc1")
    assert canon == canonicalize_smiles(PANOBINOSTAT_SMILES)

    in_dist = inspect_molecule(PANOBINOSTAT_SMILES, reference_smiles=[PANOBINOSTAT_SMILES, TRAMETINIB_SMILES])
    assert in_dist.max_tanimoto == pytest.approx(1.0)
    assert in_dist.is_ood is False

    ood = inspect_molecule("CCO", reference_smiles=[PANOBINOSTAT_SMILES, TRAMETINIB_SMILES], ood_threshold=0.35)
    assert ood.max_tanimoto is not None and ood.max_tanimoto < 0.35
    assert ood.is_ood is True

    with pytest.raises(ValueError):
        canonicalize_smiles("not_a_smiles!!!")


def test_top_k_genes_strict_positive_descending():
    genes = ["G0", "G1", "G2", "G3", "G4"]
    expr = np.array([0.0, 2.5, 5.0, -1.0, 1.0], dtype=np.float32)
    assert top_k_genes(expr, genes, k=2) == "G2 G1"
    assert top_k_genes(expr, genes, k=10) == "G2 G1 G4"


def test_prompt_contract_drug_crispr_and_combinatorial():
    drug = PerturbationSpec(
        kind="drug",
        name="Panobinostat",
        smiles=PANOBINOSTAT_SMILES,
        concentration_um=0.5,
    )
    drug_txt = format_perturbation_text(drug)
    assert drug_txt == (
        "Drug name: Panobinostat\n"
        f"Drug SMILES: {canonicalize_smiles(PANOBINOSTAT_SMILES)}\n"
        "Concentration: 0.5 uM"
    )

    kg = {"MYC": "MYC encodes a nuclear phosphoprotein.", "TP53": "TP53 encodes a tumor suppressor."}
    crispr = PerturbationSpec(kind="crispr", name="MYC_KD", gene="myc")
    assert format_perturbation_text(crispr, kg_sentences=kg) == "Gene knockdown: MYC encodes a nuclear phosphoprotein."

    combo = PerturbationSpec(
        kind="combinatorial",
        name="MYC+TP53",
        items=(crispr, PerturbationSpec(kind="crispr", name="TP53_KD", gene="TP53")),
    )
    combo_txt = format_perturbation_text(combo, kg_sentences=kg)
    assert "Gene knockdown: MYC encodes" in combo_txt
    assert "Gene knockdown: TP53 encodes" in combo_txt

    genes = ["TP53", "MYC", "KRAS"]
    ctrl = np.array([3.0, 1.0, 0.0], dtype=np.float32)
    base = np.array([2.0, 4.0, 0.5], dtype=np.float32)
    inner = build_prompt(drug_txt, genes, ctrl, base)
    wrapped = wrap_gemma4_turn(inner)
    validate_formatted_prompt(wrapped)
    assert wrapped.startswith("<bos><|turn>user\n" + PREAMBLE)
    assert "Source: TP53 MYC\n\nMean Global prediction: MYC TP53 KRAS\nTarget: <turn|>\n<|turn>model\n" in wrapped

    with pytest.raises(ValueError, match="<|think|>"):
        validate_formatted_prompt(wrapped + "<|think|>")
