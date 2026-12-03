"""Strict tests for Stage 2 ExpressionDecoder, HF fixtures, and DryRun end-to-end AnnData."""

from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pytest
import torch

from anndata_cellgemma import (
    DryRunBackend,
    PerturbationSpec,
    build_decoder_features,
    load_decoder_from_dir,
    parse_residual_tokens,
    predict_anndata,
    prepare_anndata,
    reconstruct_expression,
    save_decoder_to_dir,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def test_real_hf_tahoe_and_k562_decoders_load_and_preserve_nonnegativity():
    for ds in ("tahoe", "k562"):
        dec, mean_deltas, genes = load_decoder_from_dir(FIXTURES_DIR / "decoders" / ds)
        assert dec.input_dim == 12
        assert dec.hidden_dims == [32, 32, 32]
        assert len(genes) == len(mean_deltas)
        assert len(genes) > 18000

        ctrl = np.zeros(len(genes), dtype=np.float32)
        ctrl[:5] = [4.0, 2.5, 1.0, 0.2, 0.0]
        mean_vec = np.array([mean_deltas[g] for g in genes], dtype=np.float32)
        baseline = np.maximum(0.0, ctrl + mean_vec)

        # Single-token and multi-token emission, including duplicate and unknown genes
        raw_out = f"+{genes[0]} +{genes[1]} +{genes[0]} -{genes[2]} -{genes[3]} +FAKE_GENE_XYZ"
        res = reconstruct_expression(raw_out, genes, ctrl, baseline, dec)
        assert res.up_genes == [genes[0], genes[1]]
        assert res.down_genes == [genes[2], genes[3]]
        assert np.all(res.predicted_expr >= 0.0)
        assert res.residual_rank_vec[0] == pytest.approx(1.0)
        assert res.residual_rank_vec[1] == pytest.approx(0.5)
        assert res.residual_rank_vec[2] == pytest.approx(-1.0)
        assert res.residual_rank_vec[3] == pytest.approx(-0.5)


def test_decoder_single_token_and_empty_guards_and_truncation():
    dec, _, genes = load_decoder_from_dir(FIXTURES_DIR / "decoders" / "tahoe")
    ctrl = np.ones(len(genes), dtype=np.float32)
    baseline = np.ones(len(genes), dtype=np.float32)

    # Empty generation should not trigger BatchNorm1d error
    empty_res = reconstruct_expression("", genes, ctrl, baseline, dec)
    assert np.allclose(empty_res.residual_vec, 0.0)
    assert np.allclose(empty_res.predicted_expr, baseline)

    # Single token (N=1) must work in eval() mode
    single_res = reconstruct_expression(f"+{genes[0]}", genes, ctrl, baseline, dec)
    assert single_res.up_genes == [genes[0]]
    assert single_res.residual_vec[0] != 0.0

    # Truncation floor check (eff_up / eff_dn clamped to >= 550)
    g2i = {g: i for i, g in enumerate(genes)}
    feats_std, _, _ = build_decoder_features([genes[0]], [genes[1]], g2i, baseline, is_truncated=False)
    feats_tr, _, _ = build_decoder_features([genes[0]], [genes[1]], g2i, baseline, is_truncated=True)
    assert feats_std.shape == (2, 12)
    assert feats_std[0, 2].item() == 1.0
    assert feats_tr[0, 2].item() == 550.0
    assert feats_tr[0, 3].item() == 550.0
    assert feats_std[0, 4:].tolist() == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]


def test_save_and_reload_decoder_roundtrip_exact(tmp_path: Path):
    dec, mean_deltas, genes = load_decoder_from_dir(FIXTURES_DIR / "decoders" / "tahoe")
    out_dir = tmp_path / "custom_dec"
    save_decoder_to_dir(dec, mean_deltas, out_dir)

    dec2, md2, genes2 = load_decoder_from_dir(out_dir)
    assert genes2 == genes
    assert len(md2) == len(mean_deltas)

    x = torch.randn(4, 12)
    c = torch.rand(4) + 0.1
    with torch.no_grad():
        assert torch.allclose(dec(x, c), dec2(x, c), atol=1e-6)


def test_parse_residual_tokens_dedup_and_order():
    g2i = {"CDKN1A": 0, "MYC": 1, "CALR": 2}
    parsed = parse_residual_tokens("+calr +CALR -myc +unknown -cdkn1a plainword", g2i)
    assert parsed.up == ["CALR"]
    assert parsed.down == ["MYC", "CDKN1A"]
    assert parsed.interleaved == [("+CALR", "CALR", 1), ("-MYC", "MYC", 1), ("-CDKN1A", "CDKN1A", 2)]
    assert parsed.discarded_tokens == ["+unknown", "plainword"]


def test_end_to_end_real_hf_controls_anndata_dryrun():
    tahoe_h5ad = FIXTURES_DIR / "tahoe_controls_10cells.h5ad"
    kg_path = FIXTURES_DIR / "kg_sample.json"
    if not tahoe_h5ad.exists() or not kg_path.exists():
        pytest.skip("Real HF control fixtures not present.")

    adata = ad.read_h5ad(tahoe_h5ad)
    dec, mean_deltas, dec_genes = load_decoder_from_dir(FIXTURES_DIR / "decoders" / "tahoe")
    with open(kg_path, encoding="utf-8") as f:
        kg = json.load(f)

    states = prepare_anndata(
        adata,
        groupby="dataset",
        mean_deltas=mean_deltas,
        decoder_genes=dec_genes,
        n_bootstrap=2,
        seed=123,
        already_normalized_log1p=True,
    )
    assert len(states) == 2

    pano_smiles = "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1"
    perts = [
        PerturbationSpec(kind="drug", name="Panobinostat", smiles=pano_smiles, concentration_um=0.5),
        PerturbationSpec(kind="crispr", name="MYC_KD", gene="MYC"),
    ]
    backend = DryRunBackend(
        replay_map={
            ("tahoe", "Panobinostat"): "+H1-0 +H3-3B +CALR -MDM2",
            ("tahoe", "MYC_KD"): "+GYPB +HBZ -C1QBP -SRM",
        }
    )

    pred_adata = predict_anndata(
        states,
        perts,
        dec,
        backend,
        kg_sentences=kg,
        reference_smiles=[pano_smiles],
    )
    assert pred_adata.shape == (2, len(dec_genes))
    assert "cellgemma_pred" in pred_adata.layers
    assert "cellgemma_lfc" in pred_adata.layers
    assert "cellgemma_lfc_std" in pred_adata.layers
    assert "cellgemma_residual_rank" in pred_adata.layers
    assert pred_adata.obs.loc["tahoe__Panobinostat", "is_ood"] == False
    assert pred_adata.obs.loc["tahoe__Panobinostat", "mean_count_up"] == pytest.approx(3.0)
    assert pred_adata.obs.loc["tahoe__Panobinostat", "mean_count_down"] == pytest.approx(1.0)
    assert len(backend.recorded_prompts) == 4  # 2 bootstraps * 2 perturbations


def test_end_to_end_real_hf_k562_crispr_dryrun():
    k562_h5ad = FIXTURES_DIR / "k562_controls_10cells.h5ad"
    kg_path = FIXTURES_DIR / "kg_sample.json"
    if not k562_h5ad.exists() or not kg_path.exists():
        pytest.skip("Real HF K562 control fixtures not present.")

    adata = ad.read_h5ad(k562_h5ad)
    dec, mean_deltas, dec_genes = load_decoder_from_dir(FIXTURES_DIR / "decoders" / "k562")
    with open(kg_path, encoding="utf-8") as f:
        kg = json.load(f)

    states = prepare_anndata(
        adata,
        groupby="dataset",
        mean_deltas=mean_deltas,
        decoder_genes=dec_genes,
        already_normalized_log1p=True,
    )
    perts = [
        PerturbationSpec(kind="crispr", name="MYC_KD", gene="MYC"),
        PerturbationSpec(kind="crispr", name="DNMT1_KD", gene="DNMT1"),
    ]
    backend = DryRunBackend(
        replay_map={
            ("k562", "MYC_KD"): "+GYPB +HBZ +ALAS2 -C1QBP -SRM",
            ("k562", "DNMT1_KD"): "+SLC7A8 +LGALS1 +MDK -NOLC1 -MRTO4",
        }
    )
    pred = predict_anndata(states, perts, dec, backend, kg_sentences=kg)
    assert pred.shape == (2, len(dec_genes))
    assert pred.obs.loc["k562__MYC_KD", "mean_count_up"] == pytest.approx(3.0)
    assert pred.obs.loc["k562__DNMT1_KD", "mean_count_down"] == pytest.approx(2.0)
    assert "Gene knockdown:" in backend.recorded_prompts[0][1]
    assert np.all(pred.layers["cellgemma_pred"] >= 0.0)
