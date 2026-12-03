"""Tests for Phase 3 calibrate_decoder (perturbation-split CV) and downstream pathway scoring."""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from anndata_cellgemma import (
    DryRunBackend,
    PerturbationSpec,
    calibrate_decoder,
    decompose_mean_vs_residual,
    embed_predictions,
    load_decoder_from_dir,
    load_gmt,
    predict_anndata,
    prepare_anndata,
    save_decoder_to_dir,
    score_pathways,
    top_pathways,
)


def _build_synthetic_perturbation_anndata(n_genes: int = 80) -> tuple[ad.AnnData, dict[tuple[str, str], str]]:
    rng = np.random.default_rng(7)
    genes = [f"GENE{i:03d}" for i in range(n_genes)]
    groups = ["A549", "K562"]
    perts = [f"DRUG_{k}" for k in range(6)]

    # Shared dataset-wide mean-shift across perturbations
    true_mean_shift = np.zeros(n_genes, dtype=np.float32)
    true_mean_shift[:10] = 0.5
    true_mean_shift[10:20] = -0.3

    rows = []
    obs_meta = []
    stage1_outputs: dict[tuple[str, str], str] = {}

    for grp in groups:
        base_ctrl = rng.uniform(1.0, 4.0, size=n_genes).astype(np.float32)
        for rep in range(4):
            noise = rng.normal(0.0, 0.03, size=n_genes).astype(np.float32)
            rows.append(np.maximum(0.0, base_ctrl + noise))
            obs_meta.append({"cell_type": grp, "perturbation": "DMSO"})

        for p_idx, pert in enumerate(perts):
            up_idx = list(range(20 + p_idx * 4, 20 + p_idx * 4 + 4))
            dn_idx = list(range(50 + p_idx * 3, 50 + p_idx * 3 + 3))
            residual = np.zeros(n_genes, dtype=np.float32)
            for rank, g_i in enumerate(up_idx):
                residual[g_i] = 1.8 - 0.3 * rank
            for rank, g_i in enumerate(dn_idx):
                residual[g_i] = -(0.9 - 0.2 * rank)

            stage1_outputs[(grp, pert)] = " ".join(
                [f"+{genes[i]}" for i in up_idx] + [f"-{genes[i]}" for i in dn_idx]
            )
            for rep in range(3):
                noise = rng.normal(0.0, 0.03, size=n_genes).astype(np.float32)
                post = np.maximum(0.0, base_ctrl + true_mean_shift + residual + noise)
                rows.append(post)
                obs_meta.append({"cell_type": grp, "perturbation": pert})

    obs_df = pd.DataFrame(obs_meta, index=[f"cell_{i}" for i in range(len(rows))])
    var_df = pd.DataFrame(index=pd.Index(genes, name="gene_symbol"))
    adata = ad.AnnData(X=np.stack(rows, axis=0).astype(np.float32), obs=obs_df, var=var_df)
    return adata, stage1_outputs


def test_calibrate_decoder_perturbation_cv_and_save_roundtrip(tmp_path: Path):
    obs_adata, stage1_map = _build_synthetic_perturbation_anndata()
    res = calibrate_decoder(
        obs_adata,
        condition_col="perturbation",
        control_label="DMSO",
        groupby="cell_type",
        stage1_outputs=stage1_map,
        n_folds=3,
        epochs=80,
        lr=1e-2,
        batch_size=16,
        already_normalized_log1p=True,
        seed=42,
    )

    rep = res.report
    assert rep.n_perturbations == 6
    assert rep.n_folds == 3
    all_val_perts = [p for f in rep.folds for p in f.val_perturbations]
    assert len(all_val_perts) == 6 and len(set(all_val_perts)) == 6

    # Calibrated Stage 2 MLP must substantially beat Mean-Shift baseline on held-out drugs
    assert rep.calibrated_pearson_delta > rep.mean_shift_pearson_delta
    assert rep.mean_delta_improvement > 0.2
    assert rep.calibrated_mse < rep.mean_shift_mse

    # Saved artifact must be 100% compatible with load_decoder_from_dir
    out_dir = tmp_path / "calibrated_custom"
    save_decoder_to_dir(res.decoder, res.mean_deltas, out_dir)
    loaded_dec, loaded_md, loaded_genes = load_decoder_from_dir(out_dir)
    assert loaded_genes == res.genes
    assert len(loaded_md) == len(res.genes)


def test_calibrate_decoder_requires_at_least_two_perturbations():
    obs_adata, stage1_map = _build_synthetic_perturbation_anndata()
    single_pert = obs_adata[obs_adata.obs["perturbation"].isin(["DMSO", "DRUG_0"])].copy()
    with pytest.raises(ValueError, match="at least 2 distinct"):
        calibrate_decoder(
            single_pert,
            condition_col="perturbation",
            control_label="DMSO",
            stage1_outputs=stage1_map,
            already_normalized_log1p=True,
        )


def test_downstream_pathway_scoring_gmt_decomposition_and_embedding(tmp_path: Path):
    obs_adata, stage1_map = _build_synthetic_perturbation_anndata(n_genes=80)
    ctrl_only = obs_adata[obs_adata.obs["perturbation"] == "DMSO"].copy()
    cal = calibrate_decoder(
        obs_adata,
        condition_col="perturbation",
        control_label="DMSO",
        groupby="cell_type",
        stage1_outputs=stage1_map,
        n_folds=3,
        epochs=60,
        lr=1e-2,
        batch_size=16,
        already_normalized_log1p=True,
    )
    states = prepare_anndata(
        ctrl_only,
        groupby="cell_type",
        mean_deltas=cal.mean_deltas,
        decoder_genes=cal.genes,
        already_normalized_log1p=True,
    )
    perts = [
        PerturbationSpec(kind="clinical", name="DRUG_0", text="DRUG_0"),
        PerturbationSpec(kind="clinical", name="DRUG_1", text="DRUG_1"),
    ]
    backend = DryRunBackend(replay_map=stage1_map)
    pred = predict_anndata(states, perts, cal.decoder, backend)

    # Write GMT fixture: PATH_UP aligns with DRUG_0's upregulated genes (GENE020..GENE025)
    gmt_file = tmp_path / "test_sets.gmt"
    gmt_file.write_text(
        "PATH_UP\tdesc\tGENE020\tGENE021\tGENE022\tGENE023\tGENE024\tGENE025\n"
        "PATH_DOWN\tdesc\tGENE050\tGENE051\tGENE052\tGENE053\tGENE054\tGENE055\n",
        encoding="utf-8",
    )
    net = load_gmt(gmt_file)

    score_pathways(pred, net, method="ulm", min_n=5, use_decoupler=False)
    assert "pathway_ulm_score" in pred.obsm
    assert "pathway_ulm_pval" in pred.obsm

    scores = pred.obsm["pathway_ulm_score"]
    pvals = pred.obsm["pathway_ulm_pval"]
    assert scores.loc["A549__DRUG_0", "PATH_UP"] > 2.0
    assert pvals.loc["A549__DRUG_0", "PATH_UP"] < 0.05
    assert scores.loc["A549__DRUG_0", "PATH_DOWN"] < -1.5

    # Also test wmean and residual-layer warning
    score_pathways(pred, net, method="wmean", min_n=5, use_decoupler=False)
    assert "pathway_wmean_score" in pred.obsm
    with pytest.warns(UserWarning, match="cellgemma_residual_rank"):
        score_pathways(pred, net, layer="cellgemma_residual_rank", method="ulm", min_n=5, use_decoupler=False)

    top_df = top_pathways(pred, method="ulm", n_top=2)
    assert len(top_df) == pred.n_obs * 2

    decomp = decompose_mean_vs_residual(pred, obs_id="A549__DRUG_0", n_top=15)
    assert np.allclose(decomp["total_lfc"], decomp["mean_shift"] + decomp["residual"], atol=1e-5)

    embed_predictions(pred, n_comps=2, run_umap=False)
    assert "X_pca" in pred.obsm
    assert pred.obsm["X_pca"].shape == (pred.n_obs, 2)
