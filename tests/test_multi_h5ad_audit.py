"""Adversarial multi-.h5ad audit tests: z-score traps, Ensembl+NaNs, BH-FDR, log2FC, singletons."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import anndata as ad
from scipy import sparse

from anndata_cellgemma import (
    DryRunBackend,
    PerturbationSpec,
    load_decoder_from_dir,
    predict_anndata,
    prepare_anndata,
    score_pathways,
    top_pathways,
)
from anndata_cellgemma.calibrate import calibrate_decoder


def test_adversarial_messy_h5ad_zscore_trap_ensembl_nan_singleton():
    # Build adversarial AnnData: negative z-scored .X decoy, real integer raw counts in layers['raw_counts'],
    # Ensembl IDs with version suffixes, NaN symbols, duplicate HGNC symbols, and a singleton group.
    raw = sparse.csr_matrix(
        np.array(
            [
                [20, 10, 5, 0, 15],
                [25, 12, 6, 3, 18],
                [8, 4, 2, 1, 9],  # singleton group 'RareCell'
            ],
            dtype=np.float32,
        )
    )
    decoy_z = np.array(
        [
            [-1.5, 0.2, 1.1, -0.8, 0.4],
            [1.5, -0.2, -1.1, 0.8, -0.4],
            [0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    obs = pd.DataFrame(
        {"cell_type": ["Tumor", "Tumor", "RareCell"]},
        index=["c1", "c2", "c3"],
    )
    var = pd.DataFrame(
        {"hgnc": ["TP53", "tp53", np.nan, "MYC", "CALR"]},
        index=[
            "ENSG00000141510.15",
            "ENSG00000141510.16",
            "ENSG00000000000.1",
            "ENSG00000136997.9",
            "ENSG00000179218.14",
        ],
    )
    adata = ad.AnnData(X=decoy_z, obs=obs, var=var)
    adata.layers["raw_counts"] = raw

    # Must reject decoy z-scored .X when counts_layer is omitted
    with pytest.raises(ValueError, match="Negative values detected"):
        prepare_anndata(adata, groupby="cell_type")

    dec, mean_deltas, dec_genes = load_decoder_from_dir("tests/fixtures/decoders/tahoe")
    states = prepare_anndata(
        adata,
        groupby="cell_type",
        counts_layer="raw_counts",
        symbol_col="hgnc",
        mean_deltas=mean_deltas,
        decoder_genes=dec_genes,
        n_bootstrap=3,
        seed=99,
    )
    assert len(states) == 6  # 2 groups * 3 bootstraps

    backend = DryRunBackend(
        replay_map={
            ("Tumor", "Panobinostat"): "+CALR +TP53 -MYC",
            ("RareCell", "Panobinostat"): "+CALR -MYC",
        }
    )
    pert = [
        PerturbationSpec(
            kind="drug",
            name="Panobinostat",
            smiles="Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
            concentration_um=0.5,
        )
    ]
    pred = predict_anndata(states, pert, dec, backend)

    # Singleton group flag must catch n_cells == 1 even when n_bootstrap=3
    assert pred.obs.loc["Tumor__Panobinostat", "singleton_group"] == False
    assert pred.obs.loc["RareCell__Panobinostat", "singleton_group"] == True
    assert np.allclose(pred[pred.obs_names == "RareCell__Panobinostat"].layers["cellgemma_lfc_std"], 0.0)

    # Verify log2FC conversion exactness (ln delta / ln(2))
    assert np.allclose(
        pred.layers["cellgemma_log2fc"],
        pred.layers["cellgemma_lfc"] / np.log(2.0),
        atol=1e-5,
    )
    assert pred.uns["cellgemma_meta"]["lfc_base"] == "natural_log1p"


def test_pathway_bh_fdr_and_calibration_spearman_metrics():
    # Verify BH-FDR adjustment is stored and >= raw p-values across multiple pathways
    from tests.test_calibrate_and_downstream import _build_synthetic_perturbation_anndata

    obs_adata, stage1_map = _build_synthetic_perturbation_anndata(n_genes=80)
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
    assert cal.report.calibrated_spearman_delta > 0.3
    assert cal.report.calibrated_top_deg_sign_acc >= 0.8

    ctrl_only = obs_adata[obs_adata.obs["perturbation"] == "DMSO"].copy()
    states = prepare_anndata(
        ctrl_only,
        groupby="cell_type",
        mean_deltas=cal.mean_deltas,
        decoder_genes=cal.genes,
        already_normalized_log1p=True,
    )
    perts = [PerturbationSpec(kind="clinical", name="DRUG_0", text="DRUG_0")]
    pred = predict_anndata(states, perts, cal.decoder, DryRunBackend(replay_map=stage1_map))

    net = {
        "PATH_TRUE": [f"GENE{i:03d}" for i in range(20, 26)],
        "PATH_NULL_1": [f"GENE{i:03d}" for i in range(30, 36)],
        "PATH_NULL_2": [f"GENE{i:03d}" for i in range(40, 46)],
    }
    score_pathways(pred, net, method="ulm", min_n=5, use_decoupler=False)
    assert "pathway_ulm_padj" in pred.obsm
    pvals = pred.obsm["pathway_ulm_pval"].to_numpy()
    padjs = pred.obsm["pathway_ulm_padj"].to_numpy()
    assert np.all(padjs >= pvals - 1e-12)
    assert np.all((padjs >= 0.0) & (padjs <= 1.0))

    top_df = top_pathways(pred, method="ulm", n_top=3)
    assert "padj" in top_df.columns
