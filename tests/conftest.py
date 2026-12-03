"""Shared pytest fixtures for anndata-cellgemma."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest


def build_synthetic_perturbation_anndata(
    n_genes: int = 80,
) -> tuple[ad.AnnData, dict[tuple[str, str], str]]:
    """Create a synthetic multi-cell-type perturbation AnnData with known mean-shift and residuals."""
    rng = np.random.default_rng(7)
    genes = [f"GENE{i:03d}" for i in range(n_genes)]
    groups = ["A549", "K562"]
    perts = [f"DRUG_{k}" for k in range(6)]

    true_mean_shift = np.zeros(n_genes, dtype=np.float32)
    true_mean_shift[:10] = 0.5
    true_mean_shift[10:20] = -0.3

    rows = []
    obs_meta = []
    stage1_outputs: dict[tuple[str, str], str] = {}

    for grp in groups:
        base_ctrl = rng.uniform(1.0, 4.0, size=n_genes).astype(np.float32)
        for _ in range(4):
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
            for _ in range(3):
                noise = rng.normal(0.0, 0.03, size=n_genes).astype(np.float32)
                post = np.maximum(0.0, base_ctrl + true_mean_shift + residual + noise)
                rows.append(post)
                obs_meta.append({"cell_type": grp, "perturbation": pert})

    obs_df = pd.DataFrame(obs_meta, index=[f"cell_{i}" for i in range(len(rows))])
    var_df = pd.DataFrame(index=pd.Index(genes, name="gene_symbol"))
    adata = ad.AnnData(X=np.stack(rows, axis=0).astype(np.float32), obs=obs_df, var=var_df)
    return adata, stage1_outputs


@pytest.fixture()
def synthetic_perturbation_data() -> tuple[ad.AnnData, dict[tuple[str, str], str]]:
    """Pytest fixture providing a synthetic perturbation cohort and Stage 1 map."""
    return build_synthetic_perturbation_anndata(n_genes=80)
