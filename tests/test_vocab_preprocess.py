"""Unit and fixture tests for HGNC vocabulary mapping and AnnData preprocessing."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from anndata_cellgemma import (
    CellGemmaVocab,
    library_size_norm_log1p,
    prepare_anndata,
    validate_counts_matrix,
)


def test_bundled_gene_catalog_loads_19881_symbols():
    vocab = CellGemmaVocab()
    assert len(vocab.genes) == 19881
    assert "TP53" in vocab.genes
    assert "MYC" in vocab.genes
    assert "GPNMB" in vocab.genes


def test_ensembl_and_duplicate_symbol_mapping():
    vocab = CellGemmaVocab()
    mapped, report = vocab.map_gene_names(
        ["ENSG00000141510.12", "tp53", "myc", "ENSG99999999999", "  kras  "],
        ensembl_to_symbol={"ENSG00000141510": "TP53"},
        decoder_genes=["TP53", "MYC", "KRAS", "EGFR"],
    )
    assert mapped == ["TP53", "TP53", "MYC", None, "KRAS"]
    assert report.total_input_genes == 5
    assert report.unique_mapped_genes == 3
    assert report.duplicate_mapped_genes == ["TP53"]
    assert report.unmapped_genes == ["ENSG99999999999"]
    assert report.decoder_coverage == pytest.approx(0.75)


def test_validate_counts_rejects_negative_and_zscored():
    with pytest.raises(ValueError, match="Negative values detected"):
        validate_counts_matrix(np.array([[-0.5, 1.2], [0.0, 2.0]], dtype=np.float32))

    with pytest.raises(ValueError, match="already normalized/log-transformed"):
        validate_counts_matrix(np.array([[0.0, 1.432], [2.11, 0.5]], dtype=np.float32))

    validate_counts_matrix(np.array([[0.0, 1.432], [2.11, 0.5]], dtype=np.float32), allow_float_log1p=True)


def test_prepare_anndata_sparse_pseudobulk_and_bootstrap():
    counts = sparse.csr_matrix(
        np.array(
            [
                [10, 0, 5, 2],
                [12, 3, 5, 0],
                [0, 8, 2, 4],
                [2, 6, 4, 4],
            ],
            dtype=np.float32,
        )
    )
    obs = pd.DataFrame(
        {"cell_type": ["A549", "A549", "K562", "K562"]},
        index=["c1", "c2", "c3", "c4"],
    )
    var = pd.DataFrame(
        {"symbol": ["TP53", "MYC", "TP53", "KRAS"]},
        index=["ENSG00000141510.1", "MYC", "tp53_dup", "kras"],
    )
    adata = ad.AnnData(X=np.full((4, 4), -1.0, dtype=np.float32), obs=obs, var=var)
    adata.layers["counts"] = counts

    mean_deltas = {"TP53": 0.5, "MYC": -2.0, "KRAS": 0.1, "EGFR": 0.3}
    states = prepare_anndata(
        adata,
        groupby="cell_type",
        counts_layer="counts",
        symbol_col="symbol",
        mean_deltas=mean_deltas,
        decoder_genes=["TP53", "MYC", "KRAS", "EGFR"],
        n_bootstrap=3,
        seed=7,
    )
    assert len(states) == 6  # 2 cell types * 3 bootstraps
    a549_0 = states[0]
    assert a549_0.group_name == "A549"
    assert a549_0.genes == ["TP53", "MYC", "KRAS", "EGFR"]
    assert a549_0.ctrl_expr.dtype == np.float32
    assert np.all(a549_0.baseline >= 0.0)
    # EGFR absent in input -> ctrl_expr=0, baseline = max(0, 0 + 0.3) = 0.3
    assert a549_0.ctrl_expr[3] == pytest.approx(0.0)
    assert a549_0.baseline[3] == pytest.approx(0.3)
    # MYC negative delta clamped cleanly at 0 when needed
    assert np.allclose(a549_0.baseline, np.maximum(0.0, a549_0.ctrl_expr + a549_0.mean_delta_vec))


def test_library_size_norm_log1p_math():
    vec = np.array([100.0, 300.0, 0.0], dtype=np.float64)
    out = library_size_norm_log1p(vec, target_sum=1e4)
    expected = np.log1p(np.array([2500.0, 7500.0, 0.0], dtype=np.float32))
    assert np.allclose(out, expected, atol=1e-5)
