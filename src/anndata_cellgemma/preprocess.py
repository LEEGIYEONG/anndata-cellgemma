"""AnnData validation, gene alignment, pseudobulking, and CellGemma preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import anndata as ad
import numpy as np
from scipy import sparse

from .vocab import CellGemmaVocab, VocabMappingReport


@dataclass
class PreparedCellState:
    """Preprocessed pseudobulk control state aligned to a CellGemma decoder universe."""

    group_name: str
    bootstrap_idx: int
    n_cells: int
    genes: list[str]
    ctrl_expr: np.ndarray
    baseline: np.ndarray
    mean_delta_vec: np.ndarray
    vocab_report: VocabMappingReport


def validate_counts_matrix(X: np.ndarray | sparse.spmatrix, *, allow_float_log1p: bool = False) -> None:
    """Reject NaN/Inf and negative values (such as z-scored/scaled matrices)."""
    data = X.data if sparse.issparse(X) else np.asarray(X)
    if data.size == 0:
        raise ValueError("Expression matrix is empty.")
    if not np.all(np.isfinite(data)):
        raise ValueError("Expression matrix contains NaN or Inf values.")
    min_val = float(data.min())
    if min_val < 0.0:
        raise ValueError(
            f"Negative values detected (min={min_val:.4f}). "
            "CellGemma requires non-negative raw counts (or normalized log1p counts), "
            "not z-scored/scaled matrices."
        )
    if not allow_float_log1p and np.issubdtype(data.dtype, np.floating):
        # Heuristic check: raw counts stored as float still satisfy x == floor(x)
        flat = np.asarray(data).ravel()
        sample = flat[: min(10000, flat.size)]
        if np.any(np.abs(sample - np.floor(sample)) > 1e-4) and float(sample.max()) < 25.0:
            raise ValueError(
                "Expression matrix contains non-integer floats with small max (<25), "
                "suggesting it is already normalized/log-transformed. Pass `counts_layer` "
                "pointing to raw counts or set `already_normalized_log1p=True`."
            )


def _extract_matrix_and_genes(
    adata: ad.AnnData,
    counts_layer: str | None = None,
    use_raw: bool = False,
    symbol_col: str | None = None,
) -> tuple[np.ndarray | sparse.spmatrix, list[str], dict[str, str] | None]:
    if counts_layer is not None:
        if counts_layer not in adata.layers:
            raise KeyError(f"Layer {counts_layer!r} not found in adata.layers.")
        X = adata.layers[counts_layer]
        var_df = adata.var
    elif use_raw:
        if adata.raw is None:
            raise ValueError("`use_raw=True` requested, but `adata.raw` is None.")
        X = adata.raw.X
        var_df = adata.raw.var
    else:
        X = adata.X
        var_df = adata.var

    var_names = [str(v) for v in var_df.index]
    ens_map: dict[str, str] | None = None
    if symbol_col is not None:
        if symbol_col not in var_df.columns:
            raise KeyError(f"Column {symbol_col!r} not found in var DataFrame.")
        ens_map = {}
        for idx, sym in zip(var_df.index, var_df[symbol_col]):
            if sym is None or (isinstance(sym, float) and np.isnan(sym)):
                continue
            sym_str = str(sym).strip()
            if not sym_str or sym_str.upper() in ("NAN", "NONE", "NA"):
                continue
            ens_map[str(idx).upper()] = sym_str
    return X, var_names, ens_map


def _sum_rows(X: np.ndarray | sparse.spmatrix, row_indices: np.ndarray) -> np.ndarray:
    sub = X[row_indices]
    if sparse.issparse(sub):
        return np.asarray(sub.sum(axis=0), dtype=np.float64).ravel()
    return np.asarray(sub.sum(axis=0), dtype=np.float64).ravel()


def _mean_rows(X: np.ndarray | sparse.spmatrix, row_indices: np.ndarray) -> np.ndarray:
    sub = X[row_indices]
    if sparse.issparse(sub):
        return np.asarray(sub.mean(axis=0), dtype=np.float64).ravel()
    return np.asarray(sub.mean(axis=0), dtype=np.float64).ravel()


def _aggregate_mapped_vector(
    raw_vec: np.ndarray,
    mapped_symbols: Sequence[str | None],
    target_genes: Sequence[str],
    *,
    mode: str = "sum",
) -> np.ndarray:
    gene_to_idx = {g: i for i, g in enumerate(target_genes)}
    out = np.zeros(len(target_genes), dtype=np.float64)
    counts = np.zeros(len(target_genes), dtype=np.int64)
    for col_idx, sym in enumerate(mapped_symbols):
        if sym is None:
            continue
        t_idx = gene_to_idx.get(sym)
        if t_idx is not None:
            out[t_idx] += float(raw_vec[col_idx])
            counts[t_idx] += 1
    if mode == "mean":
        nonzero = counts > 0
        out[nonzero] /= counts[nonzero]
    return out


def library_size_norm_log1p(counts_vec: np.ndarray, target_sum: float = 1e4) -> np.ndarray:
    """Apply library-size normalization followed by log1p (CellGemma preprocessing)."""
    total = float(counts_vec.sum())
    if total <= 0.0:
        raise ValueError("Pseudobulk expression vector sums to zero; cannot normalize.")
    normed = (counts_vec / total) * float(target_sum)
    return np.log1p(normed).astype(np.float32)


def prepare_anndata(
    adata: ad.AnnData,
    *,
    groupby: str | None = None,
    counts_layer: str | None = None,
    use_raw: bool = False,
    symbol_col: str | None = None,
    ensembl_map: Mapping[str, str] | None = None,
    mean_deltas: Mapping[str, float] | None = None,
    decoder_genes: Iterable[str] | None = None,
    vocab: CellGemmaVocab | None = None,
    target_sum: float = 1e4,
    n_bootstrap: int = 1,
    bootstrap_frac: float = 0.8,
    seed: int = 42,
    min_cells: int = 1,
    already_normalized_log1p: bool = False,
) -> list[PreparedCellState]:
    """Convert an AnnData object into pseudobulked, aligned CellGemma PreparedCellState entries."""
    if n_bootstrap < 1:
        raise ValueError("`n_bootstrap` must be >= 1.")
    if not (0.0 < bootstrap_frac <= 1.0):
        raise ValueError("`bootstrap_frac` must be in (0, 1].")

    vocab_obj = vocab or CellGemmaVocab()
    X, var_names, col_ens_map = _extract_matrix_and_genes(
        adata, counts_layer=counts_layer, use_raw=use_raw, symbol_col=symbol_col
    )
    validate_counts_matrix(X, allow_float_log1p=already_normalized_log1p)

    merged_ens_map: dict[str, str] = {}
    if col_ens_map:
        merged_ens_map.update(col_ens_map)
    if ensembl_map:
        merged_ens_map.update({str(k).upper(): str(v) for k, v in ensembl_map.items()})

    norm_mean_deltas = (
        {k.upper(): float(v) for k, v in mean_deltas.items()}
        if mean_deltas is not None
        else {}
    )

    if decoder_genes is not None:
        target_genes = [vocab_obj.normalize_symbol(g) for g in decoder_genes]
    elif norm_mean_deltas:
        target_genes = sorted(norm_mean_deltas.keys())
    else:
        mapped_tmp, _ = vocab_obj.map_gene_names(var_names, ensembl_to_symbol=merged_ens_map)
        target_genes = sorted({g for g in mapped_tmp if g is not None and g in vocab_obj.genes})

    mapped_symbols, vocab_report = vocab_obj.map_gene_names(
        var_names,
        ensembl_to_symbol=merged_ens_map or None,
        decoder_genes=target_genes,
    )

    mean_delta_vec = np.array(
        [norm_mean_deltas.get(g, 0.0) for g in target_genes], dtype=np.float32
    )

    if groupby is not None:
        if groupby not in adata.obs.columns:
            raise KeyError(f"`groupby` column {groupby!r} not found in adata.obs.")
        groups: dict[str, np.ndarray] = {}
        series = adata.obs[groupby].astype(str)
        for g_val in series.unique():
            idx = np.flatnonzero(series.to_numpy() == g_val)
            if len(idx) >= min_cells:
                groups[str(g_val)] = idx
    else:
        if adata.n_obs < min_cells:
            raise ValueError(f"adata has {adata.n_obs} cells, fewer than `min_cells={min_cells}`.")
        groups = {"all_cells": np.arange(adata.n_obs)}

    if not groups:
        raise ValueError(f"No cell groups met `min_cells={min_cells}`.")

    rng = np.random.default_rng(seed)
    states: list[PreparedCellState] = []

    for group_name, cell_idx in groups.items():
        for b_idx in range(n_bootstrap):
            if n_bootstrap == 1:
                sample_idx = cell_idx
            else:
                draw_n = max(1, int(np.ceil(len(cell_idx) * bootstrap_frac)))
                sample_idx = rng.choice(cell_idx, size=draw_n, replace=True)

            if already_normalized_log1p:
                raw_vec = _mean_rows(X, sample_idx)
                ctrl_expr = _aggregate_mapped_vector(
                    raw_vec, mapped_symbols, target_genes, mode="mean"
                ).astype(np.float32)
            else:
                raw_vec = _sum_rows(X, sample_idx)
                aligned_counts = _aggregate_mapped_vector(
                    raw_vec, mapped_symbols, target_genes, mode="sum"
                )
                ctrl_expr = library_size_norm_log1p(aligned_counts, target_sum=target_sum)

            baseline = np.maximum(0.0, ctrl_expr + mean_delta_vec).astype(np.float32)
            states.append(
                PreparedCellState(
                    group_name=group_name,
                    bootstrap_idx=b_idx,
                    n_cells=int(len(sample_idx)),
                    genes=list(target_genes),
                    ctrl_expr=ctrl_expr,
                    baseline=baseline,
                    mean_delta_vec=mean_delta_vec,
                    vocab_report=vocab_report,
                )
            )
    return states
