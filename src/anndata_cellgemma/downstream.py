"""Downstream pathway activity (decoupleR-compatible ULM/WMean), GMT, and Scanpy helpers."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Mapping, Sequence

import anndata as ad
import numpy as np
import pandas as pd
from scipy import stats


def load_gmt(gmt_path: str | Path) -> pd.DataFrame:
    """Parse an MSigDB/Reactome `.gmt` file into a decoupleR-style `(source, target, weight)` DataFrame."""
    rows: list[dict[str, object]] = []
    with open(gmt_path, encoding="utf-8") as f:
        for line in f:
            parts = [p.strip() for p in line.rstrip("\n").split("\t") if p.strip()]
            if len(parts) < 3:
                continue
            pathway = parts[0]
            for gene in parts[2:]:
                rows.append({"source": pathway, "target": gene.upper(), "weight": 1.0})
    if not rows:
        raise ValueError(f"No valid gene sets parsed from GMT file: {gmt_path}")
    return pd.DataFrame(rows)


def gene_sets_to_network(gene_sets: Mapping[str, Sequence[str]]) -> pd.DataFrame:
    """Convert a `{pathway: [genes...]}` dictionary to a `(source, target, weight)` DataFrame."""
    rows = [
        {"source": str(pathway), "target": str(gene).strip().upper(), "weight": 1.0}
        for pathway, genes in gene_sets.items()
        for gene in genes
        if str(gene).strip()
    ]
    if not rows:
        raise ValueError("`gene_sets` produced an empty network.")
    return pd.DataFrame(rows)


def _normalize_network(net: pd.DataFrame | Mapping[str, Sequence[str]]) -> pd.DataFrame:
    if isinstance(net, Mapping):
        df = gene_sets_to_network(net)
    else:
        df = net.copy()
    required = {"source", "target"}
    if not required.issubset(df.columns):
        raise ValueError(f"Network DataFrame must contain columns {required}, got {set(df.columns)}.")
    df["source"] = df["source"].astype(str)
    df["target"] = df["target"].astype(str).str.upper()
    if "weight" not in df.columns:
        df["weight"] = 1.0
    df["weight"] = df["weight"].astype(float)
    df = df.drop_duplicates(subset=["source", "target"])
    return df


def _run_ulm_pure(
    mat: np.ndarray,
    var_names: Sequence[str],
    obs_names: Sequence[str],
    net: pd.DataFrame,
    min_n: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Univariate Linear Model (ULM) t-value & two-sided p-value per (obs, source)."""
    gene_to_col = {str(g).upper(): i for i, g in enumerate(var_names)}
    n_obs, n_genes = mat.shape
    sources: list[str] = []
    score_cols: list[np.ndarray] = []
    pval_cols: list[np.ndarray] = []

    df_resid = n_genes - 2
    if df_resid < 1:
        raise ValueError("Need at least 3 genes in AnnData to compute ULM pathway statistics.")

    for source, grp in net.groupby("source", sort=True):
        matched_idx = []
        matched_w = []
        for tgt, w in zip(grp["target"], grp["weight"]):
            col = gene_to_col.get(str(tgt).upper())
            if col is not None:
                matched_idx.append(col)
                matched_w.append(float(w))
        if len(matched_idx) < min_n:
            continue

        x = np.zeros(n_genes, dtype=np.float64)
        x[matched_idx] = np.asarray(matched_w, dtype=np.float64)
        x_centered = x - x.mean()
        sxx = float(np.dot(x_centered, x_centered))
        if sxx < 1e-12:
            continue

        y = np.asarray(mat, dtype=np.float64)
        y_centered = y - y.mean(axis=1, keepdims=True)
        slope = (y_centered @ x_centered) / sxx
        residuals = y_centered - np.outer(slope, x_centered)
        s2 = np.sum(residuals**2, axis=1) / df_resid
        se = np.sqrt(np.maximum(s2 / sxx, 1e-18))
        t_vals = slope / se
        p_vals = 2.0 * stats.t.sf(np.abs(t_vals), df=df_resid)

        sources.append(str(source))
        score_cols.append(t_vals)
        pval_cols.append(p_vals)

    if not sources:
        raise ValueError(
            f"No pathways in `net` had >= {min_n} overlapping genes with AnnData.var_names."
        )

    scores_df = pd.DataFrame(np.column_stack(score_cols), index=obs_names, columns=sources)
    pvals_df = pd.DataFrame(np.column_stack(pval_cols), index=obs_names, columns=sources)
    return scores_df, pvals_df


def _run_wmean_pure(
    mat: np.ndarray,
    var_names: Sequence[str],
    obs_names: Sequence[str],
    net: pd.DataFrame,
    min_n: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Weighted mean pathway score with analytical z-score p-values."""
    gene_to_col = {str(g).upper(): i for i, g in enumerate(var_names)}
    n_obs = mat.shape[0]
    sources: list[str] = []
    score_cols: list[np.ndarray] = []
    pval_cols: list[np.ndarray] = []

    row_means = np.mean(mat, axis=1)
    row_stds = np.maximum(np.std(mat, axis=1), 1e-8)

    for source, grp in net.groupby("source", sort=True):
        matched_idx = []
        matched_w = []
        for tgt, w in zip(grp["target"], grp["weight"]):
            col = gene_to_col.get(str(tgt).upper())
            if col is not None:
                matched_idx.append(col)
                matched_w.append(float(w))
        if len(matched_idx) < min_n:
            continue

        w_arr = np.asarray(matched_w, dtype=np.float64)
        denom = float(np.sum(np.abs(w_arr)))
        if denom < 1e-12:
            continue
        sub = np.asarray(mat[:, matched_idx], dtype=np.float64)
        wmean = (sub @ w_arr) / denom
        # Standard error under null gene-sampling with weights
        se = row_stds * np.sqrt(np.sum(w_arr**2)) / denom
        z_vals = (wmean - row_means) / np.maximum(se, 1e-8)
        p_vals = 2.0 * stats.norm.sf(np.abs(z_vals))

        sources.append(str(source))
        score_cols.append(wmean)
        pval_cols.append(p_vals)

    if not sources:
        raise ValueError(
            f"No pathways in `net` had >= {min_n} overlapping genes with AnnData.var_names."
        )

    return (
        pd.DataFrame(np.column_stack(score_cols), index=obs_names, columns=sources),
        pd.DataFrame(np.column_stack(pval_cols), index=obs_names, columns=sources),
    )


def _bh_fdr(pvals_df: pd.DataFrame) -> pd.DataFrame:
    """Compute Benjamini-Hochberg FDR adjusted p-values per observation row."""
    arr = pvals_df.to_numpy(dtype=np.float64)
    out = np.empty_like(arr)
    for row_idx in range(arr.shape[0]):
        row = arr[row_idx]
        if hasattr(stats, "false_discovery_control"):
            out[row_idx] = stats.false_discovery_control(row, method="bh")
        else:
            m = row.size
            order = np.argsort(row)
            ranked = row[order]
            adj = ranked * m / np.arange(1, m + 1)
            adj = np.minimum.accumulate(adj[::-1])[::-1]
            out[row_idx, order] = np.clip(adj, 0.0, 1.0)
    return pd.DataFrame(out, index=pvals_df.index, columns=pvals_df.columns)


def score_pathways(
    pred_adata: ad.AnnData,
    net: pd.DataFrame | Mapping[str, Sequence[str]],
    *,
    layer: str = "cellgemma_lfc",
    method: str = "ulm",
    min_n: int = 5,
    use_decoupler: bool = True,
) -> ad.AnnData:
    """Score biological pathway or TF activity on CellGemma-predicted expression shifts.

    Defaults to `layer='cellgemma_lfc'` (Stage 2 total predicted LFC) to avoid
    distorting enrichment with Stage 1 mean-shift residuals. Writes scores, raw p-values,
    and Benjamini-Hochberg FDR adjusted p-values (`pathway_<method>_padj`) to `.obsm`.
    """
    if layer == "cellgemma_residual_rank":
        warnings.warn(
            "Scoring pathways on `cellgemma_residual_rank` reflects deviation from the "
            "dataset-wide mean-shift rather than total perturbation LFC (`cellgemma_lfc`).",
            UserWarning,
            stacklevel=2,
        )

    if layer not in pred_adata.layers:
        raise KeyError(f"Layer {layer!r} not found in pred_adata.layers.")

    norm_net = _normalize_network(net)
    mat = np.asarray(pred_adata.layers[layer], dtype=np.float64)
    method_low = method.lower()

    scores_df: pd.DataFrame | None = None
    pvals_df: pd.DataFrame | None = None
    padj_df: pd.DataFrame | None = None
    engine_used = "built-in"

    if use_decoupler:
        try:
            import decoupler as dc  # type: ignore

            tmp = ad.AnnData(
                X=mat.copy(),
                obs=pred_adata.obs.copy(),
                var=pred_adata.var.copy(),
            )
            mt_ns = getattr(dc, "mt", None)
            if mt_ns is not None and hasattr(mt_ns, method_low):
                getattr(mt_ns, method_low)(data=tmp, net=norm_net, tmin=min_n)
                scores_df = tmp.obsm[f"score_{method_low}"]
                pvals_df = tmp.obsm.get(f"pval_{method_low}")
                padj_df = tmp.obsm.get(f"padj_{method_low}")
                if pvals_df is None and padj_df is not None:
                    pvals_df = padj_df
                engine_used = "decoupler"
        except Exception:
            scores_df = None

    if scores_df is None or pvals_df is None:
        if method_low == "ulm":
            scores_df, pvals_df = _run_ulm_pure(
                mat, pred_adata.var_names, pred_adata.obs_names, norm_net, min_n=min_n
            )
        elif method_low == "wmean":
            scores_df, pvals_df = _run_wmean_pure(
                mat, pred_adata.var_names, pred_adata.obs_names, norm_net, min_n=min_n
            )
        else:
            raise ValueError(f"Unsupported built-in pathway method {method!r}; use 'ulm' or 'wmean'.")

    if padj_df is None:
        padj_df = _bh_fdr(pvals_df)

    pred_adata.obsm[f"pathway_{method_low}_score"] = scores_df
    pred_adata.obsm[f"pathway_{method_low}_pval"] = pvals_df
    pred_adata.obsm[f"pathway_{method_low}_padj"] = padj_df
    pred_adata.uns["cellgemma_pathway_meta"] = {
        "layer": layer,
        "method": method_low,
        "min_n": min_n,
        "fdr_method": "benjamini_hochberg",
        "engine": engine_used,
        "n_pathways": int(scores_df.shape[1]),
    }
    return pred_adata


def top_pathways(
    pred_adata: ad.AnnData,
    *,
    method: str = "ulm",
    n_top: int = 10,
) -> pd.DataFrame:
    """Return a tidy table of top up/down pathways ranked by absolute score per sample."""
    method_low = method.lower()
    score_key = f"pathway_{method_low}_score"
    pval_key = f"pathway_{method_low}_pval"
    padj_key = f"pathway_{method_low}_padj"
    if score_key not in pred_adata.obsm:
        raise KeyError(f"{score_key!r} not found in pred_adata.obsm. Run `score_pathways()` first.")

    scores: pd.DataFrame = pred_adata.obsm[score_key]
    pvals: pd.DataFrame = pred_adata.obsm[pval_key]
    padjs: pd.DataFrame = pred_adata.obsm[padj_key] if padj_key in pred_adata.obsm else pvals

    rows = []
    for obs_id in scores.index:
        s_row = scores.loc[obs_id]
        p_row = pvals.loc[obs_id]
        q_row = padjs.loc[obs_id]
        order = np.argsort(-np.abs(s_row.to_numpy()))[:n_top]
        for idx in order:
            pathway = scores.columns[int(idx)]
            rows.append(
                {
                    "obs_id": obs_id,
                    "pathway": pathway,
                    "score": float(s_row[pathway]),
                    "pval": float(p_row[pathway]),
                    "padj": float(q_row[pathway]),
                }
            )
    return pd.DataFrame(rows)


def decompose_mean_vs_residual(
    pred_adata: ad.AnnData,
    obs_id: str | None = None,
    n_top: int = 20,
) -> pd.DataFrame:
    """Decompose total predicted LFC into `mean_shift` + `residual` per gene."""
    for req in ("cellgemma_pred", "cellgemma_lfc", "cellgemma_ctrl", "cellgemma_baseline"):
        if req not in pred_adata.layers:
            raise KeyError(f"Required layer {req!r} missing from pred_adata.layers.")

    target_obs = [obs_id] if obs_id is not None else list(pred_adata.obs_names)
    rows = []
    genes = list(pred_adata.var_names)

    for oid in target_obs:
        r_idx = pred_adata.obs_names.get_loc(oid)
        ctrl = np.asarray(pred_adata.layers["cellgemma_ctrl"][r_idx], dtype=np.float32)
        base = np.asarray(pred_adata.layers["cellgemma_baseline"][r_idx], dtype=np.float32)
        pred = np.asarray(pred_adata.layers["cellgemma_pred"][r_idx], dtype=np.float32)
        total_lfc = np.asarray(pred_adata.layers["cellgemma_lfc"][r_idx], dtype=np.float32)

        mean_shift = base - ctrl
        residual = pred - base
        order = np.argsort(-np.abs(total_lfc))[:n_top]
        for g_idx in order:
            rows.append(
                {
                    "obs_id": oid,
                    "gene": genes[int(g_idx)],
                    "total_lfc": float(total_lfc[int(g_idx)]),
                    "mean_shift": float(mean_shift[int(g_idx)]),
                    "residual": float(residual[int(g_idx)]),
                }
            )
    return pd.DataFrame(rows)


def embed_predictions(
    pred_adata: ad.AnnData,
    *,
    layer: str = "cellgemma_lfc",
    n_comps: int = 10,
    run_umap: bool = True,
) -> ad.AnnData:
    """Compute PCA (and UMAP via Scanpy when installed) on CellGemma predictions."""
    mat = np.asarray(pred_adata.layers[layer], dtype=np.float64)
    if mat.shape[0] < 2:
        raise ValueError("Need at least 2 observations in `pred_adata` to compute embeddings.")

    try:
        import scanpy as sc  # type: ignore

        work = ad.AnnData(X=mat, obs=pred_adata.obs.copy(), var=pred_adata.var.copy())
        eff_comps = max(1, min(n_comps, work.n_obs - 1, work.n_vars - 1))
        sc.tl.pca(work, n_comps=eff_comps)
        pred_adata.obsm["X_pca"] = work.obsm["X_pca"]
        if run_umap and work.n_obs >= 4:
            sc.pp.neighbors(work, n_neighbors=min(15, work.n_obs - 1), use_rep="X_pca")
            sc.tl.umap(work)
            pred_adata.obsm["X_umap"] = work.obsm["X_umap"]
        return pred_adata
    except ImportError:
        # Pure NumPy SVD PCA fallback when Scanpy is not installed
        centered = mat - mat.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        eff_comps = max(1, min(n_comps, vt.shape[0], mat.shape[0]))
        pred_adata.obsm["X_pca"] = (centered @ vt[:eff_comps].T).astype(np.float32)
        return pred_adata
