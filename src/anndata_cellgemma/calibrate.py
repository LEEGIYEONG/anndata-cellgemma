"""Few-shot Stage 2 ExpressionDecoder calibration with perturbation-grouped validation."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import anndata as ad
import numpy as np
import torch
from scipy import stats

from .backends import InferenceBackend, resolve_backend
from .decoder import ExpressionDecoder, build_decoder_features, parse_residual_tokens
from .preprocess import library_size_norm_log1p, prepare_anndata, validate_counts_matrix
from .prompt import PerturbationSpec, build_prompt, format_perturbation_text, wrap_gemma4_turn
from .vocab import CellGemmaVocab


@dataclass(frozen=True)
class FoldMetrics:
    """Held-out evaluation metrics for a single perturbation-grouped CV fold."""

    fold_idx: int
    val_perturbations: list[str]
    n_val_samples: int
    mean_shift_pearson_delta: float
    calibrated_pearson_delta: float
    calibrated_spearman_delta: float
    calibrated_top_deg_sign_acc: float
    delta_improvement: float
    mean_shift_mse: float
    calibrated_mse: float


@dataclass(frozen=True)
class CalibrationReport:
    """Cross-validated calibration summary proving Stage 2 generalization."""

    n_perturbations: int
    n_folds: int
    mean_shift_pearson_delta: float
    calibrated_pearson_delta: float
    calibrated_spearman_delta: float
    calibrated_top_deg_sign_acc: float
    mean_delta_improvement: float
    mean_shift_mse: float
    calibrated_mse: float
    folds: list[FoldMetrics] = field(default_factory=list)


@dataclass
class CalibrationResult:
    """Fitted custom ExpressionDecoder, mean_delta_global, and CV benchmark report."""

    decoder: ExpressionDecoder
    mean_deltas: dict[str, float]
    genes: list[str]
    report: CalibrationReport


def _safe_pearson_delta(pred_lfc: np.ndarray, obs_lfc: np.ndarray) -> float:
    if pred_lfc.size < 2 or np.std(pred_lfc) < 1e-12 or np.std(obs_lfc) < 1e-12:
        return 0.0
    r, _ = stats.pearsonr(pred_lfc, obs_lfc)
    return float(r) if np.isfinite(r) else 0.0


def _safe_spearman_delta(pred_lfc: np.ndarray, obs_lfc: np.ndarray) -> float:
    if pred_lfc.size < 2 or np.std(pred_lfc) < 1e-12 or np.std(obs_lfc) < 1e-12:
        return 0.0
    r, _ = stats.spearmanr(pred_lfc, obs_lfc)
    return float(r) if np.isfinite(r) else 0.0


def _top_deg_sign_accuracy(pred_lfc: np.ndarray, obs_lfc: np.ndarray, top_k: int = 20) -> float:
    nonzero_mask = np.abs(obs_lfc) > 1e-6
    if not np.any(nonzero_mask):
        return 0.0
    nz_indices = np.flatnonzero(nonzero_mask)
    order = nz_indices[np.argsort(-np.abs(obs_lfc[nz_indices]))]
    idx = order[: min(int(top_k), order.size)]
    return float(np.mean(np.sign(pred_lfc[idx]) == np.sign(obs_lfc[idx])))


def _compute_group_pert_profiles(
    obs_adata: ad.AnnData,
    *,
    condition_col: str,
    control_label: str,
    groupby: str | None,
    counts_layer: str | None,
    use_raw: bool,
    symbol_col: str | None,
    target_genes: list[str],
    target_sum: float,
    already_normalized_log1p: bool,
) -> tuple[dict[str, np.ndarray], list[tuple[str, str, np.ndarray, np.ndarray]]]:
    """Extract aligned `(ctrl_expr, obs_post_expr)` pairs per `(group, perturbation)`."""
    if condition_col not in obs_adata.obs.columns:
        raise KeyError(f"`condition_col` {condition_col!r} not found in obs_adata.obs.")

    X_check = (
        obs_adata.layers[counts_layer]
        if counts_layer is not None
        else (obs_adata.raw.X if use_raw and obs_adata.raw is not None else obs_adata.X)
    )
    validate_counts_matrix(X_check, allow_float_log1p=already_normalized_log1p)

    cond_series = obs_adata.obs[condition_col].astype(str)
    ctrl_mask = cond_series == str(control_label)
    if not bool(ctrl_mask.any()):
        raise ValueError(f"No control cells found with {condition_col} == {control_label!r}.")

    ctrl_adata = obs_adata[ctrl_mask].copy()
    ctrl_states = prepare_anndata(
        ctrl_adata,
        groupby=groupby,
        counts_layer=counts_layer,
        use_raw=use_raw,
        symbol_col=symbol_col,
        decoder_genes=target_genes,
        target_sum=target_sum,
        already_normalized_log1p=already_normalized_log1p,
    )
    ctrl_by_group = {s.group_name: s.ctrl_expr for s in ctrl_states}

    samples: list[tuple[str, str, np.ndarray, np.ndarray]] = []
    perts = [p for p in cond_series.unique() if p != str(control_label)]
    if not perts:
        raise ValueError("No non-control perturbations found in `obs_adata`.")

    for pert_name in perts:
        p_adata = obs_adata[cond_series == pert_name].copy()
        p_states = prepare_anndata(
            p_adata,
            groupby=groupby,
            counts_layer=counts_layer,
            use_raw=use_raw,
            symbol_col=symbol_col,
            decoder_genes=target_genes,
            target_sum=target_sum,
            already_normalized_log1p=already_normalized_log1p,
        )
        for st in p_states:
            if st.group_name not in ctrl_by_group:
                continue
            samples.append((st.group_name, str(pert_name), ctrl_by_group[st.group_name], st.ctrl_expr))

    if not samples:
        raise ValueError("No matched (group, perturbation) pairs overlapped with control groups.")
    return ctrl_by_group, samples


def _fit_decoder_mlp(
    samples: Sequence[tuple[str, str, np.ndarray, np.ndarray]],
    raw_texts: Mapping[tuple[str, str], str],
    genes: Sequence[str],
    mean_delta_vec: np.ndarray,
    *,
    init_decoder: ExpressionDecoder | None = None,
    epochs: int = 40,
    lr: float = 5e-3,
    batch_size: int = 128,
    weight_decay: float = 1e-4,
    seed: int = 42,
    device: str = "cpu",
) -> ExpressionDecoder:
    """Fit or fine-tune an ExpressionDecoder MLP on `(features, baseline) -> obs - baseline`."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    if init_decoder is not None:
        decoder = copy.deepcopy(init_decoder).to(device)
    else:
        decoder = ExpressionDecoder(input_dim=12, hidden_dims=(32, 32, 32)).to(device)

    gene_to_idx = {g: i for i, g in enumerate(genes)}
    feat_chunks: list[torch.Tensor] = []
    base_chunks: list[torch.Tensor] = []
    target_chunks: list[torch.Tensor] = []

    for grp, pert, ctrl_expr, obs_expr in samples:
        baseline = np.maximum(0.0, ctrl_expr + mean_delta_vec).astype(np.float32)
        text = raw_texts.get((grp, pert), "")
        parsed = parse_residual_tokens(text, gene_to_idx)
        if not (parsed.up or parsed.down):
            continue
        feats, base_vals, idxs = build_decoder_features(
            parsed.up, parsed.down, gene_to_idx, baseline, is_truncated=False
        )
        target_delta = torch.tensor(
            (obs_expr[idxs] - baseline[idxs]).astype(np.float32),
            dtype=torch.float32,
        )
        feat_chunks.append(feats)
        base_chunks.append(base_vals)
        target_chunks.append(target_delta)

    if not feat_chunks:
        return decoder.eval()

    X_feat = torch.cat(feat_chunks, dim=0)
    X_base = torch.cat(base_chunks, dim=0)
    Y_delta = torch.cat(target_chunks, dim=0).view(-1, 1)

    n_total = X_feat.shape[0]
    if n_total < 2:
        # BatchNorm1d requires >= 2 samples during .train(); return initialized decoder safely.
        return decoder.eval()

    decoder.train()
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = torch.nn.MSELoss()

    eff_batch = max(2, min(int(batch_size), n_total))
    for _ in range(epochs):
        perm = torch.randperm(n_total)
        batches: list[torch.Tensor] = [
            perm[start : start + eff_batch] for start in range(0, n_total, eff_batch)
        ]
        # Fold trailing singleton into the previous batch so BatchNorm1d(13) keeps 100% of samples
        if len(batches) >= 2 and batches[-1].numel() == 1:
            tail = batches.pop()
            batches[-1] = torch.cat([batches[-1], tail], dim=0)
        for b_idx in batches:
            if b_idx.numel() < 2:
                continue
            optimizer.zero_grad(set_to_none=True)
            pred = decoder(X_feat[b_idx].to(device), X_base[b_idx].to(device))
            loss = loss_fn(pred, Y_delta[b_idx].to(device))
            loss.backward()
            optimizer.step()

    return decoder.eval()


def _evaluate_samples(
    samples: Sequence[tuple[str, str, np.ndarray, np.ndarray]],
    raw_texts: Mapping[tuple[str, str], str],
    genes: Sequence[str],
    mean_delta_vec: np.ndarray,
    decoder: ExpressionDecoder,
    device: str = "cpu",
) -> tuple[float, float, float, float, float, float]:
    """Return `(ms_pearson_delta, cal_pearson_delta, cal_spearman_delta, sign_acc, ms_mse, cal_mse)`."""
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    ms_corrs, cal_corrs, cal_spearmans, sign_accs, ms_mses, cal_mses = [], [], [], [], [], []
    decoder.eval()

    for grp, pert, ctrl_expr, obs_expr in samples:
        baseline = np.maximum(0.0, ctrl_expr + mean_delta_vec).astype(np.float32)
        obs_lfc = obs_expr - ctrl_expr
        ms_lfc = baseline - ctrl_expr

        text = raw_texts.get((grp, pert), "")
        parsed = parse_residual_tokens(text, gene_to_idx)
        res_vec = np.zeros_like(baseline, dtype=np.float32)
        if parsed.up or parsed.down:
            feats, base_vals, idxs = build_decoder_features(
                parsed.up, parsed.down, gene_to_idx, baseline, is_truncated=False
            )
            with torch.no_grad():
                deltas = decoder(feats.to(device), base_vals.to(device))
            res_vec[idxs] = deltas.cpu().numpy().flatten().astype(np.float32)

        cal_expr = baseline + res_vec
        cal_lfc = cal_expr - ctrl_expr

        ms_corrs.append(_safe_pearson_delta(ms_lfc, obs_lfc))
        cal_corrs.append(_safe_pearson_delta(cal_lfc, obs_lfc))
        cal_spearmans.append(_safe_spearman_delta(cal_lfc, obs_lfc))
        sign_accs.append(_top_deg_sign_accuracy(cal_lfc, obs_lfc, top_k=20))
        ms_mses.append(float(np.mean((ms_lfc - obs_lfc) ** 2)))
        cal_mses.append(float(np.mean((cal_lfc - obs_lfc) ** 2)))

    return (
        float(np.mean(ms_corrs)),
        float(np.mean(cal_corrs)),
        float(np.mean(cal_spearmans)),
        float(np.mean(sign_accs)),
        float(np.mean(ms_mses)),
        float(np.mean(cal_mses)),
    )


def calibrate_decoder(
    obs_adata: ad.AnnData,
    *,
    condition_col: str = "perturbation",
    control_label: str = "DMSO",
    groupby: str | None = None,
    counts_layer: str | None = None,
    use_raw: bool = False,
    symbol_col: str | None = None,
    perturbation_specs: Mapping[str, PerturbationSpec] | None = None,
    backend: InferenceBackend | str | None = None,
    stage1_outputs: Mapping[tuple[str, str], str] | None = None,
    kg_sentences: Mapping[str, str] | None = None,
    init_decoder: ExpressionDecoder | None = None,
    decoder_genes: Sequence[str] | None = None,
    n_folds: int = 3,
    epochs: int = 40,
    lr: float = 5e-3,
    batch_size: int = 128,
    target_sum: float = 1e4,
    already_normalized_log1p: bool = False,
    top_k: int = 1000,
    seed: int = 42,
    device: str = "cpu",
) -> CalibrationResult:
    """Calibrate a custom Stage 2 ExpressionDecoder with leakage-free perturbation CV.

    Splits samples strictly by `condition_col` (never random cell splits) and computes
    `mean_delta_global` inside each training fold only. After reporting held-out
    Pearson delta metrics, refits the final decoder & `mean_delta_global` on all
    observed perturbations for deployment.
    """
    vocab = CellGemmaVocab()
    if decoder_genes is not None:
        target_genes = [vocab.normalize_symbol(g) for g in decoder_genes]
    else:
        mapped, _ = vocab.map_gene_names([str(v) for v in obs_adata.var_names])
        target_genes = sorted({g for g in mapped if g is not None and g in vocab.genes})
        if not target_genes:
            target_genes = list(dict.fromkeys(vocab.normalize_symbol(str(v)) for v in obs_adata.var_names))

    _, samples = _compute_group_pert_profiles(
        obs_adata,
        condition_col=condition_col,
        control_label=control_label,
        groupby=groupby,
        counts_layer=counts_layer,
        use_raw=use_raw,
        symbol_col=symbol_col,
        target_genes=target_genes,
        target_sum=target_sum,
        already_normalized_log1p=already_normalized_log1p,
    )

    unique_perts = sorted({s[1] for s in samples})
    if len(unique_perts) < 2:
        raise ValueError(
            "calibrate_decoder requires at least 2 distinct non-control perturbations "
            "for leakage-free held-out cross-validation."
        )

    eff_folds = min(int(n_folds), len(unique_perts))
    rng = np.random.default_rng(seed)
    shuffled_perts = list(unique_perts)
    rng.shuffle(shuffled_perts)
    pert_folds = [list(arr) for arr in np.array_split(shuffled_perts, eff_folds)]

    resolved_backend = resolve_backend(backend) if backend is not None else None
    if resolved_backend is None and stage1_outputs is None:
        raise ValueError("Provide either `backend` or precomputed `stage1_outputs`.")

    fold_metrics: list[FoldMetrics] = []

    def _get_stage1_for_fold(
        fold_samples: Sequence[tuple[str, str, np.ndarray, np.ndarray]],
        train_mean_delta: np.ndarray,
    ) -> dict[tuple[str, str], str]:
        if stage1_outputs is not None:
            return {
                (grp, pert): stage1_outputs[(grp, pert)]
                for grp, pert, _, _ in fold_samples
                if (grp, pert) in stage1_outputs
            }
        assert resolved_backend is not None
        prompts, keys = [], []
        for grp, pert, ctrl_expr, _ in fold_samples:
            if perturbation_specs and pert in perturbation_specs:
                spec = perturbation_specs[pert]
            else:
                spec = PerturbationSpec(kind="clinical", name=pert, text=pert)
            p_txt = format_perturbation_text(spec, kg_sentences=kg_sentences)
            baseline = np.maximum(0.0, ctrl_expr + train_mean_delta).astype(np.float32)
            inner = build_prompt(p_txt, target_genes, ctrl_expr, baseline, top_k=top_k)
            prompts.append(wrap_gemma4_turn(inner))
            keys.append((grp, pert))
        gens = resolved_backend.generate_batch(prompts, keys=keys)
        return {k: g.raw_text for k, g in zip(keys, gens)}

    for f_idx, val_perts in enumerate(pert_folds):
        val_set = set(val_perts)
        train_samples = [s for s in samples if s[1] not in val_set]
        val_samples = [s for s in samples if s[1] in val_set]

        # Compute mean_delta_global STRICTLY from training fold (zero leakage!)
        train_deltas = np.stack([obs - ctrl for _, _, ctrl, obs in train_samples], axis=0)
        fold_mean_delta = train_deltas.mean(axis=0).astype(np.float32)

        fold_texts = _get_stage1_for_fold(train_samples + val_samples, fold_mean_delta)
        fold_dec = _fit_decoder_mlp(
            train_samples,
            fold_texts,
            target_genes,
            fold_mean_delta,
            init_decoder=init_decoder,
            epochs=epochs,
            lr=lr,
            batch_size=batch_size,
            seed=seed + f_idx,
            device=device,
        )
        ms_r, cal_r, cal_rho, sign_acc, ms_mse, cal_mse = _evaluate_samples(
            val_samples, fold_texts, target_genes, fold_mean_delta, fold_dec, device=device
        )
        fold_metrics.append(
            FoldMetrics(
                fold_idx=f_idx,
                val_perturbations=sorted(val_set),
                n_val_samples=len(val_samples),
                mean_shift_pearson_delta=round(ms_r, 6),
                calibrated_pearson_delta=round(cal_r, 6),
                calibrated_spearman_delta=round(cal_rho, 6),
                calibrated_top_deg_sign_acc=round(sign_acc, 6),
                delta_improvement=round(cal_r - ms_r, 6),
                mean_shift_mse=round(ms_mse, 6),
                calibrated_mse=round(cal_mse, 6),
            )
        )

    # Final refit on all observed perturbations for deployment
    all_deltas = np.stack([obs - ctrl for _, _, ctrl, obs in samples], axis=0)
    final_mean_delta = all_deltas.mean(axis=0).astype(np.float32)
    final_texts = _get_stage1_for_fold(samples, final_mean_delta)
    final_decoder = _fit_decoder_mlp(
        samples,
        final_texts,
        target_genes,
        final_mean_delta,
        init_decoder=init_decoder,
        epochs=epochs,
        lr=lr,
        batch_size=batch_size,
        seed=seed,
        device=device,
    )

    report = CalibrationReport(
        n_perturbations=len(unique_perts),
        n_folds=eff_folds,
        mean_shift_pearson_delta=round(float(np.mean([f.mean_shift_pearson_delta for f in fold_metrics])), 6),
        calibrated_pearson_delta=round(float(np.mean([f.calibrated_pearson_delta for f in fold_metrics])), 6),
        calibrated_spearman_delta=round(float(np.mean([f.calibrated_spearman_delta for f in fold_metrics])), 6),
        calibrated_top_deg_sign_acc=round(float(np.mean([f.calibrated_top_deg_sign_acc for f in fold_metrics])), 6),
        mean_delta_improvement=round(float(np.mean([f.delta_improvement for f in fold_metrics])), 6),
        mean_shift_mse=round(float(np.mean([f.mean_shift_mse for f in fold_metrics])), 6),
        calibrated_mse=round(float(np.mean([f.calibrated_mse for f in fold_metrics])), 6),
        folds=fold_metrics,
    )
    mean_deltas_dict = {g: float(v) for g, v in zip(target_genes, final_mean_delta)}
    return CalibrationResult(
        decoder=final_decoder,
        mean_deltas=mean_deltas_dict,
        genes=target_genes,
        report=report,
    )
