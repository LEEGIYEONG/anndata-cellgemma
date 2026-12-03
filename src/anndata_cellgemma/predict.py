"""End-to-end prediction orchestration writing scverse-compliant AnnData outputs."""

from __future__ import annotations

from collections import defaultdict
from typing import Mapping, Sequence

import anndata as ad
import numpy as np
import pandas as pd

from .backends import InferenceBackend, resolve_backend
from .chemistry import inspect_molecule
from .decoder import ExpressionDecoder, reconstruct_expression
from .preprocess import PreparedCellState
from .prompt import PerturbationSpec, build_prompt, format_perturbation_text, wrap_gemma4_turn

RESEARCH_DISCLAIMER = (
    "CellGemma predictions reflect in vitro transcriptomic patterns for exploratory "
    "hypothesis generation only (~48.9% biological signal across benchmarks) and require "
    "independent wet-lab validation."
)


def predict_anndata(
    prepared_states: Sequence[PreparedCellState],
    perturbations: Sequence[PerturbationSpec],
    decoder: ExpressionDecoder,
    backend: InferenceBackend | str,
    *,
    kg_sentences: Mapping[str, str] | None = None,
    reference_smiles: Sequence[str] | None = None,
    ood_threshold: float = 0.35,
    top_k: int = 1000,
    aggregate_bootstraps: bool = True,
    is_truncated_override: bool | None = None,
) -> ad.AnnData:
    """Run two-stage CellGemma inference and assemble an AnnData result object."""
    if not prepared_states:
        raise ValueError("`prepared_states` cannot be empty.")
    if not perturbations:
        raise ValueError("`perturbations` cannot be empty.")

    resolved_backend = resolve_backend(backend)

    mol_checks = {}
    pert_texts: dict[str, str] = {}
    for p in perturbations:
        pert_texts[p.name] = format_perturbation_text(p, kg_sentences=kg_sentences)
        if p.kind == "drug" and p.smiles is not None:
            mol_checks[p.name] = inspect_molecule(
                p.smiles,
                reference_smiles=reference_smiles,
                ood_threshold=ood_threshold,
            )

    jobs: list[tuple[PreparedCellState, PerturbationSpec, str]] = []
    keys: list[tuple[str, str]] = []
    for state in prepared_states:
        for pert in perturbations:
            inner = build_prompt(
                pert_texts[pert.name],
                state.genes,
                state.ctrl_expr,
                state.baseline,
                top_k=top_k,
            )
            jobs.append((state, pert, wrap_gemma4_turn(inner)))
            keys.append((state.group_name, pert.name))

    generations = resolved_backend.generate_batch([j[2] for j in jobs], keys=keys)

    raw_records = []
    for (state, pert, _), gen in zip(jobs, generations):
        trunc = gen.is_truncated if is_truncated_override is None else is_truncated_override
        recon = reconstruct_expression(
            gen.raw_text,
            state.genes,
            state.ctrl_expr,
            state.baseline,
            decoder,
            is_truncated=trunc,
        )
        raw_records.append((state, pert, gen, recon))

    genes = prepared_states[0].genes
    grouped: dict[tuple[str, str], list[tuple]] = defaultdict(list)
    for rec in raw_records:
        state, pert, _, _ = rec
        key = (
            (state.group_name, pert.name)
            if aggregate_bootstraps
            else (f"{state.group_name}__b{state.bootstrap_idx}", pert.name)
        )
        grouped[key].append(rec)

    pred_rows, lfc_rows, lfc_std_rows = [], [], []
    rank_rows, ctrl_rows, base_rows = [], [], []
    obs_rows = []
    obs_names = []
    meta_records = []

    for (grp_label, pert_name), items in grouped.items():
        first_state, first_pert, _, _ = items[0]
        preds = np.stack([it[3].predicted_expr for it in items], axis=0)
        lfcs = np.stack([it[3].predicted_lfc for it in items], axis=0)
        ranks = np.stack([it[3].residual_rank_vec for it in items], axis=0)
        ctrls = np.stack([it[0].ctrl_expr for it in items], axis=0)
        bases = np.stack([it[0].baseline for it in items], axis=0)

        pred_rows.append(preds.mean(axis=0))
        lfc_rows.append(lfcs.mean(axis=0))
        lfc_std_rows.append(lfcs.std(axis=0))
        rank_rows.append(ranks.mean(axis=0))
        ctrl_rows.append(ctrls.mean(axis=0))
        base_rows.append(bases.mean(axis=0))

        mol = mol_checks.get(pert_name)
        obs_names.append(f"{grp_label}__{pert_name}")
        obs_rows.append(
            {
                "group": first_state.group_name,
                "perturbation": pert_name,
                "kind": first_pert.kind,
                "n_cells": first_state.n_cells,
                "singleton_group": first_state.n_cells <= 1,
                "n_bootstraps": len(items),
                "mean_count_up": float(np.mean([len(it[3].up_genes) for it in items])),
                "mean_count_down": float(np.mean([len(it[3].down_genes) for it in items])),
                "any_truncated": any(it[3].is_truncated for it in items),
                "is_ood": mol.is_ood if mol is not None else None,
                "max_tanimoto": mol.max_tanimoto if mol is not None else None,
                "vocab_coverage": first_state.vocab_report.vocab_coverage,
                "decoder_coverage": first_state.vocab_report.decoder_coverage,
            }
        )
        meta_records.append(
            {
                "obs_id": f"{grp_label}__{pert_name}",
                "backend": items[0][2].backend_name,
                "top_up": items[0][3].up_genes[:15],
                "top_down": items[0][3].down_genes[:15],
                "canonical_smiles": mol.canonical_smiles if mol is not None else None,
            }
        )

    obs_df = pd.DataFrame(obs_rows, index=obs_names)
    var_df = pd.DataFrame(index=pd.Index(genes, name="gene_symbol"))

    out = ad.AnnData(
        X=np.stack(pred_rows, axis=0).astype(np.float32),
        obs=obs_df,
        var=var_df,
    )
    out.layers["cellgemma_pred"] = out.X.copy()
    lfc_mat = np.stack(lfc_rows, axis=0).astype(np.float32)
    out.layers["cellgemma_lfc"] = lfc_mat
    out.layers["cellgemma_log2fc"] = (lfc_mat / np.float32(np.log(2.0))).astype(np.float32)
    out.layers["cellgemma_lfc_std"] = np.stack(lfc_std_rows, axis=0).astype(np.float32)
    out.layers["cellgemma_residual_rank"] = np.stack(rank_rows, axis=0).astype(np.float32)
    out.layers["cellgemma_ctrl"] = np.stack(ctrl_rows, axis=0).astype(np.float32)
    out.layers["cellgemma_baseline"] = np.stack(base_rows, axis=0).astype(np.float32)
    out.uns["cellgemma_meta"] = {
        "backend": getattr(resolved_backend, "name", "unknown"),
        "lfc_base": "natural_log1p",
        "log2fc_layer": "cellgemma_log2fc",
        "aggregate_bootstraps": aggregate_bootstraps,
        "research_disclaimer": RESEARCH_DISCLAIMER,
        "records": meta_records,
    }
    return out
