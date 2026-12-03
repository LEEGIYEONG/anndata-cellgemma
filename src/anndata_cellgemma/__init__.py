"""Scanpy/AnnData bridge and Stage 2 ExpressionDecoder toolkit for CellGemma."""

from __future__ import annotations

from .backends import (
    DryRunBackend,
    GenerationOutput,
    HFTransformersBackend,
    InferenceBackend,
    VLLMBackend,
    resolve_backend,
    validate_formatted_prompt,
)
from .calibrate import CalibrationReport, CalibrationResult, FoldMetrics, calibrate_decoder
from .chemistry import MoleculeCheckResult, canonicalize_smiles, inspect_molecule, max_tanimoto_similarity
from .decoder import (
    ExpressionDecoder,
    ParsedResiduals,
    ReconstructionResult,
    build_decoder_features,
    load_decoder_from_dir,
    load_decoder_from_hf,
    parse_residual_tokens,
    reconstruct_expression,
    save_decoder_to_dir,
)
from .downstream import (
    decompose_mean_vs_residual,
    embed_predictions,
    gene_sets_to_network,
    load_gmt,
    score_pathways,
    top_pathways,
)
from .predict import predict_anndata
from .preprocess import PreparedCellState, library_size_norm_log1p, prepare_anndata, validate_counts_matrix
from .prompt import (
    PREAMBLE,
    PerturbationSpec,
    build_prompt,
    format_perturbation_text,
    top_k_genes,
    wrap_gemma4_turn,
)
from .vocab import CellGemmaVocab, VocabMappingReport, load_gene_catalog

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "PREAMBLE",
    "CellGemmaVocab",
    "VocabMappingReport",
    "load_gene_catalog",
    "PreparedCellState",
    "prepare_anndata",
    "validate_counts_matrix",
    "library_size_norm_log1p",
    "MoleculeCheckResult",
    "canonicalize_smiles",
    "inspect_molecule",
    "max_tanimoto_similarity",
    "PerturbationSpec",
    "top_k_genes",
    "format_perturbation_text",
    "build_prompt",
    "wrap_gemma4_turn",
    "ExpressionDecoder",
    "ParsedResiduals",
    "ReconstructionResult",
    "parse_residual_tokens",
    "build_decoder_features",
    "reconstruct_expression",
    "load_decoder_from_dir",
    "load_decoder_from_hf",
    "save_decoder_to_dir",
    "DryRunBackend",
    "HFTransformersBackend",
    "VLLMBackend",
    "GenerationOutput",
    "InferenceBackend",
    "resolve_backend",
    "validate_formatted_prompt",
    "predict_anndata",
    "CalibrationReport",
    "CalibrationResult",
    "FoldMetrics",
    "calibrate_decoder",
    "score_pathways",
    "top_pathways",
    "decompose_mean_vs_residual",
    "embed_predictions",
    "load_gmt",
    "gene_sets_to_network",
]
