"""Strict non-conversational prompt contract for CellGemma (google/cellgemma-e4b)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Mapping, Sequence

import numpy as np

from .chemistry import canonicalize_smiles

PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in 'Mean "
    "Global prediction:' and you need to predict the residual from that mean "
    "to the true final expression."
)

PerturbationKind = Literal["drug", "crispr", "cytokine", "clinical", "combinatorial"]


@dataclass(frozen=True)
class PerturbationSpec:
    """Structured perturbation specification aligned to CellGemma's training formats."""

    kind: PerturbationKind
    name: str
    smiles: str | None = None
    concentration_um: float | None = None
    gene: str | None = None
    text: str | None = None
    items: tuple[PerturbationSpec, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.kind == "drug":
            if not self.smiles:
                raise ValueError("Drug perturbation requires `smiles`.")
            if self.concentration_um is None or self.concentration_um <= 0:
                raise ValueError("Drug perturbation requires positive `concentration_um`.")
        elif self.kind in ("crispr", "cytokine"):
            if not self.gene:
                raise ValueError(f"{self.kind} perturbation requires `gene`.")
        elif self.kind == "clinical":
            if not (self.text or self.name):
                raise ValueError("Clinical perturbation requires `text` or `name`.")
        elif self.kind == "combinatorial":
            if len(self.items) < 2:
                raise ValueError("Combinatorial perturbation requires at least 2 `items`.")


def top_k_genes(vec: np.ndarray, genes: Sequence[str], k: int = 1000) -> str:
    """Format the top-k strictly positive expressed genes, highest first, as a sentence."""
    if len(vec) != len(genes):
        raise ValueError(f"Expression length {len(vec)} != genes length {len(genes)}.")
    order = np.argsort(vec, kind="mergesort")[::-1]
    ranked = [genes[int(i)] for i in order if vec[int(i)] > 0][:k]
    return " ".join(ranked)


def format_perturbation_text(
    spec: PerturbationSpec,
    kg_sentences: Mapping[str, str] | None = None,
) -> str:
    """Format perturbation metadata strictly matching CellGemma's training contract."""
    if spec.kind == "drug":
        assert spec.smiles is not None and spec.concentration_um is not None
        canon_smiles = canonicalize_smiles(spec.smiles)
        conc_str = f"{spec.concentration_um:g} uM"
        return (
            f"Drug name: {spec.name.strip()}\n"
            f"Drug SMILES: {canon_smiles}\n"
            f"Concentration: {conc_str}"
        )

    if spec.kind == "crispr":
        assert spec.gene is not None
        sym = spec.gene.strip().upper()
        if not kg_sentences or sym not in kg_sentences:
            raise KeyError(
                f"Gene {sym!r} missing from `kg_sentences`. "
                "CellGemma requires knowledge-graph sentences for CRISPR prompts."
            )
        return f"Gene knockdown: {kg_sentences[sym].strip()}"

    if spec.kind == "cytokine":
        assert spec.gene is not None
        sym = spec.gene.strip().upper()
        if not kg_sentences or sym not in kg_sentences:
            raise KeyError(
                f"Cytokine {sym!r} missing from `kg_sentences`. "
                "CellGemma expects '<GENE> <KG_SENTENCE>' for cytokine prompts."
            )
        return f"{sym} {kg_sentences[sym].strip()}"

    if spec.kind == "clinical":
        return (spec.text or spec.name).strip()

    if spec.kind == "combinatorial":
        blocks = [format_perturbation_text(item, kg_sentences=kg_sentences) for item in spec.items]
        return "\n".join(blocks)

    raise ValueError(f"Unsupported perturbation kind: {spec.kind!r}")


def build_prompt(
    perturbation_text: str,
    genes: Sequence[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    top_k: int = 1000,
) -> str:
    """Build the inner CellGemma prompt without Gemma 4 turn tags."""
    source_sentence = top_k_genes(ctrl_expr, genes, k=top_k)
    mean_sentence = top_k_genes(baseline, genes, k=top_k)
    if not source_sentence:
        raise ValueError("Source cell sentence is empty (no genes with expression > 0).")
    if not mean_sentence:
        raise ValueError("Mean Global prediction sentence is empty (no genes > 0).")
    return (
        f"{PREAMBLE}\n\n"
        f"{perturbation_text.strip()}\n\n"
        f"Source: {source_sentence}\n\n"
        f"Mean Global prediction: {mean_sentence}\n"
        "Target: "
    )


def wrap_gemma4_turn(prompt: str) -> str:
    """Wrap inner prompt with exact Gemma 4 turn tags (use add_special_tokens=False)."""
    return f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
