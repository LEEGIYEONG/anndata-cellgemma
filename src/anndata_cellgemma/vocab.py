"""Gene vocabulary alignment and HGNC symbol normalization for CellGemma."""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Iterable, Mapping


@dataclass(frozen=True)
class VocabMappingReport:
    """Summary of how input AnnData gene names map to CellGemma's HGNC vocabulary."""

    total_input_genes: int
    unique_mapped_genes: int
    vocab_matched_genes: int
    unmapped_genes: list[str]
    duplicate_mapped_genes: list[str]
    vocab_coverage: float
    decoder_coverage: float | None = None


def load_gene_catalog(catalog_path: str | Path | None = None) -> dict[str, list[str]]:
    """Load the bundled 19,881-gene HGNC/HPA catalog (or a custom JSON path)."""
    if catalog_path is not None:
        with open(catalog_path, encoding="utf-8") as f:
            raw = json.load(f)
        return {k.upper(): v for k, v in raw.items()}

    data_file = resources.files("anndata_cellgemma").joinpath("data/gene_catalog.json")
    with data_file.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    return {k.upper(): v for k, v in raw.items()}


def _strip_ensembl_version(gene_id: str) -> str:
    """Strip Ensembl version suffix (e.g., ENSG00000141510.12 -> ENSG00000141510)."""
    if gene_id.upper().startswith("ENSG") and "." in gene_id:
        return gene_id.split(".", 1)[0].upper()
    return gene_id


class CellGemmaVocab:
    """Manages CellGemma's human protein-coding HGNC vocabulary and ID mapping."""

    def __init__(self, catalog: Mapping[str, list[str]] | None = None) -> None:
        self.catalog: dict[str, list[str]] = (
            {k.upper(): list(v) for k, v in catalog.items()}
            if catalog is not None
            else load_gene_catalog()
        )
        self.genes: frozenset[str] = frozenset(self.catalog.keys())

    @staticmethod
    def normalize_symbol(symbol: str) -> str:
        """Normalize a gene symbol to stripped uppercase HGNC convention."""
        return symbol.strip().upper()

    def map_gene_names(
        self,
        var_names: Iterable[str],
        ensembl_to_symbol: Mapping[str, str] | None = None,
        decoder_genes: Iterable[str] | None = None,
    ) -> tuple[list[str | None], VocabMappingReport]:
        """Map input gene identifiers to uppercase HGNC symbols and compute coverage.

        Args:
            var_names: Sequence of input gene names (HGNC symbols or Ensembl IDs).
            ensembl_to_symbol: Optional mapping from Ensembl IDs (with or without
                version suffix) to HGNC symbols.
            decoder_genes: Optional sequence of genes present in a Stage 2 decoder.

        Returns:
            Tuple of `(mapped_symbols, VocabMappingReport)` where each entry in
            `mapped_symbols` is the normalized HGNC symbol or `None` if unmapped.
        """
        ens_map: dict[str, str] = {}
        if ensembl_to_symbol:
            for k, v in ensembl_to_symbol.items():
                if v is None or str(v).strip() == "":
                    continue
                ens_map[_strip_ensembl_version(str(k).strip().upper())] = self.normalize_symbol(
                    str(v)
                )

        mapped: list[str | None] = []
        seen: set[str] = set()
        duplicates: set[str] = set()
        unmapped: list[str] = []

        for raw_name in var_names:
            raw_str = str(raw_name).strip()
            upper = raw_str.upper()
            stripped_ens = _strip_ensembl_version(upper)

            if upper in ens_map:
                sym = ens_map[upper]
            elif stripped_ens in ens_map:
                sym = ens_map[stripped_ens]
            elif upper.startswith("ENSG") and upper not in self.genes:
                mapped.append(None)
                unmapped.append(raw_str)
                continue
            else:
                sym = upper

            if not sym or sym in ("NAN", "NONE", "NA"):
                mapped.append(None)
                unmapped.append(raw_str)
                continue

            if sym in seen:
                duplicates.add(sym)
            seen.add(sym)
            mapped.append(sym)

        total_input = len(mapped)
        matched_vocab = len(seen & self.genes)
        vocab_cov = matched_vocab / len(self.genes) if self.genes else 0.0

        dec_cov: float | None = None
        if decoder_genes is not None:
            dec_set = {self.normalize_symbol(g) for g in decoder_genes}
            dec_cov = len(seen & dec_set) / len(dec_set) if dec_set else 0.0

        report = VocabMappingReport(
            total_input_genes=total_input,
            unique_mapped_genes=len(seen),
            vocab_matched_genes=matched_vocab,
            unmapped_genes=unmapped,
            duplicate_mapped_genes=sorted(duplicates),
            vocab_coverage=round(vocab_cov, 6),
            decoder_coverage=round(dec_cov, 6) if dec_cov is not None else None,
        )
        return mapped, report
