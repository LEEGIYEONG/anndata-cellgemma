"""Zero-GPU quickstart demonstrating AnnData -> CellGemma -> Pathway scoring."""

from __future__ import annotations

from pathlib import Path

import anndata as ad

from anndata_cellgemma import (
    DryRunBackend,
    PerturbationSpec,
    decompose_mean_vs_residual,
    load_decoder_from_dir,
    predict_anndata,
    prepare_anndata,
    score_pathways,
    top_pathways,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    adata = ad.read_h5ad(REPO_ROOT / "tests/fixtures/tahoe_controls_10cells.h5ad")
    decoder, mean_deltas, dec_genes = load_decoder_from_dir(
        REPO_ROOT / "tests/fixtures/decoders/tahoe"
    )

    states = prepare_anndata(
        adata,
        groupby="dataset",
        mean_deltas=mean_deltas,
        decoder_genes=dec_genes,
        n_bootstrap=3,
        already_normalized_log1p=True,
    )

    perts = [
        PerturbationSpec(
            kind="drug",
            name="Panobinostat",
            smiles="Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
            concentration_um=0.5,
        ),
        PerturbationSpec(
            kind="drug",
            name="Trametinib",
            smiles="CC(=O)Nc1cccc(-n2c(=O)n(C3CC3)c(=O)c3c(Nc4ccc(I)cc4F)n(C)c(=O)c(C)c32)c1",
            concentration_um=0.5,
        ),
    ]

    # Swap DryRunBackend for VLLMBackend("http://localhost:8000") or HFTransformersBackend(...)
    backend = DryRunBackend(
        replay_map={
            ("tahoe", "Panobinostat"): "+H1-0 +H3-3B +CALR +CDKN1A +GADD45A -MDM2 -MYC",
            ("tahoe", "Trametinib"): "+TXNRD1 +CAVIN1 +BLVRB -DUSP5 -EGR1 -LRP1 -ARHGAP26",
        }
    )

    pred = predict_anndata(
        states,
        perts,
        decoder,
        backend,
        reference_smiles=[p.smiles for p in perts if p.smiles],
    )

    sample_pathways = {
        "HDAC_Chromatin_Immune": ["H1-0", "H3-3B", "CALR", "CDKN1A", "GADD45A"],
        "MAPK_Growth_Feedback": ["DUSP5", "EGR1", "LRP1", "ARHGAP26", "MYC"],
    }
    score_pathways(pred, sample_pathways, layer="cellgemma_lfc", method="ulm", min_n=5)

    print("Predicted AnnData:", pred)
    print("\nTop Pathways:")
    print(top_pathways(pred, method="ulm", n_top=2).to_string(index=False))
    print("\nMean-shift vs Residual Decomposition (Panobinostat):")
    print(decompose_mean_vs_residual(pred, obs_id="tahoe__Panobinostat", n_top=8).to_string(index=False))


if __name__ == "__main__":
    main()
