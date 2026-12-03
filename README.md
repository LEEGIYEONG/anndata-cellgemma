# anndata-cellgemma

**`Scanpy` (`AnnData`) ↔ CellGemma Bridge & Custom Stage 2 Decoder Toolkit**

[![CI](https://github.com/LEEGIYEONG/anndata-cellgemma/actions/workflows/ci.yml/badge.svg)](https://github.com/LEEGIYEONG/anndata-cellgemma/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

A `Scanpy` / `scverse`-compatible Python toolkit bridging single-cell `AnnData` (`.h5ad`) datasets with Google DeepMind's [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) foundation model, featuring leakage-free Stage 2 `ExpressionDecoder` calibration and downstream pathway analysis.

---

## Why `anndata-cellgemma`?

Google's official [CellGemma Perturbation Studio](https://huggingface.co/spaces/google/cellgemma) provides an interactive web demo over curated benchmark examples (`tahoe`, `k562`). However, applying CellGemma to **your own `.h5ad` single-cell cohorts** (e.g., patient-derived organoids or novel tumor scRNA-seq) introduces three practical barriers that this package solves directly:

1. **Strict Preprocessing & Prompt Contract:** Rejecting z-scored/negative matrices, aligning gene IDs to CellGemma's 19,881 human protein-coding HGNC vocabulary, pseudobulk `log1p` normalization, `mean_delta_global` baseline shifting, and strict non-conversational Gemma 4 turn formatting (`<bos><|turn>user\n...`).
2. **Separating Stage 1 Residuals from Total LFC:** Stage 1 tokens (`+GENE` / `-GENE`) represent **residuals relative to the dataset-wide mean-shift**, *not* total differentially expressed genes relative to unperturbed controls. Running pathway enrichment directly on raw residual tokens distorts biological interpretation; `anndata-cellgemma` reconstructs total predicted LFC via Stage 2 `ExpressionDecoder` (`cellgemma_lfc`) and cleanly separates `mean_shift` vs. `residual`.
3. **Domain Calibration Across Assays:** Pretrained Stage 2 decoders (`tahoe`, `l1000`, `sciplex`, `norman`, `k562`, etc.) are coupled to their source assay normalization. `calibrate_decoder()` lets you fine-tune or train a custom Stage 2 `ExpressionDecoder` MLP on your own pilot perturbation `.h5ad` using **perturbation-grouped cross-validation** with zero data leakage.

---

## Architecture

```mermaid
flowchart LR
    A["Raw scRNA-seq (.h5ad)"] --> B["vocab & preprocess<br/>(HGNC 20K · Raw Guard · Pseudobulk · log1p)"]
    B --> C["chemistry & prompt<br/>(Canonical SMILES · Tanimoto OOD · Gemma 4 Turn)"]
    C --> D{"Stage 1 Inference Backend"}
    D -->|"Local GPU"| D1["HFTransformersBackend"]
    D -->|"Docker / Remote"| D2["VLLMBackend"]
    D -->|"No-GPU / CI"| D3["DryRunBackend"]
    D1 & D2 & D3 -->|"+GENE / -GENE Residuals"| E{"Stage 2 ExpressionDecoder"}
    E -->|"13 Official Datasets"| E1["Pretrained safetensors"]
    E -->|"Custom Lab Assay"| E2["calibrate_decoder() (Perturbation CV)"]
    E1 & E2 --> F["AnnData Output<br/>(cellgemma_lfc · residual_rank · decoupleR/Scanpy)"]
```

---

## Key Features

* **HGNC Vocabulary Alignment & Raw-Count Guardrails (`vocab`, `preprocess`)**
  * Bundled **19,881 human protein-coding HGNC symbols** from `spaces/google/cellgemma`.
  * Ensembl ID resolution (including version suffix stripping), negative/z-scored matrix rejection, group & bootstrap resampling pseudobulk (`n_bootstrap`), and `log1p` library-size normalization.
* **Chemical Validation & Strict Prompt Contract (`chemistry`, `prompt`)**
  * RDKit canonical isomeric SMILES normalization and Morgan-fingerprint **Tanimoto similarity OOD flagging**.
  * Exact formatting for small-molecule drugs, CRISPR (`kg_sentences.json`), cytokines, clinical treatments, and combinatorial perturbations.
* **Pluggable Stage 1 Backends (`backends`)**
  * `HFTransformersBackend`: Left-padded batched generation, `add_special_tokens=False`, `[eos, <turn|>]` stop IDs, and exact token-level truncation detection (`is_truncated`).
  * `VLLMBackend`: Concurrent OpenAI-compatible `/v1/completions` client (`stop=["<turn|>", "<eos>"]`, `add_special_tokens=False`, `finish_reason == "length"` truncation tracking).
  * `DryRunBackend`: Zero-GPU prompt contract validator and deterministic replay engine for CI and pipeline debugging.
* **Stage 2 `ExpressionDecoder` & Custom Calibration (`decoder`, `calibrate`)**
  * Byte-compatible with all 13 official `google/cellgemma-e4b/decoders/<dataset>/` checkpoints (`input_dim=12`, `hidden_dims=[32, 32, 32]`, `12,100` bytes `safetensors`).
  * `calibrate_decoder()`: Strict **perturbation-grouped K-fold CV** (never random cell splits) with fold-isolated `mean_delta_global` estimation, reporting held-out **Pearson $\Delta$** and MSE against the mean-shift baseline and exporting drop-in 3-file checkpoints (`save_decoder_to_dir`).
* **`scverse` / `decoupleR` Downstream Analysis (`downstream`)**
  * Pathway & TF activity scoring (`score_pathways`) defaulting to `cellgemma_lfc` (using `decoupler` when installed, or built-in exact ULM / WMean + `.gmt` loader) with **Benjamini-Hochberg FDR (`pathway_<method>_padj`)** multiple-testing correction.
  * `decompose_mean_vs_residual()` decomposing gene-level `total_lfc = mean_shift + residual`.
  * `embed_predictions()` for `Scanpy` PCA/UMAP (with pure NumPy SVD PCA fallback).

---

## Visual Benchmarks & Validation

All figures below are generated reproducibly from the package via `python scripts/generate_figures.py`:

### 1. Mean-Shift vs. Drug-Specific Residual & Pathway Enrichment (`BH-FDR`)

![Mean-Shift vs Residual Decomposition and Pathway ULM Heatmap](assets/fig1_mean_vs_residual.png)

### 2. Leakage-Free Stage 2 Calibration (`Perturbation-Grouped CV`)

![Custom Stage 2 ExpressionDecoder Calibration Benchmark](assets/fig2_calibration_benchmark.png)

* **Multi-`.h5ad` Stress-Tested:** Verified on real `google/cellgemma-e4b` `tahoe` (`10 × 19,720`) and `k562` (`10 × 18,238`) controls, real 10x Genomics `pbmc3k.h5ad` (`2,638` cells across 8 immune clusters using live `load_decoder_from_hf("parse")`), real published Perturb-seq / CROP-seq cohorts (`Adamson2016`, `Datlinger2017`), and adversarial `.h5ad` files (z-scored `.X` decoys, Ensembl `.version` IDs, `NaN` symbols, duplicate genes, and singleton groups).

| Public `.h5ad` Cohort | Shape (`cells × genes`) | Decoder Matched | HGNC Vocab Cov. | Decoder Cov. | Observed Result (`DryRun` / Oracle Stage 1) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `tahoe_controls_10cells.h5ad` | `10 × 19,720` | `tahoe` | 0.992 | 1.000 | Reconstructed `cellgemma_lfc` + ULM `padj < 1e-3` |
| `k562_controls_10cells.h5ad` | `10 × 18,238` | `k562` | 0.917 | 1.000 | Reconstructed `MYC_KD` / `DNMT1_KD` pathways |
| `pbmc3k.h5ad` (10x PBMC) | `2,638 × 1,838` (`.raw`) | `parse` (HF) | 0.561 | 0.608 | Rejected z-scored `.X`; 8 clusters × 3 bootstraps |
| `Adamson2016` (K562 Perturb-seq) | `5,768 × 35,635` (raw) | `k562` | 0.891 | 0.903 | 3-fold CV Pearson $\Delta$: `0.366 → 0.529` (97.5% sign acc.) |
| `Datlinger2017` (Jurkat CROP-seq) | `5,905 × 36,722` (raw) | `jurkat` (HF) | 0.787 | 0.804 | 6 replicates × 2 bootstraps → `(6, 18,238)` in 3.5s |

> **Note:** The table above validates preprocessing, decoder reconstruction, calibration, and pathway scoring using `DryRunBackend` / oracle residual tokens. Live 8B GPU results are reported in Section 3 below.

### 3. Live 8B Stage 1 (`google/cellgemma-e4b`) End-to-End GPU Benchmark

Executed on **Kaggle `2 × Tesla T4 (15.6 GB)`** (`transformers 5.25.1`, `torch.bfloat16`, `max_new_tokens=512`, `temperature=0.0`) via [`examples/kaggle_live_8b_benchmark.ipynb`](examples/kaggle_live_8b_benchmark.ipynb):

> **Precision Finding:** Running Gemma 4 / CellGemma in `torch.float16` on T4 overflows logits to `NaN` (generating `<pad>` tokens only). Switching to `torch.bfloat16` resolved this completely (`HFTransformersBackend` now warns automatically on CUDA `float16` or all-`<pad>` outputs).

* **Tahoe A549 Live 8B Inference (`315.3s` for 4 prompts):**
  * **`Panobinostat`:** Generated `+HSPA5 +HSP90B1 +PDIA4 +CALR +SAT1 ... +H1-0` / `-PDE4D -SMAD3 ...`; ULM `Chromatin_Apoptosis` **`score = +16.32 (padj = 3.26e-59)`**, `MAPK_Motility` **`score = -8.78 (padj = 1.83e-18)`**.
  * **`Trametinib`:** Generated `+AKR1C2 +ROBO1 +PTPRJ ... +TXNRD1` / `-STC1 ... -ARHGAP26 -ITGA2`; ULM `MAPK_Motility` **`score = -15.84 (padj = 6.97e-56)`**, `Chromatin_Apoptosis` `score = +1.00 (padj = 0.316, non-significant)`.
* **Adamson2016 (K562 Perturb-seq) Cross-Assay Live 8B Benchmark (`485.9s` for 6 CRISPRi perturbations, `is_truncated=True` at 512 tokens):**
  * Zero-shot transfer using the pretrained `k562` (Replogle) decoder improved Pearson $\Delta$ over the `k562` mean-shift baseline on **4 / 6** perturbations (`ZNF326_pDS262`: `-0.0420 → +0.0801`, `EP300_pDS268`: `-0.1200 → -0.0702`, `BHLHE40_pDS258`: `+0.0311 → +0.0685`, `CREB1_pDS269`: `-0.0738 → -0.0566`).
  * Running `calibrate_decoder()` 3-fold CV with only 4 training perturbations per fold (`lr=5e-3`, `30 epochs`) yielded `mean_shift_pearson_delta = 0.3658` vs. `calibrated_pearson_delta = 0.2997` (Fold 0 improved `0.3414 → 0.3461`, while Fold 1 overfit `0.3331 → 0.1471`), demonstrating that perturbation-grouped CV faithfully catches small-$N$ cross-assay overfitting rather than masking it.

---

## Installation

```bash
git clone https://github.com/LEEGIYEONG/anndata-cellgemma.git
cd anndata-cellgemma
python -m venv .venv
# Windows: .\.venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install -e .
# Optional extras:
pip install -e ".[transformers]"   # local Gemma 4 Transformers inference
pip install -e ".[downstream]"     # Scanpy & decoupleR integration
pip install -e ".[dev]"            # pytest & ruff
```

---

## Quickstart (Zero-GPU)

Run the end-to-end example on real `google/cellgemma-e4b` `tahoe` control cells (`10 × 19,720`) and official Stage 2 weights without a GPU:

```bash
python examples/quickstart_dryrun.py
```

```python
import anndata as ad
from anndata_cellgemma import (
    DryRunBackend,
    PerturbationSpec,
    decompose_mean_vs_residual,
    load_decoder_from_dir,
    predict_anndata,
    prepare_anndata,
    score_pathways,
)

# 1. Load .h5ad and align to CellGemma's HGNC vocabulary + normalization
adata = ad.read_h5ad("tests/fixtures/tahoe_controls_10cells.h5ad")
decoder, mean_deltas, dec_genes = load_decoder_from_dir("tests/fixtures/decoders/tahoe")

states = prepare_anndata(
    adata,
    groupby="dataset",
    mean_deltas=mean_deltas,
    decoder_genes=dec_genes,
    n_bootstrap=3,
    already_normalized_log1p=True,
)

# 2. Run inference (swap DryRunBackend for "vllm://localhost:8000" or HFTransformersBackend)
perts = [
    PerturbationSpec(
        kind="drug",
        name="Panobinostat",
        smiles="Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
        concentration_um=0.5,
    )
]
backend = DryRunBackend(
    replay_map={("tahoe", "Panobinostat"): "+H1-0 +H3-3B +CALR +CDKN1A +GADD45A -MDM2 -MYC"}
)
pred = predict_anndata(states, perts, decoder, backend)

# 3. Score pathways on Stage 2 total LFC & decompose mean-shift vs. residual
score_pathways(
    pred,
    {"HDAC_Chromatin_Immune": ["H1-0", "H3-3B", "CALR", "CDKN1A", "GADD45A"]},
    layer="cellgemma_lfc",
    method="ulm",
)
print(decompose_mean_vs_residual(pred, obs_id="tahoe__Panobinostat", n_top=8))
```

---

## Calibrating a Custom Stage 2 Decoder

```python
from anndata_cellgemma import calibrate_decoder, save_decoder_to_dir

result = calibrate_decoder(
    obs_adata,
    condition_col="perturbation",
    control_label="DMSO",
    groupby="cell_type",
    backend="vllm://localhost:8000",
    n_folds=3,
)
print(result.report)
save_decoder_to_dir(result.decoder, result.mean_deltas, "my_lab_decoder/")
```

---

## Stage 1 Serving via Docker Desktop (`vLLM`)

On Windows or Linux workstations with Docker Desktop and NVIDIA GPU passthrough (`--gpus all`), serve `google/cellgemma-e4b` inside a `vLLM` Linux container and connect via `VLLMBackend`:

> **VRAM Note:** Unquantized `bfloat16` weights for `google/cellgemma-e4b` span 3 shards totaling ~15.5 GB. A 6 GB laptop GPU (e.g., RTX 3060 Laptop GPU) requires quantization, CPU offload via `accelerate` (`device_map="auto"`), or a 16+ GB VRAM workstation/remote GPU host.

```powershell
docker run --rm --gpus all `
  -p 8000:8000 `
  -v "$env:USERPROFILE\.cache\huggingface:/root/.cache/huggingface" `
  -e HF_TOKEN=$env:HF_TOKEN `
  vllm/vllm-openai:latest `
  --model google/cellgemma-e4b `
  --max-model-len 16384
```

```python
from anndata_cellgemma import VLLMBackend, predict_anndata

backend = VLLMBackend("http://localhost:8000", max_concurrency=4)
backend.health_check()
pred = predict_anndata(states, perts, decoder, backend=backend)
```

---

## Output `AnnData` Schema

| Location | Contents |
| :--- | :--- |
| `pred.X` / `.layers["cellgemma_pred"]` | Stage 2 reconstructed post-perturbation expression (`log1p` space) |
| `.layers["cellgemma_lfc"]` | Total predicted Log-Fold Change relative to control (`pred - ctrl`, natural `log1p` delta) |
| `.layers["cellgemma_log2fc"]` | Base-2 Log-Fold Change (`cellgemma_lfc / ln(2)`) for standard wet-lab comparisons |
| `.layers["cellgemma_lfc_std"]` | Bootstrap standard deviation across resamples (`n_bootstrap > 1`; `obs["singleton_group"]` flags `n_cells <= 1`) |
| `.layers["cellgemma_residual_rank"]` | Signed Stage 1 residual rank score (`+1/(r+1)` / `-1/(r+1)`) |
| `.layers["cellgemma_ctrl"]`, `.layers["cellgemma_baseline"]` | Aligned control & mean-shift baseline vectors |
| `.obsm["pathway_<method>_score"]`, `_pval`, `_padj` | `decoupleR` or built-in ULM/WMean pathway scores, raw p-values, and BH-FDR adjusted p-values |
| `.uns["cellgemma_meta"]` | Reproducibility metadata, `lfc_base`, vocabulary coverage, OOD flags, disclaimer |

---

## Testing

```bash
pytest -v
```

---

## Attribution & Disclaimer

* Built on Google DeepMind's [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) (Apache 2.0) and [`spaces/google/cellgemma`](https://huggingface.co/spaces/google/cellgemma) (Apache 2.0). Test fixtures under `tests/fixtures/` are derived from those Apache 2.0 repositories.
* **Research Use Only:** CellGemma predictions reflect *in vitro* transcriptomic patterns (~48.9% achievable biological signal across benchmarks) for exploratory hypothesis generation and require independent wet-lab validation.
