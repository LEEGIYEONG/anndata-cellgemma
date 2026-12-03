# Agent Guidelines for `anndata-cellgemma`

You are developing **`anndata-cellgemma`**, a `scverse`/`Scanpy`-compatible Python library bridging single-cell `AnnData (.h5ad)` datasets with Google DeepMind's `CellGemma` (`google/cellgemma-e4b`) and custom Stage 2 `ExpressionDecoder` calibration.

Consult `skill.md` in the repository root before touching preprocessing, prompt construction, inference backends, or `ExpressionDecoder` code.

---

## 1. Non-Negotiable Technical Invariants

1. **Strict Prompt Contract:**
   - Never alter `PREAMBLE` wording, section ordering (`Preamble -> Perturbation -> Source -> Mean Global prediction -> Target: `), or Gemma 4 turn tags (`<bos><|turn>user\n...<turn|>\n<|turn>model\n`).
   - Always pass `add_special_tokens=False` when tokenizing formatted prompts.
2. **Preprocessing Guardrails:**
   - Never silently feed z-scored, scaled, or negative `adata.X` matrices into CellGemma. Validate non-negativity and integer/count-like properties (or require an explicit `counts_layer` / `adata.raw`).
   - Normalize all gene symbols to uppercase HGNC protein-coding symbols and explicitly record token-vocabulary coverage in `adata.uns['cellgemma_meta']`.
3. **Stage 2 `ExpressionDecoder` Tensor Contract:**
   - `features` MUST have shape `(N, 12)` `float32`: `[is_up, dir_rank_0idx, eff_up, eff_dn, 0,0,0,0,0,0,0,1]`.
   - `control_expression` passed to `ExpressionDecoder.forward()` MUST be `baseline` (`max(0, ctrl_expr + mean_delta_global)`), **not** raw `ctrl_expr`.
   - Always guard empty token emissions (`if up or down:`) and run inference under `decoder.eval()` + `torch.no_grad()`.
   - Record whether Stage 1 output was truncated (`hit_cap`); never silently treat truncated lists as complete without flagging or handling `eff_up`/`eff_dn`.
4. **Custom Decoder Compatibility:**
   - Any custom calibrated `ExpressionDecoder` saved by `anndata-cellgemma` MUST write the exact 3-file Hugging Face schema (`config.json`, `model.safetensors`, `mean_delta_global.json`) with identical `bn0` + `mlp` state-dict keys.

---

## 2. Scientific & Bioinformatics Guardrails

1. **Separate Residuals from Total LFC:**
   - Store Stage 2 total predicted expression in `adata.layers['cellgemma_pred']` and total LFC (`pred - ctrl`) in `adata.layers['cellgemma_lfc']`.
   - Store Stage 1 pure residual sign/rank (`+GENE` / `-GENE` relative to mean-shift) separately in `adata.layers['cellgemma_residual_rank']`.
   - Downstream pathway enrichment (`decoupleR` / PROGENy / GSEA) MUST default to `cellgemma_lfc` (total effect), never raw Stage 1 residual ranks alone.
2. **Prevent Data Leakage in Calibration:**
   - `calibrate_decoder()` MUST split train/validation by perturbation (drug/gene target), never by random cell split, and compute `mean_delta_global` strictly from the training fold.
3. **Uncertainty & OOD Transparency:**
   - Support bootstrap pseudobulk resampling (`n_bootstrap`) to report mean LFC and cross-sample consistency instead of single-cell point estimates alone.
   - Compute RDKit canonical SMILES and Morgan-fingerprint Tanimoto similarity against reference training compounds when available, flagging out-of-distribution (OOD) inputs in `adata.uns['cellgemma_meta']`.
4. **Research-Use Disclaimer:**
   - Clearly document that predictions are *in vitro* hypothesis-generation outputs (~48.9% biological signal benchmarked in the model card) and require wet-lab validation.

---

## 3. Engineering & Testing Standards

- **GPU-Free Testability:** Every core module (`preprocess`, `chemistry`, `prompt`, `decoder`, `backends`, `predict`) MUST be unit-tested in CI without downloading the ~15.5 GB `google/cellgemma-e4b` weights, using synthetic `AnnData` fixtures, `DryRunBackend`, mock `HFTransformersBackend` tokenizer/model pairs, a local `ThreadingHTTPServer` mock for `VLLMBackend`, and exact 12 KB `ExpressionDecoder` fixtures.
- **Local Hardware & Docker Desktop Awareness:** This workstation has **Docker Desktop (`Docker 29.9.3`)** and an **`NVIDIA GeForce RTX 3060 Laptop GPU`** (local Python currently has `transformers 4.53.2`, while Gemma 4 `google/cellgemma-e4b` targets `transformers >= 5.x`). Use Docker Desktop Linux containers for `vllm` serving or remote GPU hosts when running full-precision Stage 1 weights (~15.5 GB), and never assume unquantized Stage 1 weights fit in 6 GB laptop VRAM.
- **No Unverified Claims:** Never hardcode biological annotations, performance numbers, or model schemas from memory; verify against `skill.md`, `google/cellgemma-e4b`, or actual test execution output.
- **Clean `scverse` Conventions:** Keep `AnnData` metadata structured under `adata.uns['cellgemma_meta']`, follow `pytest` + `ruff` + type hints (`from __future__ import annotations`), and keep functions modular with clear docstrings.
