---
name: cellgemma-anndata-bridge
description: >-
  Verified technical specification and implementation skill for CellGemma
  (google/cellgemma-e4b) two-stage inference, preprocessing, prompt contract,
  and Stage 2 ExpressionDecoder tensor/math specifications for anndata-cellgemma.
---

# CellGemma (`google/cellgemma-e4b`) Technical & Implementation Skill

This document captures the verified specifications obtained by directly inspecting
`google/cellgemma-e4b` (model card, `config.json`, `generation_config.json`,
`tokenizer_config.json`, all 13 `decoders/<dataset>/` configs, `safetensors` headers,
and `mean_delta_global.json`) and `spaces/google/cellgemma` (`engine.py`).

---

## 1. Repository & Artifact Inventory (`google/cellgemma-e4b`)

- **License:** Apache 2.0
- **Architecture:** `Gemma4ForCausalLM` (`model_type: "gemma4_text"`), `num_hidden_layers: 42`,
  `hidden_size: 2560`, `sliding_window: 512`, `max_position_embeddings: 131072`,
  `vocab_size: 282240` (base Gemma 4 E4B extended with ~20K human protein-coding HGNC gene tokens).
- **Special / Control Token IDs (`generation_config.json`, `tokenizer_config.json`):**
  - `pad_token_id`: `0` (`<pad>`)
  - `eos_token_id`: `1` (`<eos>`)
  - `bos_token_id`: `2` (`<bos>`)
  - `sot_token`: `<|turn>`, `eot_token`: `<turn|>`
- **Auxiliary Hub Assets:**
  - `controls_sample.json` (~65.2 MB): sample untreated control cells per dataset (`{"genes": [...], "cells": [{"cell_id": ..., "expression": [...]}]}`).
  - `kg_sentences.json` (~30.8 MB): STRING-derived knowledge-graph text descriptions keyed by uppercase gene symbol (required for CRISPR and cytokine prompts).
- **Pretrained Stage 2 Decoders (`decoders/<dataset>/`):**
  Each directory contains exactly 3 files:
  - `config.json` (68 bytes): `{"input_dim": 12, "hidden_dims": [32, 32, 32]}`
  - `model.safetensors` (12,100 bytes)
  - `mean_delta_global.json`: `{GENE_SYMBOL: float}` mean-shift delta in normalized `log1p` space.

| Modality | Dataset Key | `input_dim` | `hidden_dims` | `n_genes` in `mean_delta_global.json` |
| :--- | :--- | :---: | :---: | :---: |
| Small Molecule | `tahoe` | 12 | `[32, 32, 32]` | 19,720 |
| Small Molecule | `emeraldbay` | 12 | `[32, 32, 32]` | 19,860 |
| Small Molecule | `sciplex` | 12 | `[32, 32, 32]` | 18,947 |
| Small Molecule (Bulk) | `l1000` | 12 | `[32, 32, 32]` | 11,923 |
| CRISPRa (Combinatorial) | `norman` | 12 | `[32, 32, 32]` | 18,149 |
| CRISPRi | `hepg2` | 12 | `[32, 32, 32]` | 18,238 |
| CRISPRi | `jurkat` | 12 | `[32, 32, 32]` | 18,238 |
| CRISPRi | `k562` | 12 | `[32, 32, 32]` | 18,238 |
| CRISPRi | `rpe1` | 12 | `[32, 32, 32]` | 18,238 |
| CRISPR KD | `vcc` | 12 | `[32, 32, 32]` | 18,080 |
| Cytokine | `parse` | 12 | `[32, 32, 32]` | 18,330 |
| Cytokine | `dong` | 12 | `[32, 32, 32]` | 14,985 |
| Clinical TME | `tisch` | 12 | `[32, 32, 32]` | 18,542 |

---

## 2. Input Expression Preprocessing Rules

1. **Raw Counts → Pseudobulk:** Aggregate raw scRNA-seq counts (`adata.layers['counts']` or `adata.raw`, never z-scored/negative values) per cell group / bootstrap subsample.
2. **Gene Universe Alignment:** Map gene identifiers to uppercase HGNC human protein-coding symbols. Missing symbols from a dataset's `mean_delta_global.json` default to `0.0` (log coverage rate in `adata.uns`).
3. **Normalization & Transform:** Library-size normalize counts and apply `log1p`.
4. **Mean-Shift Baseline Vector:**
   $$\text{baseline} = \max(0.0,\; \text{ctrl\_expr} + \text{mean\_delta\_global\_vec})$$
5. **Cell Sentence Construction (`top_k=1000`):**
   - Rank genes strictly where expression `> 0`, descending (`np.argsort(v)[::-1]`).
   - Join top `<= 1000` uppercase symbols with a single space `" "`.
   - Generate separate sentences for `Source:` (from `ctrl_expr`) and `Mean Global prediction:` (from `baseline`).

---

## 3. Stage 1 Prompt & Generation Contract

CellGemma is **strictly non-conversational**. Never add a system prompt, `<|think|>`, or free-form chat instructions.

### Exact Preamble
```text
Examine how the single-cell sample, captured in 'Source:', responds transcriptionally to the perturbation under the stated experimental conditions. You are given the dataset-wide average prediction in 'Mean Global prediction:' and you need to predict the residual from that mean to the true final expression.
```

### Perturbation Metadata Formats
- **Small Molecule (`drug`):** Canonicalize SMILES with RDKit (`Chem.MolToSmiles(mol, canonical=True)`).
  ```text
  Drug name: <NAME>
  Drug SMILES: <CANONICAL_SMILES>
  Concentration: <VALUE> uM
  ```
- **Genetic Knockdown (`crispr`):** Look up `kg_sentences.json[GENE].strip()`.
  ```text
  Gene knockdown: <KG_SENTENCE>
  ```
- **Cytokine:** `<CYTOKINE_GENE>` + `kg_sentences.json[CYTOKINE_GENE].strip()`.
- **Clinical Treatment:** Plain-text treatment name.
- **Combinatorial:** Concatenate each single perturbation block sequentially in full.

### Prompt Assembly & Turn Wrapper
```python
prompt = (
    f"{PREAMBLE}\n\n{perturbation_text}\n\n"
    f"Source: {top_k_genes(ctrl_expr, genes, 1000)}\n\n"
    f"Mean Global prediction: {top_k_genes(baseline, genes, 1000)}\n"
    "Target: "
)
formatted = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
# MUST tokenize with add_special_tokens=False so <bos> is not duplicated.
```

### Generation Parameters
- **Eval/Benchmark default:** `do_sample=True`, `temperature=0.7`, `max_new_tokens=8192`
- **Deterministic / Studio option:** `do_sample=False` (`temperature=0.0`)
- **Stop tokens:** `eos_token_id = [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<turn|>")]`

---

## 4. Stage 2 `ExpressionDecoder` Exact Tensor & Weight Specification

### Output Token Parsing
- Split generated text on whitespace.
- Keep tokens starting with `+` or `-` (length `>= 2`), strip sign, `.upper()`.
- Validate symbol against dataset's `gene_to_idx` and **deduplicate in emission order** (matching `spaces/google/cellgemma/engine.py`, preventing duplicate-token overwrite).
- Separate into `up: list[str]` and `down: list[str]` preserving emission order.

### Input Tensor Spec (for $N = |up| + |down|$ emitted valid genes)
- Guard: If $N == 0$, skip decoder call and return `residual_vec = np.zeros_like(baseline)`.
- `features`: `torch.float32`, shape **`(N, 12)`**, row layout:
  - `[:, 0]`: `is_up` (`1.0` for `+GENE`, `0.0` for `-GENE`)
  - `[:, 1]`: `dir_rank` (`0.0, 1.0, ..., len(dir_list)-1` — **0-indexed within its own direction** `up` or `down`)
  - `[:, 2]`: `eff_up` = `float(len(up))` *(Note: `engine.py` uses `max(len(up), 550)` when `is_truncated=True` under tight `max_new_tokens` caps)*
  - `[:, 3]`: `eff_dn` = `float(len(down))` *(or `max(len(down), 550)` if truncated)*
  - `[:, 4:12]`: `task_oh` = `[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]` (8-dim one-hot vector, index 7 = `1.0` for `mean_global` residual task)
- `control_expression`: `torch.float32`, shape **`(N,)`**, containing **`baseline[idx]`** (i.e., `max(0, ctrl_expr + mean_delta_global)`, **NOT** raw `ctrl_expr`!).

### Architecture & `safetensors` State Dict Schema
```python
class ExpressionDecoder(nn.Module):
    def __init__(self, input_dim: int = 12, hidden_dims: list[int] = [32, 32, 32], max_exp_arg: float = 88.0):
        super().__init__()
        self.input_dim = input_dim
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers: list[nn.Module] = [self.bn0]
        d = input_dim + 1  # 13
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, features: torch.Tensor, control_expression: torch.Tensor) -> torch.Tensor:
        eps = 1e-6
        ctrl = control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))  # (N, 13) -> (N, 1)
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps
```

- **Verified `model.safetensors` keys (18 tensors, 12,100 bytes):**
  - `bn0.{weight, bias, running_mean, running_var}` `[13]` F32, `bn0.num_batches_tracked` `[]` I64
  - `mlp.0.{weight, bias, running_mean, running_var}` `[13]` F32, `mlp.0.num_batches_tracked` `[]` I64 *(shared reference to `bn0`)*
  - `mlp.1.weight` `[32, 13]`, `mlp.1.bias` `[32]` F32
  - `mlp.3.weight` `[32, 32]`, `mlp.3.bias` `[32]` F32
  - `mlp.5.weight` `[32, 32]`, `mlp.5.bias` `[32]` F32
  - `mlp.7.weight` `[1, 32]`, `mlp.7.bias` `[1]` F32
- **Final Expression & LFC Reconstruction:**
  - `residual_vec[idxs] = deltas.cpu().numpy().flatten()`
  - `predicted_expr = baseline + residual_vec` *(guaranteed `>= 0` via the `exp` parameterization when `x < 0`)*
  - `predicted_lfc = predicted_expr - ctrl_expr` *(in `log1p` space)*

---

## 5. Custom Decoder Calibration Guidelines (`anndata-cellgemma`)

1. **Always call `.eval()` during inference** (`BatchNorm1d` raises on `N == 1` in `.train()` mode).
2. **During training (`calibrate_decoder`):**
   - Keep `input_dim=12`, `hidden_dims=[32, 32, 32]` and the exact `bn0`/`mlp` module layout so saved checkpoints remain 100% drop-in compatible with `decoders/<name>/model.safetensors`.
   - Compute dataset `mean_delta_global.json` from training perturbations only (never leak held-out test perturbations).
   - Evaluate improvement via **perturbation-grouped hold-out splits** (never cell-level random splits) using **Pearson $\Delta$** (`corr(pred - ctrl, obs - ctrl)`).

---

## 6. Stage 1 Backend Implementations & Local/Docker Serving

### `HFTransformersBackend` (`backends/hf.py`)
- Set `tokenizer.padding_side = "left"` for batched generation and tokenize with `add_special_tokens=False`.
- Stop IDs: `[tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<turn|>")]`.
- Sampling: `do_sample = temperature > 0.01`; deterministic greedy when `temperature <= 0.01`.
- Exact truncation detection: trim trailing `pad_token_id`, then `is_truncated = (not has_stop_token) and (len(gen_tokens) >= max_new_tokens)`.

### `VLLMBackend` (`backends/vllm.py`)
- Targets `POST /v1/completions` (and `GET /v1/models` via `health_check()`).
- Always pass `"add_special_tokens": False` in the JSON payload because `wrap_gemma4_turn()` already prepends `<bos>`.
- Pass `"stop": ["<turn|>", "<eos>"]` and detect truncation via `choice["finish_reason"] == "length"`.
- On Windows hosts with **Docker Desktop** (verified `Docker version 29.9.3` in this workspace), launch Linux `vllm/vllm-openai` containers with `--gpus all` (note that unquantized `bfloat16` weights total ~15.5 GB across 3 shards, so a 6 GB laptop GPU such as `NVIDIA GeForce RTX 3060 Laptop GPU` requires quantization, CPU offload via `accelerate`, or a remote GPU server).
