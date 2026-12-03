"""Stage 2 ExpressionDecoder architecture, token parser, and checkpoint I/O."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import safetensors.torch
import torch
from huggingface_hub import hf_hub_download
from torch import nn

TASK_ONE_HOT_MEAN_GLOBAL: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)


@dataclass(frozen=True)
class ParsedResiduals:
    """Deduplicated Stage 1 residual gene lists preserving emission order."""

    up: list[str]
    down: list[str]
    interleaved: list[tuple[str, str, int]]
    discarded_tokens: list[str]


@dataclass
class ReconstructionResult:
    """Continuous Stage 2 expression & LFC reconstruction alongside Stage 1 residual ranks."""

    predicted_expr: np.ndarray
    predicted_lfc: np.ndarray
    residual_vec: np.ndarray
    residual_rank_vec: np.ndarray
    up_genes: list[str]
    down_genes: list[str]
    is_truncated: bool


class ExpressionDecoder(nn.Module):
    """Dataset-specific Stage 2 MLP reconstructing continuous residual deltas."""

    def __init__(
        self,
        input_dim: int = 12,
        hidden_dims: Sequence[int] = (32, 32, 32),
        max_exp_arg: float = 88.0,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dims = [int(h) for h in hidden_dims]
        self.max_exp_arg = float(max_exp_arg)
        self.bn0 = nn.BatchNorm1d(self.input_dim + 1)
        layers: list[nn.Module] = [self.bn0]
        d = self.input_dim + 1
        for h in self.hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(
        self, features: torch.Tensor, control_expression: torch.Tensor
    ) -> torch.Tensor:
        """Predict residual deltas relative to `control_expression` (mean-shift baseline)."""
        eps = 1e-6
        ctrl = control_expression.view(-1, 1)
        x = self.mlp(torch.cat([features, ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        # Guard exact singularity when ctrl == eps and x == 0.0 (avoids 0/0 -> NaN in torch.where)
        ctrl_safe = torch.where(
            torch.abs(ctrl_safe) < 1e-12,
            torch.full_like(ctrl_safe, 1e-12),
            ctrl_safe,
        )
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


def parse_residual_tokens(
    text: str,
    gene_to_idx: Mapping[str, int],
) -> ParsedResiduals:
    """Parse `+GENE` / `-GENE` tokens, deduplicating in emission order."""
    up: list[str] = []
    down: list[str] = []
    interleaved: list[tuple[str, str, int]] = []
    discarded: list[str] = []
    seen: set[str] = set()

    for tok in text.split():
        if len(tok) < 2 or tok[0] not in ("+", "-"):
            discarded.append(tok)
            continue
        sym = tok[1:].upper()
        if sym not in gene_to_idx:
            discarded.append(tok)
            continue
        if sym in seen:
            continue
        seen.add(sym)
        if tok[0] == "+":
            up.append(sym)
            interleaved.append(("+" + sym, sym, len(up)))
        else:
            down.append(sym)
            interleaved.append(("-" + sym, sym, len(down)))

    return ParsedResiduals(
        up=up,
        down=down,
        interleaved=interleaved,
        discarded_tokens=discarded,
    )


def build_decoder_features(
    up: Sequence[str],
    down: Sequence[str],
    gene_to_idx: Mapping[str, int],
    baseline: np.ndarray,
    *,
    is_truncated: bool = False,
    truncation_floor: int = 550,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Build exact `(N, 12)` features and `(N,)` baseline vector for ExpressionDecoder."""
    eff_up = float(max(len(up), truncation_floor) if is_truncated else len(up))
    eff_dn = float(max(len(down), truncation_floor) if is_truncated else len(down))
    task_oh = list(TASK_ONE_HOT_MEAN_GLOBAL)

    feats: list[list[float]] = []
    baseline_vals: list[float] = []
    idxs: list[int] = []

    for is_up, g_list in ((1.0, up), (0.0, down)):
        for rank, gene in enumerate(g_list):
            idx = gene_to_idx[gene]
            feats.append([is_up, float(rank), eff_up, eff_dn] + task_oh)
            baseline_vals.append(float(baseline[idx]))
            idxs.append(idx)

    return (
        torch.tensor(feats, dtype=torch.float32),
        torch.tensor(baseline_vals, dtype=torch.float32),
        idxs,
    )


def reconstruct_expression(
    text: str,
    genes: Sequence[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    decoder: ExpressionDecoder,
    *,
    is_truncated: bool = False,
    truncation_floor: int = 550,
) -> ReconstructionResult:
    """Run Stage 2 ExpressionDecoder reconstruction and retain signed residual ranks."""
    gene_to_idx = {g: i for i, g in enumerate(genes)}
    parsed = parse_residual_tokens(text, gene_to_idx)
    residual_vec = np.zeros_like(baseline, dtype=np.float32)
    residual_rank_vec = np.zeros_like(baseline, dtype=np.float32)

    if parsed.up or parsed.down:
        feats, baseline_vals, idxs = build_decoder_features(
            parsed.up,
            parsed.down,
            gene_to_idx,
            baseline,
            is_truncated=is_truncated,
            truncation_floor=truncation_floor,
        )
        decoder_device = next(decoder.parameters()).device
        decoder.eval()
        with torch.no_grad():
            deltas = decoder(
                feats.to(decoder_device),
                baseline_vals.to(decoder_device),
            )
        residual_vec[idxs] = deltas.cpu().numpy().flatten().astype(np.float32)

        for rank, g in enumerate(parsed.up):
            residual_rank_vec[gene_to_idx[g]] = np.float32(1.0 / (rank + 1))
        for rank, g in enumerate(parsed.down):
            residual_rank_vec[gene_to_idx[g]] = np.float32(-1.0 / (rank + 1))

    predicted_expr = (baseline + residual_vec).astype(np.float32)
    predicted_lfc = (predicted_expr - ctrl_expr).astype(np.float32)
    return ReconstructionResult(
        predicted_expr=predicted_expr,
        predicted_lfc=predicted_lfc,
        residual_vec=residual_vec,
        residual_rank_vec=residual_rank_vec,
        up_genes=parsed.up,
        down_genes=parsed.down,
        is_truncated=is_truncated,
    )


def load_decoder_from_dir(
    decoder_dir: str | Path,
    *,
    device: str | torch.device = "cpu",
) -> tuple[ExpressionDecoder, dict[str, float], list[str]]:
    """Load an ExpressionDecoder, mean_delta_global, and ordered genes from a local directory."""
    d_path = Path(decoder_dir)
    with open(d_path / "config.json", encoding="utf-8") as f:
        cfg = json.load(f)
    decoder = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    state_dict = safetensors.torch.load_file(str(d_path / "model.safetensors"))
    decoder.load_state_dict(state_dict)
    decoder.to(device).eval()

    with open(d_path / "mean_delta_global.json", encoding="utf-8") as f:
        raw_deltas = json.load(f)
    mean_deltas = {k.upper(): float(v) for k, v in raw_deltas.items()}
    return decoder, mean_deltas, list(mean_deltas.keys())


def load_decoder_from_hf(
    dataset: str,
    *,
    model_id: str = "google/cellgemma-e4b",
    token: str | None = None,
    device: str | torch.device = "cpu",
) -> tuple[ExpressionDecoder, dict[str, float], list[str]]:
    """Download and load a pretrained ExpressionDecoder from Hugging Face Hub."""
    cfg_path = hf_hub_download(model_id, f"decoders/{dataset}/config.json", token=token)
    weights_path = hf_hub_download(
        model_id, f"decoders/{dataset}/model.safetensors", token=token
    )
    deltas_path = hf_hub_download(
        model_id, f"decoders/{dataset}/mean_delta_global.json", token=token
    )
    with open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)
    decoder = ExpressionDecoder(cfg["input_dim"], cfg["hidden_dims"])
    decoder.load_state_dict(safetensors.torch.load_file(weights_path))
    decoder.to(device).eval()

    with open(deltas_path, encoding="utf-8") as f:
        raw_deltas = json.load(f)
    mean_deltas = {k.upper(): float(v) for k, v in raw_deltas.items()}
    return decoder, mean_deltas, list(mean_deltas.keys())


def save_decoder_to_dir(
    decoder: ExpressionDecoder,
    mean_deltas: Mapping[str, float],
    output_dir: str | Path,
) -> Path:
    """Save ExpressionDecoder in exact Hugging Face 3-file schema (config, safetensors, mean_delta)."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    cfg = {
        "input_dim": decoder.input_dim,
        "hidden_dims": list(decoder.hidden_dims),
    }
    with open(out_path / "config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    # Clone shared bn0/mlp.0 tensors so safetensors.save_file writes identical 18-tensor layout cleanly.
    raw_sd = decoder.state_dict()
    cloned_sd = {k: v.detach().cpu().clone() for k, v in raw_sd.items()}
    safetensors.torch.save_file(cloned_sd, str(out_path / "model.safetensors"))

    norm_deltas = {k.upper(): float(v) for k, v in mean_deltas.items()}
    with open(out_path / "mean_delta_global.json", "w", encoding="utf-8") as f:
        json.dump(norm_deltas, f)

    return out_path
