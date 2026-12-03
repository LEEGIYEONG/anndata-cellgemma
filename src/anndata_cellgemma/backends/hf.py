"""Local HuggingFace Transformers Stage 1 backend for CellGemma (google/cellgemma-e4b)."""

from __future__ import annotations

import warnings
from typing import Any, Sequence

import torch

from .base import GenerationOutput, validate_formatted_prompt


def _select_device_and_dtype(
    device: str | None, torch_dtype: torch.dtype | None
) -> tuple[str, torch.dtype]:
    if device is None:
        if torch.cuda.is_available():
            resolved_device = "cuda"
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            resolved_device = "mps"
        else:
            resolved_device = "cpu"
    else:
        resolved_device = device

    if torch_dtype is not None:
        resolved_dtype = torch_dtype
    elif resolved_device in ("cuda", "mps"):
        resolved_dtype = torch.bfloat16
    else:
        resolved_dtype = torch.float32
    return resolved_device, resolved_dtype


class HFTransformersBackend:
    """Local Stage 1 backend wrapping Gemma4ForCausalLM via HuggingFace Transformers."""

    name = "hf_transformers"

    def __init__(
        self,
        model_id: str = "google/cellgemma-e4b",
        *,
        device: str | None = None,
        torch_dtype: torch.dtype | None = None,
        device_map: str | dict[str, Any] | None = None,
        batch_size: int = 1,
        max_new_tokens: int = 8192,
        temperature: float = 0.7,
        top_k: int = 64,
        top_p: float = 0.95,
        hf_token: str | None = None,
        attn_implementation: str | None = None,
        strict_validate: bool = True,
        model: Any | None = None,
        tokenizer: Any | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError("`batch_size` must be >= 1.")
        if max_new_tokens < 1:
            raise ValueError("`max_new_tokens` must be >= 1.")

        self.model_id = model_id
        self.device, self.torch_dtype = _select_device_and_dtype(device, torch_dtype)
        if self.torch_dtype == torch.float16 and self.device == "cuda":
            warnings.warn(
                "Using `torch.float16` with Gemma 4 / CellGemma on CUDA can overflow logits to NaN "
                "(emitting only <pad> tokens). Prefer `torch.bfloat16`.",
                UserWarning,
                stacklevel=2,
            )
        self.device_map = device_map
        self.batch_size = int(batch_size)
        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)
        self.top_k = int(top_k)
        self.top_p = float(top_p)
        self.hf_token = hf_token
        self.attn_implementation = attn_implementation
        self.strict_validate = strict_validate
        self._model = model
        self._tokenizer = tokenizer

    def load(self) -> None:
        """Lazily load tokenizer and Gemma4ForCausalLM weights."""
        if self._model is not None and self._tokenizer is not None:
            return
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "HFTransformersBackend requires `transformers` (with Gemma 4 support). "
                "Install via `pip install anndata-cellgemma[transformers]`."
            ) from exc

        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_id, token=self.hf_token
            )

        if self._model is None:
            load_kwargs: dict[str, Any] = {
                "dtype": self.torch_dtype,
                "low_cpu_mem_usage": True,
                "token": self.hf_token,
            }
            if self.device_map is not None:
                load_kwargs["device_map"] = self.device_map
            if self.attn_implementation is not None:
                load_kwargs["attn_implementation"] = self.attn_implementation

            try:
                model = AutoModelForCausalLM.from_pretrained(self.model_id, **load_kwargs)
            except TypeError:
                # Fallback for transformers versions expecting `torch_dtype` instead of `dtype`
                load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
                model = AutoModelForCausalLM.from_pretrained(self.model_id, **load_kwargs)

            if self.device_map is None:
                model = model.to(self.device)
            self._model = model.eval()

    def _resolve_stop_and_pad_ids(self) -> tuple[int, list[int]]:
        assert self._tokenizer is not None
        pad_id = getattr(self._tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = 0

        eos_ids: list[int] = []
        base_eos = getattr(self._tokenizer, "eos_token_id", None)
        if isinstance(base_eos, int) and base_eos >= 0:
            eos_ids.append(base_eos)
        elif isinstance(base_eos, (list, tuple)):
            eos_ids.extend(int(x) for x in base_eos if int(x) >= 0)

        if hasattr(self._tokenizer, "convert_tokens_to_ids"):
            eot_id = self._tokenizer.convert_tokens_to_ids("<turn|>")
            unk_id = getattr(self._tokenizer, "unk_token_id", None)
            if isinstance(eot_id, int) and eot_id >= 0 and eot_id != unk_id and eot_id not in eos_ids:
                eos_ids.append(eot_id)

        if not eos_ids:
            eos_ids = [1]
        return int(pad_id), eos_ids

    def generate_batch(
        self,
        formatted_prompts: Sequence[str],
        keys: Sequence[tuple[str, str]] | None = None,
    ) -> list[GenerationOutput]:
        if not formatted_prompts:
            return []

        key_list = list(keys) if keys is not None else [None] * len(formatted_prompts)
        if len(key_list) != len(formatted_prompts):
            raise ValueError("`keys` length must match `formatted_prompts` length.")

        if self.strict_validate:
            for prompt in formatted_prompts:
                validate_formatted_prompt(prompt)

        self.load()
        assert self._model is not None and self._tokenizer is not None

        if hasattr(self._tokenizer, "padding_side"):
            self._tokenizer.padding_side = "left"

        pad_id, eos_ids = self._resolve_stop_and_pad_ids()
        eos_set = set(eos_ids)
        do_sample = self.temperature > 0.01

        target_device = getattr(self._model, "device", torch.device(self.device))
        results: list[GenerationOutput] = []

        for start in range(0, len(formatted_prompts), self.batch_size):
            batch_prompts = list(formatted_prompts[start : start + self.batch_size])
            batch_keys = key_list[start : start + self.batch_size]

            encoded = self._tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=len(batch_prompts) > 1,
                add_special_tokens=False,
            )
            if hasattr(encoded, "to"):
                encoded = encoded.to(target_device)
            else:
                encoded = {k: v.to(target_device) for k, v in encoded.items()}

            prompt_padded_len = int(encoded["input_ids"].shape[1])

            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": self.max_new_tokens,
                "do_sample": do_sample,
                "pad_token_id": pad_id,
                "eos_token_id": eos_ids if len(eos_ids) > 1 else eos_ids[0],
            }
            if do_sample:
                gen_kwargs["temperature"] = self.temperature
                gen_kwargs["top_k"] = self.top_k
                gen_kwargs["top_p"] = self.top_p

            with torch.no_grad():
                outputs = self._model.generate(**encoded, **gen_kwargs)

            for row_idx, key in enumerate(batch_keys):
                gen_ids = outputs[row_idx, prompt_padded_len:]
                raw_gen_list = [int(t) for t in gen_ids.tolist()]
                gen_list = list(raw_gen_list)

                # Trim trailing padding from batched generation
                while gen_list and gen_list[-1] == pad_id and pad_id not in eos_set:
                    gen_list.pop()

                if raw_gen_list and not gen_list:
                    warnings.warn(
                        f"All {len(raw_gen_list)} generated tokens for key={key!r} were <pad> "
                        f"(token_id={pad_id}). This typically indicates float16 logit overflow; "
                        "use `torch.bfloat16`.",
                        UserWarning,
                        stacklevel=2,
                    )

                has_stop = any(tok in eos_set for tok in gen_list)
                is_truncated = (not has_stop) and (len(gen_list) >= self.max_new_tokens)

                text = self._tokenizer.decode(
                    gen_ids, skip_special_tokens=True
                ).strip()

                results.append(
                    GenerationOutput(
                        raw_text=text,
                        is_truncated=is_truncated,
                        backend_name=self.name,
                        metadata={
                            "key": key,
                            "model_id": self.model_id,
                            "prompt_tokens": prompt_padded_len,
                            "raw_generated_tokens": len(raw_gen_list),
                            "generated_tokens": len(gen_list),
                        },
                    )
                )
        return results
