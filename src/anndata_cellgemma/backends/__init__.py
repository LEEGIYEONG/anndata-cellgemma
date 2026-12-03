"""Backend URI resolver and public exports for Stage 1 inference backends."""

from __future__ import annotations

from typing import Any

from .base import GenerationOutput, InferenceBackend, validate_formatted_prompt
from .dryrun import DryRunBackend
from .hf import HFTransformersBackend
from .vllm import VLLMBackend


def resolve_backend(backend: InferenceBackend | str, **kwargs: Any) -> InferenceBackend:
    """Resolve an InferenceBackend instance or URI string (`dryrun`, `hf://...`, `vllm://...`)."""
    if not isinstance(backend, str):
        return backend

    spec = backend.strip()
    if spec == "dryrun" or spec.startswith("dryrun://"):
        return DryRunBackend(**kwargs)

    if spec.startswith("hf://"):
        model_id = spec[len("hf://") :] or "google/cellgemma-e4b"
        return HFTransformersBackend(model_id=model_id, **kwargs)

    if spec.startswith("transformers://"):
        model_id = spec[len("transformers://") :] or "google/cellgemma-e4b"
        return HFTransformersBackend(model_id=model_id, **kwargs)

    if spec.startswith(("vllm://", "http://", "https://")):
        return VLLMBackend(base_url=spec, **kwargs)

    raise ValueError(
        f"Unrecognized backend specifier: {backend!r}. "
        "Expected an InferenceBackend instance, 'dryrun', 'hf://<model_id>', or 'vllm://<host>:<port>'."
    )


__all__ = [
    "GenerationOutput",
    "InferenceBackend",
    "DryRunBackend",
    "HFTransformersBackend",
    "VLLMBackend",
    "resolve_backend",
    "validate_formatted_prompt",
]
