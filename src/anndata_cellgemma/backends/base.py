"""Base protocols, output containers, and prompt validation for Stage 1 backends."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence, runtime_checkable

from ..prompt import PREAMBLE


@dataclass(frozen=True)
class GenerationOutput:
    """Output returned by a Stage 1 CellGemma inference backend."""

    raw_text: str
    is_truncated: bool = False
    backend_name: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class InferenceBackend(Protocol):
    """Protocol implemented by HF Transformers, vLLM, and DryRun backends."""

    name: str

    def generate_batch(
        self,
        formatted_prompts: Sequence[str],
        keys: Sequence[tuple[str, str]] | None = None,
    ) -> list[GenerationOutput]:
        """Run Stage 1 inference on formatted Gemma 4 turn prompts."""
        ...


def validate_formatted_prompt(formatted_prompt: str) -> None:
    """Assert that a formatted prompt obeys CellGemma's strict non-conversational contract."""
    required_markers = (
        "<bos><|turn>user\n",
        PREAMBLE,
        "\nSource: ",
        "\nMean Global prediction: ",
        "\nTarget: <turn|>\n<|turn>model\n",
    )
    for marker in required_markers:
        if marker not in formatted_prompt:
            raise ValueError(f"Formatted prompt violates CellGemma contract; missing: {marker!r}")
    if "<|think|>" in formatted_prompt:
        raise ValueError("CellGemma does not support `<|think|>` tokens.")
