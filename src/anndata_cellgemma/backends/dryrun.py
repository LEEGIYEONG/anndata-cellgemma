"""GPU-free DryRun/Replay backend for prompt validation and deterministic testing."""

from __future__ import annotations

from typing import Callable, Mapping, Sequence

from .base import GenerationOutput, validate_formatted_prompt


class DryRunBackend:
    """GPU-free backend that validates prompts and replays deterministic/mock outputs."""

    name = "dryrun"

    def __init__(
        self,
        replay_map: Mapping[tuple[str, str], str] | None = None,
        generator_fn: Callable[[str, tuple[str, str] | None], str] | None = None,
        default_response: str = "",
        strict_validate: bool = True,
    ) -> None:
        self.replay_map: dict[tuple[str, str], str] = dict(replay_map or {})
        self.generator_fn = generator_fn
        self.default_response = default_response
        self.strict_validate = strict_validate
        self.recorded_prompts: list[tuple[tuple[str, str] | None, str]] = []

    def generate_batch(
        self,
        formatted_prompts: Sequence[str],
        keys: Sequence[tuple[str, str]] | None = None,
    ) -> list[GenerationOutput]:
        outputs: list[GenerationOutput] = []
        key_list = list(keys) if keys is not None else [None] * len(formatted_prompts)
        if len(key_list) != len(formatted_prompts):
            raise ValueError("`keys` length must match `formatted_prompts` length.")

        for prompt, key in zip(formatted_prompts, key_list):
            if self.strict_validate:
                validate_formatted_prompt(prompt)
            self.recorded_prompts.append((key, prompt))

            if key is not None and key in self.replay_map:
                raw_text = self.replay_map[key]
            elif self.generator_fn is not None:
                raw_text = self.generator_fn(prompt, key)
            else:
                raw_text = self.default_response

            outputs.append(
                GenerationOutput(
                    raw_text=raw_text,
                    is_truncated=False,
                    backend_name=self.name,
                    metadata={"key": key, "prompt_chars": len(prompt)},
                )
            )
        return outputs
