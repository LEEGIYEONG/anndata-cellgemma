"""OpenAI-compatible vLLM HTTP backend for CellGemma (local or Docker Desktop GPU server)."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Sequence

from .base import GenerationOutput, validate_formatted_prompt


def _normalize_base_url(url: str) -> str:
    cleaned = url.strip().rstrip("/")
    if cleaned.startswith("vllm://"):
        cleaned = "http://" + cleaned[len("vllm://") :]
    if cleaned.endswith("/v1/completions"):
        cleaned = cleaned[: -len("/v1/completions")]
    elif cleaned.endswith("/v1"):
        cleaned = cleaned[: -len("/v1")]
    return cleaned


class VLLMBackend:
    """Stage 1 inference client targeting an OpenAI-compatible vLLM `/v1/completions` endpoint."""

    name = "vllm"

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        *,
        model: str = "google/cellgemma-e4b",
        api_key: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 8192,
        top_k: int = 64,
        top_p: float = 0.95,
        stop_tokens: Sequence[str] = ("<turn|>", "<eos>"),
        add_special_tokens: bool = False,
        timeout_s: float = 120.0,
        max_concurrency: int = 4,
        strict_validate: bool = True,
    ) -> None:
        if max_tokens < 1:
            raise ValueError("`max_tokens` must be >= 1.")
        if max_concurrency < 1:
            raise ValueError("`max_concurrency` must be >= 1.")

        self.base_url = _normalize_base_url(base_url)
        self.completions_url = f"{self.base_url}/v1/completions"
        self.models_url = f"{self.base_url}/v1/models"
        self.model = model
        self.api_key = api_key
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.top_k = int(top_k)
        self.top_p = float(top_p)
        self.stop_tokens = list(stop_tokens)
        self.add_special_tokens = bool(add_special_tokens)
        self.timeout_s = float(timeout_s)
        self.max_concurrency = int(max_concurrency)
        self.strict_validate = strict_validate

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def health_check(self) -> dict[str, Any]:
        """Query `/v1/models` to verify the vLLM server is reachable."""
        req = urllib.request.Request(self.models_url, headers=self._headers(), method="GET")
        try:
            with urllib.request.urlopen(req, timeout=min(self.timeout_s, 10.0)) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Cannot reach vLLM server at {self.models_url}: {exc}"
            ) from exc

    def _build_payload(self, prompt: str) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "max_tokens": self.max_tokens,
            "temperature": 0.0 if self.temperature <= 0.01 else self.temperature,
            "stop": self.stop_tokens,
            # Formatted prompts already start with <bos>; prevent vLLM double-BOS prepending.
            "add_special_tokens": self.add_special_tokens,
        }
        if self.temperature > 0.01:
            payload["top_p"] = self.top_p
            payload["top_k"] = self.top_k
        return payload

    def _request_one(self, prompt: str, key: tuple[str, str] | None) -> GenerationOutput:
        body = json.dumps(self._build_payload(prompt)).encode("utf-8")
        req = urllib.request.Request(
            self.completions_url,
            data=body,
            headers=self._headers(),
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"vLLM HTTP {exc.code} from {self.completions_url}: {err_body}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Failed to connect to vLLM endpoint {self.completions_url}: {exc}"
            ) from exc

        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"vLLM returned no choices for key={key!r}: {data}")

        choice = choices[0]
        raw_text = str(choice.get("text", "")).strip()
        finish_reason = choice.get("finish_reason")
        is_truncated = finish_reason == "length"

        return GenerationOutput(
            raw_text=raw_text,
            is_truncated=is_truncated,
            backend_name=self.name,
            metadata={
                "key": key,
                "model": self.model,
                "finish_reason": finish_reason,
                "usage": data.get("usage"),
            },
        )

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

        if self.max_concurrency == 1 or len(formatted_prompts) == 1:
            return [self._request_one(p, k) for p, k in zip(formatted_prompts, key_list)]

        with ThreadPoolExecutor(max_workers=self.max_concurrency) as pool:
            return list(pool.map(self._request_one, formatted_prompts, key_list))
