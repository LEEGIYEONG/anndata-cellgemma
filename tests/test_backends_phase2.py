"""Strict tests for Phase 2 HFTransformersBackend, VLLMBackend, and resolve_backend."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import anndata as ad
import pytest
import torch

from anndata_cellgemma import (
    DryRunBackend,
    HFTransformersBackend,
    PerturbationSpec,
    VLLMBackend,
    build_prompt,
    format_perturbation_text,
    load_decoder_from_dir,
    predict_anndata,
    prepare_anndata,
    resolve_backend,
    wrap_gemma4_turn,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def _sample_formatted_prompt(drug_name: str = "Panobinostat") -> str:
    import numpy as np

    pert_txt = format_perturbation_text(
        PerturbationSpec(
            kind="drug",
            name=drug_name,
            smiles="Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
            concentration_um=0.5,
        )
    )
    inner = build_prompt(
        pert_txt,
        ["TP53", "MYC", "CALR"],
        np.array([3.0, 2.0, 1.0], dtype=np.float32),
        np.array([2.5, 2.2, 1.5], dtype=np.float32),
    )
    return wrap_gemma4_turn(inner)


class _DummyTokenizer:
    pad_token_id = 0
    eos_token_id = 1
    bos_token_id = 2
    unk_token_id = 3
    padding_side = "right"

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def convert_tokens_to_ids(self, tok: str) -> int:
        return 99 if tok == "<turn|>" else self.unk_token_id

    def __call__(self, texts, return_tensors="pt", padding=False, add_special_tokens=True):
        self.calls.append(
            {
                "texts": list(texts),
                "padding": padding,
                "add_special_tokens": add_special_tokens,
                "padding_side": self.padding_side,
            }
        )
        # Assign deterministic lengths by prompt index so left-padding is exercised
        batch_len = max(4, len(texts) + 3)
        input_ids = torch.full((len(texts), batch_len), 10, dtype=torch.long)
        return {"input_ids": input_ids}

    def decode(self, ids, skip_special_tokens=True) -> str:
        toks = [int(x) for x in ids.tolist()]
        if 501 in toks:
            return "+CALR +H1-0 -MDM2"
        return "+GYPB -C1QBP"


class _DummyModel:
    device = torch.device("cpu")

    def __init__(self, *, truncate: bool = False) -> None:
        self.truncate = truncate
        self.gen_calls: list[dict[str, Any]] = []

    def generate(self, **kwargs):
        self.gen_calls.append(kwargs)
        input_ids = kwargs["input_ids"]
        bsz = input_ids.shape[0]
        if self.truncate:
            gen = torch.tensor([[501, 502, 503, 504]] * bsz, dtype=torch.long)
        else:
            gen = torch.tensor([[501, 99, 0, 0]] * bsz, dtype=torch.long)
        return torch.cat([input_ids, gen], dim=1)


def test_hf_backend_contract_and_truncation_detection():
    tok = _DummyTokenizer()
    model_ok = _DummyModel(truncate=False)
    backend = HFTransformersBackend(
        device="cpu",
        batch_size=2,
        max_new_tokens=4,
        temperature=0.0,
        model=model_ok,
        tokenizer=tok,
    )
    prompts = [_sample_formatted_prompt("DrugA"), _sample_formatted_prompt("DrugB"), _sample_formatted_prompt("DrugC")]
    outs = backend.generate_batch(prompts, keys=[("g1", "DrugA"), ("g1", "DrugB"), ("g1", "DrugC")])

    assert len(outs) == 3
    assert all(not o.is_truncated for o in outs)
    assert all(o.raw_text == "+CALR +H1-0 -MDM2" for o in outs)
    assert tok.calls[0]["add_special_tokens"] is False
    assert tok.calls[0]["padding_side"] == "left"
    assert tok.calls[0]["padding"] is True  # batch of 2
    assert tok.calls[1]["padding"] is False  # remainder batch of 1
    assert model_ok.gen_calls[0]["do_sample"] is False
    assert model_ok.gen_calls[0]["eos_token_id"] == [1, 99]

    # Truncated run (hits max_new_tokens=4 without EOS/EOT)
    model_trunc = _DummyModel(truncate=True)
    backend_trunc = HFTransformersBackend(
        device="cpu",
        max_new_tokens=4,
        temperature=0.7,
        model=model_trunc,
        tokenizer=tok,
    )
    trunc_outs = backend_trunc.generate_batch([prompts[0]])
    assert trunc_outs[0].is_truncated is True
    assert model_trunc.gen_calls[0]["do_sample"] is True
    assert model_trunc.gen_calls[0]["temperature"] == pytest.approx(0.7)

    with pytest.raises(ValueError, match="violates CellGemma contract"):
        backend.generate_batch(["bad free-form prompt"])


def test_hf_backend_warns_on_float16_and_all_pad_overflow():
    class _AllPadModel:
        device = torch.device("cpu")

        def generate(self, **kwargs):
            input_ids = kwargs["input_ids"]
            return torch.cat([input_ids, torch.zeros((input_ids.shape[0], 4), dtype=torch.long)], dim=1)

    with pytest.warns(UserWarning, match="torch.float16"):
        HFTransformersBackend(device="cuda", torch_dtype=torch.float16, model=_AllPadModel(), tokenizer=_DummyTokenizer())

    pad_backend = HFTransformersBackend(
        device="cpu", max_new_tokens=4, temperature=0.0, model=_AllPadModel(), tokenizer=_DummyTokenizer()
    )
    with pytest.warns(UserWarning, match="were <pad>"):
        outs = pad_backend.generate_batch([_sample_formatted_prompt("OverflowTest")])
    assert outs[0].metadata["raw_generated_tokens"] == 4
    assert outs[0].metadata["generated_tokens"] == 0


def test_vllm_backend_against_live_mock_http_server_and_anndata_e2e():
    received_payloads: list[dict[str, Any]] = []
    received_auth: list[str | None] = []

    class _MockVLLMHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            if self.path == "/v1/models":
                body = json.dumps({"data": [{"id": "google/cellgemma-e4b"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            if self.path != "/v1/completions":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            received_payloads.append(payload)
            received_auth.append(self.headers.get("Authorization"))

            prompt = payload["prompt"]
            if "FAIL_500" in prompt:
                err = json.dumps({"error": "simulated failure"}).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return

            if "TruncatedDrug" in prompt:
                choice = {"text": "+H1-0 +CALR", "finish_reason": "length"}
            else:
                choice = {"text": "+H1-0 +H3-3B +CALR -MDM2", "finish_reason": "stop"}

            body = json.dumps({"choices": [choice], "usage": {"total_tokens": 42}}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockVLLMHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        backend = VLLMBackend(
            f"http://127.0.0.1:{port}",
            api_key="test-key",
            max_concurrency=2,
            temperature=0.0,
        )
        health = backend.health_check()
        assert health["data"][0]["id"] == "google/cellgemma-e4b"

        p1 = _sample_formatted_prompt("Panobinostat")
        p2 = _sample_formatted_prompt("TruncatedDrug")
        outs = backend.generate_batch([p1, p2], keys=[("tahoe", "Panobinostat"), ("tahoe", "TruncatedDrug")])

        assert outs[0].is_truncated is False
        assert outs[0].raw_text == "+H1-0 +H3-3B +CALR -MDM2"
        assert outs[1].is_truncated is True
        assert outs[1].raw_text == "+H1-0 +CALR"

        assert all(p["add_special_tokens"] is False for p in received_payloads)
        assert all(p["stop"] == ["<turn|>", "<eos>"] for p in received_payloads)
        assert all(auth == "Bearer test-key" for auth in received_auth)

        # End-to-end predict_anndata with real tahoe AnnData + real tahoe ExpressionDecoder + vllm:// URI
        tahoe_h5ad = FIXTURES_DIR / "tahoe_controls_10cells.h5ad"
        if tahoe_h5ad.exists():
            adata = ad.read_h5ad(tahoe_h5ad)
            dec, mean_deltas, dec_genes = load_decoder_from_dir(FIXTURES_DIR / "decoders" / "tahoe")
            states = prepare_anndata(
                adata,
                groupby="dataset",
                mean_deltas=mean_deltas,
                decoder_genes=dec_genes,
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
                    name="TruncatedDrug",
                    smiles="CCO",
                    concentration_um=1.0,
                ),
            ]
            pred = predict_anndata(states, perts, dec, backend=f"vllm://127.0.0.1:{port}")
            assert pred.shape == (2, len(dec_genes))
            assert pred.obs.loc["tahoe__Panobinostat", "any_truncated"] == False
            assert pred.obs.loc["tahoe__TruncatedDrug", "any_truncated"] == True
            assert pred.uns["cellgemma_meta"]["backend"] == "vllm"

        # HTTP 500 error propagation
        bad_prompt = _sample_formatted_prompt("FAIL_500")
        with pytest.raises(RuntimeError, match="vLLM HTTP 500"):
            backend.generate_batch([bad_prompt])
    finally:
        server.shutdown()
        server.server_close()


def test_resolve_backend_uris():
    assert isinstance(resolve_backend("dryrun"), DryRunBackend)

    hf_b = resolve_backend("hf://google/cellgemma-e4b", device="cpu")
    assert isinstance(hf_b, HFTransformersBackend)
    assert hf_b.model_id == "google/cellgemma-e4b"

    vllm_b = resolve_backend("vllm://localhost:8000/v1")
    assert isinstance(vllm_b, VLLMBackend)
    assert vllm_b.completions_url == "http://localhost:8000/v1/completions"

    with pytest.raises(ValueError, match="Unrecognized backend specifier"):
        resolve_backend("unknown://foo")
