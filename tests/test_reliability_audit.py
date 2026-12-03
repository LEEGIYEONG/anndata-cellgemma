"""Adversarial reliability, edge-case, leakage, and failure-mode audit tests."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import torch

from anndata_cellgemma import (
    DryRunBackend,
    ExpressionDecoder,
    HFTransformersBackend,
    PerturbationSpec,
    VLLMBackend,
    calibrate_decoder,
    canonicalize_smiles,
    predict_anndata,
    prepare_anndata,
    score_pathways,
)


def test_decoder_singularity_and_gradient_stability():
    """Guard against ctrl == 1e-6 with x == 0.0 producing 0/0 -> NaN forward or backward."""
    dec = ExpressionDecoder(input_dim=12, hidden_dims=(32, 32, 32))
    # Force exact zero linear output (x == 0.0) by zeroing final layer
    with torch.no_grad():
        dec.mlp[-1].weight.zero_()
        dec.mlp[-1].bias.zero_()
    dec.eval()

    feats = torch.randn(4, 12)
    ctrl = torch.tensor([0.0, 1e-6, 1e-6, 5.0], dtype=torch.float32, requires_grad=True)
    out = dec(feats, ctrl)
    assert torch.all(torch.isfinite(out))
    assert torch.all(ctrl.view(-1, 1) + out >= 0.0)

    out.sum().backward()
    assert ctrl.grad is not None
    assert torch.all(torch.isfinite(ctrl.grad))


def test_calibrate_decoder_backend_path_and_zero_fold_leakage(
    synthetic_perturbation_data: tuple[ad.AnnData, dict[tuple[str, str], str]],
):
    obs_adata, stage1_map = synthetic_perturbation_data
    obs_adata = obs_adata.copy()
    stage1_map = dict(stage1_map)
    # Inject massive spike on GENE079 ONLY for DRUG_5 (silent in DRUG_0..DRUG_4)
    spike_mask = obs_adata.obs["perturbation"] == "DRUG_5"
    obs_adata.X[spike_mask.to_numpy(), 79] += 12.0

    # Update stage1_map for DRUG_5 to reflect +GENE079
    for grp in ("A549", "K562"):
        stage1_map[(grp, "DRUG_5")] = "+GENE079 " + stage1_map[(grp, "DRUG_5")]

    specs = {
        f"DRUG_{k}": PerturbationSpec(kind="clinical", name=f"DRUG_{k}", text=f"DRUG_{k}")
        for k in range(6)
    }
    backend = DryRunBackend(replay_map=stage1_map)

    res = calibrate_decoder(
        obs_adata,
        condition_col="perturbation",
        control_label="DMSO",
        groupby="cell_type",
        perturbation_specs=specs,
        backend=backend,
        n_folds=3,
        epochs=50,
        lr=1e-2,
        batch_size=16,
        already_normalized_log1p=True,
        seed=42,
    )
    # Verify Stage 1 backend path was actually executed across 3 CV folds + final refit
    assert len(backend.recorded_prompts) == 4 * 12

    # Verify fold holding out DRUG_5 has high mean-shift MSE because GENE079 spike did NOT leak
    spike_fold = [f for f in res.report.folds if "DRUG_5" in f.val_perturbations][0]
    other_folds = [f for f in res.report.folds if "DRUG_5" not in f.val_perturbations]
    assert spike_fold.mean_shift_mse > max(f.mean_shift_mse for f in other_folds) + 0.5


def test_calibrate_decoder_noisy_stage1_and_rank_ablation(
    synthetic_perturbation_data: tuple[ad.AnnData, dict[tuple[str, str], str]],
):
    """Verify calibration holds under noisy/dropped Stage 1 tokens and uses rank signal."""
    obs_adata, clean_map = synthetic_perturbation_data
    rng = np.random.default_rng(123)
    genes = list(obs_adata.var_names)

    # Corrupt Stage 1 outputs: drop 25% true genes and inject 2 false positives
    noisy_map: dict[tuple[str, str], str] = {}
    shuffled_map: dict[tuple[str, str], str] = {}
    for k, v in clean_map.items():
        toks = v.split()
        kept = [t for i, t in enumerate(toks) if i != 2]
        noisy_toks = kept + [f"+{genes[75]}", f"-{genes[76]}"]
        noisy_map[k] = " ".join(noisy_toks)
        shuf = list(noisy_toks)
        rng.shuffle(shuf)
        shuffled_map[k] = " ".join(shuf)

    noisy_res = calibrate_decoder(
        obs_adata,
        condition_col="perturbation",
        control_label="DMSO",
        groupby="cell_type",
        stage1_outputs=noisy_map,
        n_folds=3,
        epochs=60,
        lr=1e-2,
        batch_size=16,
        already_normalized_log1p=True,
        seed=42,
    )
    shuf_res = calibrate_decoder(
        obs_adata,
        condition_col="perturbation",
        control_label="DMSO",
        groupby="cell_type",
        stage1_outputs=shuffled_map,
        n_folds=3,
        epochs=60,
        lr=1e-2,
        batch_size=16,
        already_normalized_log1p=True,
        seed=42,
    )
    assert noisy_res.report.calibrated_pearson_delta > noisy_res.report.mean_shift_pearson_delta + 0.15
    assert noisy_res.report.calibrated_mse <= shuf_res.report.calibrated_mse + 0.02


def test_preprocess_use_raw_min_cells_and_unaggregated_bootstraps():
    raw_counts = np.array(
        [
            [50, 20, 10, 0],
            [60, 25, 12, 5],
            [10, 5, 2, 1],  # single cell in 'Rare'
        ],
        dtype=np.float32,
    )
    obs = pd.DataFrame({"grp": ["Major", "Major", "Rare"]}, index=["c1", "c2", "c3"])
    var = pd.DataFrame(index=pd.Index(["TP53", "MYC", "CALR", "KRAS"]))
    raw_adata = ad.AnnData(X=raw_counts, obs=obs, var=var)
    adata = ad.AnnData(X=np.full_like(raw_counts, -5.0), obs=obs.copy(), var=var.copy())
    adata.raw = raw_adata

    # min_cells=2 drops 'Rare'
    states = prepare_anndata(
        adata,
        groupby="grp",
        use_raw=True,
        min_cells=2,
        n_bootstrap=2,
        seed=11,
    )
    assert len(states) == 2
    assert all(s.group_name == "Major" for s in states)

    # min_cells=10 rejects all groups
    with pytest.raises(ValueError, match="No cell groups met"):
        prepare_anndata(adata, groupby="grp", use_raw=True, min_cells=10)

    # groupby=None uses all_cells
    all_states = prepare_anndata(adata, groupby=None, use_raw=True, n_bootstrap=2)
    assert len(all_states) == 2
    assert all_states[0].group_name == "all_cells"

    dec = ExpressionDecoder()
    pert = [PerturbationSpec(kind="clinical", name="TestPert", text="TestPert")]
    pred_unagg = predict_anndata(
        all_states,
        pert,
        dec,
        DryRunBackend(default_response="+TP53 -MYC"),
        aggregate_bootstraps=False,
    )
    assert list(pred_unagg.obs_names) == ["all_cells__b0__TestPert", "all_cells__b1__TestPert"]


def test_downstream_signed_weights_and_zero_variance_lfc():
    genes = [f"G{i}" for i in range(20)]
    lfc = np.zeros((2, 20), dtype=np.float32)
    # Row 0: activators G0..G2 up (+2.0), repressors G3..G5 down (-2.0) -> strong +TF score
    lfc[0, 0:3] = 2.0
    lfc[0, 3:6] = -2.0
    # Row 1: exact zero LFC everywhere -> must return finite score=0.0, pval=1.0, padj=1.0

    pred = ad.AnnData(
        X=lfc.copy(),
        obs=pd.DataFrame(index=["ActiveTF", "SilentCell"]),
        var=pd.DataFrame(index=pd.Index(genes)),
    )
    pred.layers["cellgemma_lfc"] = lfc

    signed_net = pd.DataFrame(
        {
            "source": ["TF_MYC"] * 6,
            "target": ["G0", "G1", "G2", "G3", "G4", "G5"],
            "weight": [1.0, 1.0, 1.0, -1.0, -1.0, -1.0],
        }
    )
    score_pathways(pred, signed_net, method="ulm", min_n=5, use_decoupler=False)
    scores = pred.obsm["pathway_ulm_score"]
    pvals = pred.obsm["pathway_ulm_pval"]
    padjs = pred.obsm["pathway_ulm_padj"]

    assert scores.loc["ActiveTF", "TF_MYC"] > 5.0
    assert padjs.loc["ActiveTF", "TF_MYC"] < 1e-4
    assert scores.loc["SilentCell", "TF_MYC"] == pytest.approx(0.0)
    assert pvals.loc["SilentCell", "TF_MYC"] == pytest.approx(1.0)
    assert np.all(np.isfinite(scores.to_numpy()))
    assert np.all(np.isfinite(padjs.to_numpy()))

    score_pathways(pred, signed_net, method="wmean", min_n=5, use_decoupler=False)
    assert pred.obsm["pathway_wmean_score"].loc["ActiveTF", "TF_MYC"] > 1.5


def test_chemistry_desalt_and_backend_failure_modes():
    pano = "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1"
    salt = pano + ".CC(=O)O"
    assert canonicalize_smiles(salt, desalt=True) == canonicalize_smiles(pano)

    with pytest.raises(ValueError, match="batch_size"):
        HFTransformersBackend(batch_size=0)

    # Test out-of-order concurrent responses & malformed JSON on VLLMBackend
    class _LatencyHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            prompt = payload["prompt"]
            if "MALFORMED" in prompt:
                body = b"{not-json"
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if "SLOW" in prompt:
                time.sleep(0.08)
                txt = "+SLOW_GENE"
            else:
                txt = "+FAST_GENE"
            body = json.dumps({"choices": [{"text": txt, "finish_reason": "stop"}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _LatencyHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        vllm = VLLMBackend(f"http://127.0.0.1:{port}", max_concurrency=3, strict_validate=False)
        outs = vllm.generate_batch(["SLOW prompt", "FAST prompt", "SLOW prompt 2"])
        # Order MUST match input order despite SLOW sleeping 80ms
        assert [o.raw_text for o in outs] == ["+SLOW_GENE", "+FAST_GENE", "+SLOW_GENE"]

        with pytest.raises(json.JSONDecodeError):
            vllm.generate_batch(["MALFORMED"])
    finally:
        srv.shutdown()
        srv.server_close()

    # Unreachable server raises RuntimeError cleanly
    dead = VLLMBackend("http://127.0.0.1:9", timeout_s=0.5, strict_validate=False)
    with pytest.raises(RuntimeError, match="Cannot reach|Failed to connect"):
        dead.health_check()
