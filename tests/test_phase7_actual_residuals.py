import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/phase7/actual_residuals"


def read_csv(name):
    with (OUT / name).open() as f:
        return list(csv.DictReader(f))


def test_required_phase7_artifacts_exist():
    for name in [
        "LAYER_RATE_DISTORTION.csv",
        "TOKENWISE_LOGITS_QUALITY.csv",
        "ROUTER_CHANGES.npz",
        "INDEXER_CHANGES.csv",
        "RESIDUAL_MANIFEST.json",
        "PLE_VALIDATION.csv",
        "GPU_ENVIRONMENT.json",
        "DATA_AUDIT.json",
    ]:
        assert (OUT / name).exists(), name
    assert (ROOT / "research/phase7/actual_residuals/DECISION.md").exists()
    assert (ROOT / "research/phase7/actual_residuals/REPRODUCE.md").exists()
    assert (ROOT / "experiments/phase7/actual_residuals/llama_cpp_research.patch").exists()


def test_frozen_adapter_hash_and_uv_export_hash_recorded():
    adapter = ROOT / "results/phase6/ple_sensitive_coding/PHASE5_FROZEN_ADAPTERS_BF16.npz"
    h = hashlib.sha256(adapter.read_bytes()).hexdigest()
    assert h == "b09c38a5fd7d44cdd70e71d9175e22ee972ee932c7d51c39d8388888984211a0"
    summary = json.loads((OUT / "PLE_VALIDATION_SUMMARY.json").read_text())
    assert summary["adapter"]["sha256"] == h
    assert summary["adapter"]["uv_sha256"] == "9056291ebb5a4b5bef6f499ea11a3af076d6d829bc35fd184d0ac9e0e439ec7b"


def test_ple_gate_values_and_reference_row():
    rows = read_csv("PLE_VALIDATION.csv")
    methods = {r["method"] for r in rows}
    assert {"exact_bf16_ple_reference", "scalar1", "scalar1_lowrank16_row", "scalar2"} <= methods
    summary = json.loads((OUT / "PLE_VALIDATION_SUMMARY.json").read_text())
    for method in ["scalar1", "scalar1_lowrank16_row", "scalar2"]:
        assert not summary["gates"][method]["mean_domain_kl_le_0_03"]
        assert not summary["gates"][method]["max_domain_kl_le_0_05"]
    assert summary["gates"]["scalar1_lowrank16_row"]["mean_domain_kl"] > summary["gates"]["scalar1"]["mean_domain_kl"]
    assert summary["gates"]["scalar2"]["mean_domain_kl"] < summary["gates"]["scalar1"]["mean_domain_kl"]


def test_rate_distortion_schema_and_controls():
    rows = read_csv("LAYER_RATE_DISTORTION.csv")
    required = {"layer", "method", "physical_bytes", "bpw", "domain", "sample_count", "mean_kl", "p90_kl", "delta_nll", "top1", "evidence"}
    assert required <= set(rows[0])
    methods = {r["method"] for r in rows}
    assert {"zero_control", "actual_qmoe_residual", "random_norm_matched", "direct_symmetric_int1", "direct_symmetric_int2", "direct_symmetric_int4"} <= methods
    zero = next(r for r in rows if r["method"] == "zero_control" and r["domain"] == "ALL")
    assert float(zero["mean_kl"]) < 2e-6
    assert float(zero["top1"]) == 1.0
    assert float(zero["hidden_l20_mean_rel_l2"]) == 0.0
    qmoe = next(r for r in rows if r["method"] == "actual_qmoe_residual" and r["domain"] == "ALL")
    assert float(qmoe["bpw"]) == 0.9074294368426005
    assert 0.05 < float(qmoe["mean_kl"]) < 0.07
    direct4 = next(r for r in rows if r["method"] == "direct_symmetric_int4" and r["domain"] == "ALL")
    assert float(direct4["mean_kl"]) < float(qmoe["mean_kl"])


def test_tokenwise_schema_and_deduplication():
    rows = read_csv("TOKENWISE_LOGITS_QUALITY.csv")
    required = {"sequence_id", "token_position", "domain", "reference_id", "candidate_id", "local_residual_norm", "reference_norm", "kl", "delta_nll", "same_top1"}
    assert required <= set(rows[0])
    keys = [(r["candidate_id"], r["token_position"]) for r in rows]
    assert len(keys) == len(set(keys))
    counts = {}
    for r in rows:
        counts[r["candidate_id"]] = counts.get(r["candidate_id"], 0) + 1
    for method in ["scalar1", "scalar1_lowrank16_row", "scalar2", "zero_control", "actual_qmoe_residual", "random_norm_matched"]:
        assert counts[method] == 1275


def test_router_changes_shapes_and_indexer_rows():
    z = np.load(OUT / "ROUTER_CHANGES.npz")
    n = len(z["position_ids"])
    assert n == 2560
    assert z["baseline_top8"].shape == (n, 8)
    assert z["perturbed_top8"].shape == (n, 8)
    assert z["routing_weights"].shape[0] == n
    rows = read_csv("INDEXER_CHANGES.csv")
    assert {"layer", "position", "baseline_selected_count", "perturbed_selected_count", "baseline_perturbed_selected_overlap", "jaccard_overlap"} <= set(rows[0])
    assert all(float(r["jaccard_overlap"]) == 1.0 for r in rows[:100])
    summary = json.loads((OUT / "ROUTER_INDEXER_CHANGE_SUMMARY.json").read_text())
    assert 0.19 < summary["router"]["top1_changed_fraction"] < 0.20
    assert summary["indexer"]["mean_jaccard_overlap"] == 1.0


def test_manifest_declares_reference_and_scale():
    manifest = json.loads((OUT / "RESIDUAL_MANIFEST.json").read_text())
    assert manifest["shape"] == [2560, 2048]
    assert "uncompressed original BF16" in manifest["reference_identity"]
    assert "eps=1" in manifest["exact_scale"]
    assert manifest["router_reconstruction"]["top1_agreement"] == 1.0
    assert manifest["bf16_vs_iq3_weight_reference_discrepancy_bounded"]
    direct = json.loads((OUT / "DIRECT_RATE_RESIDUAL_MANIFEST.json").read_text())
    assert direct["methods"]["direct_symmetric_int4"]["mean_relative_l2"] < 0.25


def test_gpu_environment_budget_and_boundary():
    env = json.loads((OUT / "GPU_ENVIRONMENT.json").read_text())
    assert env["gpu"] == "Tesla T4"
    assert env["gpu_wall_budget"]["within_cap"] is True
    assert env["gpu_wall_budget"]["conservative_total_seconds"] < 900
    assert "not RX570" in env["hardware_boundary"]
    audit = json.loads((OUT / "DATA_AUDIT.json").read_text())
    assert audit["reference_identity"]["no_full_bf16_checkpoint_downloaded"] is True
    assert "not integrated codec" in audit["evidence_labels"]["downstream"]


def test_reproduction_and_reuse_guards():
    reproduce = (ROOT / "research/phase7/actual_residuals/REPRODUCE.md").read_text()
    assert "QWEN_ACT_MAX_PER_TENSOR=4000" in reproduce
    replay = (ROOT / "experiments/phase7/actual_residuals/run_residual_replay.py").read_text()
    assert "replay_meta_matches" in replay
    assert "residual_file.exists()" in replay
    assert "| set(direct_methods)" in replay
    ple = (ROOT / "experiments/phase7/actual_residuals/run_ple_validation.py").read_text()
    assert "existing + tokenwise" in ple
    patch = (ROOT / "experiments/phase7/actual_residuals/llama_cpp_research.patch").read_text()
    assert "std::ios::trunc" in patch
