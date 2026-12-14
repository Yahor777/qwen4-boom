import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/phase9/causal_validation"


def test_reference_integrity_boundary_explanation():
    ref = json.loads((OUT / "REFERENCE_INTEGRITY.json").read_text())
    assert ref["stored_reference_format"]["boundary_clipped_rows"] == 7
    assert ref["stored_reference_format"]["nonboundary_clipped_rows"] == 0
    assert ref["nll_metrics_exact_control"]["valid_content_mean_delta_nll_excluding_local510"] < 1e-5
    rows = list(csv.DictReader((OUT / "BOUNDARY_NLL_AUDIT.csv").open()))
    boundary = [r for r in rows if r["local_pos"] == "510"]
    assert len(boundary) == 7
    assert all(r["target_token"] == "17317" for r in boundary)
    assert all(r["target_tail_clipped"] == "True" for r in boundary)


def test_direct_bf16_comparison_not_subtracted():
    summary = json.loads((OUT / "BF16_REPLACEMENT_SUMMARY.json").read_text())
    assert summary["arms"]["qmoe_vs_bf16_expert"]["mean_kl"] > 0.03
    assert summary["arms"]["direct_int4_vs_bf16_expert"]["mean_kl"] < 0.02
    assert abs(summary["arms"]["bf16_expert_vs_bf16_expert"]["mean_kl"]) == 0.0
    rows = list(csv.DictReader((OUT / "BF16_REPLACEMENT_COMPARISON.csv").open()))
    comparisons = {f"{r['candidate_id']}_vs_{r['reference_id']}" for r in rows}
    assert {"qmoe_vs_bf16_expert", "direct_int4_vs_bf16_expert"}.issubset(comparisons)


def test_ple_causal_value_dominance():
    summary = json.loads((OUT / "PLE_CAUSAL_SUMMARY.json").read_text())
    assert summary["controls"]["exact_exact_control_pass"] is True
    effects = summary["headline_effects"]
    assert effects["exact_key_quantized_value_mean_kl"] > 10 * effects["quantized_key_exact_value_mean_kl"]
    assert 0.9 < effects["value_only_fraction_of_joint"] < 1.1


def test_tail_prediction_schema_and_no_teacher_features():
    rows = list(csv.DictReader((OUT / "TAIL_PREDICTION.csv").open()))
    assert len(rows) == 70
    required = {"pr_auc", "precision", "recall", "false_negative_rate", "kl_capture_fraction", "budget_fraction"}
    assert required.issubset(rows[0])
    summary = json.loads((OUT / "TAIL_PREDICTION_SUMMARY.json").read_text())
    assert "independently reset 512-token document" in summary["split"]
    assert "quantized_embedding_rms" in summary["feature_names"]
    forbidden = {"teacher_residual", "teacher_logits", "future_kl"}
    assert forbidden.isdisjoint(summary["feature_names"])


def test_router_weight_l1_is_expert_id_aligned():
    rows = list(csv.DictReader((OUT / "CAUSAL_ROUTER_CHANGES.csv").open()))
    by_comparison = {r["comparison"]: r for r in rows}
    key = float(by_comparison["exact_exact_vs_quantized_exact"]["routing_weight_l1_mean"])
    value = float(by_comparison["exact_exact_vs_exact_quantized"]["routing_weight_l1_mean"])
    assert 0.07 < key < 0.09
    assert 0.28 < value < 0.33
    assert value > 3 * key


def test_compact_capture_manifest_and_arrays():
    manifest = json.loads((OUT / "compact_capture/CAPTURE_MANIFEST.json").read_text())
    assert manifest["artifacts"]["layer10_expert_compact_capture_npz"]["bytes"] < 20_000_000
    assert manifest["artifacts"]["ple_independent_compact_capture_npz"]["bytes"] < 20_000_000
    expert = np.load(OUT / "compact_capture/layer10_expert_compact_capture.npz", allow_pickle=True)
    assert expert["ordered_routing_sequence_ids_all_positions"].shape == (2560, 8)
    assert expert["ordered_routing_sequence_ids_recomputed_all_positions"].shape == (2560, 8)
    assert expert["positions"].ndim == 1
    assert expert["hidden_inputs_to_routed_experts_f16"].shape[1] == 2048
    ple = np.load(OUT / "compact_capture/ple_independent_compact_capture.npz", allow_pickle=True)
    assert ple["ple_row_ids"].shape == (3584, 16)
    assert ple["token_ids"].shape == (3584,)
