import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/phase12/quality"
RESEARCH = ROOT / "research/phase12/quality"


def rows(name):
    with (OUT / name).open() as f:
        return list(csv.DictReader(f))


def test_exact_control_and_joint_failure():
    q = rows("QUALITY_MATRIX.csv")
    exact = next(r for r in q if r["arm"] == "exact_control" and r["domain"] == "MEAN_OF_DOMAINS")
    joint = next(r for r in q if r["arm"] == "student_perplexity" and r["domain"] == "MEAN_OF_DOMAINS")
    assert abs(float(exact["mean_kl"])) < 1e-5
    assert float(exact["top1"]) == 1.0
    assert float(joint["mean_kl"]) > 0.03
    worst = max(float(r["mean_kl"]) for r in q if r["arm"] == "student_perplexity" and r["domain"] not in {"ALL_POOLED", "MEAN_OF_DOMAINS"})
    assert worst > 0.05


def test_recovery_worsens_validation():
    r = rows("PROGRESSIVE_RECOVERY.csv")
    endpoints = [x for x in r if x["metric"] == "endpoint_relative_l2_to_reference_output" and x["split"] == "validation"]
    assert len(endpoints) == 2
    for x in endpoints:
        assert float(x["corrected_relative_l2_mean"]) > float(x["baseline_relative_l2_mean"])
        assert float(x["relative_error_reduction"]) < 0.0


def test_hidden_damage_not_compensated_by_layer11():
    r = [x for x in rows("CONSECUTIVE_HIDDEN_PROPAGATION.csv") if x["domain"] == "MEAN_OF_DOMAINS"]
    vals = {int(x["layer"]): float(x["hidden_relative_l2_mean"]) for x in r}
    assert vals[9] > 0.2
    assert vals[11] >= vals[9]


def test_no_release_candidate_or_size_speed_overclaim():
    text = (RESEARCH / "RELEASE_DECISION.md").read_text()
    assert "RELEASE_NO_GO" in text
    assert "RELEASE_GO | FORBIDDEN" in text
    pareto = rows("QUALITY_SIZE_SPEED_PARETO.csv")
    assert pareto
    for row in pareto:
        if row["artifact_status"].startswith("byte ledger") or "projection" in row["artifact_status"]:
            assert row["release_relevance"] != "release candidate"
    selected = json.loads((OUT / "SELECTED_CANDIDATE_HASHES.json").read_text())
    assert selected["selected_candidate"] is None


def test_capture_manifest_and_accounting_constraints():
    manifest = json.loads((OUT / "CONSECUTIVE_LAYER_CAPTURES.json").read_text())
    assert manifest["layers"] == [9, 10, 11]
    assert manifest["positions"] == 3584
    assert manifest["split"]["calibration_chunks"] == [0, 1, 2, 3]
    assert manifest["split"]["validation_chunks"] == [4, 5, 6]
    accounting = json.loads((RESEARCH / "GPU_ACCOUNTING.json").read_text())
    actual = accounting["actual_execution_accounting"]
    assert actual["total_gpu_wall_s"] <= accounting["phase12_conservative_cap_s"]
    assert actual["failed_gpu_launches"] == 0


def test_sequential_residual_stride_and_capture_correctness():
    src = (ROOT / "experiments/phase12/quality/run_consecutive_capture.py").read_text()
    assert '"QWEN_PERTURB_NSEQ": "1"' in src
    assert '"QWEN_PERTURB_NSEQ": "4"' not in src
    correctness = json.loads((OUT / "CAPTURE_CORRECTNESS.json").read_text())
    assert correctness["reference_generation_vs_exact_kld_hidden_layers_9_10_11"] == "bitexact"
    assert "every chunk 0..6" in correctness["corrected_residual_intervention"]
