import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/phase10/causal_rate_distortion"
RESEARCH = ROOT / "research/phase10/causal_rate_distortion"


def rows(name):
    with (OUT / name).open() as f:
        return list(csv.DictReader(f))


def test_required_deliverables_exist():
    for name in ["PLAN.md", "GPU_BUDGET.json", "DECISION.md", "REPRODUCE.md", "AGENT1_HANDOFF.md", "AGENT2_HANDOFF.md", "AGENT3_HANDOFF.md", "DFLASH_BLOCKED.md"]:
        assert (RESEARCH / name).exists(), name
    for name in ["VALUE_RECOVERY_CURVE.csv", "VALUE_DIRECTION_EFFECTS.csv", "DFLASH_ACCEPTANCE.csv", "CANDIDATE_COMPARISON.csv"]:
        assert (OUT / name).exists(), name


def test_value_recovery_curve_and_gate_bound():
    data = rows("VALUE_RECOVERY_CURVE.csv")
    alphas = {float(r["alpha"]) for r in data}
    assert {0.0, 0.25, 0.5, 0.75, 0.875, 0.9375, 1.0} <= alphas
    all_rows = {float(r["alpha"]): r for r in data if r["domain"] == "ALL"}
    assert int(all_rows[0.9375]["excluded_boundary510_count"]) == 7
    assert float(all_rows[0.9375]["mean_domain_kl"]) <= 0.03
    assert float(all_rows[0.9375]["worst_domain_mean_kl"]) <= 0.05
    assert float(all_rows[0.875]["mean_domain_kl"]) <= 0.03
    assert float(all_rows[0.875]["worst_domain_mean_kl"]) > 0.05
    assert float(all_rows[0.0]["mean_kl"]) > float(all_rows[0.9375]["mean_kl"])
    assert "POST_REGISTERED_REFINEMENT" in all_rows[0.9375]["evidence"]


def test_quadratic_model_is_comparison_not_assumption():
    summary = json.loads((OUT / "VALUE_RECOVERY_SUMMARY.json").read_text())
    assert summary["minimum_measured_alpha_passing_gates"] == 0.9375
    assert summary["analytical_quadratic_alpha_for_all_mean_gate"] < 0.9375
    interior = summary["quadratic_endpoint_model"]["0.5"]
    assert interior["actual_over_model"] != 1.0
    assert abs(interior["actual_minus_model"]) < 0.01


def test_router_curve_uses_expert_aligned_l1():
    data = rows("VALUE_RECOVERY_ROUTER.csv")
    by_alpha = {float(r["alpha"]): r for r in data}
    assert set(by_alpha) == {0.0, 0.25, 0.5, 0.75, 1.0}
    assert float(by_alpha[0.0]["routing_weight_l1_mean"]) > float(by_alpha[1.0]["routing_weight_l1_mean"])
    assert float(by_alpha[0.0]["top1_changed_fraction"]) > float(by_alpha[1.0]["top1_changed_fraction"])
    assert all(int(r["positions"]) == 3584 for r in data)


def test_direction_effects_cover_norm_and_raw_controls():
    data = rows("VALUE_DIRECTION_EFFECTS.csv")
    arms = {r["arm"] for r in data}
    assert {"actual_full_residual", "random_norm_matched", "dominant32_norm_matched", "remaining96_norm_matched", "dominant32_raw_projection", "remaining96_raw_projection"} <= arms
    all_rows = {r["arm"]: r for r in data if r["domain"] == "ALL"}
    assert float(all_rows["random_norm_matched"]["mean_kl"]) > float(all_rows["dominant32_norm_matched"]["mean_kl"])
    assert float(all_rows["dominant32_norm_matched"]["mean_kl"]) > float(all_rows["remaining96_norm_matched"]["mean_kl"])
    assert float(all_rows["actual_full_residual"]["mean_kl"]) < 0.03
    assert "none; raw projection" in all_rows["dominant32_raw_projection"]["norm_matching"]


def test_direction_capture_reuse_requires_exact_fingerprint():
    source = (ROOT / "experiments/phase10/causal_rate_distortion/run_value_directions.py").read_text()
    assert "capture_fingerprint" in source
    assert "candidate.get(\"capture_fingerprint\") == expected_fingerprint" in source
    assert "--skip-gpu requires a fingerprint-valid existing capture" in source
    summary = json.loads((OUT / "VALUE_DIRECTION_SUMMARY.json").read_text())
    assert "exact fingerprint" in summary["capture_reuse_policy"]

    assert "tokens.next.csv" in source
    assert "os.replace(staged_tokens, tokens)" in source
    assert "preserving previous capture" in source


def test_router_load_only_never_launches_gpu_capture():
    source = (ROOT / "experiments/phase10/causal_rate_distortion/capture_value_recovery_router.py").read_text()
    assert "if load_only:" in source
    assert "--load-only requires existing router capture" in source
    load_branch = source.split("if load_only:", 1)[1].split("else:", 1)[0]
    assert "run_capture" not in load_branch


def test_blocked_or_rejected_workloads_do_not_fabricate_acceptance():
    acc = rows("DFLASH_ACCEPTANCE.csv")
    assert acc[0]["status"] == "BLOCKED"
    assert "no GPU acceptance run" in acc[0]["reason"]
    candidates = rows("CANDIDATE_COMPARISON.csv")
    assert all(r["gpu_decision"] in {"REJECTED_NO_GPU", "BLOCKED_NO_CANDIDATE", "NOT_REPEATED"} for r in candidates)


def test_gpu_budget_accounting_within_cap():
    budget = json.loads((RESEARCH / "GPU_BUDGET.json").read_text())
    actual = budget["actual_execution_accounting"]
    assert actual["total_gpu_wall_s"] < budget["cap_s"]
    assert actual["dflash_wall_s"] == 0.0
    assert actual["candidate_gpu_wall_s"] == 0.0
    assert actual["failed_gpu_launches"] == 0
    assert actual["peak_vram_mib_observed"] < 4096
