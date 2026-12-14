import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "research/phase11/working_model_rc1"
OUT = ROOT / "results/phase11/working_model_rc1"


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def test_required_phase11_deliverables_exist():
    for name in ["EVAL_PROTOCOL.md", "GPU_ACCOUNTING.json", "RELEASE_DECISION.md", "LOCAL_TEST.md", "REPRODUCE.md", "AGENT1_HANDOFF.md", "AGENT2_HANDOFF.md", "AGENT3_HANDOFF.md", "PROGRESSIVE_RECOVERY.md", "SPEED_SPECULATION.md"]:
        assert (RESEARCH / name).exists(), name
    for name in ["QUALITY_MATRIX.csv", "CAUSAL_INTERACTIONS.csv", "CAUSAL_INTERACTION_SUMMARY.json", "CANDIDATE_HASHES.json", "GENERATION_LOGS.md", "ABILITY_MATRIX.csv", "BASELINE_PROVENANCE.json", "DATA_AUDIT.json"]:
        assert (OUT / name).exists(), name
    assert len(list((OUT / "generation_logs").glob("*.stdout.txt"))) >= 4


def test_causal_interaction_measured_matrix_and_gate_failure():
    data = rows(OUT / "QUALITY_MATRIX.csv")
    all_rows = {r["component_set"]: r for r in data if r["domain"] == "ALL"}
    assert {"exact_reference", "compressed_ple_only", "compressed_moe_only", "compressed_ple_moe_joint"} <= set(all_rows)
    assert float(all_rows["exact_reference"]["mean_kl"]) < 1e-4
    assert float(all_rows["compressed_ple_only"]["mean_kl"]) > 0.08
    assert float(all_rows["compressed_moe_only"]["mean_kl"]) > 0.06
    assert float(all_rows["compressed_ple_moe_joint"]["mean_kl"]) > float(all_rows["compressed_ple_only"]["mean_kl"])
    assert float(all_rows["compressed_ple_moe_joint"]["mean_kl"]) > float(all_rows["compressed_moe_only"]["mean_kl"])
    assert float(all_rows["compressed_ple_moe_joint"]["mean_kl"]) > 0.03
    summary = json.loads((OUT / "CAUSAL_INTERACTION_SUMMARY.json").read_text())
    assert summary["quality_gate_results"]["compressed_ple_moe_joint"]["passes_causal_surrogate_gates"] is False
    assert summary["quality_gate_results"]["compressed_ple_moe_joint"]["mean_domain_kl"] > summary["quality_gate_results"]["compressed_ple_moe_joint"]["pooled_all_mean_kl"]


def test_interaction_is_subadditive_but_not_recovery():
    data = rows(OUT / "CAUSAL_INTERACTIONS.csv")
    all_row = next(r for r in data if r["domain"] == "MEAN_OF_DOMAINS")
    assert float(all_row["interaction_excess_mean_kl"]) < 0.0
    assert 0.75 < float(all_row["joint_over_additive_ratio"]) < 0.85
    assert float(all_row["joint_mean_kl"]) > 0.1
    text = (RESEARCH / "RELEASE_DECISION.md").read_text()
    assert "не recovery" in text or "not a usable recovery" in (RESEARCH / "PROGRESSIVE_RECOVERY.md").read_text()


def test_uncertainty_and_evidence_boundaries_present():
    summary = json.loads((OUT / "CAUSAL_INTERACTION_SUMMARY.json").read_text())
    uncertainty = summary["paired_uncertainty"]
    assert uncertainty["joint_minus_moe"]["observed_mean_kl_difference"] > 0
    assert uncertainty["joint_minus_ple"]["observed_mean_kl_difference"] > 0
    assert uncertainty["joint_minus_moe"]["blocks"] == 5
    assert "not integrated codec validation" in summary["classification"]
    assert "domains share 512-token" in summary["corpus_limitation"]


def test_gpu_accounting_and_no_rx570_overclaim():
    budget = json.loads((RESEARCH / "GPU_ACCOUNTING.json").read_text())
    actual = budget["actual_execution_accounting"]
    assert 45.0 < actual["total_gpu_wall_s"] < 60.0
    assert actual["total_gpu_wall_s"] < budget["phase11_conservative_cap_s"]
    assert actual["failed_gpu_launches"] == 0
    decision = (RESEARCH / "RELEASE_DECISION.md").read_text()
    assert "T4 не является RX570 evidence" in decision
    assert "RELEASE_NO_GO" in decision


def test_candidates_are_blocked_or_rejected_not_rc1():
    candidates = json.loads((OUT / "CANDIDATE_HASHES.json").read_text())
    assert "BLOCKED" in candidates["agent1_dflash2"]["status"]
    assert "BLOCKED" in candidates["agent2_compact_moe"]["status"]
    assert "REJECTED_NO_GPU" in candidates["agent3_compact_ple"]["status"]
    ability = rows(OUT / "ABILITY_MATRIX.csv")
    assert all(r["status"] == "BLOCKED_NO_INTEGRATED_CANDIDATE" for r in ability)


def test_harness_has_fingerprint_staging_and_watchdog():
    source = (ROOT / "experiments/phase11/working_model_rc1/run_causal_interactions.py").read_text()
    assert "config_fingerprint" in source
    assert "tokens.next.csv" in source
    assert "os.replace(staged_tokens, final_tokens)" in source
    assert "timeout=min(120.0, remaining)" in source
    assert "total = base_spent + new_wall" in source
    assert "save_accounting()" in source
    assert "class GPUExecutionError" in source
    assert "new_wall += exc.wall_s" in source
    assert "post-run processing failed after GPU execution" in source
    assert "--skip-gpu requires fingerprint-valid existing capture" in source
    assert "_HASH_CACHE_PATH" in source
    assert "st.st_mtime_ns" in source
    assert "_write_hash_cache" in source
    assert "validate_baseline_provenance" in source
    assert "baseline provenance mismatch" in source
