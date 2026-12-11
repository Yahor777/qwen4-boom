import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research/phase14/integration"


def load(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def test_ready_profile_contract():
    profile = json.loads((ROOT / "runtime/rc1/ready_profile.json").read_text(encoding="utf-8"))
    assert profile["profile_id"] == "boom_ready_ud_iq1s_cpu_alpha"
    assert profile["draft_enabled_default"] is False
    assert profile["server_defaults"]["host"] == "127.0.0.1"
    assert profile["storage_bytes"]["complete_diagnostic_total"] == 22415513376
    assert len(profile["target_sha256"]) == 64


def test_parallel10_measured_pass():
    rows = list(csv.DictReader((OUT / "PARALLEL_BENCH.csv").open(encoding="utf-8")))
    by_n = {int(r["concurrency"]): r for r in rows}
    assert set(by_n) == {1, 2, 4, 8, 10}
    row = by_n[10]
    assert int(row["requests_completed"]) == 10
    assert int(row["requests_errored"]) == 0
    assert int(row["context_per_slot"]) == 2048
    assert int(row["total_context"]) == 20480
    assert int(row["total_completion_tokens_accepted_output"]) == 160
    assert abs(float(row["aggregate_accepted_output_tokens_per_second_end_to_end"]) - 8.871206880652549) < 1e-12
    assert int(float(row["peak_process_rss_bytes_observed"])) == 13543477248
    isolation = load("PARALLEL_ISOLATION.json")
    assert isolation["status"] == "PASS"
    assert isolation["parallel10_pass"] is True
    assert all(not level["foreign_sentinel_leaks"] for level in isolation["levels"])


def test_real_api_and_vision_smoke_artifacts():
    actual = load("ACTUAL_GENERATION.json")
    assert actual["status"] == "PASS_REAL_API_SMOKE"
    assert actual["speculative_enabled"] is False
    assert actual["peak_process_rss_bytes_observed"] == 12879966208
    kinds = {r["kind"]: r for r in actual["results"]}
    assert {"text", "code", "ru", "pl"}.issubset(kinds)
    assert all(r["status"] == "PASS_REAL_COMPLETION" and r["text"] for r in kinds.values())
    vision = load("VISION_SMOKE.json")
    assert vision["status"] == "PASS_REAL_VISION_REQUEST"
    assert "red and blue" in vision["content"]
    assert "TEST" in vision["content"]


def test_spec_exactness_and_lamq_not_overclaimed():
    spec = load("SPEC_EXACTNESS.json")
    assert spec["status"].startswith("FAIL_FOR_DFLASH2")
    assert spec["ready_profile_default_speculative_enabled"] is False
    lamq = load("LAMQ_FEASIBILITY.json")
    assert lamq["status"] == "STUDIED_NOT_SELECTED_FOR_WINDOWS_RX570_READY"
    assert lamq["source"]["pinned_commit"] == "42cd33945fe88e9908b16f2dfe5f41d025f16cb0"
    assert lamq["hf_pins"]["qwen4_11_8gb"]["listed_total_bytes"] == 19773078899
    assert any("no RX570 Vulkan backend" in x for x in lamq["portability_findings"])


def test_manifest_budget_and_handoff_boundaries():
    ready = load("READY_MANIFEST.json")
    assert ready["complete_external_weight_bytes"] == 22415513376
    assert ready["measured_vm"]["parallel10_pass"] is True
    assert "CPU" in ready["measured_vm"]["device"]
    compact = load("COMPACT_MANIFEST.json")
    assert compact["status"].startswith("MISSING_COMPLETE_SEMANTIC_ARTIFACT")
    assert compact["pinned_inputs"]["pr52_ple"]["semantic_full_encoded_artifact"] == "ABSENT"
    budget = load("GLOBAL_BUDGET.json")
    assert budget["ready_external_diagnostic"]["size_pass_10gb"] is False
    assert budget["compact_projected_not_released"]["quality_speed_approval"] is False
    contract = load("PHASE14_CONTRACT.json")
    assert contract["acceptance_status"]["SPEC_EXACT_PASS"] == "FAIL_FOR_DFLASH2_IN_PHASE13"
    assert contract["state"]["speculative_default"] is False
