import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research/phase14/integration"


def load(name):
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def test_user_entrypoint_scripts_exist():
    for name in ["download.ps1", "build.ps1", "start.ps1", "smoke.ps1", "bench.ps1", "bench_parallel.ps1"]:
        assert (ROOT / name).exists(), name


def test_ready_profile_contract():
    profile = json.loads((ROOT / "runtime/rc1/ready_profile.json").read_text(encoding="utf-8"))
    assert profile["profile_id"] == "boom_ready_ud_iq1s_cpu_alpha"
    assert profile["draft_enabled_default"] is False
    assert profile["server_defaults"]["host"] == "127.0.0.1"
    assert profile["storage_bytes"]["complete_diagnostic_total"] == 22415513376
    assert len(profile["target_sha256"]) == 64


def test_parallel10_measured_pass():
    rows = list(csv.DictReader((OUT / "PARALLEL_BENCH.csv").open(encoding="utf-8")))
    assert len(rows) == 15
    assert {int(r["concurrency"]) for r in rows} == {1, 2, 4, 8, 10}
    assert {int(r["repeat"]) for r in rows} == {0, 1, 2}
    p10 = [r for r in rows if int(r["concurrency"]) == 10]
    assert len(p10) == 3
    assert all(int(r["requests_completed"]) == 10 for r in p10)
    assert all(int(r["requests_errored"]) == 0 for r in p10)
    assert all(int(r["context_per_slot"]) == 2048 for r in p10)
    assert all(int(r["total_context"]) == 20480 for r in p10)
    assert all(int(r["total_completion_tokens_accepted_output"]) == 160 for r in p10)
    throughputs = sorted(float(r["aggregate_accepted_output_tokens_per_second_end_to_end"]) for r in p10)
    assert throughputs[1] > 9.0
    assert max(int(float(r["peak_process_rss_bytes_observed"])) for r in p10) == 17573654528
    isolation = load("PARALLEL_ISOLATION.json")
    assert isolation["status"] == "PASS"
    assert isolation["parallel10_pass"] is True
    assert all(not level["foreign_sentinel_leaks"] for level in isolation["levels"])
    assert all(not level["missing_own_sentinel"] for level in isolation["levels"])


def test_real_api_and_vision_smoke_artifacts():
    actual = load("ACTUAL_GENERATION.json")
    assert actual["status"] == "PASS_REAL_API_SMOKE"
    assert actual["speculative_enabled"] is False
    assert 12_000_000_000 < actual["peak_process_rss_bytes_observed"] < 14_000_000_000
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
