import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
spec = importlib.util.spec_from_file_location("validate_worker_handoff", ROOT / "runtime/boom_final/tools/validate_worker_handoff.py")
mod = importlib.util.module_from_spec(spec)
sys.modules["validate_worker_handoff"] = mod
spec.loader.exec_module(mod)


def load_interface():
    return json.loads((ROOT / "research/boom_final/WORKER_HANDOFF_INTERFACE.json").read_text())


def minimal_common(worker_role):
    return {
        "schema": "qwen4boom.worker-handoff.v1",
        "created_utc": "2026-12-12T00:00:00Z",
        "worker_role": worker_role,
        "session_id": "devin-test",
        "branch_or_worktree": "test",
        "base_model": {"path": "x"},
        "teacher": "teacher",
        "hypothesis": "test",
        "status": "INCONCLUSIVE",
        "decision": "NEEDS_RUNTIME",
        "artifacts": {},
        "hashes": {},
        "train_val_test": {},
        "metrics": {"measured": {}, "analytical": {}},
        "byte_ledger": {},
        "execution_cost": {},
        "commands": [],
        "limitations": ["test"],
    }


def test_array_wildcard_required_field_accepts_real_array():
    h = minimal_common("devin3_windows_runtime_guard")
    h.update({
        "runtime_binaries": [{"path": "/tmp/llama-cli", "sha256": "0" * 64}],
        "build_flags": "test",
        "guard_enforcement_mechanism": "test",
        "guard_proven_before_full_model": False,
        "ram_attribution_method_including_file_backed_resident_cache": "test",
        "vram_budget_method": "test",
        "ssd_physical_counter_method": "test",
        "cpu_affinity_physical_core_method": "test",
        "stop_thresholds": {},
        "telemetry_schema": "test",
        "failure_injection_results": {},
        "unsupported_or_unenforceable_limits": ["x"],
    })
    res = mod.validate(h, load_interface(), ROOT)
    assert res["valid"], res


def test_array_wildcard_required_field_rejects_missing_nested_key():
    h = minimal_common("devin3_windows_runtime_guard")
    h.update({
        "runtime_binaries": [{"path": "/tmp/llama-cli"}],
        "build_flags": "test",
        "guard_enforcement_mechanism": "test",
        "guard_proven_before_full_model": False,
        "ram_attribution_method_including_file_backed_resident_cache": "test",
        "vram_budget_method": "test",
        "ssd_physical_counter_method": "test",
        "cpu_affinity_physical_core_method": "test",
        "stop_thresholds": {},
        "telemetry_schema": "test",
        "failure_injection_results": {},
        "unsupported_or_unenforceable_limits": ["x"],
    })
    res = mod.validate(h, load_interface(), ROOT)
    assert not res["valid"]
    assert any(e["path"] == "runtime_binaries[].sha256" for e in res["errors"])


def quality_pilot():
    h = minimal_common("devin2_quality_compression")
    h["decision"] = "NEEDS_DOWNSTREAM"
    h.update({
        "source_gguf": {"path": "teacher.gguf", "sha256": "1" * 64},
        "controls": {"uniform": {"test_rel": 1.0}, "random_or_reverse": {"test_rel": 2.0}},
        "failed_variants": [],
        "router_probability_normalization": "top8_normalized",
        "mrca_cache_content_hash": "2" * 64,
        "up_down_overlap_check": "no overlap",
        "expert_recipe": {"path": "recipe.json", "schema": "qwen4-boom.expert-recipe.v1", "validation": "valid"},
        "actual_packed_byte_costs_by_layer_expert_projection": "see recipe",
    })
    return h


def test_quality_pilot_does_not_require_converted_output():
    res = mod.validate(quality_pilot(), load_interface(), ROOT)
    assert res["valid"], res


def test_quality_candidate_still_requires_converted_output():
    h = quality_pilot()
    h["decision"] = "INTEGRATE_CANDIDATE"
    res = mod.validate(h, load_interface(), ROOT)
    assert not res["valid"]
    assert any(e["path"] == "output_gguf.sha256" for e in res["errors"])
