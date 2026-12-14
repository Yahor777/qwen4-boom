from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "runtime" / "boom_final" / "tools" / "analyze_private_commit_residency.py"
LIVE = ROOT / "results" / "boom_final" / "file_backed_attribution_1797095900" / "windows_live_llama_fileattrib.json"
GUARD = ROOT / "results" / "boom_final" / "file_backed_attribution_1797095900" / "windows_live_llama_guard.json"
ARTIFACT = ROOT / "results" / "boom_final" / "private_commit_residency_1797097600" / "private_commit_residency_analysis.json"

spec = importlib.util.spec_from_file_location("analyze_private_commit_residency", TOOL)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
assert spec.loader is not None
spec.loader.exec_module(mod)


def test_real_live_scan_commit_residency_analysis_exact():
    live = json.loads(LIVE.read_text())
    guard = json.loads(GUARD.read_text())
    out = mod.analyze(live, guard)
    after = out["scan_points"][1]
    assert out["status"] == "PASS_COMMIT_RESIDENCY_SEPARATION_DIAGNOSTIC_NOT_FINAL_GATE"
    assert after["rss_bytes"] == 727289856
    assert after["resident_private_bytes"] == 628641792
    assert after["resident_file_backed_mapped_or_image_bytes"] == 98570240
    assert after["attributed_resident_sum_bytes"] == 727212032
    assert after["rss_minus_attributed_sum_pages"] == 19
    assert after["private_nonresident_commit_bytes"] == 3589853184
    assert after["target_model_file_resident_bytes"] == 64720896
    assert after["non_target_file_backed_resident_bytes"] == 33849344
    assert out["strict_gate_consequence"]["within_2gib_resident_candidate_only"] is True
    assert out["bounded_intervals_not_ownership"]["vram_or_driver_backed_private_candidate_max_bytes"] == 3589853184
    assert out["bounded_intervals_not_ownership"]["unmapped_model_page_cache_candidate_max_bytes"] == 9221779456


def test_generated_artifact_matches_tool_and_not_final_gate():
    artifact = json.loads(ARTIFACT.read_text())
    live = json.loads(LIVE.read_text())
    guard = json.loads(GUARD.read_text())
    assert artifact == mod.analyze(live, guard)
    assert "not resident RAM" in artifact["strict_interpretation"]["private_commit"]
    assert "not countable as VRAM" in artifact["strict_interpretation"]["private_nonresident_commit"]
    assert "not semantically identical" in artifact["strict_interpretation"]["job_object"]
    assert "tiny 4-token diagnostic" in artifact["strict_gate_consequence"]["not_final_acceptance_reason"]


def test_inconsistent_scan_fails_closed():
    live = json.loads(LIVE.read_text())
    guard = json.loads(GUARD.read_text())
    bad = copy.deepcopy(live)
    bad["scan_after_request"]["rss_bytes"] += 128 * 4096
    out = mod.analyze(bad, guard)
    assert out["status"] == "INCONCLUSIVE_SCAN_CONSISTENCY"
