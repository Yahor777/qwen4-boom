import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/phase3/expert_validation"


def test_gpu_results_cover_required_configs_and_domains():
    rows = list(csv.DictReader((OUT / "GPU_RESULTS.csv").open()))
    assert len(rows) == 35
    assert {r["config"] for r in rows} == {"baseline", "e160_pr8", "e128_pr8", "e128_freq", "e128_publicfreq"}
    assert {r["domain"] for r in rows} == {"english", "javascript", "json_tool", "math", "polish", "python", "russian"}
    assert all(float(r["serialized_core_bytes"]) > 0 for r in rows)
    assert all(float(r["nll"]) > 0 for r in rows)


def test_physical_sizes_and_decision_are_explicit():
    decision = (ROOT / "research/phase3/expert_validation/FINAL_DECISION.md").read_text()
    experiments = (ROOT / "research/phase3/expert_validation/GPU_EXPERIMENTS.md").read_text()
    assert "NO-GO" in decision
    assert "9.213952" in experiments
    assert "10.794943" in experiments
    assert "11.774009" in experiments


def test_leakage_and_router_diagnostics_exist():
    leakage = json.loads((OUT / "leakage_check.json").read_text())
    assert leakage["results"]["python"]["exact_chunks_found_in_calibration"] > 0
    local = json.loads((OUT / "local_expert_error.json").read_text())
    assert "router_top1_agreement" in local["layers"]["10"]["e128"]
    assert "router_mean_top8_set_intersection" in local["layers"]["39"]["e160"]
