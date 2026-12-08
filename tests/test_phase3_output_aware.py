import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "phase3" / "gpu"


def test_phase3_gpu_results_csv_structure():
    rows = list(csv.DictReader((OUT / "GPU_RESULTS.csv").open()))
    assert len(rows) == 2292
    assert {r["method"] for r in rows} == {"rtn", "qmoe_unweighted", "g2_weighted"}
    assert {r["bits"] for r in rows} == {"ternary", "2bit"}
    assert {r["group_size"] for r in rows} == {"64", "128"}
    for row in rows:
        assert int(row["cal_active"]) >= 128
        assert int(row["val_active"]) >= 64
        assert float(row["physical_bytes"]) > 0
        assert float(row["bits_per_parameter"]) > 0


def test_phase3_raw_summary_and_gate_failure():
    data = json.loads((OUT / "output_aware_raw.json").read_text())
    assert [layer["layer"] for layer in data["layers"]] == [10, 39]
    assert [layer["eligible_count"] for layer in data["layers"]] == [85, 106]
    for layer in data["layers"]:
        assert len(layer["expert_counts"]) == 256
        assert layer["router_top1_overlap"] > 0.99
    best = min(data["configs"], key=lambda row: row["mean_mixture_across_layers"])
    assert best["config"] == "g2_weighted_2bit_g64"
    assert best["mean_mixture_across_layers"] > 0.05
    assert best["max_mixture_p99"] > 0.10


def test_phase3_reports_and_damping_exist():
    research = ROOT / "research" / "phase3" / "gpu"
    assert (research / "OUTPUT_AWARE_METHOD.md").exists()
    assert (research / "QUALITY_COMPARISON.md").exists()
    assert (research / "DECISION.md").exists()
    assert (ROOT / "experiments" / "phase3" / "run_gpu_output_aware.sh").exists()
    gates = list(csv.DictReader((OUT / "EXPERT_SAMPLE_GATES.csv").open()))
    assert len(gates) == 512
    assert sum(row["status"] == "eligible" for row in gates) == 191
    damping = list(csv.DictReader((OUT / "damping_sensitivity.csv").open()))
    assert len(damping) == 24
    assert {row["damping"] for row in damping} == {"0.1", "0.01"}
