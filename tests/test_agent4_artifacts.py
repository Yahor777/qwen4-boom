import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "parallel" / "agent4"


def test_agent4_inventory_accounting():
    inv = json.loads((OUT / "checkpoint_inventory.json").read_text())
    assert inv["tensor_count"] == 911
    assert inv["metadata"]["qwen4exp.expert_count"] == 256
    assert inv["metadata"]["qwen4exp.expert_used_count"] == 8
    assert inv["by_category"]["routed_experts"]["bytes"] == 12561940480


def test_agent4_baseline_measurements_are_real_runtime_outputs():
    cold = json.loads((OUT / "baseline_short_cold.json").read_text())
    warm = json.loads((OUT / "baseline_short_warm.json").read_text())
    assert cold["returncode"] == warm["returncode"] == 0
    assert cold["process_read_bytes_delta"] > 15_000_000_000
    assert warm["gpu_memory_max_bytes"] > 2_000_000_000
    assert cold["wall_time_s"] > warm["wall_time_s"]


def test_agent4_routing_analysis_structure():
    routing = json.loads((OUT / "routing_analysis.json").read_text())
    assert routing["tokens_no_special"] == 7779
    assert sorted(routing["layers"]) == ["0", "10", "39"]
    for layer in routing["layers"].values():
        assert layer["rows"] == 7680
        assert len(layer["domains"]) == 10
        for domain in layer["domains"].values():
            assert 0.0 <= domain["normalized_entropy"] <= 1.0
            assert 0.0 < domain["top32_coverage"] <= 1.0


def test_agent4_cross_expert_screen_structure():
    screen = json.loads((OUT / "cross_expert_redundancy.json").read_text())
    assert len(screen["results"]) == 3
    for layer in screen["results"]:
        assert len(layer["shared_basis"]) == 5
        assert len(layer["independent_lowrank"]) == 2
        assert len(layer["independent_quantization"]) == 2
        for row in layer["shared_basis"] + layer["independent_lowrank"] + layer["independent_quantization"]:
            assert row["storage_ratio_vs_current"] > 0
            assert row["joint_rel_err_heldout"] >= 0
