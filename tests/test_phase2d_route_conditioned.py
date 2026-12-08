import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "parallel" / "phase2d"


def test_phase2d_raw_measurements_structure():
    for group_size in (128, 64):
        data = json.loads((OUT / f"routed_gptq_results_g{group_size}.json").read_text())
        assert data["seed"] == 20261208
        assert data["group_size"] == group_size
        assert [layer["layer"] for layer in data["layers"]] == [10, 39]
        for layer in data["layers"]:
            assert layer["router_top1_overlap_sanity"] > 0.99
            assert len(layer["selected"]) == 3
            for expert in layer["experts"].values():
                assert expert["cal_active"] >= 128
                assert expert["val_active"] >= 64
                assert set(expert["output"]) == {"rtn", "gptq_uncond", "gptq_cond", "gptq2_cond"}
                for metrics in expert["output"].values():
                    assert metrics["physical_zlib_block_bytes"] > 0
                    assert metrics["physical_bits_per_original_parameter"] > 0


def test_phase2d_decision_consistent_with_gates():
    decision = json.loads((OUT / "decision.json").read_text())
    assert decision["agent"] == "phase2d-route-conditioned-qmoe"
    assert decision["verdict"] == "NO-GO"
    assert decision["gate"] == "STOP"
    for group_size in ("128", "64"):
        cond = decision["summary"][group_size]["gptq_cond"]
        assert cond["mean_mixture_error_across_layers"] > 0.05 or cond["max_mixture_p99_error"] > 0.10
        assert min(cond["zlib_block_bits_per_parameter_range"]) > 0.92


def test_phase2d_reproduction_files_exist():
    assert (ROOT / "experiments" / "parallel" / "agent4_route_conditioned_gptq.py").exists()
    assert (ROOT / "experiments" / "parallel" / "run_phase2d_route_conditioned.sh").exists()
    assert (OUT / "imatrix_activation_dump.patch").exists()
    assert (OUT / "capture_monitor.json").exists()
