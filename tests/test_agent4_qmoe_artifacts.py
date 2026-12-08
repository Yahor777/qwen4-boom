import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "results" / "parallel" / "agent4_qmoe"


def test_qmoe_screen_structure():
    data = json.loads((OUT / "qmoe_ternary_screen.json").read_text())
    assert data["seed"] == 20261208
    assert [x["layer"] for x in data["layers"]] == [10, 39]
    for layer in data["layers"]:
        assert len(layer["selected_experts"]) == 3
        for expert in layer["selected_experts"]:
            assert set(expert["matrices"]) == {"gate", "up", "down"}
            assert set(expert["output"]) >= {"rtn", "gptq", "baseline_iq2_iq3"}
            for matrix in expert["matrices"].values():
                assert set(matrix) == {"rtn", "gptq"}
                for row in matrix.values():
                    assert 0.0 <= row["zero_fraction"] <= 1.0
                    assert row["matrix_relative_frobenius_error"] >= 0.0
                    assert row["physical"]["fixed2bit_bytes"] > 0


def test_qmoe_decision_exists():
    decision = json.loads((OUT / "decision.json").read_text())
    assert decision["agent"] == "agent4-qmoe-ternary-screen"
    assert decision["verdict"] in {"GO", "NO-GO", "INCONCLUSIVE", "BLOCKED"}
