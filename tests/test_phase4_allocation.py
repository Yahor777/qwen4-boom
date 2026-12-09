import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_allocation_storage_floor_analysis(tmp_path):
    out = tmp_path / "out"
    subprocess.run(
        [sys.executable, str(ROOT / "experiments/phase4/expert_qat/allocation_analysis.py"), "--out", str(out)],
        check=True,
        cwd=ROOT,
    )
    payload = json.loads((out / "storage_allocation_analysis.json").read_text())
    assert payload["strict_budget_required_average_bits_per_param"] < 1.12
    assert payload["minimum_implemented_uniform_e256_gb_decimal"] > 4.508783104
    floor = payload["complete_model_accounting"]
    assert floor["expert_bytes_left_if_ple_free_and_other_nonexpert_bf16"] == 1_738_903_048
    assert floor["minimum_possible_1bit_no_metadata_e256_bytes"] > floor["expert_bytes_left_if_ple_free_and_other_nonexpert_bf16"]
    assert all(not row["fits_strict_phase3_expert_budget"] for row in payload["uniform"])


def test_allocation_table_is_counted_and_serialized(tmp_path):
    out = tmp_path / "out"
    importance = ROOT / "results/phase4/expert_qat/phase3_EXPERT_IMPORTANCE.reference.csv"
    if not importance.exists():
        return
    subprocess.run(
        [sys.executable, str(ROOT / "experiments/phase4/expert_qat/allocation_analysis.py"), "--importance-csv", str(importance), "--out", str(out)],
        check=True,
        cwd=ROOT,
    )
    payload = json.loads((out / "storage_allocation_analysis.json").read_text())
    scenario = payload["allocation_scenarios"]["expert_only_10gb_reference_global_energy"]
    table = out / "allocation_expert_only_10gb_reference_global_energy.bin"
    assert table.exists()
    assert table.stat().st_size == scenario["allocation_table_bytes"]
    assert scenario["total_bytes_including_allocation_table"] == scenario["total_bytes"] + scenario["allocation_table_bytes"]
    assert scenario["total_bytes_including_allocation_table"] <= scenario["budget_bytes"]
    assert scenario["fits_budget_including_allocation_table"] is True
