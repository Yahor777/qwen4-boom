import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime" / "boom_final" / "tools"))

import joint_constraint_solver as solver


def test_owner_grid_counts_reproduced_exactly():
    rows = solver.evaluate_grid()
    summary = solver.summarize(rows)
    assert len(rows) == 155_520
    assert summary["memory_primary_pass_count"] == 2_986
    assert summary["scan_pass_counts_conditioned_on_memory_primary"] == {
        "ideal_scan_only": 2_557,
        "70pct_2ms_other": 155,
        "60pct_2ms_other": 15,
        "70pct_8ms_other": 0,
    }
    assert summary["ten_x_1mi_memory_pass_count"] == 0
    assert summary["ten_x_1mi_ideal_scan_pass_count"] == 0


def test_owner_witness_exact_arithmetic():
    row = solver.witness_row()
    assert row["core_bytes"] == 888_686_848
    assert row["bank_bytes"] == 283_115_520
    assert row["aux_bytes"] == 7_865_600
    assert row["package_bytes"] == 5_323_001_688
    assert row["scenarios"]["10x128Ki"]["gpu_resident_bytes"] == 3_102_509_604
    assert row["scenarios"]["10x128Ki"]["host_resident_bytes"] == 1_243_698_072
    assert row["scenarios"]["1x1Mi"]["gpu_resident_bytes"] == 2_307_177_066
    assert row["scenarios"]["10x128Ki"]["gpu_scan_bytes_per_output"] - row["core_bytes"] - row["active_expert_scan_bytes"] - row["aux_bytes"] == 167_831_908
    assert row["scenarios"]["1x1Mi"]["gpu_scan_bytes_per_output"] - row["core_bytes"] - row["active_expert_scan_bytes"] - row["aux_bytes"] == 332_982_628
    assert row["times_ns"]["10x128Ki"] == 8_901_015
    assert row["times_ns"]["1x1Mi"] == 9_954_272


def test_integer_geometric_invariants():
    assert solver.ceil_pct(1_777_373_696, 50) == 888_686_848
    one_q4_w128 = 3 * 2048 * 128 // 32 * 18
    assert one_q4_w128 == 442_368
    assert 40 * 16 * one_q4_w128 == 283_115_520
    assert 80 * (2049 * 16 + 65_536) == 7_865_600
    assert 10 * 10 * 32 * 18 * 131_072 == 7_549_747_200  # 7.03125 GiB at ten owners and ten sequences
    assert 10 * 10 * 32 * 34 * 131_072 / 1024**3 == 13.28125
    assert 10 * 10 * 32 * 64 * 131_072 / 1024**3 == 25.0


def test_ring_boundary_changes_index_memory_not_attention_memory():
    base = solver.evaluate_config(50, 16, 128, 1, 18, 1, 18, 18, True, True)
    no_ring = solver.evaluate_config(50, 16, 128, 1, 18, 1, 18, 18, False, True)
    sc = "10x128Ki"
    assert base["scenarios"][sc]["kv_bytes"] == no_ring["scenarios"][sc]["kv_bytes"]
    assert no_ring["scenarios"][sc]["index_bytes"] > base["scenarios"][sc]["index_bytes"]
    assert base["scenarios"][sc]["memory_pass"]
    assert not no_ring["scenarios"][sc]["memory_pass"]


def test_extended_sensitivity_exact_counts_and_witness_mixed_memory():
    rows = solver.evaluate_grid()
    summary = solver.summarize(rows)
    ext = solver.extended_summary(rows, summary)
    assert ext["compute_buffer_sensitivity_survivor_counts"] == {
        "0MiB": {"70pct_2ms_other": 155, "60pct_2ms_other": 15},
        "300MiB": {"70pct_2ms_other": 71, "60pct_2ms_other": 10},
        "800MiB": {"70pct_2ms_other": 0, "60pct_2ms_other": 0},
    }
    assert ext["ple_physical_io_sensitivity"]["serial_time_at_100MBs_ns"] == 1_966_080
    assert ext["pcie_host_state_sensitivity"]["serial_time_ns_if_crossing_pcie"] == 10_586_424
    mixed = ext["mixed_scenario_witness_4x128Ki_plus_2x1Mi"]
    assert mixed["gpu_resident_bytes"] == 3_828_013_180
    assert mixed["host_resident_bytes"] == 1_243_698_072
    assert not mixed["memory_pass"]


def test_owner_witness_fails_vram_with_lower_compute_buffer_estimate():
    row = solver.witness_row()
    overhead = 300 * 1024**2
    assert row["scenarios"]["10x128Ki"]["gpu_resident_bytes"] + overhead > solver.VRAM_CAP_BYTES


def test_measured_current_graph_compute_buffer_eliminates_solver_survivors_if_applicable():
    rows = solver.evaluate_grid()
    summary = solver.summarize(rows)
    counts = solver.survivor_count_with_vram_overhead(summary, int(545.5521 * 1024**2))
    assert counts == {"70pct_2ms_other": 0, "60pct_2ms_other": 0}

def test_calibrated_current_nonmatmul_floor_leaves_no_solver_survivors_after_validated_fusion_estimate():
    rows = solver.evaluate_grid()
    summary = solver.summarize(rows)
    counts = solver.survivor_counts_replacing_fixed_other(summary, 7_485_968)
    assert counts == {"70pct_2ms_other": 0, "60pct_2ms_other": 0, "70pct_8ms_other": 0}

def test_overlap_corrected_nonmatmul_floor_still_leaves_no_solver_survivors():
    rows = solver.evaluate_grid()
    summary = solver.summarize(rows)
    counts = solver.survivor_counts_replacing_fixed_other(summary, 5_927_440)
    assert counts == {"70pct_2ms_other": 0, "60pct_2ms_other": 0, "70pct_8ms_other": 0}

def test_contract_v1_6gib_profile_recomputes_owner_grid_counts():
    rows = solver.evaluate_grid()
    summary = solver.summarize_for_vram_cap(rows, solver.ACCEPTANCE_PROFILES["v1_20261213_6gib_1400MBps_provisional"]["vram_cap_bytes"])
    assert summary["memory_primary_pass_count"] == 46744
    assert summary["scan_pass_counts_conditioned_on_memory_primary"] == {
        "ideal_scan_only": 33609,
        "70pct_2ms_other": 2026,
        "60pct_2ms_other": 96,
        "70pct_8ms_other": 0,
    }
    assert summary["ten_x_1mi_memory_pass_count"] == 0
    assert summary["ten_x_1mi_ideal_scan_pass_count"] == 0


def test_contract_v1_actual_compute_buffer_sensitivity_counts():
    rows = solver.evaluate_grid()
    summary = solver.summarize_for_vram_cap(rows, solver.ACCEPTANCE_PROFILES["v1_20261213_6gib_1400MBps_provisional"]["vram_cap_bytes"])
    cap = solver.ACCEPTANCE_PROFILES["v1_20261213_6gib_1400MBps_provisional"]["vram_cap_bytes"]
    assert solver.survivor_count_with_vram_overhead_at_cap(summary, int(545.5521 * 1024**2), cap) == {"70pct_2ms_other": 1717, "60pct_2ms_other": 89}
    assert solver.survivor_count_with_vram_overhead_at_cap(summary, int(675.6114 * 1024**2), cap) == {"70pct_2ms_other": 1572, "60pct_2ms_other": 80}
    assert solver.survivor_count_with_vram_overhead_at_cap(summary, int(2011.3333 * 1024**2), cap) == {"70pct_2ms_other": 716, "60pct_2ms_other": 54}

