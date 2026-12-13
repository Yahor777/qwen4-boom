#!/usr/bin/env python3
"""Versioned joint constraint solver for owner math-first gate 2026-12-13.

This is arithmetic exploration only: no quality, hardware, implementation or release claim.
All byte counts are exact integers; rates are decimal B/s as specified by the owner.
"""

import argparse
import json
import math
import time
from itertools import product

CORE_ACTIVE_BYTES = 1_777_373_696
INACTIVE_BYTES = 297_066_656
PLE_BYTES = 3_232_072_536
VISION_BYTES = 614_194_528
PLE_INDEX_BYTES = 64_001_432
SSM_BYTES_PER_SEQ = 66_165_146
RESERVE_BYTES = 256 * 1024**2
RAM_CAP_BYTES = 2 * 1024**3
VRAM_CAP_BYTES = 3 * 1024**3
PACKAGE_CAP_BYTES = 20_000_000_000
TIME_GATE_NS = 10_000_000

# Versioned acceptance-resource profiles.  v0 is the original strict profile;
# v1 is the owner contract update of 2026-12-13.  The scan-time bandwidth
# profiles below remain theoretical sensitivity profiles, not measured target evidence.
ACCEPTANCE_PROFILES = {
    "v0_original_3gib_100MBps": {
        "vram_cap_bytes": 3 * 1024**3,
        "physical_io_bytes_per_accepted_token_at_100toks": 1_000_000,
        "physical_io_bytes_per_second": 100_000_000,
    },
    "v1_20261213_6gib_1400MBps_provisional": {
        "vram_cap_bytes": 6 * 1024**3,
        "physical_io_bytes_per_accepted_token_at_100toks": 14_000_000,
        "physical_io_bytes_per_second": 1_400_000_000,
    },
}

CORE_PCTS = [40, 45, 50, 55, 60, 70, 80, 100]
BANKS = [4, 8, 16, 32]
WIDTHS = [128, 256, 512]
TOPKS = [1, 2, 4, 8]
EXPERT_BLOCK_BYTES = [10, 18, 34]
KV_OWNERS = [1, 2, 5, 10]
CACHE_BLOCK_BYTES = [18, 34, 64]
PROFILES = {
    "ideal_scan_only": (224_000_000_000, 50_000_000_000, 0),
    "70pct_2ms_other": (156_800_000_000, 40_000_000_000, 2_000_000),
    "60pct_2ms_other": (134_400_000_000, 40_000_000_000, 2_000_000),
    "70pct_8ms_other": (156_800_000_000, 40_000_000_000, 8_000_000),
}
SCENARIOS = {
    "10x128Ki": {"n_seq": 10, "context": 131_072},
    "1x1Mi": {"n_seq": 1, "context": 1_048_576},
    "10x1Mi": {"n_seq": 10, "context": 1_048_576},
}
PRIMARY_SCENARIOS = ("10x128Ki", "1x1Mi")


def ceil_div(a, b):
    return (int(a) + int(b) - 1) // int(b)


def ceil_pct(x, pct):
    return (int(x) * int(pct) + 99) // 100


def ceil_ns(bytes_, bytes_per_second):
    return ceil_div(int(bytes_) * 1_000_000_000, int(bytes_per_second))


def expert_geometry(bank, width, block_bytes):
    one = 3 * 2048 * width // 32 * block_bytes
    return {
        "one_expert_bytes": one,
        "bank_bytes": 40 * bank * one,
        "active_expert_scan_bytes": 40 * one,  # caller multiplies by top_k when needed
    }


def evaluate_config(core_pct, bank, width, top_k, expert_block, owners, kv_block, idx_block, ring, ssm_gpu):
    one = 3 * 2048 * width // 32 * expert_block
    bank_bytes = 40 * bank * one
    active_expert_bytes = 40 * top_k * one
    aux_bytes = 80 * (2049 * bank + 65_536)
    core_bytes = ceil_pct(CORE_ACTIVE_BYTES, core_pct)
    package_bytes = core_bytes + bank_bytes + aux_bytes + INACTIVE_BYTES + PLE_BYTES + VISION_BYTES

    cfg = {
        "core_pct": core_pct,
        "bank": bank,
        "width": width,
        "top_k": top_k,
        "expert_block32_bytes": expert_block,
        "kv_owners": owners,
        "kv_block32_bytes": kv_block,
        "index_block32_bytes": idx_block,
        "ring": ring,
        "ssm_gpu": ssm_gpu,
        "core_bytes": core_bytes,
        "bank_bytes": bank_bytes,
        "active_expert_scan_bytes": active_expert_bytes,
        "aux_bytes": aux_bytes,
        "package_bytes": package_bytes,
        "package_pass": package_bytes <= PACKAGE_CAP_BYTES,
    }

    kv_row = owners * 32 * kv_block
    idx_row = 40 * idx_block
    scenarios = {}
    for name, sc in SCENARIOS.items():
        n = sc["n_seq"]
        L = sc["context"]
        rawrows = min(L, 128) if ring else L
        kv_bytes = kv_row * n * L
        index_bytes = n * (rawrows + ceil_div(L, 4) + 129) * idx_row
        ssm_total = SSM_BYTES_PER_SEQ * n
        gpu_resident = core_bytes + bank_bytes + aux_bytes + RESERVE_BYTES + kv_bytes + index_bytes + (ssm_total if ssm_gpu else 0)
        host_resident = INACTIVE_BYTES + VISION_BYTES + PLE_INDEX_BYTES + RESERVE_BYTES + (0 if ssm_gpu else ssm_total)
        gpu_scan = (
            core_bytes + active_expert_bytes + aux_bytes
            + min(L, 2051) * 320 * kv_block
            + kv_row
            + (ceil_div(L, 4) + 129 + 2) * idx_row
            + (2 * SSM_BYTES_PER_SEQ if ssm_gpu else 0)
        )
        host_scan = 0 if ssm_gpu else 2 * SSM_BYTES_PER_SEQ
        scenarios[name] = {
            "n_seq": n,
            "context": L,
            "raw_index_rows": rawrows,
            "kv_bytes": kv_bytes,
            "index_bytes": index_bytes,
            "ssm_bytes": ssm_total,
            "gpu_resident_bytes": gpu_resident,
            "host_resident_bytes": host_resident,
            "memory_pass": gpu_resident <= VRAM_CAP_BYTES and host_resident <= RAM_CAP_BYTES,
            "gpu_scan_bytes_per_output": gpu_scan,
            "host_scan_bytes_per_output": host_scan,
        }
    cfg["scenarios"] = scenarios
    return cfg


def serial_time_ns(gpu_scan, host_scan, profile):
    gpu_bps, host_bps, other_ns = profile
    return ceil_ns(gpu_scan, gpu_bps) + ceil_ns(host_scan, host_bps) + other_ns


def evaluate_grid():
    rows = []
    for core_pct, width, expert_block, bank in product(CORE_PCTS, WIDTHS, EXPERT_BLOCK_BYTES, BANKS):
        for top_k in TOPKS:
            if top_k > bank:
                continue
            for owners, kv_block, idx_block, ring, ssm_gpu in product(KV_OWNERS, CACHE_BLOCK_BYTES, CACHE_BLOCK_BYTES, [False, True], [False, True]):
                rows.append(evaluate_config(core_pct, bank, width, top_k, expert_block, owners, kv_block, idx_block, ring, ssm_gpu))
    return rows


def summarize(rows):
    memory_primary = []
    for row in rows:
        if not row["package_pass"]:
            continue
        if all(row["scenarios"][name]["memory_pass"] for name in PRIMARY_SCENARIOS):
            memory_primary.append(row)

    profile_counts = {}
    survivors = {}
    for pname, profile in PROFILES.items():
        good = []
        for row in memory_primary:
            times = {}
            ok = True
            for sname in PRIMARY_SCENARIOS:
                sc = row["scenarios"][sname]
                t = serial_time_ns(sc["gpu_scan_bytes_per_output"], sc["host_scan_bytes_per_output"], profile)
                times[sname] = t
                ok = ok and t <= TIME_GATE_NS
            if ok:
                r = dict(row)
                r["times_ns"] = times
                good.append(r)
        profile_counts[pname] = len(good)
        survivors[pname] = good

    ten_x_1mi_memory = [row for row in rows if row["package_pass"] and row["scenarios"]["10x1Mi"]["memory_pass"]]
    ideal = PROFILES["ideal_scan_only"]
    ten_x_1mi_ideal_scan = [
        row for row in ten_x_1mi_memory
        if serial_time_ns(row["scenarios"]["10x1Mi"]["gpu_scan_bytes_per_output"], row["scenarios"]["10x1Mi"]["host_scan_bytes_per_output"], ideal) <= TIME_GATE_NS
    ]
    return {
        "total_configurations": len(rows),
        "memory_primary_pass_count": len(memory_primary),
        "scan_pass_counts_conditioned_on_memory_primary": profile_counts,
        "ten_x_1mi_memory_pass_count": len(ten_x_1mi_memory),
        "ten_x_1mi_ideal_scan_pass_count": len(ten_x_1mi_ideal_scan),
        "survivors": survivors,
        "memory_primary": memory_primary,
    }


def compact_config(row):
    return {
        "core_pct": row["core_pct"],
        "bank": row["bank"],
        "width": row["width"],
        "top_k": row["top_k"],
        "expert_block32_bytes": row["expert_block32_bytes"],
        "kv_owners": row["kv_owners"],
        "kv_block32_bytes": row["kv_block32_bytes"],
        "index_block32_bytes": row["index_block32_bytes"],
        "ring": row["ring"],
        "ssm_gpu": row["ssm_gpu"],
        "package_bytes": row["package_bytes"],
        "memory_10x128Ki": {
            "gpu": row["scenarios"]["10x128Ki"]["gpu_resident_bytes"],
            "host": row["scenarios"]["10x128Ki"]["host_resident_bytes"],
        },
        "memory_1x1Mi": {
            "gpu": row["scenarios"]["1x1Mi"]["gpu_resident_bytes"],
            "host": row["scenarios"]["1x1Mi"]["host_resident_bytes"],
        },
        "times_ns": row.get("times_ns", {}),
    }


def witness_row():
    row = evaluate_config(50, 16, 128, 1, 18, 1, 18, 18, True, True)
    row["witness_only"] = True
    row["times_ns"] = {
        name: serial_time_ns(row["scenarios"][name]["gpu_scan_bytes_per_output"], row["scenarios"][name]["host_scan_bytes_per_output"], PROFILES["70pct_2ms_other"])
        for name in PRIMARY_SCENARIOS
    }
    return row


def mixed_memory(row, classes):
    """Additive per-sequence memory for classes [(n_seq, context), ...]."""
    kv_row = row["kv_owners"] * 32 * row["kv_block32_bytes"]
    idx_row = 40 * row["index_block32_bytes"]
    gpu = row["core_bytes"] + row["bank_bytes"] + row["aux_bytes"] + RESERVE_BYTES
    host = INACTIVE_BYTES + VISION_BYTES + PLE_INDEX_BYTES + RESERVE_BYTES
    total_seq = 0
    context_parts = []
    for n, L in classes:
        rawrows = min(L, 128) if row["ring"] else L
        kv = kv_row * n * L
        index = n * (rawrows + ceil_div(L, 4) + 129) * idx_row
        gpu += kv + index
        total_seq += n
        context_parts.append({"n_seq": n, "context": L, "kv_bytes": kv, "index_bytes": index})
    ssm_total = SSM_BYTES_PER_SEQ * total_seq
    if row["ssm_gpu"]:
        gpu += ssm_total
    else:
        host += ssm_total
    return {
        "gpu_resident_bytes": gpu,
        "host_resident_bytes": host,
        "memory_pass": gpu <= VRAM_CAP_BYTES and host <= RAM_CAP_BYTES,
        "sequence_classes": context_parts,
        "ssm_bytes": ssm_total,
    }


def memory_pass_at(row, scenario_name, vram_cap_bytes):
    sc = row["scenarios"][scenario_name]
    return sc["gpu_resident_bytes"] <= vram_cap_bytes and sc["host_resident_bytes"] <= RAM_CAP_BYTES


def summarize_for_vram_cap(rows, vram_cap_bytes):
    memory_primary = [
        row for row in rows
        if row["package_pass"] and all(memory_pass_at(row, name, vram_cap_bytes) for name in PRIMARY_SCENARIOS)
    ]
    profile_counts = {}
    survivors = {}
    for pname, profile in PROFILES.items():
        good = []
        for row in memory_primary:
            times = {}
            ok = True
            for sname in PRIMARY_SCENARIOS:
                sc = row["scenarios"][sname]
                t = serial_time_ns(sc["gpu_scan_bytes_per_output"], sc["host_scan_bytes_per_output"], profile)
                times[sname] = t
                ok = ok and t <= TIME_GATE_NS
            if ok:
                r = dict(row)
                r["times_ns"] = times
                good.append(r)
        profile_counts[pname] = len(good)
        survivors[pname] = good
    ten_x_1mi_memory = [
        row for row in rows
        if row["package_pass"] and memory_pass_at(row, "10x1Mi", vram_cap_bytes)
    ]
    ideal = PROFILES["ideal_scan_only"]
    ten_x_1mi_ideal_scan = [
        row for row in ten_x_1mi_memory
        if serial_time_ns(row["scenarios"]["10x1Mi"]["gpu_scan_bytes_per_output"], row["scenarios"]["10x1Mi"]["host_scan_bytes_per_output"], ideal) <= TIME_GATE_NS
    ]
    return {
        "total_configurations": len(rows),
        "memory_primary_pass_count": len(memory_primary),
        "scan_pass_counts_conditioned_on_memory_primary": profile_counts,
        "ten_x_1mi_memory_pass_count": len(ten_x_1mi_memory),
        "ten_x_1mi_ideal_scan_pass_count": len(ten_x_1mi_ideal_scan),
        "survivors": survivors,
        "memory_primary": memory_primary,
    }


def survivor_count_with_vram_overhead(rows, overhead_bytes):
    counts = {}
    for pname in ("70pct_2ms_other", "60pct_2ms_other"):
        good = 0
        for row in rows["survivors"][pname]:
            if all(
                row["scenarios"][name]["gpu_resident_bytes"] + overhead_bytes <= VRAM_CAP_BYTES
                and row["scenarios"][name]["host_resident_bytes"] <= RAM_CAP_BYTES
                for name in PRIMARY_SCENARIOS
            ):
                good += 1
        counts[pname] = good
    return counts


def survivor_count_with_vram_overhead_at_cap(summary, overhead_bytes, vram_cap_bytes):
    counts = {}
    for pname in ("70pct_2ms_other", "60pct_2ms_other"):
        good = 0
        for row in summary["survivors"][pname]:
            if all(
                row["scenarios"][name]["gpu_resident_bytes"] + overhead_bytes <= vram_cap_bytes
                and row["scenarios"][name]["host_resident_bytes"] <= RAM_CAP_BYTES
                for name in PRIMARY_SCENARIOS
            ):
                good += 1
        counts[pname] = good
    return counts


def compute_buffer_sensitivity_at_cap(summary, vram_cap_bytes):
    out = {}
    for mib in (0, 300, 545.5521, 675.6114, 800, 2011.3333):
        overhead = int(mib * 1024**2)
        out[f"{mib}MiB"] = survivor_count_with_vram_overhead_at_cap(summary, overhead, vram_cap_bytes)
    return out


def compute_buffer_sensitivity(rows):
    out = {}
    for mib in (0, 300, 800):
        overhead = mib * 1024**2
        out[f"{mib}MiB"] = survivor_count_with_vram_overhead(rows, overhead)
    return out


def survivor_counts_replacing_fixed_other(summary, measured_nonmatmul_ns):
    counts = {}
    for pname in ("70pct_2ms_other", "60pct_2ms_other", "70pct_8ms_other"):
        gpu_bps, host_bps, owner_other_ns = PROFILES[pname]
        good = 0
        for row in summary["memory_primary"]:
            ok = True
            for sname in PRIMARY_SCENARIOS:
                sc = row["scenarios"][sname]
                scan_ns = ceil_ns(sc["gpu_scan_bytes_per_output"], gpu_bps) + ceil_ns(sc["host_scan_bytes_per_output"], host_bps)
                if scan_ns + measured_nonmatmul_ns > TIME_GATE_NS:
                    ok = False
                    break
            good += int(ok)
        counts[pname] = good
    return counts


def witness_times_replacing_fixed_other(witness, measured_nonmatmul_ns):
    gpu_bps, host_bps, _ = PROFILES["70pct_2ms_other"]
    out = {}
    for sname in PRIMARY_SCENARIOS:
        sc = witness["scenarios"][sname]
        scan_ns = ceil_ns(sc["gpu_scan_bytes_per_output"], gpu_bps) + ceil_ns(sc["host_scan_bytes_per_output"], host_bps)
        out[sname] = scan_ns + measured_nonmatmul_ns
    return out


def load_json_if_exists(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def compact_census(census):
    if not census:
        return None
    return {
        "total_active_decode_logical_bytes_per_token": census.get("total_active_decode_logical_bytes_per_token"),
        "roles": [
            {
                "role": r.get("role"),
                "placement": r.get("placement"),
                "file_bytes": r.get("file_bytes"),
                "active_decode_logical_bytes_per_token": r.get("active_decode_logical_bytes_per_token"),
            }
            for r in census.get("roles", [])
        ],
        "top_tensor_groups": [
            {
                "tensor_pattern": g.get("tensor_pattern"),
                "file_bytes": g.get("file_bytes"),
                "types": g.get("types"),
                "layer_count": g.get("layer_count"),
            }
            for g in census.get("top_tensor_groups", [])
        ],
    }


def extended_summary(rows, summary):
    summary_v1 = summarize_for_vram_cap(rows, ACCEPTANCE_PROFILES["v1_20261213_6gib_1400MBps_provisional"]["vram_cap_bytes"])
    survivors70 = summary["survivors"]["70pct_2ms_other"]
    survivors60 = summary["survivors"]["60pct_2ms_other"]
    required70 = [max(r["times_ns"].values()) / TIME_GATE_NS for r in survivors70]
    required60 = [max(r["times_ns"].values()) / TIME_GATE_NS for r in survivors60]
    witness = witness_row()
    mixed_classes = [[4, 131072], [2, 1048576]]
    census = load_json_if_exists("results/boom_final/active_placement_ledger/dense_active_scan_breakdown.json")
    roofline = load_json_if_exists("results/boom_final/production_vulkan_perf/dense_runtime_roofline.json")
    compute_probe = load_json_if_exists("results/boom_final/compute_buffer_probe_b65086/COMPUTE_BUFFER_PROBE.json")
    roofline_anchor = None
    if roofline:
        roofline_anchor = {
            "status": roofline.get("status"),
            "median_matmul_ms_per_token": roofline.get("median_matmul_ms_per_token"),
            "median_nonmatmul_ms_per_token": roofline.get("median_nonmatmul_ms_per_token"),
            "measured_gpu_only_upper_bound_tok_s": roofline.get("measured_gpu_only_upper_bound_tok_s"),
            "boundary": roofline.get("boundary"),
        }
    return {
        "schema": "qwen4boom.joint-constraint-solver-extended.v0",
        "status": "SENSITIVITY_AND_EVIDENCE_HOOKS_ONLY__NOT_ACCEPTANCE_MODEL",
        "compute_buffer_sensitivity_survivor_counts": compute_buffer_sensitivity(summary),
        "acceptance_profile_comparison": {
            "profiles": ACCEPTANCE_PROFILES,
            "v0_original_3gib_100MBps": {
                "memory_primary_pass_count": summary["memory_primary_pass_count"],
                "scan_pass_counts_conditioned_on_memory_primary": summary["scan_pass_counts_conditioned_on_memory_primary"],
                "ten_x_1mi_memory_pass_count": summary["ten_x_1mi_memory_pass_count"],
                "ten_x_1mi_ideal_scan_pass_count": summary["ten_x_1mi_ideal_scan_pass_count"],
                "compute_buffer_sensitivity_survivor_counts": compute_buffer_sensitivity_at_cap(summary, ACCEPTANCE_PROFILES["v0_original_3gib_100MBps"]["vram_cap_bytes"]),
            },
            "v1_20261213_6gib_1400MBps_provisional": {
                "memory_primary_pass_count": summary_v1["memory_primary_pass_count"],
                "scan_pass_counts_conditioned_on_memory_primary": summary_v1["scan_pass_counts_conditioned_on_memory_primary"],
                "ten_x_1mi_memory_pass_count": summary_v1["ten_x_1mi_memory_pass_count"],
                "ten_x_1mi_ideal_scan_pass_count": summary_v1["ten_x_1mi_ideal_scan_pass_count"],
                "compute_buffer_sensitivity_survivor_counts": compute_buffer_sensitivity_at_cap(summary_v1, ACCEPTANCE_PROFILES["v1_20261213_6gib_1400MBps_provisional"]["vram_cap_bytes"]),
                "note": "arithmetic memory/scan sensitivity only; the provisional 14MB physical I/O budget is not modeled by these fully-resident survivor equations",
            },
        },
        "measured_current_graph_compute_buffer_anchor": compute_probe,
        "survivor_counts_if_545p5521MiB_compute_buffer": survivor_count_with_vram_overhead(summary, int(545.5521 * 1024**2)),
        "calibrated_current_nonmatmul_sensitivity": {
            "meaning": "replace the owner fixed other term by measured current-production cloud/T4 nonmatmul time; conditional sensitivity, not proof that a redesigned compact architecture must have the same nonmatmul path",
            "current_measured_nonmatmul_ns": 7_993_776,
            "after_validated_direct_fusion_estimate_ns": 7_485_968,
            "survivor_counts_if_current_measured": survivor_counts_replacing_fixed_other(summary, 7_993_776),
            "survivor_counts_if_after_validated_direct_fusion_estimate": survivor_counts_replacing_fixed_other(summary, 7_485_968),
            "witness_times_ns_if_current_measured": witness_times_replacing_fixed_other(witness, 7_993_776),
            "witness_times_ns_if_after_validated_direct_fusion_estimate": witness_times_replacing_fixed_other(witness, 7_485_968),
            "maximal_overlap_correction": {
                "subtracted_category_floor_ns": {
                    "recurrent_state": 986_720,
                    "attention_or_sparse_index": 571_808,
                    "validated_direct_fusion_estimate": 507_808,
                },
                "additional_nonmatmul_ns_after_subtraction": 5_927_440,
                "meaning": "upper overlap correction: remove the whole measured recurrent-state and attention/sparse-index categories before adding scan bytes because those scan bytes are already represented in the owner scan formula; still leaves zero solver survivors",
                "survivor_counts": survivor_counts_replacing_fixed_other(summary, 5_927_440),
                "witness_times_ns": witness_times_replacing_fixed_other(witness, 5_927_440),
            },
        },
        "accepted_yield_sensitivity": {
            "meaning": "minimum accepted-token yield required even under ideal serial scan timing, before omitted compute/PCIe/SSD terms",
            "70pct_2ms_other": {"min": min(required70), "max": max(required70), "mean": sum(required70) / len(required70)},
            "60pct_2ms_other": {"min": min(required60), "max": max(required60), "mean": sum(required60) / len(required60)},
        },
        "ple_physical_io_sensitivity": {
            "worst_case_bytes_per_output": 16 * 2 * 4096,
            "owner_witness_assumption_including_other_io_bytes": 196_608,
            "strict_budget_fraction_of_1MB_per_output": 196_608 / 1_000_000,
            "serial_time_at_100MBs_ns": ceil_ns(196_608, 100_000_000),
            "note": "bandwidth occupancy, not automatically serial latency; overlap unmodeled",
        },
        "pcie_host_state_sensitivity": {
            "effective_pcie_bytes_per_second_assumption": 12_500_000_000,
            "ssm_rw_bytes_per_output": 2 * SSM_BYTES_PER_SEQ,
            "serial_time_ns_if_crossing_pcie": ceil_ns(2 * SSM_BYTES_PER_SEQ, 12_500_000_000),
            "note": "all 70/60 survivors use ssm_gpu=true; ssm-on-host solver passes are nonviable if this path crosses PCIe",
        },
        "mixed_scenario_witness_4x128Ki_plus_2x1Mi": mixed_memory(witness, mixed_classes),
        "actual_packed_tensor_census": compact_census(census),
        "current_runtime_measured_anchor_cloud_t4_non_target": roofline_anchor,
        "missing_inputs": [
            "measured operator coefficients for hypothetical compact core/bank alternatives",
            "compute-buffer measured peak for hypothetical compact alternatives and target backends",
            "PCIe overlap and host/device execution placement",
            "accepted draft yield for any real MTP/speculative configuration",
            "SSD miss distribution/alignment/write amplification for a real constructed survivor",
            "quality evidence for every arithmetic survivor",
        ],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/boom_final/JOINT_CONSTRAINT_SOLVER_MANIFEST.json")
    ap.add_argument("--full-rows", action="store_true", help="include all rows; default includes survivors only")
    ap.add_argument("--extended-out", help="write sensitivity/evidence extension JSON to this path")
    args = ap.parse_args()
    rows = evaluate_grid()
    summary = summarize(rows)
    witness = witness_row()
    result = {
        "schema": "qwen4boom.joint-constraint-solver.v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "OWNER_GRID_REPRODUCED_ARITHMETIC_ONLY__NO_QUALITY_OR_HARDWARE_PROOF",
        "constants": {
            "core_active_bytes": CORE_ACTIVE_BYTES,
            "inactive_bytes": INACTIVE_BYTES,
            "ple_bytes": PLE_BYTES,
            "vision_bytes": VISION_BYTES,
            "ple_index_bytes": PLE_INDEX_BYTES,
            "ssm_bytes_per_seq_conservative": SSM_BYTES_PER_SEQ,
            "reserve_bytes_per_device": RESERVE_BYTES,
            "ram_cap_bytes": RAM_CAP_BYTES,
            "vram_cap_bytes": VRAM_CAP_BYTES,
            "package_cap_bytes": PACKAGE_CAP_BYTES,
            "time_gate_ns": TIME_GATE_NS,
        },
        "grid": {
            "core_pct": CORE_PCTS,
            "banks": BANKS,
            "widths": WIDTHS,
            "topks_rule": "[1,2,4,8] <= bank",
            "expert_block32_bytes": EXPERT_BLOCK_BYTES,
            "kv_owners": KV_OWNERS,
            "cache_block32_bytes": CACHE_BLOCK_BYTES,
            "ring": [False, True],
            "ssm_gpu": [False, True],
            "profiles": PROFILES,
        },
        "expected_owner_counts": {
            "total_configurations": 155520,
            "memory_primary_pass_count": 2986,
            "scan_pass_counts_conditioned_on_memory_primary": {
                "ideal_scan_only": 2557,
                "70pct_2ms_other": 155,
                "60pct_2ms_other": 15,
                "70pct_8ms_other": 0,
            },
            "ten_x_1mi_ideal_scan_pass_count": 0,
        },
        "observed_counts": {
            "total_configurations": summary["total_configurations"],
            "memory_primary_pass_count": summary["memory_primary_pass_count"],
            "scan_pass_counts_conditioned_on_memory_primary": summary["scan_pass_counts_conditioned_on_memory_primary"],
            "ten_x_1mi_memory_pass_count": summary["ten_x_1mi_memory_pass_count"],
            "ten_x_1mi_ideal_scan_pass_count": summary["ten_x_1mi_ideal_scan_pass_count"],
        },
        "witness_only": witness,
        "survivor_configs": {
            "70pct_2ms_other": [compact_config(r) for r in summary["survivors"]["70pct_2ms_other"]],
            "60pct_2ms_other": [compact_config(r) for r in summary["survivors"]["60pct_2ms_other"]],
        },
        "boundary": "solver witness arithmetic only. Ring exactness is independently known failing; CLA frozen/cheap adaptation is independently negative. Passing arithmetic is not quality evidence, not model construction evidence, and not permission to train.",
    }
    if args.full_rows:
        result["all_rows"] = rows
    if args.extended_out:
        with open(args.extended_out, "w") as ef:
            json.dump(extended_summary(rows, summary), ef, indent=2)
            ef.write("\n")
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(json.dumps(result["observed_counts"], indent=2))
    print("witness", json.dumps({
        "package_bytes": witness["package_bytes"],
        "10x128Ki": {
            "gpu": witness["scenarios"]["10x128Ki"]["gpu_resident_bytes"],
            "host": witness["scenarios"]["10x128Ki"]["host_resident_bytes"],
            "scan": witness["scenarios"]["10x128Ki"]["gpu_scan_bytes_per_output"],
            "time_ns": witness["times_ns"]["10x128Ki"],
        },
        "1x1Mi": {
            "gpu": witness["scenarios"]["1x1Mi"]["gpu_resident_bytes"],
            "host": witness["scenarios"]["1x1Mi"]["host_resident_bytes"],
            "scan": witness["scenarios"]["1x1Mi"]["gpu_scan_bytes_per_output"],
            "time_ns": witness["times_ns"]["1x1Mi"],
        },
    }, indent=2))


if __name__ == "__main__":
    main()
