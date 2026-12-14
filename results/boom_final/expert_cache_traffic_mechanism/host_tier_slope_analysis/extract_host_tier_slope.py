#!/usr/bin/env python3
"""Analysis-only extraction of cache-capacity slope from existing artifacts."""
import hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
E = 1_351_680
DECODE_USES = 19840
DECODE_TOKENS = DECODE_USES / (40 * 8)
TIER_BYTES = 512 * 1024**2
COORDINATOR_SLOTS = 379

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

def load(rel):
    return json.loads((ROOT / rel).read_text())

def slot_curve():
    x = load("results/boom_final/expert_cache_traffic_mechanism/cache_policy_comparison.json")
    rows = []
    for r in x["capacity_rows"]:
        cur = r["runtime_crf_lru_decode"]
        rows.append({
            "slots": r["slots"],
            "payload_capacity_mib": r["slots"] * E / 1024**2,
            "hit_rate": cur["hit_rate"],
            "hits": cur["hits"],
            "misses": cur["misses"],
            "decode_miss_mib_per_output": cur["misses"] * E / 1024**2 / DECODE_TOKENS,
            "global_lru_hit_rate": r["global_lru_decode"]["hit_rate"],
            "belady_hit_rate_upper_bound": r["belady_upper_bound_decode"]["hit_rate"],
        })
    segs = []
    for a, b in zip(rows, rows[1:]):
        ds = b["slots"] - a["slots"]
        dc_mib = b["payload_capacity_mib"] - a["payload_capacity_mib"]
        save = a["decode_miss_mib_per_output"] - b["decode_miss_mib_per_output"]
        segs.append({
            "from_slots": a["slots"], "to_slots": b["slots"], "added_slots": ds,
            "added_payload_mib": dc_mib,
            "hit_rate_gain_points": 100 * (b["hit_rate"] - a["hit_rate"]),
            "hit_rate_gain_points_per_gib": 100 * (b["hit_rate"] - a["hit_rate"]) / (dc_mib / 1024),
            "hit_rate_gain_ppm_per_slot": (b["hit_rate"] - a["hit_rate"]) * 1e6 / ds,
            "decode_bytes_saved_mib_per_output": save,
            "decode_bytes_saved_kib_per_output_per_slot": save * 1024 / ds,
            "decode_bytes_saved_mib_per_output_per_gib": save / (dc_mib / 1024),
            "misses_avoided": a["misses"] - b["misses"],
        })
    return rows, segs

def measured_sweep():
    x = load("results/boom_final/expert_cache_traffic_mechanism/expert_cache_traffic_mechanism_summary.json")["cache_sensitivity"]
    rows = [{
        "cache_mib": r["moe_cache_mib"], "slots": r["estimated_slots"],
        "decode_tps": r["accepted_decode_tps_server_weighted"],
        "process_read_bytes_per_output": r["process_read_bytes_per_output"],
        "process_read_mib_per_output": r["process_read_bytes_per_output"] / 1024**2,
        "process_vram_mib_max": r["process_vram_mib_max"],
    } for r in x]
    segs = []
    for a, b in zip(rows, rows[1:]):
        save_b = a["process_read_bytes_per_output"] - b["process_read_bytes_per_output"]
        segs.append({
            "from_cache_mib": a["cache_mib"], "to_cache_mib": b["cache_mib"],
            "added_slots": b["slots"] - a["slots"],
            "process_bytes_saved_mib_per_output": save_b / 1024**2,
            "process_bytes_saved_kib_per_output_per_slot": save_b / 1024 / (b["slots"] - a["slots"]),
            "decode_tps_ratio": b["decode_tps"] / a["decode_tps"],
        })
    return rows, segs

def static_frequency():
    x = load("results/boom_final/expert_cache_traffic_mechanism/cache3072_memory_predictive/predictive_cache_policy_replay.json")
    def rows_from(mapping):
        rows = [{"slots": int(k), "hit_rate": v["hit_rate"] if "hit_rate" in v else v["coverage"]} for k, v in mapping.items()]
        rows.sort(key=lambda r: r["slots"])
        return rows
    def slopes(rows):
        out = []
        for a, b in zip(rows, rows[1:]):
            gib = (b["slots"] - a["slots"]) * E / 1024**3
            out.append({"from_slots": a["slots"], "to_slots": b["slots"], "hit_rate_gain_points": 100 * (b["hit_rate"] - a["hit_rate"]), "hit_rate_gain_points_per_gib": 100 * (b["hit_rate"] - a["hit_rate"]) / gib})
        return out
    same_rows = rows_from(x["oracle_static_frequency_same_distribution_upper_reference"])
    cross = []
    for z in x["static_frequency_cross_domain"]:
        rr = rows_from(z["capacity_rows"])
        cross.append({"train": z["train"], "test": z["test"], "rows": rr, "slopes": slopes(rr)})
    return {"same_distribution_rows": same_rows, "same_distribution_slopes": slopes(same_rows), "cross_domain": cross}

def oracle_byte_slopes():
    out = {}
    for split in ("CALIBRATION", "HELDOUT", "COMBINED"):
        rows = load(f"results/boom_final/MOE_CACHE_ORACLE_{split}.json")["belady_by_capacity"]
        ss = []
        for a, b in zip(rows, rows[1:]):
            dc_gib = (b["capacity_mib"] - a["capacity_mib"]) / 1024
            save = a["mean_oracle_miss_bytes_per_token"] - b["mean_oracle_miss_bytes_per_token"]
            ss.append({
                "from_capacity_mib": a["capacity_mib"], "to_capacity_mib": b["capacity_mib"],
                "mean_oracle_bytes_saved_mb_per_token": save / 1e6,
                "mean_oracle_bytes_saved_mb_per_token_per_gib": save / 1e6 / dc_gib,
                "mean_hit_end_mb_per_token": b["mean_oracle_miss_bytes_per_token"] / 1e6,
            })
        out[split.lower()] = {"rows": rows, "slopes": ss}
    return out

def host_tier_assessment(slot_rows, slot_segments):
    by_slots = {r["slots"]: r for r in slot_rows}
    seg_793_1190 = next(s for s in slot_segments if s["from_slots"] == 793 and s["to_slots"] == 1190)
    payload_slots = int(TIER_BYTES // E)
    exact_save = seg_793_1190["decode_bytes_saved_mib_per_output"]
    base = by_slots[793]["decode_miss_mib_per_output"]
    exact_frac = exact_save / base
    scaled_frac = exact_frac * COORDINATOR_SLOTS / payload_slots
    crit = load("results/boom_final/expert_cache_traffic_mechanism/production_critical_path_decomposition/decode_subtraction_summary.json")["pairs"]
    speed = {}
    for key, label in (("cache1024_default", "default"), ("cache1024_parallel", "parallel")):
        p = crit[key]
        dec = p["per_incremental_output"]["server_decode_ms"]
        read = p["per_incremental_output"]["direct_io_read_wait_ms"]
        row = {}
        for suffix, frac in (("optimistic_397_payload_slots", exact_frac), ("rough_379_slot_scaling", scaled_frac)):
            saved = read * frac
            nd = dec - saved
            row[suffix] = {
                "assumed_ssd_read_reduction_fraction": frac,
                "read_time_saved_ms_per_output_upper_bound": saved,
                "decode_ms_per_output_upper_bound": nd,
                "decode_tps_upper_bound": 1000 / nd,
                "decode_speedup_upper_bound": dec / nd,
            }
        speed[label] = row
    mem = load("results/boom_final/expert_cache_traffic_mechanism/cache3072_memory_predictive/cache3072_memory_attribution.json")
    strict_ram = 2 * 1024**3
    observed = {
        "strict_shape_post_request_vmhwm_bytes": 899899392,
        "older_cache3072_post_request_vmhwm_bytes": mem["post_request_ram_from_cache3072_probe"]["VmHWM_bytes"],
    }
    ram = {}
    for k, v in observed.items():
        ram[k] = {
            "vmhwm_mib": v / 1024**2,
            "headroom_before_tier_mib": (strict_ram - v) / 1024**2,
            "headroom_after_512mib_tier_mib": (strict_ram - v - TIER_BYTES) / 1024**2,
        }
    return {
        "tier_bytes": TIER_BYTES,
        "payload_slots_at_1351680_bytes": payload_slots,
        "coordinator_estimated_current_implementation_slots": COORDINATOR_SLOTS,
        "exact_793_to_1190_payload_slot_segment": seg_793_1190,
        "base_decode_miss_mib_per_output_at_793": base,
        "exact_byte_reduction_fraction_upper_if_device_equivalent": exact_frac,
        "rough_byte_reduction_fraction_if_only_379_slots": scaled_frac,
        "rough_byte_saving_mib_per_output_if_only_379_slots": base * scaled_frac,
        "critical_path_speed_upper_bounds": speed,
        "ram_accounting": ram,
        "host_buffer_problem": {
            "cpu_mapped_model_buffer_mib": mem["host_memory_buffers_not_vram"]["cpu_mapped_model_buffer_mib"],
            "vulkan_host_model_buffer_mib": mem["host_memory_buffers_not_vram"]["vulkan_host_model_buffer_mib"],
            "strict_contract_note": "if mmap/cache is fully attributable, this host mapping alone exceeds 2 GiB before a host tier",
        },
    }

def main():
    slot_rows, slot_segments = slot_curve()
    out = {
        "schema": "qwen4boom.host-tier-slope-analysis.v1",
        "status": "ANALYSIS_ONLY_EXISTING_ARTIFACTS_DIAGNOSTIC_NOT_RX570_PROOF",
        "assumptions": {
            "expert_payload_bytes_per_slot": E,
            "decode_uses": DECODE_USES,
            "decode_tokens_in_math_code_trace": DECODE_TOKENS,
            "mib_binary": True,
        },
        "same_distribution_runtime_policy_capacity_curve": slot_rows,
        "same_distribution_runtime_policy_marginal_segments": slot_segments,
        "measured_cache_sweep": {},
        "static_frequency_slopes": static_frequency(),
        "oracle_byte_slopes": oracle_byte_slopes(),
        "host_tier_512mib_assessment": {},
    }
    rows, segs = measured_sweep()
    out["measured_cache_sweep"] = {"rows": rows, "marginal_segments": segs}
    out["host_tier_512mib_assessment"] = host_tier_assessment(slot_rows, slot_segments)
    dest = Path(__file__).parent / "host_tier_slope_analysis.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"out": str(dest), "sha256": sha256_file(dest)}, indent=2))

if __name__ == "__main__":
    main()
