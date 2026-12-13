#!/usr/bin/env python3
"""Subtract n1 prompt controls from math-only n48 streaming controls."""
import hashlib, json
from pathlib import Path

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

def load(path):
    return json.loads(Path(path).read_text())

def one(root, label):
    d = Path(root) / label
    probe = load(d / "streaming_external_mtp_probe.json")
    stats = load(d / "nospec.expert_stream_stats.json")
    row = probe["arms"][0]["rows"][0]
    return {"probe": probe, "stats": stats, "row": row}

def delta_control(root, cache, arm):
    long_label = f"cache{cache}_{arm}_math48_t2b2ub2"
    short_label = f"cache{cache}_{arm}_n1_t2b2ub2"
    long = one(root / "math48_controls", long_label)
    short = one(root / "prompt_controls", short_label)
    lt = long["row"].get("tokens") or []
    st = short["row"].get("tokens") or []
    nlong = (long["row"].get("timings") or {}).get("predicted_n") or len(lt)
    nshort = (short["row"].get("timings") or {}).get("predicted_n") or len(st)
    dn = nlong - nshort
    ls, ss = long["stats"], short["stats"]
    keys = [
        "stream_read_ns", "stream_primary_read_ns", "stream_parallel_wait_ns", "stream_upload_submit_ns",
        "stream_event_sync_ns", "stream_hash_ns", "stream_read_bytes", "stream_uploaded_bytes",
        "stream_read_requests", "parallel_helper_wall_ns", "parallel_helper_cpu_ns", "parallel_tasks", "parallel_bytes",
        "ubatch_le_8_hits", "ubatch_le_8_misses",
    ]
    d = {k: (ls.get(k) or 0) - (ss.get(k) or 0) for k in keys}
    wall = long["row"]["wall_seconds"] - short["row"]["wall_seconds"]
    decode_ms = ((long["row"].get("timings") or {}).get("predicted_ms") or 0) - ((short["row"].get("timings") or {}).get("predicted_ms") or 0)
    prompt_ms = ((long["row"].get("timings") or {}).get("prompt_ms") or 0) - ((short["row"].get("timings") or {}).get("prompt_ms") or 0)
    proc_b = (long["row"].get("process_read_bytes_delta") or 0) - (short["row"].get("process_read_bytes_delta") or 0)
    disk_b = (long["row"].get("disk_read_bytes_delta") or 0) - (short["row"].get("disk_read_bytes_delta") or 0)
    cpu_s = (long["row"].get("process_cpu_seconds_delta") or 0) - (short["row"].get("process_cpu_seconds_delta") or 0)
    hit_total = d["ubatch_le_8_hits"] + d["ubatch_le_8_misses"]
    sens = []
    for frac in (0.75, 0.50, 0.25):
        saved = (1.0 - frac) * d["stream_read_ns"] / 1e9
        pred_wall = wall - saved
        pred_decode = decode_ms / 1000.0 - saved
        sens.append({
            "expert_bytes_remaining_fraction": frac,
            "predicted_incremental_e2e_tps_if_exposed_read_scales": dn / pred_wall if pred_wall > 0 else None,
            "predicted_incremental_decode_tps_if_exposed_read_scales": dn / pred_decode if pred_decode > 0 else None,
        })
    return {
        "cache_mib": cache, "arm": arm,
        "long_label": long_label, "short_label": short_label,
        "n1_token_equals_math48_prefix": st == lt[:len(st)],
        "incremental_outputs": dn,
        "wall_s_delta": wall,
        "server_decode_ms_delta": decode_ms,
        "server_prompt_ms_delta_noise": prompt_ms,
        "process_read_bytes_delta": proc_b,
        "disk_read_bytes_delta": disk_b,
        "process_cpu_s_delta": cpu_s,
        "stream_stats_delta": d,
        "per_incremental_output": {
            "wall_ms": wall * 1000 / dn,
            "server_decode_ms": decode_ms / dn,
            "process_read_mb": proc_b / 1e6 / dn,
            "disk_read_mb": disk_b / 1e6 / dn,
            "logical_stream_read_mb": d["stream_read_bytes"] / 1e6 / dn,
            "direct_io_read_wait_ms": d["stream_read_ns"] / 1e6 / dn,
            "direct_io_primary_read_ms": d["stream_primary_read_ns"] / 1e6 / dn,
            "direct_io_parallel_wait_ms": d["stream_parallel_wait_ns"] / 1e6 / dn,
            "pinned_upload_submit_cpu_ms": d["stream_upload_submit_ns"] / 1e6 / dn,
            "pinned_upload_event_sync_ms": d["stream_event_sync_ns"] / 1e6 / dn,
            "process_cpu_ms": cpu_s * 1000 / dn,
        },
        "incremental_hit_rate": d["ubatch_le_8_hits"] / hit_total if hit_total else None,
        "incremental_hits": d["ubatch_le_8_hits"],
        "incremental_misses": d["ubatch_le_8_misses"],
        "hypothetical_expert_byte_reduction_sensitivity": sens,
    }

def main():
    root = Path(__file__).parent
    out = {"schema": "qwen4boom.decode-subtraction-critical-path.v1", "status": "DIAGNOSTIC_NOT_RX570_PROOF", "pairs": {}, "reproducibility_vs_main_matrix": {}}
    for cache in (1024, 3072):
        for arm in ("default", "parallel"):
            out["pairs"][f"cache{cache}_{arm}"] = delta_control(root, cache, arm)
        d = out["pairs"][f"cache{cache}_default"]
        p = out["pairs"][f"cache{cache}_parallel"]
        out["pairs"][f"cache{cache}_parallel_over_default"] = {
            "incremental_decode_tps_ratio": (d["server_decode_ms_delta"] / p["server_decode_ms_delta"]) if p["server_decode_ms_delta"] else None,
            "read_wait_reduction_ms_per_output": d["per_incremental_output"]["direct_io_read_wait_ms"] - p["per_incremental_output"]["direct_io_read_wait_ms"],
            "process_bytes_identical": d["process_read_bytes_delta"] == p["process_read_bytes_delta"],
            "logical_stream_bytes_identical": d["stream_stats_delta"]["stream_read_bytes"] == p["stream_stats_delta"]["stream_read_bytes"],
        }
        # Cross-check the math-only n48 controls against the first math row in the main math+code matrix.
        for arm in ("default", "parallel"):
            ctl = one(root / "math48_controls", f"cache{cache}_{arm}_math48_t2b2ub2")
            main = load(root / "raw" / f"cache{cache}_{arm}_t2b2ub2" / "streaming_external_mtp_probe.json")["arms"][0]["rows"][0]
            out["reproducibility_vs_main_matrix"][f"cache{cache}_{arm}"] = {
                "tokens_identical": (ctl["row"].get("tokens") or []) == (main.get("tokens") or []),
                "process_read_bytes_identical": ctl["row"].get("process_read_bytes_delta") == main.get("process_read_bytes_delta"),
                "disk_read_bytes_identical": ctl["row"].get("disk_read_bytes_delta") == main.get("disk_read_bytes_delta"),
            }
    dest = root / "decode_subtraction_summary.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"out": str(dest), "sha256": sha256_file(dest)}, indent=2))

if __name__ == "__main__":
    main()
