#!/usr/bin/env python3
import hashlib
import json
from pathlib import Path

def load_json(path):
    return json.loads(Path(path).read_text())

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()

def ratio(a, b):
    return a / b if isinstance(a, (int, float)) and isinstance(b, (int, float)) and b else None

def summarize_run(path):
    path = Path(path)
    probe = load_json(path / "streaming_external_mtp_probe.json")
    arm = probe["arms"][0]
    stats = load_json(path / f"{arm['label']}.expert_stream_stats.json")
    rows = arm["rows"]
    outputs = sum((r.get("timings") or {}).get("predicted_n") or len(r.get("tokens") or []) for r in rows)
    wall = sum(r["wall_seconds"] for r in rows)
    prompt_ms = sum((r.get("timings") or {}).get("prompt_ms") or 0 for r in rows)
    decode_ms = sum((r.get("timings") or {}).get("predicted_ms") or 0 for r in rows)
    proc_read = sum(r.get("process_read_bytes_delta") or 0 for r in rows)
    disk_read = sum(r.get("disk_read_bytes_delta") or 0 for r in rows)
    disk_write = sum(r.get("disk_write_bytes_delta") or 0 for r in rows)
    cpu_s = sum(r.get("process_cpu_seconds_delta") or 0 for r in rows)
    hits = stats.get("host_tier_hits") or 0
    misses = stats.get("host_tier_misses") or 0
    hit_b = stats.get("host_tier_hit_bytes") or 0
    miss_b = stats.get("host_tier_miss_bytes") or 0
    return {
        "label": path.name,
        "model": probe["model"],
        "server_cmd": arm["server_cmd"],
        "server_sha256": sha256_file(arm["server_cmd"][0]),
        "outputs": outputs,
        "startup_seconds": arm["startup_seconds"],
        "wall_s": wall,
        "server_prompt_s": prompt_ms / 1000,
        "server_decode_s": decode_ms / 1000,
        "accepted_decode_tps_server_weighted": outputs * 1000 / decode_ms if decode_ms else None,
        "accepted_end_to_end_tps": outputs / wall if wall else None,
        "process_read_bytes": proc_read,
        "process_read_mb_per_output": proc_read / outputs / 1e6,
        "disk_read_bytes": disk_read,
        "disk_read_mb_per_output": disk_read / outputs / 1e6,
        "disk_write_bytes": disk_write,
        "disk_write_mb_per_output": disk_write / outputs / 1e6,
        "process_cpu_s": cpu_s,
        "process_cpu_ms_per_output": cpu_s * 1000 / outputs,
        "process_cpu_utilization_wall": cpu_s / wall if wall else None,
        "memory_initial": arm.get("memory_initial"),
        "memory_final": arm.get("memory_final"),
        "max_process_gpu_mib": max((x.get("process_memory_mib") or 0 for x in arm.get("gpu_samples", [])), default=None),
        "token_hashes": {r["case"]: r["tokens_sha256"] for r in rows},
        "content_hashes": {r["case"]: r["content_sha256"] for r in rows},
        "stream_stats": stats,
        "stream_per_output_ms": {
            "direct_io_read_wait_main_thread": (stats.get("stream_read_ns") or 0) / 1e6 / outputs,
            "direct_io_primary_read": (stats.get("stream_primary_read_ns") or 0) / 1e6 / outputs,
            "pinned_upload_submit_cpu": (stats.get("stream_upload_submit_ns") or 0) / 1e6 / outputs,
            "pinned_upload_event_sync": (stats.get("stream_event_sync_ns") or 0) / 1e6 / outputs,
            "host_tier_copy": (stats.get("host_tier_copy_ns") or 0) / 1e6 / outputs,
            "host_tier_insert_copy": (stats.get("host_tier_insert_copy_ns") or 0) / 1e6 / outputs,
            "host_tier_hit_copy": (stats.get("host_tier_hit_copy_ns") or 0) / 1e6 / outputs,
            "host_tier_insert_wait": (stats.get("host_tier_insert_wait_ns") or 0) / 1e6 / outputs,
            "parallel_read_wait": (stats.get("stream_parallel_wait_ns") or 0) / 1e6 / outputs,
            "host_tier_upload_submit": (stats.get("host_tier_upload_submit_ns") or 0) / 1e6 / outputs,
        },
        "host_tier": {
            "enabled": bool(stats.get("host_tier_enabled")),
            "capacity_bytes": stats.get("host_tier_capacity_bytes") or 0,
            "resident_bytes": stats.get("host_tier_resident_bytes") or 0,
            "entries": stats.get("host_tier_entries") or 0,
            "hits": hits,
            "misses": misses,
            "hit_rate_count": hits / (hits + misses) if hits + misses else None,
            "hit_bytes": hit_b,
            "miss_bytes": miss_b,
            "hit_rate_bytes": hit_b / (hit_b + miss_b) if hit_b + miss_b else None,
            "hit_mb_per_output": hit_b / outputs / 1e6,
            "inserted_bytes": stats.get("host_tier_inserted_bytes") or 0,
            "evicted_bytes": stats.get("host_tier_evicted_bytes") or 0,
            "evictions": stats.get("host_tier_evictions") or 0,
            "uploaded_bytes": stats.get("host_tier_uploaded_bytes") or 0,
        },
        "rows": [{
            "case": r["case"], "wall_s": r["wall_seconds"], "timings": r.get("timings"),
            "process_read_bytes_delta": r.get("process_read_bytes_delta"),
            "disk_read_bytes_delta": r.get("disk_read_bytes_delta"),
            "disk_write_bytes_delta": r.get("disk_write_bytes_delta"),
            "process_cpu_seconds_delta": r.get("process_cpu_seconds_delta"),
            "tokens_sha256": r["tokens_sha256"], "content_sha256": r["content_sha256"],
        } for r in rows],
    }

def compare(base, host):
    keys = [
        "accepted_decode_tps_server_weighted", "accepted_end_to_end_tps",
        "process_read_mb_per_output", "disk_read_mb_per_output", "disk_write_mb_per_output",
        "process_cpu_ms_per_output", "max_process_gpu_mib",
    ]
    out = {k: {"host_over_baseline_ratio": ratio(host.get(k), base.get(k)), "host_minus_baseline": (host.get(k) - base.get(k)) if isinstance(host.get(k), (int, float)) and isinstance(base.get(k), (int, float)) else None} for k in keys}
    for k in ["VmRSS", "VmHWM", "RssAnon", "RssFile"]:
        out["memory_final_" + k] = {
            "baseline": base["memory_final"].get(k),
            "hosttier384": host["memory_final"].get(k),
            "host_minus_baseline": (host["memory_final"].get(k) or 0) - (base["memory_final"].get(k) or 0),
        }
    out["stream_logical_read_bytes"] = {
        "baseline": base["stream_stats"].get("stream_read_bytes"),
        "hosttier384": host["stream_stats"].get("stream_read_bytes"),
        "host_over_baseline_ratio": ratio(host["stream_stats"].get("stream_read_bytes"), base["stream_stats"].get("stream_read_bytes")),
    }
    out["stream_uploaded_bytes_equal"] = base["stream_stats"].get("stream_uploaded_bytes") == host["stream_stats"].get("stream_uploaded_bytes")
    out["token_hashes_equal"] = {c: base["token_hashes"].get(c) == host["token_hashes"].get(c) for c in sorted(set(base["token_hashes"]) & set(host["token_hashes"]))}
    out["content_hashes_equal"] = {c: base["content_hashes"].get(c) == host["content_hashes"].get(c) for c in sorted(set(base["content_hashes"]) & set(host["content_hashes"]))}
    out["stream_read_wait_ms_per_output"] = {
        "baseline": base["stream_per_output_ms"]["direct_io_read_wait_main_thread"],
        "hosttier384": host["stream_per_output_ms"]["direct_io_read_wait_main_thread"],
        "host_over_baseline_ratio": ratio(host["stream_per_output_ms"]["direct_io_read_wait_main_thread"], base["stream_per_output_ms"]["direct_io_read_wait_main_thread"]),
    }
    return out

def main():
    root = Path(__file__).parent
    runs = {}
    for d in sorted((root / "raw").glob("*")):
        if d.is_dir() and (d / "streaming_external_mtp_probe.json").exists():
            runs[d.name] = summarize_run(d)
    out = {
        "schema": "qwen4boom.hosttier-async-cache3584-integrated-mtp.v1",
        "status": "T4_VULKAN_OPT_IN_DIAGNOSTIC_NOT_PRODUCTION_DEFAULT_NOT_RX570_PROOF",
        "speculation": "disabled_nospec_baseline_only",
        "shape": "denseC integrated blk40 MTP cache3584,nmax1/pmin0.5,t2,b2,ub2,strict affinity,pipeline+parallel-read,fixed1.4GB/s,async host-tier diagnostic",
        "runs": runs,
    }
    if "baseline_cache3584_integrated_mtp_pmin05_parallel_paced1400m" in runs and "hosttier384_cache3584_integrated_mtp_pmin05_parallel_paced1400m" in runs:
        out["comparison"] = compare(runs["baseline_cache3584_integrated_mtp_pmin05_parallel_paced1400m"], runs["hosttier384_cache3584_integrated_mtp_pmin05_parallel_paced1400m"])
    dest = root / "hosttier_async_cache3584_integrated_mtp_summary.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"out": str(dest), "sha256": sha256_file(dest)}, indent=2))

if __name__ == "__main__":
    main()
