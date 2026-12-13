#!/usr/bin/env python3
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROBE = "streaming_external_mtp_probe.json"
SUMMARY = "streaming_external_mtp_probe.summary.json"


def load_run(root, name):
    raw = json.load(open(root / name / PROBE))
    summary = json.load(open(root / name / SUMMARY))
    arm = raw["arms"][0]
    agg = summary["arms"]["nospec"]
    process_vram = max((s.get("process_memory_mib") or 0) for s in arm["gpu_samples"])
    return {
        "name": name,
        "raw": raw,
        "summary": summary,
        "rows": arm["rows"],
        "accepted_decode_tps": agg["accepted_decode_tps_server_weighted"],
        "accepted_end_to_end_tps": agg["accepted_end_to_end_tps"],
        "process_read_bytes_per_output": agg["process_read_bytes_per_output"],
        "process_read_bytes_per_wall_second": agg["process_read_bytes_per_wall_second"],
        "process_cpu_seconds": agg.get("process_cpu_seconds"),
        "process_cpu_seconds_per_output": agg.get("process_cpu_seconds_per_output"),
        "process_cpu_utilization_wall": agg.get("process_cpu_utilization_wall"),
        "wall_seconds": agg["wall_seconds"],
        "threads": sorted({r.get("process_num_threads_after") for r in arm["rows"]}),
        "process_vram_mib_max": process_vram,
        "vmhwm_bytes": arm["memory_final"].get("VmHWM"),
    }


def public(run):
    return {k: v for k, v in run.items() if k not in {"raw", "summary", "rows"}}


def compare(default, parallel):
    exact_rows = []
    for d, p in zip(default["rows"], parallel["rows"]):
        exact_rows.append({
            "case": d["case"],
            "token_arrays_exact": d["tokens"] == p["tokens"],
            "token_sha256": d["tokens_sha256"],
            "content_sha256": d["content_sha256"],
            "process_read_bytes_identical": d["process_read_bytes_delta"] == p["process_read_bytes_delta"],
            "disk_read_bytes_identical": d["disk_read_bytes_delta"] == p["disk_read_bytes_delta"],
            "decode_tps_default": d["timings"]["predicted_per_second"],
            "decode_tps_parallel": p["timings"]["predicted_per_second"],
            "decode_tps_ratio": p["timings"]["predicted_per_second"] / d["timings"]["predicted_per_second"],
        })
    return {
        "decode_tps_ratio": parallel["accepted_decode_tps"] / default["accepted_decode_tps"],
        "end_to_end_tps_ratio": parallel["accepted_end_to_end_tps"] / default["accepted_end_to_end_tps"],
        "process_read_bytes_ratio": parallel["process_read_bytes_per_output"] / default["process_read_bytes_per_output"],
        "process_read_wall_ratio": parallel["process_read_bytes_per_wall_second"] / default["process_read_bytes_per_wall_second"],
        "cpu_utilization_delta_cores": (parallel.get("process_cpu_utilization_wall") or 0) - (default.get("process_cpu_utilization_wall") or 0),
        "cpu_seconds_per_output_ratio": (parallel.get("process_cpu_seconds_per_output") or 0) / (default.get("process_cpu_seconds_per_output") or 1),
        "process_vram_delta_mib": parallel["process_vram_mib_max"] - default["process_vram_mib_max"],
        "vmhwm_delta_bytes": (parallel.get("vmhwm_bytes") or 0) - (default.get("vmhwm_bytes") or 0),
        "thread_count_delta": (max((t for t in parallel["threads"] if t is not None), default=None) - max((t for t in default["threads"] if t is not None), default=None)) if any(t is not None for t in parallel["threads"] + default["threads"]) else None,
        "all_token_arrays_exact": all(r["token_arrays_exact"] for r in exact_rows),
        "all_process_bytes_identical": all(r["process_read_bytes_identical"] for r in exact_rows),
        "all_disk_bytes_identical": all(r["disk_read_bytes_identical"] for r in exact_rows),
        "cases": exact_rows,
    }


def main():
    root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT
    names = [
        "cache1024", "cache1024_parallelread", "cache1024_cpu_default", "cache1024_cpu_parallel",
        "cache3072", "cache3072_parallelread", "cache3072_cpu_default", "cache3072_cpu_parallel",
        "cache1024_t2b2_default", "cache1024_t2b2_parallel",
        "cache1024_t2b2_pin2_default", "cache1024_t2b2_pin2_parallel",
    ]
    runs = {name: load_run(root, name) for name in names}

    repeat = {}
    for cache in (1024, 3072):
        first_default = runs[f"cache{cache}"]
        first_parallel = runs[f"cache{cache}_parallelread"]
        repeat_default = runs[f"cache{cache}_cpu_default"]
        repeat_parallel = runs[f"cache{cache}_cpu_parallel"]
        repeat[f"cache{cache}"] = {
            "first": compare(first_default, first_parallel),
            "repeat": compare(repeat_default, repeat_parallel),
            "run_variance": {
                "default_repeat_ratio": repeat_default["accepted_decode_tps"] / first_default["accepted_decode_tps"],
                "parallel_repeat_ratio": repeat_parallel["accepted_decode_tps"] / first_parallel["accepted_decode_tps"],
                "first_default_tps": first_default["accepted_decode_tps"],
                "repeat_default_tps": repeat_default["accepted_decode_tps"],
                "first_parallel_tps": first_parallel["accepted_decode_tps"],
                "repeat_parallel_tps": repeat_parallel["accepted_decode_tps"],
            },
            "repeat_default": public(repeat_default),
            "repeat_parallel": public(repeat_parallel),
        }

    shape = {}
    for label, prefix in (
        ("threads2_batch2_ubatch2_unpinned", "cache1024_t2b2"),
        ("threads2_batch2_ubatch2_taskset_cpu0_1", "cache1024_t2b2_pin2"),
    ):
        d = runs[f"{prefix}_default"]
        p = runs[f"{prefix}_parallel"]
        shape[label] = {
            "comparison": compare(d, p),
            "default": public(d),
            "parallel": public(p),
        }

    reference_rows = {r["case"]: r for r in runs["cache1024"]["rows"]}
    prefix_controls = []
    for shape_name, prefix in (
        ("threads2_batch2_ubatch2_unpinned", "cache1024_t2b2"),
        ("threads2_batch2_ubatch2_taskset_cpu0_1", "cache1024_t2b2_pin2"),
    ):
        for arm in ("default", "parallel"):
            for row in runs[f"{prefix}_{arm}"]["rows"]:
                ref = reference_rows.get(row["case"])
                prefix_controls.append({
                    "shape": shape_name,
                    "arm": arm,
                    "case": row["case"],
                    "tokens_exact_prefix_vs_batch8_ubatch8": bool(ref and row["tokens"] == ref["tokens"][:len(row["tokens"])]),
                })

    out = {
        "schema": "qwen4boom.parallel-read-validation.v1",
        "status": "DIAGNOSTIC_NOT_RX570_PROOF",
        "comparison": "default LLAMA_BOOM_EXPERT_STREAM_PIPELINE=1 vs same plus inherited LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ=1",
        "base_command_shape": "python3 results/boom_final/mtp_reconstruction_accepted_token_lane/run_streaming_external_mtp_probe.py --baseline-only --outdir <outdir> --moe-cache-mib <cache> --n-predict <n> [--threads 2 --batch 2 --ubatch 2]",
        "repeat_variance": repeat,
        "shape_validation": shape,
        "batch_shape_prefix_controls": prefix_controls,
        "notes": [
            "accepted output means final completion tokens only; no draft tokens are present in these nospec runs",
            "process_cpu_utilization_wall is total process CPU seconds divided by request wall seconds, so 1.0 means one fully busy core on average",
            "taskset_cpu0_1 pins harness and inherited server process to two logical CPUs in this cloud VM; it is a strict affinity sensitivity control, not owner-hardware proof",
            "T4/Linux/Vulkan streaming-like diagnostic only, not RX570 evidence",
        ],
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
