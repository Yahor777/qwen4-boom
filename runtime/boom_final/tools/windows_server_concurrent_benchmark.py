#!/usr/bin/env python3
"""Windows concurrent llama-server wave benchmark.

Unlike windows_server_benchmark.py, this submits requests concurrently. Process
IO and physical disk deltas are wave-level only and must not be interpreted as
independent per-request attribution.
"""
import argparse
import json
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import psutil

from windows_server_benchmark import gpu_dedicated, physical_disk_read_bytes, proc_state, stream_completion, wait_health


def monitor_process(proc, stop, peaks, interval=0.25):
    while not stop.is_set():
        state = proc_state(proc)
        for key in peaks:
            peaks[key] = max(peaks[key], state.get(key, 0))
        stop.wait(interval)


def overlap_stats(intervals, parallel):
    events = []
    for start, end in intervals:
        events.append((start, 1))
        events.append((end, -1))
    events.sort()
    active = 0
    max_active = 0
    full_start = None
    full_seconds = 0.0
    prev = None
    for ts, delta in events:
        if prev is not None and active == parallel:
            full_seconds += ts - prev
        active += delta
        max_active = max(max_active, active)
        if active == parallel:
            full_start = ts
        prev = ts
    return {
        "max_observed_overlap": max_active,
        "full_parallel_overlap_seconds": full_seconds,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-exe", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--mmproj")
    ap.add_argument("--port", type=int, default=9972)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--affinity", default="0,1,2,3")
    ap.add_argument("--context", type=int, default=4096)
    ap.add_argument("--parallel", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--gpu-layers", default="all")
    ap.add_argument("--moe-cache-mib", type=int, default=1024)
    ap.add_argument("--moe-cache-cpu-share", type=float, default=0.0)
    ap.add_argument("--load-mode", default="dio", choices=["mmap", "dio", "direct_io"])
    ap.add_argument("--startup-timeout", type=float, default=900)
    ap.add_argument("--request-timeout", type=float, default=1800)
    ap.add_argument("--extra-server-arg", action="append", default=[])
    args = ap.parse_args()

    tasks = [
        ("code_python", "Write a complete Python program that parses a small arithmetic expression language and evaluates it. Be concise but complete."),
        ("russian_explanation", "Кратко объясни на русском языке, как проверить реальное ускорение спекулятивного декодирования."),
        ("math_reasoning", "Solve step by step: derive a simple storage bandwidth model for streamed expert inference."),
    ]
    cmd = [args.server_exe, "-m", args.model, "-c", str(args.context), "--host", "127.0.0.1", "--port", str(args.port),
           "--parallel", str(args.parallel), "--cont-batching", "--jinja", "-t", str(args.threads),
           "-ngl", args.gpu_layers, "--lazy-mode", "on", "--load-mode", "dio" if args.load_mode == "direct_io" else args.load_mode,
           "--reasoning", "off", "-cmoe", "--moe-cache-mib", str(args.moe_cache_mib),
           "--moe-cache-cpu-share", str(args.moe_cache_cpu_share)]
    if args.mmproj:
        cmd += ["--mmproj", args.mmproj]
    cmd += list(args.extra_server_arg)

    log_path = Path(args.output + ".server.log")
    with log_path.open("wb") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    psproc = psutil.Process(proc.pid)
    if args.affinity.strip():
        try:
            psproc.cpu_affinity([int(x) for x in args.affinity.split(",") if x.strip()])
        except Exception:
            pass
    base = f"http://127.0.0.1:{args.port}"
    stop = threading.Event()
    peaks = {"rss_bytes": 0, "private_bytes": 0, "gpu_dedicated_bytes": 0}
    mon = threading.Thread(target=monitor_process, args=(psproc, stop, peaks), daemon=True)
    try:
        startup = wait_health(base, proc, args.startup_timeout)
        mon.start()
        waves = []
        for rep in range(args.repeats):
            before = proc_state(psproc)
            disk_before = physical_disk_read_bytes(args.model)
            wave_wall_start = time.perf_counter()

            def one(index):
                name, prompt = tasks[index % len(tasks)]
                start = time.perf_counter()
                result = stream_completion(base, prompt, args.max_tokens, args.request_timeout)
                end = time.perf_counter()
                result.update({"index": index, "task": name, "repeat": rep, "start_offset_seconds": start - wave_wall_start, "end_offset_seconds": end - wave_wall_start})
                return result

            with ThreadPoolExecutor(max_workers=args.parallel) as pool:
                futures = [pool.submit(one, i) for i in range(args.parallel)]
                measurements = [f.result() for f in as_completed(futures)]
            wave_wall = time.perf_counter() - wave_wall_start
            after = proc_state(psproc)
            disk_after = physical_disk_read_bytes(args.model)
            measurements.sort(key=lambda x: x["index"])
            intervals = [(m["start_offset_seconds"], m["end_offset_seconds"]) for m in measurements]
            valid = [m for m in measurements if m["completion_tokens"] >= args.max_tokens]
            total_completion = sum(m["completion_tokens"] for m in measurements)
            waves.append({
                "repeat": rep,
                "requested_parallel": args.parallel,
                "wall_seconds": wave_wall,
                "overlap": overlap_stats(intervals, args.parallel),
                "valid_max_tokens": len(valid),
                "completion_tokens_total": total_completion,
                "aggregate_accepted_output_tokens_per_second": total_completion / wave_wall if wave_wall else None,
                "single_request_end_to_end_tps_min": min((m["accepted_output_tokens_per_second"] for m in valid), default=None),
                "single_request_end_to_end_tps_mean": sum(m["accepted_output_tokens_per_second"] for m in valid) / len(valid) if valid else None,
                "ttft_seconds_max": max((m["ttft_seconds"] or 0 for m in measurements), default=None),
                "process_io_read_bytes_delta": after.get("io_read_bytes", 0) - before.get("io_read_bytes", 0),
                "physical_disk_read_bytes_delta": disk_after["read_bytes"] - disk_before["read_bytes"],
                "measurements": measurements,
            })
        out = {
            "schema": "qwen4boom.windows-server-concurrent-benchmark.v1",
            "status": "PASS" if all(w["valid_max_tokens"] == args.parallel and w["overlap"]["max_observed_overlap"] == args.parallel for w in waves) else "INCOMPLETE",
            "model": args.model,
            "server_cmd": cmd,
            "startup_seconds": startup,
            "threads": args.threads,
            "affinity_logical_processors": args.affinity,
            "context": args.context,
            "parallel": args.parallel,
            "max_tokens": args.max_tokens,
            "repeats": args.repeats,
            "process_peak_observed": peaks,
            "waves": waves,
            "boundary": "Wave-level Windows evidence only. Process IO and physical disk deltas cover overlapping requests together; they are not independent per-request attribution. Accepted output tokens count final completion tokens only. Physical disk counters are whole-device upper-bound workload signals.",
        }
        Path(args.output).write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
        print(json.dumps({"status": out["status"], "waves": [{k: w[k] for k in ("wall_seconds", "overlap", "aggregate_accepted_output_tokens_per_second", "physical_disk_read_bytes_delta")} for w in waves]}, indent=2))
    finally:
        stop.set()
        mon.join(timeout=2)
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


if __name__ == "__main__":
    main()
