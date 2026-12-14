#!/usr/bin/env python3
"""Concurrent OpenAI-compatible benchmark for the Phase14 Ready profile.

One model load and one llama-server process are used for each concurrency level.
Requests start behind a thread barrier, carry independent sentinel IDs, stream to
per-request JSONL files, and count only final accepted completion tokens.
"""

import argparse
import csv
import json
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

from streaming import assert_port_free, redact_command, stream_chat

from benchmark_server import (
    get_metrics,
    median,
    process_rss_bytes,
    terminate_process_tree,
    wait_ready,
)


def http_json(url, headers=None, timeout=10):
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def launch_server(args, parallel, total_context):
    cmd = [
        str(args.server_exe),
        "-m", str(args.target_model),
        "-c", str(total_context),
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "--parallel", str(parallel),
        "--cont-batching",
        "--metrics",
        "-t", str(args.threads),
        "-ngl", str(args.gpu_layers),
        "--lazy-mode", str(args.lazy_mode),
        "--load-mode", "mmap",
        "--reasoning", str(args.reasoning),
    ]
    if args.api_key:
        cmd += ["--api-key", args.api_key]
    if args.cpu_moe:
        cmd.append("-cmoe")
    if args.moe_cache_mib > 0:
        cmd += ["--moe-cache-mib", str(args.moe_cache_mib), "--moe-cache-cpu-share", str(args.moe_cache_cpu_share)]
    if args.mmproj:
        cmd += ["--mmproj", str(args.mmproj)]
    if args.enable_spec:
        if args.spec_type != "draft-mtp" and not args.draft_model:
            raise RuntimeError("--enable-spec requires --draft-model unless using integrated draft-mtp")
        if args.draft_model:
            cmd += ["-md", str(args.draft_model), "-ngld", str(args.draft_gpu_layers)]
        cmd += [
            "--spec-type", args.spec_type,
            "--spec-draft-n-max", str(args.draft_width),
        ]
    assert_port_free("127.0.0.1", args.port)
    log_path = args.output_dir / f"server_parallel{parallel}.log"
    log = open(log_path, "wb")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    return proc, log, log_path, cmd


def run_one(base, payload, api_key, timeout):
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
    return stream_chat(base + "/v1/chat/completions", payload, timeout, headers=headers)


def run_level(args, parallel):
    base = f"http://127.0.0.1:{args.port}"
    total_context = parallel * args.context_per_slot
    proc, log, server_log, cmd = launch_server(args, parallel, total_context)
    level_dir = args.output_dir / f"n{parallel}"
    level_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    request_records = []
    errors = []
    peak_rss = process_rss_bytes(proc.pid) or 0
    try:
        wait_ready(base, proc, args.startup_timeout)
        peak_rss = max(peak_rss, process_rss_bytes(proc.pid) or 0)

        for repeat in range(args.repeats):
            barrier = threading.Barrier(parallel)
            lock = threading.Lock()
            repeat_records = []
            repeat_errors = []
            before_metrics = get_metrics(base)
            batch_zero = time.perf_counter()

            def worker(idx, repeat=repeat, barrier=barrier):
                sentinel = f"QX{parallel}{idx}{repeat}"
                prompt = (
                    f"Reply with exactly this token first: {sentinel}. "
                    "Then write one very short sentence about compression. Do not output any other token of the same form."
                )
                payload = {
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": args.max_tokens,
                    "temperature": 0.0,
                    "top_k": 1,
                    "stream": False,
                    "cache_prompt": False,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                try:
                    barrier.wait(timeout=120)
                    t0 = time.perf_counter()
                    data, text, ttft, intervals, wall = run_one(base, payload, args.api_key, args.request_timeout)
                    usage = data.get("usage") or {}
                    timings = data.get("timings") or {}
                    finish = ((data.get("choices") or [data.get("last_choice", {})])[0].get("finish_reason"))
                    completion_tokens = int(usage.get("completion_tokens") or timings.get("predicted_n") or 0)
                    prompt_tokens = int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0)
                    rec = {
                        "concurrency": parallel,
                        "repeat": repeat,
                        "thermal_state": "cold_server" if repeat == 0 else "warm_server",
                        "request_index": idx,
                        "sentinel": sentinel,
                        "start_offset_seconds": t0 - batch_zero,
                        "wall_seconds": wall,
                        "ttft_seconds": ttft,
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens_accepted_output": completion_tokens,
                        "finish_reason": finish,
                        "text": text,
                        "reasoning_chars": len(data.get("reasoning_content", "")),
                        "sentinel_present": sentinel in text or sentinel in data.get("reasoning_content", ""),
                        "client_output_event_p50_seconds": median(intervals),
                        "client_output_event_p95_seconds": sorted(intervals)[min(len(intervals) - 1, int(len(intervals) * 0.95))] if intervals else None,
                    }
                    out_file = level_dir / f"request_r{repeat}_{idx}.jsonl"
                    out_file.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
                    with lock:
                        repeat_records.append(rec)
                except Exception as e:
                    with lock:
                        repeat_errors.append({"concurrency": parallel, "repeat": repeat, "request_index": idx, "error": repr(e)})

            threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(parallel)]
            level_t0 = time.perf_counter()
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=args.request_timeout + 180)
                if t.is_alive():
                    repeat_errors.append({"concurrency": parallel, "repeat": repeat, "request_index": None, "error": "request thread timeout"})
            level_wall = time.perf_counter() - level_t0
            after_metrics = get_metrics(base)
            rss = process_rss_bytes(proc.pid)
            if rss:
                peak_rss = max(peak_rss, rss)

            completed = len(repeat_records)
            total_completion = sum(r["completion_tokens_accepted_output"] for r in repeat_records)
            total_prompt = sum(r["prompt_tokens"] for r in repeat_records)
            ttfts = sorted(r["ttft_seconds"] for r in repeat_records if r["ttft_seconds"] is not None)
            walls = sorted(r["wall_seconds"] for r in repeat_records)
            per_tps = [r["completion_tokens_accepted_output"] / r["wall_seconds"] for r in repeat_records if r["wall_seconds"] > 0]
            predicted_s = after_metrics.get("tokens_predicted_seconds_total", 0.0) - before_metrics.get("tokens_predicted_seconds_total", 0.0)
            accepted_decode_tps = total_completion / predicted_s if predicted_s > 0 else None
            rows.append({
                "concurrency": parallel,
                "repeat": repeat,
                "thermal_state": "cold_server" if repeat == 0 else "warm_server",
                "total_context": total_context,
                "context_per_slot": args.context_per_slot,
                "active_slots_configured": parallel,
                "requests_started": parallel,
                "requests_completed": completed,
                "requests_errored": len(repeat_errors),
                "wall_seconds_barrier_to_last_completion": level_wall,
                "total_prompt_tokens": total_prompt,
                "total_completion_tokens_accepted_output": total_completion,
                "aggregate_accepted_output_tokens_per_second_end_to_end": total_completion / level_wall if level_wall > 0 else None,
                "aggregate_accepted_output_tokens_per_second_server_decode": accepted_decode_tps,
                "per_request_tps_min": min(per_tps) if per_tps else None,
                "per_request_tps_avg": sum(per_tps) / len(per_tps) if per_tps else None,
                "per_request_tps_max": max(per_tps) if per_tps else None,
                "ttft_p50_seconds": median(ttfts),
                "ttft_p95_seconds": ttfts[min(len(ttfts) - 1, int(len(ttfts) * 0.95))] if ttfts else None,
                "completion_latency_p50_seconds": median(walls),
                "completion_latency_p95_seconds": walls[min(len(walls) - 1, int(len(walls) * 0.95))] if walls else None,
                "peak_process_rss_bytes_observed": peak_rss or None,
                "server_log": str(server_log),
            })
            request_records.extend(repeat_records)
            errors.extend(repeat_errors)
    finally:
        terminate_process_tree(proc)
        log.close()

    sentinel_set = [r["sentinel"] for r in request_records]
    foreign = []
    missing = []
    for r in request_records:
        combined = (r.get("text") or "")
        others = [s for s in sentinel_set if s != r["sentinel"] and s in combined]
        if others:
            foreign.append({"request_index": r["request_index"], "repeat": r["repeat"], "foreign_sentinels": others})
        if not r.get("sentinel_present"):
            missing.append({"request_index": r["request_index"], "repeat": r["repeat"], "sentinel": r["sentinel"]})
    expected = parallel * args.repeats
    isolation = {
        "schema": "qwen4boom.phase14.parallel_isolation.v1",
        "concurrency": parallel,
        "repeats": args.repeats,
        "requests_completed": len(request_records),
        "requests_expected": expected,
        "errors": errors,
        "foreign_sentinel_leaks": foreign,
        "missing_own_sentinel": missing,
        "status": "PASS" if not errors and len(request_records) == expected and not foreign and not missing else "FAIL_OR_INCOMPLETE",
        "evidence_boundary": "sentinel isolation detects obvious output cross-talk; it is not a cryptographic proof of state independence",
    }
    return rows, request_records, isolation, errors, cmd


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-exe", required=True)
    ap.add_argument("--target-model", required=True)
    ap.add_argument("--draft-model")
    ap.add_argument("--mmproj")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--port", type=int, default=9941)
    ap.add_argument("--parallel-levels", default="1,2,4,8,10")
    ap.add_argument("--context-per-slot", type=int, default=2048)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--gpu-layers", default="0")
    ap.add_argument("--draft-gpu-layers", default="0")
    ap.add_argument("--draft-width", type=int, default=1)
    ap.add_argument("--spec-type", default="draft-mtp")
    ap.add_argument("--enable-spec", action="store_true", help="opt-in experimental speculative MTP; exact-sequence compliance is not guaranteed")
    ap.add_argument("--cpu-moe", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--moe-cache-mib", type=int, default=0)
    ap.add_argument("--moe-cache-cpu-share", type=float, default=0.0)
    ap.add_argument("--lazy-mode", choices=["on", "auto", "off"], default="on")
    ap.add_argument("--reasoning", default="off")
    ap.add_argument("--max-tokens", type=int, default=24)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--api-key")
    ap.add_argument("--startup-timeout", type=float, default=300)
    ap.add_argument("--request-timeout", type=float, default=600)
    args = ap.parse_args(argv)
    if args.context_per_slot < 256:
        raise RuntimeError("--context-per-slot must be at least 256")
    if args.repeats < 1:
        raise RuntimeError("--repeats must be at least 1")
    args.output_dir = Path(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    levels = [int(x.strip()) for x in args.parallel_levels.split(",") if x.strip()]
    rows = []
    all_requests = []
    isolations = []
    commands = []
    for n in levels:
        try:
            r, reqs, isolation, errors, cmd = run_level(args, n)
            rows.extend(r)
            all_requests.extend(reqs)
            isolations.append(isolation)
            commands.append({"concurrency": n, "command": redact_command(cmd)})
        except Exception as e:
            rows.append({
                "concurrency": n,
                "repeat": 0,
                "thermal_state": "cold_server",
                "total_context": n * args.context_per_slot,
                "context_per_slot": args.context_per_slot,
                "active_slots_configured": n,
                "requests_started": n,
                "requests_completed": 0,
                "requests_errored": n,
                "error": repr(e),
            })
            isolations.append({
                "schema": "qwen4boom.phase14.parallel_isolation.v1",
                "concurrency": n,
                "repeats": args.repeats,
                "requests_completed": 0,
                "requests_expected": n * args.repeats,
                "errors": [{"concurrency": n, "error": repr(e)}],
                "foreign_sentinel_leaks": [],
                "missing_own_sentinel": [],
                "status": "FAIL_OR_INCOMPLETE",
                "evidence_boundary": "level failed before completion; later levels still ran instead of hiding the failure",
            })
            commands.append({"concurrency": n, "command": [], "launch_error": repr(e)})

    bench_csv = args.output_dir / "PARALLEL_BENCH.csv"
    fieldnames = sorted({k for row in rows for k in row})
    with open(bench_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    with open(args.output_dir / "PARALLEL_REQUESTS.jsonl", "w", encoding="utf-8") as f:
        for rec in all_requests:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    summary = {
        "schema": "qwen4boom.phase14.parallel_isolation.v1",
        "status": "PASS" if all(x["status"] == "PASS" for x in isolations) else "FAIL_OR_INCOMPLETE",
        "levels": isolations,
        "commands": commands,
        "speculative_enabled": bool(args.enable_spec),
        "spec_default_reason": "speculative MTP is opt-in because exact token-sequence identity is not guaranteed",
        "parallel10_pass": any(x["concurrency"] == 10 and x["status"] == "PASS" for x in isolations),
    }
    (args.output_dir / "PARALLEL_ISOLATION.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    mem_csv = args.output_dir / "MEMORY_TRACE.csv"
    with open(mem_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["concurrency", "context_per_slot", "total_context", "peak_process_rss_bytes_observed", "requests_completed", "requests_errored"])
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k) for k in w.fieldnames})
    print(json.dumps({"status": summary["status"], "bench_csv": str(bench_csv), "parallel10_pass": summary["parallel10_pass"]}, ensure_ascii=False))
    return 0 if summary["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
