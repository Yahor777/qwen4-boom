#!/usr/bin/env python3
"""Local llama-server benchmark driver for Qwen4/DFlash2 integration.

Uses only local HTTP inference after the server starts. It reports final
completion tokens only; rejected draft tokens are never counted as output.
"""

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

try:
    import psutil  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    psutil = None


def http_json(url, payload=None, timeout=30):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def http_text(url, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="replace")


def wait_ready(base, proc, timeout_s):
    deadline = time.time() + timeout_s
    last = None
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with code {proc.returncode}; see server log")
        try:
            x = http_json(base + "/health", timeout=2)
            if x.get("status") in ("ok", "ready") or x.get("status") == "success":
                return
        except Exception as e:
            last = e
        time.sleep(0.5)
    raise RuntimeError(f"server did not become ready: {last}")


def parse_metrics(text):
    out = {}
    for line in text.splitlines():
        m = re.match(r"llamacpp:([A-Za-z0-9_]+)(?:\{[^}]*\})?\s+([0-9.eE+-]+)$", line.strip())
        if m:
            try:
                out[m.group(1)] = float(m.group(2))
            except ValueError:
                pass
    return out


def stream_chat(url, payload, timeout):
    """Run one streaming chat request and return (final_data, text, ttft_s, event_intervals, wall_s)."""
    wire = dict(payload)
    wire["stream"] = True
    wire.setdefault("stream_options", {"include_usage": True})
    data = json.dumps(wire).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    first_content_s = None
    last_content_t = None
    intervals = []
    text_parts = []
    reasoning_parts = []
    final = {}
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                obj = json.loads(body)
            except json.JSONDecodeError:
                continue
            final.update({k: v for k, v in obj.items() if k in ("usage", "timings", "model", "created")})
            now = time.perf_counter()
            content = ""
            reasoning = ""
            choices = obj.get("choices") or []
            if choices:
                choice = choices[0]
                delta = choice.get("delta")
                if isinstance(delta, dict):
                    if isinstance(delta.get("content"), str):
                        content = delta["content"]
                    if isinstance(delta.get("reasoning_content"), str):
                        reasoning = delta["reasoning_content"]
                elif isinstance(choice.get("text"), str):
                    content = choice["text"]
                elif isinstance(choice.get("message"), dict) and isinstance(choice["message"].get("content"), str):
                    content = choice["message"]["content"]
            if content or reasoning:
                if first_content_s is None:
                    first_content_s = now - started
                if last_content_t is not None:
                    intervals.append(now - last_content_t)
                last_content_t = now
                if content:
                    text_parts.append(content)
                if reasoning:
                    reasoning_parts.append(reasoning)
            if isinstance(obj.get("choices"), list) and obj["choices"]:
                final["last_choice"] = obj["choices"][0]
    final["reasoning_content"] = "".join(reasoning_parts)
    wall_s = time.perf_counter() - started
    return final, "".join(text_parts), first_content_s, intervals, wall_s


def output_sequence_for_prefix(output):
    seq = "\x00R\x00" + output.get("reasoning_content", "")
    if output.get("text") or output.get("finish_reason") == "stop":
        seq += "\x00A\x00" + output.get("text", "")
    return seq


def response_text(data):
    choices = data.get("choices") or []
    if not choices:
        return ""
    choice = choices[0]
    message = choice.get("message")
    if isinstance(message, dict) and isinstance(message.get("content"), str):
        return message["content"]
    if isinstance(choice.get("text"), str):
        return choice["text"]
    return ""


def get_metrics(base):
    try:
        return parse_metrics(http_text(base + "/metrics", timeout=5))
    except Exception:
        return {}


def windows_process_rss_bytes(pid):
    if os.name != "nt":
        return None
    try:
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return None
        try:
            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return None
            return int(counters.WorkingSetSize)
        finally:
            kernel32.CloseHandle(handle)
    except Exception:
        return None


def proc_status_rss_bytes(pid):
    try:
        with open(f"/proc/{pid}/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except Exception:
        pass
    return None


def process_rss_bytes(pid):
    if psutil is not None:
        try:
            p = psutil.Process(pid)
            total = p.memory_info().rss
            for child in p.children(recursive=True):
                try:
                    total += child.memory_info().rss
                except Exception:
                    pass
            return total
        except Exception:
            pass
    return windows_process_rss_bytes(pid) or proc_status_rss_bytes(pid)


def terminate_process_tree(proc):
    if proc.poll() is not None:
        return
    if psutil is not None:
        try:
            parent = psutil.Process(proc.pid)
            for child in parent.children(recursive=True):
                child.terminate()
            parent.terminate()
            try:
                parent.wait(10)
            except psutil.TimeoutExpired:
                parent.kill()
            return
        except Exception:
            pass
    proc.terminate()
    try:
        proc.wait(10)
    except subprocess.TimeoutExpired:
        proc.kill()


def launch_server(args, speculative):
    cmd = [
        str(args.server_exe),
        "-m", str(args.target_model),
        "-c", str(args.context),
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "--parallel", "1",
        "--metrics",
        "-t", str(args.threads),
        "-ngl", str(args.gpu_layers),
        "--lazy-mode", str(args.lazy_mode),
        "--load-mode", "mmap",
        "--reasoning-effort", str(args.reasoning_effort),
    ]
    if args.cpu_moe:
        cmd.append("-cmoe")
    if args.moe_cache_mib > 0:
        cmd += ["--moe-cache-mib", str(args.moe_cache_mib), "--moe-cache-cpu-share", str(args.moe_cache_cpu_share)]
    if args.mmproj:
        cmd += ["--mmproj", str(args.mmproj)]
    if speculative:
        cmd += [
            "-md", str(args.draft_model),
            "--spec-type", "draft-dflash2",
            "--spec-draft-n-max", str(args.draft_width),
            "-ngld", str(args.draft_gpu_layers),
        ]
    log_path = args.output_dir / ("server_speculative.log" if speculative else "server_baseline.log")
    log = open(log_path, "wb")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    return proc, log, log_path, cmd


def run_mode(args, speculative):
    mode = "speculative" if speculative else "baseline"
    base = f"http://127.0.0.1:{args.port}"
    proc, log, server_log, cmd = launch_server(args, speculative)
    rows = []
    outputs = []
    peak_rss = process_rss_bytes(proc.pid) or 0
    try:
        wait_ready(base, proc, args.startup_timeout)
        peak_rss = max(peak_rss, process_rss_bytes(proc.pid) or 0)
        for run in range(args.runs):
            before = get_metrics(base)
            prompt_unit = args.prompt.replace("{run}", str(run))
            prompt = "\n".join([prompt_unit] * args.prompt_repeat)
            if args.prompt_repeat > 1:
                prompt += "\nAnswer the final question concisely."
            payload = {
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": args.max_tokens,
                "temperature": args.temperature,
                "top_k": 1 if args.greedy else 40,
                "stream": False,
                "cache_prompt": False,
            }
            data, text, ttft_s, output_event_intervals, wall_s = stream_chat(base + "/v1/chat/completions", payload, args.request_timeout)
            after = get_metrics(base)
            rss = process_rss_bytes(proc.pid)
            if rss:
                peak_rss = max(peak_rss, rss)
            usage = data.get("usage") or {}
            timings = data.get("timings") or {}
            if not text:
                text = response_text(data)
            finish_reason = ((data.get("choices") or [data.get("last_choice", {})])[0].get("finish_reason"))
            outputs.append({"run": run, "prompt_unit": prompt_unit, "prompt_repeat": args.prompt_repeat, "text": text, "reasoning_content": data.get("reasoning_content", ""), "finish_reason": finish_reason})
            metric_prompt_tokens = after.get("prompt_tokens_total", 0.0) - before.get("prompt_tokens_total", 0.0)
            metric_pred_tokens = after.get("tokens_predicted_total", 0.0) - before.get("tokens_predicted_total", 0.0)
            metric_prompt_s = after.get("prompt_seconds_total", 0.0) - before.get("prompt_seconds_total", 0.0)
            metric_pred_s = after.get("tokens_predicted_seconds_total", 0.0) - before.get("tokens_predicted_seconds_total", 0.0)
            completion_tokens = int(usage.get("completion_tokens") or timings.get("predicted_n") or metric_pred_tokens or 0)
            prompt_tokens = int(usage.get("prompt_tokens") or timings.get("prompt_n") or metric_prompt_tokens or 0)
            metric_draft_tokens = after.get("spec_decode_num_draft_tokens_total", 0.0) - before.get("spec_decode_num_draft_tokens_total", 0.0)
            metric_accepted_draft = after.get("spec_decode_num_accepted_tokens_total", 0.0) - before.get("spec_decode_num_accepted_tokens_total", 0.0)
            draft_tokens = int(metric_draft_tokens or timings.get("draft_n") or 0)
            accepted_draft = int(metric_accepted_draft or timings.get("draft_n_accepted") or 0)
            verif_steps = after.get("spec_decode_num_drafts_total", 0.0) - before.get("spec_decode_num_drafts_total", 0.0)
            predicted_ms = float(timings.get("predicted_ms") or 0.0)
            prompt_ms = float(timings.get("prompt_ms") or 0.0)
            if predicted_ms <= 0 and metric_pred_s > 0:
                predicted_ms = metric_pred_s * 1000.0
            if prompt_ms <= 0 and metric_prompt_s > 0:
                prompt_ms = metric_prompt_s * 1000.0
            decode_output_tokens = max(completion_tokens - 1, 0)
            accepted_output_tps = decode_output_tokens / (predicted_ms / 1000.0) if predicted_ms > 0 else None
            whole_request_output_tps = completion_tokens / wall_s if wall_s > 0 else None
            sorted_intervals = sorted(output_event_intervals)
            p50_step = median(sorted_intervals)
            p95_step = sorted_intervals[min(len(sorted_intervals) - 1, int(len(sorted_intervals) * 0.95))] if sorted_intervals else None
            rows.append({
                "mode": mode,
                "run": run,
                "wall_seconds": wall_s,
                "ttft_seconds": ttft_s,
                "prompt_tokens": prompt_tokens,
                "completion_tokens_accepted_output": completion_tokens,
                "prompt_ms": prompt_ms or None,
                "predicted_ms": predicted_ms or None,
                "prompt_tokens_per_second": prompt_tokens / (prompt_ms / 1000.0) if prompt_ms > 0 else None,
                "accepted_output_tokens_per_second": accepted_output_tps,
                "output_tokens_per_second_whole_request_client_wall": whole_request_output_tps,
                "draft_tokens_proposed_not_output": draft_tokens or None,
                "draft_tokens_accepted": accepted_draft or None,
                "draft_acceptance_rate": (accepted_draft / draft_tokens) if draft_tokens else None,
                "verification_steps": int(verif_steps) if verif_steps else None,
                "mean_len_upstream_estimate": (1.0 + accepted_draft / verif_steps) if verif_steps else None,
                "mean_accepted_draft_tokens_per_verification_step": (accepted_draft / verif_steps) if verif_steps else None,
                "output_tokens_after_first": decode_output_tokens,
                "client_output_event_p50_seconds": p50_step,
                "client_output_event_p95_seconds": p95_step,
                "finish_reason": finish_reason,
                "server_log": str(server_log),
            })
    finally:
        terminate_process_tree(proc)
        log.close()
    summary = {
        "mode": mode,
        "runs": len(rows),
        "command": cmd,
        "peak_process_rss_bytes_observed": peak_rss or None,
        "peak_vram_bytes": None,
        "peak_vram_status": "NOT_MEASURED_BY_PORTABLE_HARNESS",
        "median_accepted_output_tokens_per_second": median([r["accepted_output_tokens_per_second"] for r in rows if r["accepted_output_tokens_per_second"]]),
        "median_output_tokens_per_second_whole_request_client_wall": median([r["output_tokens_per_second_whole_request_client_wall"] for r in rows if r["output_tokens_per_second_whole_request_client_wall"]]),
        "median_prompt_tokens_per_second": median([r["prompt_tokens_per_second"] for r in rows if r["prompt_tokens_per_second"]]),
        "median_mean_len_upstream_estimate": median([r["mean_len_upstream_estimate"] for r in rows if r["mean_len_upstream_estimate"]]),
        "median_draft_acceptance_rate": median([r["draft_acceptance_rate"] for r in rows if r["draft_acceptance_rate"] is not None]),
    }
    return rows, summary, outputs


def median(xs):
    xs = sorted(xs)
    if not xs:
        return None
    return xs[len(xs) // 2] if len(xs) % 2 else (xs[len(xs)//2 - 1] + xs[len(xs)//2]) / 2


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-exe", required=True)
    ap.add_argument("--target-model", required=True)
    ap.add_argument("--draft-model")
    ap.add_argument("--mmproj")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--port", type=int, default=9931)
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--gpu-layers", default="99")
    ap.add_argument("--draft-gpu-layers", default="99")
    ap.add_argument("--draft-width", type=int, default=8)
    ap.add_argument("--cpu-moe", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--moe-cache-mib", type=int, default=2048)
    ap.add_argument("--moe-cache-cpu-share", type=float, default=0.0)
    ap.add_argument("--lazy-mode", choices=["on", "auto", "off"], default="on")
    ap.add_argument("--reasoning-effort", default="xhigh")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--greedy", action="store_true", default=True)
    ap.add_argument("--prompt", default="Run {run}: explain in detail how a compression algorithm works.")
    ap.add_argument("--prompt-repeat", type=int, default=1, help="repeat the prompt unit for long-context performance inputs; measured prompt_tokens remain authoritative")
    ap.add_argument("--modes", default="baseline,speculative")
    ap.add_argument("--startup-timeout", type=float, default=300)
    ap.add_argument("--request-timeout", type=float, default=600)
    args = ap.parse_args(argv)
    if args.prompt_repeat < 1:
        raise RuntimeError("--prompt-repeat must be at least 1")
    args.output_dir = Path(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    modes = [x.strip() for x in args.modes.split(",") if x.strip()]
    all_rows = []
    summaries = []
    outputs_by_mode = {}
    for mode in modes:
        if mode == "speculative" and not args.draft_model:
            raise RuntimeError("speculative mode requires --draft-model")
        rows, summary, outputs = run_mode(args, mode == "speculative")
        all_rows.extend(rows)
        summaries.append(summary)
        outputs_by_mode[mode] = outputs

    csv_path = args.output_dir / "benchmark_runs.csv"
    fieldnames = sorted({k for row in all_rows for k in row})
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_rows)
    json_path = args.output_dir / "benchmark_summary.json"
    greedy_equivalence = {"status": "NOT_RUN", "mismatches": []}
    if "baseline" in outputs_by_mode and "speculative" in outputs_by_mode:
        mismatches = []
        inconclusive_mismatches = []
        truncated = []
        for b, sp in zip(outputs_by_mode["baseline"], outputs_by_mode["speculative"]):
            if b["run"] != sp["run"]:
                continue
            is_truncated = b.get("finish_reason") != "stop" or sp.get("finish_reason") != "stop"
            if is_truncated:
                truncated.append({"run": b["run"], "baseline_finish_reason": b.get("finish_reason"), "speculative_finish_reason": sp.get("finish_reason")})
            if b["text"] != sp["text"] or b.get("reasoning_content", "") != sp.get("reasoning_content", ""):
                row = {"run": b["run"], "baseline_chars": len(b["text"]), "speculative_chars": len(sp["text"]), "baseline_reasoning_chars": len(b.get("reasoning_content", "")), "speculative_reasoning_chars": len(sp.get("reasoning_content", ""))}
                b_all = output_sequence_for_prefix(b)
                sp_all = output_sequence_for_prefix(sp)
                prefix_only = b_all.startswith(sp_all) or sp_all.startswith(b_all)
                shorter = b if len(b_all) < len(sp_all) else sp
                shorter_stopped = len(b_all) != len(sp_all) and shorter.get("finish_reason") == "stop"
                if is_truncated and prefix_only and not shorter_stopped:
                    inconclusive_mismatches.append(row)
                else:
                    mismatches.append(row)
        status = "FAIL" if mismatches else ("INCONCLUSIVE_TRUNCATED" if truncated or inconclusive_mismatches else "PASS")
        greedy_equivalence = {
            "status": status,
            "mismatches": mismatches,
            "inconclusive_prefix_mismatches": inconclusive_mismatches,
            "truncated_pairs": truncated,
            "note": "exact answer and reasoning_content equality for fixed greedy prompts; prefix-only differences in truncated pairs are inconclusive; numerical logits equivalence is not measured by this harness",
        }
    outputs_path = args.output_dir / "generation_outputs.json"
    with open(outputs_path, "w", encoding="utf-8") as f:
        json.dump(outputs_by_mode, f, indent=2)
        f.write("\n")

    result = {
        "schema_version": "qwen4-boom.rc1-benchmark.v1",
        "created_unix": time.time(),
        "runs_csv": str(csv_path),
        "generation_outputs": str(outputs_path),
        "greedy_equivalence": greedy_equivalence,
        "summaries": summaries,
        "notes": [
            "completion_tokens_accepted_output excludes rejected speculative draft tokens",
            "accepted_output_tokens_per_second excludes the first token because its latency is part of TTFT/prefill and uses server-side generation timing",
            "whole-request client wall throughput is reported separately because SSE chunks are not token boundaries",
            "mean_len_upstream_estimate uses the same 1 + accepted_draft/verification_steps estimator as llama.cpp logs; raw counters are also reported",
            "peak_vram_bytes is null unless a platform-specific external measurement is added",
            "baseline/speculative output equivalence must be checked separately with fixed prompts and greedy decoding",
        ],
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
