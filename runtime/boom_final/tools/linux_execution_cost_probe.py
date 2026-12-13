#!/usr/bin/env python3
"""Linux llama-server execution-cost probe with prefill/decode IO split.

Diagnostic harness only. It measures final accepted completion tokens; it never
counts rejected speculative draft tokens.
"""
import argparse
import hashlib
import json
import os
import subprocess
import threading
import time
import urllib.request
from pathlib import Path


def read_pid_io(pid):
    out = {}
    try:
        for line in open(f"/proc/{pid}/io"):
            key, val = line.split(":", 1)
            out[key.strip()] = int(val.strip())
    except Exception:
        pass
    return out


def read_pid_status(pid):
    out = {}
    keys = ("VmRSS:", "VmHWM:", "VmSize:", "RssAnon:", "RssFile:", "RssShmem:", "VmSwap:")
    try:
        for line in open(f"/proc/{pid}/status"):
            if line.startswith(keys):
                out[line.split(":")[0] + "_bytes"] = int(line.split()[1]) * 1024
    except Exception:
        pass
    return out


def read_pid_cpu(pid):
    try:
        data = open(f"/proc/{pid}/stat").read()
        rest = data[data.rfind(")") + 2:].split()
        hz = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
        return {
            "utime_seconds": int(rest[11]) / hz,
            "stime_seconds": int(rest[12]) / hz,
            "total_seconds": (int(rest[11]) + int(rest[12])) / hz,
        }
    except Exception:
        return {}


def delta_cpu(after, before):
    if not after or not before:
        return {}
    return {
        "utime_seconds": after["utime_seconds"] - before["utime_seconds"],
        "stime_seconds": after["stime_seconds"] - before["stime_seconds"],
        "total_seconds": after["total_seconds"] - before["total_seconds"],
    }


def disk_key_for_path(path):
    try:
        st = os.stat(path)
        return os.major(st.st_dev), os.minor(st.st_dev)
    except Exception:
        return None


def read_diskstats(key):
    if key is None:
        return {}
    try:
        for line in open("/proc/diskstats"):
            f = line.split()
            if int(f[0]) == key[0] and int(f[1]) == key[1]:
                return {
                    "device": f[2],
                    "major": key[0],
                    "minor": key[1],
                    "reads_completed": int(f[3]),
                    "read_sectors": int(f[5]),
                    "read_bytes": int(f[5]) * 512,
                    "write_sectors": int(f[9]),
                    "write_bytes": int(f[9]) * 512,
                }
    except Exception:
        pass
    return {"major": key[0], "minor": key[1], "error": "device not found in /proc/diskstats"}


def delta_counter(after, before, keys):
    out = {}
    for key in keys:
        if key in after and key in before:
            out[key + "_delta"] = after[key] - before[key]
    return out


def gpu_memory(pid):
    result = {"available": False}
    try:
        total = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL, timeout=2).strip()
        if total:
            name, mem_total, mem_used, util = [x.strip() for x in total.splitlines()[0].split(",")]
            result.update({
                "available": True,
                "gpu_name": name,
                "gpu_memory_total_mib": int(mem_total),
                "gpu_memory_used_mib": int(mem_used),
                "gpu_utilization_percent": int(util),
            })
        rows = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL, timeout=2).strip()
        used = 0
        found = False
        for row in rows.splitlines():
            parts = [x.strip() for x in row.split(",")]
            if len(parts) >= 2 and int(parts[0]) == pid:
                used += int(parts[1])
                found = True
        result["process_gpu_memory_mib"] = used if found else 0
    except Exception as exc:
        result["error"] = str(exc)
    return result


def snapshot(pid, disk_key):
    return {
        "time": time.perf_counter(),
        "io": read_pid_io(pid),
        "status": read_pid_status(pid),
        "cpu": read_pid_cpu(pid),
        "disk": read_diskstats(disk_key),
        "gpu": gpu_memory(pid),
    }


def diff_snap(after, before):
    out = {
        "wall_seconds": after["time"] - before["time"],
        "process_io": delta_counter(after["io"], before["io"], ["rchar", "wchar", "read_bytes", "write_bytes"]),
        "cpu": delta_cpu(after["cpu"], before["cpu"]),
        "disk": delta_counter(after["disk"], before["disk"], ["reads_completed", "read_sectors", "read_bytes", "write_sectors", "write_bytes"]),
    }
    cpu_total = out["cpu"].get("total_seconds")
    if cpu_total is not None and out["wall_seconds"] > 0:
        out["cpu"]["average_physical_core_equivalent"] = cpu_total / out["wall_seconds"]
    for key in ("VmRSS_bytes", "RssAnon_bytes", "RssFile_bytes"):
        if key in after["status"]:
            out[key + "_end"] = after["status"][key]
    return out


def wait_health(base, proc, timeout):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited rc={proc.returncode}")
        try:
            with urllib.request.urlopen(base + "/health", timeout=2) as res:
                if res.status == 200:
                    return time.perf_counter() - t0
        except Exception:
            time.sleep(0.3)
    raise TimeoutError("server startup timeout")


def stream_completion(base, prompt, max_tokens, timeout, on_first_content=None):
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "top_k": 1,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft = None
    pieces = []
    usage = {}
    timings = {}
    finish = None
    with urllib.request.urlopen(req, timeout=timeout) as res:
        for raw in res:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("timings"):
                timings = obj["timings"]
            for choice in obj.get("choices") or []:
                piece = (choice.get("delta") or {}).get("content")
                if piece:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                        if on_first_content:
                            on_first_content()
                    pieces.append(piece)
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
    wall = time.perf_counter() - t0
    completion = int(usage.get("completion_tokens") or 0)
    return {
        "wall_seconds": wall,
        "ttft_seconds": ttft,
        "decode_seconds_after_ttft": wall - ttft if ttft is not None else None,
        "completion_tokens": completion,
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "accepted_output_tokens_per_second": completion / wall if wall and completion else None,
        "accepted_output_tokens_per_second_after_ttft": completion / (wall - ttft) if ttft and wall > ttft and completion else None,
        "finish_reason": finish,
        "server_timings": timings,
        "content_sha256": hashlib.sha256("".join(pieces).encode()).hexdigest(),
        "content_chars": len("".join(pieces)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-exe", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--port", type=int, default=9971)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--context", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--ubatch", type=int, default=8)
    ap.add_argument("--gpu-layers", default="all")
    ap.add_argument("--moe-cache-mib", type=int, default=1024)
    ap.add_argument("--moe-cache-cpu-share", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--prompt", default="Write a complete Python program that parses a small arithmetic expression language, evaluates it, and includes concise comments explaining the parser. Continue until the implementation is complete.")
    ap.add_argument("--startup-timeout", type=float, default=900)
    ap.add_argument("--request-timeout", type=float, default=1800)
    ap.add_argument("--sample-interval", type=float, default=0.1)
    ap.add_argument("--extra-server-arg", action="append", default=[])
    args = ap.parse_args()

    cmd = [
        args.server_exe, "-m", args.model,
        "-c", str(args.context), "-b", str(args.batch), "-ub", str(args.ubatch),
        "--host", "127.0.0.1", "--port", str(args.port),
        "--parallel", "1", "--cont-batching", "--jinja",
        "-t", str(args.threads), "-ngl", str(args.gpu_layers),
        "--lazy-mode", "on", "--load-mode", "dio", "--reasoning", "off",
        "-cmoe", "--moe-cache-mib", str(args.moe_cache_mib),
        "--moe-cache-cpu-share", str(args.moe_cache_cpu_share),
    ] + list(args.extra_server_arg)

    env = os.environ.copy()
    env["LLAMA_BOOM_STREAM_EXPERTS"] = "1"
    env["LLAMA_BOOM_IO_FAIL_CLOSED"] = "1"
    env.setdefault("LLAMA_BOOM_IO_LEDGER", args.output + ".load-ledger.json")

    disk_key = disk_key_for_path(args.model)
    log_path = Path(args.output + ".server.log")
    with log_path.open("wb") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        base = f"http://127.0.0.1:{args.port}"
        stop = threading.Event()
        samples = []
        monitor_pid = proc.pid

        def monitor():
            while not stop.is_set():
                s = snapshot(monitor_pid, disk_key)
                s["relative_seconds"] = s["time"] - monitor.t0
                samples.append(s)
                stop.wait(args.sample_interval)

        monitor.t0 = time.perf_counter()
        thread = threading.Thread(target=monitor, daemon=True)
        thread.start()
        try:
            spawn = snapshot(proc.pid, disk_key)
            startup_seconds = wait_health(base, proc, args.startup_timeout)
            ready = snapshot(proc.pid, disk_key)
            startup = diff_snap(ready, spawn)

            request_start = snapshot(proc.pid, disk_key)
            ttft_box = {}

            def first_content():
                ttft_box["snapshot"] = snapshot(proc.pid, disk_key)

            result = stream_completion(base, args.prompt, args.max_tokens, args.request_timeout, first_content)
            request_end = snapshot(proc.pid, disk_key)
            ttft_snap = ttft_box.get("snapshot", request_end)
            prefill = diff_snap(ttft_snap, request_start)
            decode = diff_snap(request_end, ttft_snap)
            total = diff_snap(request_end, request_start)

            def peaks():
                out = {}
                for path, key in [
                    ("status", "VmRSS_bytes"), ("status", "VmHWM_bytes"),
                    ("status", "RssAnon_bytes"), ("status", "RssFile_bytes"),
                ]:
                    vals = [s.get(path, {}).get(key) for s in samples if s.get(path, {}).get(key) is not None]
                    out["max_" + key] = max(vals) if vals else None
                vals = [s.get("gpu", {}).get("process_gpu_memory_mib") for s in samples if s.get("gpu", {}).get("process_gpu_memory_mib") is not None]
                out["max_process_gpu_memory_mib"] = max(vals) if vals else None
                vals = [s.get("gpu", {}).get("gpu_memory_used_mib") for s in samples if s.get("gpu", {}).get("gpu_memory_used_mib") is not None]
                out["max_total_gpu_memory_used_mib"] = max(vals) if vals else None
                return out

            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)

            packed_ple = None
            try:
                import re
                log_text = log_path.read_text(errors="replace")
                matches = re.findall(r"packed PLE direct-I/O reads: logical (\d+) B, system requests (\d+) B, syscalls (\d+), alignment padding (\d+) B, stage peak (\d+) B", log_text)
                if matches:
                    vals = [int(v) for v in matches[-1]]
                    packed_ple = {
                        "logical_read_bytes": vals[0],
                        "system_read_request_bytes": vals[1],
                        "read_syscalls": vals[2],
                        "alignment_padding_bytes": vals[3],
                        "stage_allocated_peak_bytes": vals[4],
                        "boundary": "packed PLE direct-I/O file stats include header/q2-id initialization and row reads; process IO counters remain the total-system measurement",
                    }
            except Exception:
                pass

            out = {
                "schema": "qwen4boom.linux-execution-cost-probe.v1",
                "status": "PASS" if result["finish_reason"] else "INCOMPLETE",
                "non_target_boundary": "Linux cloud measurement only; not Windows/RX570 target evidence.",
                "server_cmd": cmd,
                "environment": {
                    "LLAMA_BOOM_STREAM_EXPERTS": env.get("LLAMA_BOOM_STREAM_EXPERTS"),
                    "LLAMA_BOOM_IO_FAIL_CLOSED": env.get("LLAMA_BOOM_IO_FAIL_CLOSED"),
                    "LLAMA_BOOM_IO_LEDGER": env.get("LLAMA_BOOM_IO_LEDGER"),
                    "LLAMA_BOOM_PLE_DIRECT_ROWS": env.get("LLAMA_BOOM_PLE_DIRECT_ROWS") or "auto-on-because-fail-closed",
                    "GGML_VK_DISABLE_INTEGER_DOT_PRODUCT": env.get("GGML_VK_DISABLE_INTEGER_DOT_PRODUCT"),
                    "GGML_VK_DISABLE_COOPMAT": env.get("GGML_VK_DISABLE_COOPMAT"),
                    "GGML_VK_DISABLE_COOPMAT2": env.get("GGML_VK_DISABLE_COOPMAT2"),
                    "GGML_VK_DISABLE_BFLOAT16": env.get("GGML_VK_DISABLE_BFLOAT16"),
                    "GGML_VK_DISABLE_F16": env.get("GGML_VK_DISABLE_F16"),
                    "GGML_VK_BATCH_INVARIANT_MM": env.get("GGML_VK_BATCH_INVARIANT_MM"),
                    "GGML_VK_FORCE_MUL_MAT_VEC_ID": env.get("GGML_VK_FORCE_MUL_MAT_VEC_ID"),
                    "GGML_VK_DISABLE_FA_SPLIT_K": env.get("GGML_VK_DISABLE_FA_SPLIT_K"),
                    "GGML_VK_FA_FIXED_SPLIT_K": env.get("GGML_VK_FA_FIXED_SPLIT_K"),
                    "GGML_CPU_DISABLE_REPACK": env.get("GGML_CPU_DISABLE_REPACK"),
                    "GGML_CPU_DISABLE_TILED_MMID": env.get("GGML_CPU_DISABLE_TILED_MMID"),
                    "GGML_CPU_DISABLE_TILED_MM": env.get("GGML_CPU_DISABLE_TILED_MM"),
                    "GGML_CPU_DISABLE_LLAMAFILE": env.get("GGML_CPU_DISABLE_LLAMAFILE"),
                    "GGML_CPU_DISABLE_TILED_FA": env.get("GGML_CPU_DISABLE_TILED_FA"),
                },
                "model": args.model,
                "model_sha256_expected": "1eeb047f7adc29e99b0aa609996904bfe68800c837455e2fa9290c3f5c6e60e1",
                "startup_seconds": startup_seconds,
                "startup_cost": startup,
                "request": result,
                "phase_costs": {
                    "prefill_until_first_content": prefill,
                    "decode_after_first_content": decode,
                    "total_request": total,
                },
                "resource_peaks": peaks(),
                "packed_ple_direct_io": packed_ple,
                "server_exit_rc": proc.poll(),
                "monitor_samples": len(samples),
                "counter_semantics": {
                    "rchar": "logical bytes returned by read-like syscalls, including cache hits",
                    "read_bytes": "Linux per-process storage-attributed block-layer bytes; O_DIRECT expert reads should be counted here, but this is not a device-wide physical counter",
                    "disk_read_bytes": "whole block-device counter for the device backing the model path; upper-bound workload signal and may include unrelated traffic",
                    "accepted_tokens": "final completion_tokens only; rejected draft tokens are never counted",
                    "prefill_boundary": "client-observed first content byte/TTFT, so it includes HTTP/queueing overhead; server_timings gives model-side detail",
                },
                "server_log": str(log_path),
            }
            Path(args.output).write_text(json.dumps(out, indent=2) + "\n")
            print(json.dumps({
                "status": out["status"],
                "completion_tokens": result["completion_tokens"],
                "ttft_seconds": result["ttft_seconds"],
                "wall_seconds": result["wall_seconds"],
                "accepted_output_tokens_per_second_after_ttft": result["accepted_output_tokens_per_second_after_ttft"],
                "prefill_read_bytes": prefill["process_io"].get("read_bytes_delta"),
                "decode_read_bytes": decode["process_io"].get("read_bytes_delta"),
                "prefill_disk_read_bytes": prefill["disk"].get("read_bytes_delta"),
                "decode_disk_read_bytes": decode["disk"].get("read_bytes_delta"),
            }, indent=2))
        finally:
            stop.set()
            thread.join(timeout=2)
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)


if __name__ == "__main__":
    main()
