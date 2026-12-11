#!/usr/bin/env python3
"""Run llama-server inside temporary Linux cgroup v2 resource caps.

This is a diagnostic strict-cap harness. It measures the actual server process tree
inside a transient systemd scope. It is not Windows/RX570 evidence.
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import urllib.request


def posix_fadvise_dontneed(path: Path):
    libc = ctypes.CDLL(None, use_errno=True)
    fd = os.open(path, os.O_RDONLY)
    try:
        # POSIX_FADV_DONTNEED = 4 on Linux. Offset/len zero means whole file.
        rc = libc.posix_fadvise(fd, 0, 0, 4)
        if rc != 0:
            return {"path": str(path), "status": "FAILED", "errno": rc}
        return {"path": str(path), "status": "REQUESTED_DONTNEED"}
    finally:
        os.close(fd)


def http_json(url, payload, timeout):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def read_keyvals(path: Path):
    out = {}
    try:
        for line in path.read_text().splitlines():
            parts = line.split()
            if not parts:
                continue
            if len(parts) == 1:
                out[parts[0]] = 0
            else:
                out[parts[0]] = int(parts[1])
    except FileNotFoundError:
        pass
    return out


def read_io(path: Path):
    out = {}
    try:
        for line in path.read_text().splitlines():
            parts = line.split(maxsplit=1)
            if len(parts) < 2:
                continue
            dev, rest = parts
            vals = {}
            for item in rest.split():
                if "=" not in item:
                    continue
                k, v = item.split("=", 1)
                vals[k] = int(v)
            out[dev] = vals
    except FileNotFoundError:
        pass
    return out


def cgroup_paths(unit):
    base = Path("/sys/fs/cgroup/system.slice") / (unit + ".scope")
    return {
        "base": base,
        "memory_current": base / "memory.current",
        "memory_peak": base / "memory.peak",
        "memory_stat": base / "memory.stat",
        "io_stat": base / "io.stat",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-exe", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--mmproj")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--port", type=int, default=9960)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--cpus", default="0-1")
    ap.add_argument("--memory-max", type=int, default=2147483648)
    ap.add_argument("--io-bps", type=int, default=100000000)
    ap.add_argument("--device", default="/dev/vda1")
    ap.add_argument("--context", type=int, default=2048)
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--gpu-layers", default="0")
    ap.add_argument("--cpu-moe", action="store_true", help="pass -cmoe: keep MoE expert weights in CPU/host memory")
    ap.add_argument("--moe-cache-mib", type=int, default=0)
    ap.add_argument("--moe-cache-cpu-share", type=float, default=0.0)
    ap.add_argument("--extra-server-arg", action="append", default=[], help="additional raw llama-server argument; repeat for flags with values")
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--startup-timeout", type=float, default=300)
    ap.add_argument("--request-timeout", type=float, default=900)
    ap.add_argument("--prompt", default="Explain in one paragraph how speculative decoding works.")
    ap.add_argument("--cold-cache", action="store_true")
    args = ap.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    evictions = []
    if args.cold_cache:
        for p in [Path(args.model)] + ([Path(args.mmproj)] if args.mmproj else []):
            evictions.append(posix_fadvise_dontneed(p))

    unit = f"qwen4cap{os.getpid()}"
    server_cmd = [
        str(args.server_exe), "-m", str(args.model), "-c", str(args.context),
        "--host", "127.0.0.1", "--port", str(args.port), "--parallel", str(args.parallel),
        "--cont-batching", "--metrics", "--jinja", "-t", str(args.threads),
        "-ngl", str(args.gpu_layers), "--lazy-mode", "on", "--load-mode", "mmap",
        "--reasoning-effort", "off",
    ]
    if args.cpu_moe:
        server_cmd.append("-cmoe")
    if args.moe_cache_mib > 0:
        server_cmd += ["--moe-cache-mib", str(args.moe_cache_mib), "--moe-cache-cpu-share", str(args.moe_cache_cpu_share)]
    if args.mmproj:
        server_cmd += ["--mmproj", str(args.mmproj)]
    server_cmd += list(args.extra_server_arg)
    cmd = [
        "sudo", "systemd-run", "--scope", "--unit", unit,
        "-p", f"MemoryMax={args.memory_max}",
        "-p", f"IOReadBandwidthMax={args.device} {args.io_bps}",
        "-p", f"IOWriteBandwidthMax={args.device} {args.io_bps}",
        "-p", f"AllowedCPUs={args.cpus}",
    ] + server_cmd

    paths = cgroup_paths(unit)
    log_path = out / "server_capped.log"
    samples_path = out / "CAPPED_MEMORY_TRACE.csv"
    log = open(log_path, "wb")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    samples = []
    stop = threading.Event()

    def sampler():
        t0 = time.perf_counter()
        while not stop.is_set():
            mem_current = None
            mem_peak = None
            try:
                mem_current = int(paths["memory_current"].read_text().strip())
            except Exception:
                pass
            try:
                mem_peak = int(paths["memory_peak"].read_text().strip())
            except Exception:
                pass
            stat = read_keyvals(paths["memory_stat"])
            io = read_io(paths["io_stat"])
            iosum = {"rbytes": 0, "wbytes": 0, "rios": 0, "wios": 0}
            for vals in io.values():
                for k in iosum:
                    iosum[k] += vals.get(k, 0)
            samples.append({
                "elapsed_s": time.perf_counter() - t0,
                "memory_current_bytes": mem_current,
                "memory_peak_bytes": mem_peak,
                "anon_bytes": stat.get("anon"),
                "file_bytes": stat.get("file"),
                "kernel_bytes": stat.get("kernel"),
                "slab_bytes": stat.get("slab"),
                "io_rbytes": iosum["rbytes"],
                "io_wbytes": iosum["wbytes"],
                "io_rios": iosum["rios"],
                "io_wios": iosum["wios"],
            })
            time.sleep(0.2)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{args.port}"
    started = time.perf_counter()
    status = "FAIL_OR_BLOCKED"
    result = {"status": "NOT_RUN"}
    startup_s = None
    error = None
    try:
        ready = False
        while time.perf_counter() - started < args.startup_timeout:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited during startup rc={proc.returncode}; see {log_path}")
            try:
                with urllib.request.urlopen(base + "/health", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.5)
        if not ready:
            raise RuntimeError("startup timeout")
        startup_s = time.perf_counter() - started
        payload = {
            "messages": [{"role": "user", "content": args.prompt}],
            "temperature": 0.0, "top_k": 1, "max_tokens": args.max_tokens,
            "stream": False, "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        t0 = time.perf_counter()
        data = http_json(base + "/v1/chat/completions", payload, args.request_timeout)
        wall = time.perf_counter() - t0
        usage = data.get("usage") or {}
        msg = data.get("choices", [{}])[0].get("message", {})
        completion = int(usage.get("completion_tokens") or 0)
        result = {
            "status": "PASS_REAL_COMPLETION" if msg.get("content") else "FAIL_EMPTY_COMPLETION",
            "content": msg.get("content"),
            "usage": usage,
            "startup_seconds": startup_s,
            "request_wall_seconds": wall,
            "accepted_output_tokens": completion,
            "end_to_end_accepted_output_tokens_per_second": completion / wall if wall and completion else None,
        }
        status = "PASS_CAPPED_SINGLE_REQUEST" if result["status"] == "PASS_REAL_COMPLETION" else "FAIL_EMPTY_COMPLETION"
    except Exception as e:
        error = repr(e)
        result = {"status": "FAIL_OR_BLOCKED", "error": error, "startup_seconds": startup_s}
    finally:
        stop.set()
        th.join(timeout=2)
        if proc.poll() is None:
            try:
                subprocess.run(["sudo", "systemctl", "stop", unit + ".scope"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
            except subprocess.TimeoutExpired:
                subprocess.run(["sudo", "systemctl", "kill", "-s", "SIGKILL", unit + ".scope"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        log.close()

    with samples_path.open("w", newline="") as f:
        fields = list(samples[0].keys()) if samples else ["elapsed_s"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(samples)
    peaks = {}
    for key in ["memory_current_bytes", "memory_peak_bytes", "anon_bytes", "file_bytes", "kernel_bytes", "slab_bytes", "io_rbytes", "io_wbytes"]:
        vals = [s.get(key) for s in samples if s.get(key) is not None]
        peaks[key] = max(vals) if vals else None
    first_io = next((s for s in samples if s.get("io_rbytes") is not None), None)
    last_io = next((s for s in reversed(samples) if s.get("io_rbytes") is not None), None)
    io_delta = None
    if first_io and last_io:
        io_delta = {k: (last_io.get(k) or 0) - (first_io.get(k) or 0) for k in ["io_rbytes", "io_wbytes", "io_rios", "io_wios"]}
    summary = {
        "schema": "qwen4boom.final.capped-llama-benchmark.v1",
        "status": status,
        "evidence_boundary": "Linux cgroup CPU-only strict-cap diagnostic; not Windows/RX570/Vulkan evidence",
        "caps": {
            "memory_max_bytes": args.memory_max,
            "io_bytes_per_second_each_direction": args.io_bps,
            "allowed_cpus": args.cpus,
            "threads": args.threads,
            "note": "cgroup v2 memory.max includes pages charged to this scope; reused externally charged cache cannot be perfectly attributed, so cold-cache mode requests DONTNEED first",
        },
        "cold_cache_evictions": evictions,
        "server_command": server_cmd,
        "systemd_unit": unit,
        "result": result,
        "peaks": peaks,
        "io_delta_during_scope": io_delta,
        "sample_count": len(samples),
        "samples_csv": str(samples_path),
        "server_log": str(log_path),
        "process_exit_code": proc.returncode,
    }
    (out / "CAPPED_BENCHMARK.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"status": status, "output_dir": str(out), "error": error}, indent=2))
    return 0 if status.startswith("PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
