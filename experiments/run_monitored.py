#!/usr/bin/env python3
"""Run one command while recording host RSS, process I/O, GPU memory, and wall time."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path


def read_status(pid: int) -> dict[str, int]:
    out: dict[str, int] = {}
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith(("VmRSS:", "VmHWM:", "VmSize:")):
                out[line.split(":", 1)[0]] = int(line.split()[1]) * 1024
    except FileNotFoundError:
        pass
    try:
        for line in Path(f"/proc/{pid}/io").read_text().splitlines():
            if line.startswith(("read_bytes:", "write_bytes:")):
                out[line.split(":", 1)[0]] = int(line.split()[1])
    except (FileNotFoundError, PermissionError):
        pass
    return out


def gpu_sample() -> tuple[int, float]:
    try:
        p = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
            check=False,
            text=True,
            capture_output=True,
            timeout=2,
        )
        first = p.stdout.strip().splitlines()[0].split(",")
        return int(first[0]) * 1024 * 1024, float(first[1])
    except Exception:
        return 0, 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cwd", default=None)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    cmd = args.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        raise SystemExit("missing command")

    env = dict(os.environ)
    start = time.perf_counter()
    proc = subprocess.Popen(cmd, cwd=args.cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True, errors="replace")
    samples = []
    log_parts: list[str] = []
    while proc.poll() is None:
        st = read_status(proc.pid)
        gpu_mem, gpu_util = gpu_sample()
        st["gpu_memory_used_bytes"] = gpu_mem
        st["gpu_utilization_percent"] = gpu_util
        st["elapsed_s"] = time.perf_counter() - start
        samples.append(st)
        time.sleep(0.5)
    out, _ = proc.communicate()
    log_parts.append(out or "")
    end = time.perf_counter()
    final = read_status(proc.pid)
    gpu_mem, gpu_util = gpu_sample()
    final["gpu_memory_used_bytes"] = gpu_mem
    final["gpu_utilization_percent"] = gpu_util
    samples.append(final)
    summary = {
        "command": cmd,
        "returncode": proc.returncode,
        "wall_time_s": end - start,
        "process_rss_max_bytes": max((s.get("VmRSS", 0) for s in samples), default=0),
        "process_hwm_max_bytes": max((s.get("VmHWM", 0) for s in samples), default=0),
        "process_read_bytes_delta": max((s.get("read_bytes", 0) for s in samples), default=0),
        "process_write_bytes_delta": max((s.get("write_bytes", 0) for s in samples), default=0),
        "gpu_memory_max_bytes": max((s.get("gpu_memory_used_bytes", 0) for s in samples), default=0),
        "gpu_utilization_mean_percent": sum((s.get("gpu_utilization_percent", 0.0) for s in samples)) / max(1, len(samples)),
        "samples": samples,
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    path.with_suffix(".log").write_text("".join(log_parts), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ["returncode", "wall_time_s", "process_rss_max_bytes", "process_read_bytes_delta", "gpu_memory_max_bytes"]}))


if __name__ == "__main__":
    main()
