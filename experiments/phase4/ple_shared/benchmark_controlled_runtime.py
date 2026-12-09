#!/usr/bin/env python3
"""Measure baseline controlled-substrate llama.cpp speed, explicitly not compressed-runtime speed."""
from __future__ import annotations

import json
import os
import resource
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results" / "phase4" / "ple_shared" / "controlled_runtime_benchmark.json"
MODEL = "/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
PLE = "/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf"
BIN = "/home/ubuntu/repos/llama.cpp/build/bin/llama-bench"


def main() -> None:
    cmd = [BIN, "-m", MODEL, "-ngl", "0", "-t", "8", "-r", "1", "--no-warmup", "-p", "128", "-n", "32", "-o", "json"]
    # llama-bench does not accept the repository-local --ple CLI extension directly;
    # use its registered common env var instead.
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", LLAMA_ARG_SHARD=PLE)
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd="/home/ubuntu/repos/llama.cpp", env=env, text=True, capture_output=True, timeout=600)
    wall = time.perf_counter() - t0
    rows = []
    try:
        rows = json.loads(p.stdout)
    except Exception:
        pass
    result = {
        "evidence": "MEASURED controlled surrogate runtime speed; not compressed-format runtime and not RX570 evidence",
        "command": cmd,
        "returncode": p.returncode,
        "wall_time_s": wall,
        "peak_rss_bytes_after_children": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024,
        "stdout_json": rows,
        "stderr_tail": p.stderr[-4000:],
    }
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"out": str(OUT), "returncode": p.returncode, "rows": len(rows)}, sort_keys=True))


if __name__ == "__main__":
    main()
