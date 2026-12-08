#!/usr/bin/env python3
"""Run bounded domain PPL baselines or evaluate existing surrogate outputs."""
from __future__ import annotations

import json
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORE = "/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
PLE = "/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf"


def run_one(path: Path):
    out = ROOT / "results" / "phase2b" / f"domain_bf16_{path.name.replace('_2048.txt','')}.json"
    cmd = [
        "/home/ubuntu/repos/llama.cpp/build-cuda/bin/llama-perplexity", "-m", CORE, "--ple", PLE,
        "-ngl", "99", "-cmoe", "-c", "512", "-t", "4", "-tb", "4", "--seed", "20261208",
        "-f", str(path), "--chunks", "4",
    ]
    t0 = time.perf_counter()
    p = subprocess.run(cmd, cwd="/home/ubuntu/repos/llama.cpp", text=True, capture_output=True, timeout=300)
    text = p.stdout + p.stderr
    line = next((x.strip() for x in text.splitlines() if "Final estimate: PPL =" in x), None)
    val = None
    if line:
        m = re.search(r"PPL = ([0-9.]+) \+\/- ([0-9.]+)", line)
        if m:
            val = [float(m.group(1)), float(m.group(2))]
    rec = {"text": str(path), "returncode": p.returncode, "wall_time_s": time.perf_counter() - t0, "ppl_line": line, "ppl": val, "log_tail": "\n".join(text.splitlines()[-15:])}
    out.write_text(json.dumps(rec, indent=2) + "\n")
    return str(out)


def main():
    files = sorted((ROOT / "data" / "phase2b").glob("*_2048.txt"))
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(run_one, p) for p in files]
        for f in as_completed(futs):
            print(f.result(), flush=True)


if __name__ == "__main__":
    main()
