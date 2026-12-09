#!/usr/bin/env python3
"""Capture native controlled-runtime routed mixture output at the layer10 intervention point."""

import hashlib
import json
import os
import subprocess
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA = Path("/home/ubuntu/data/phase8_reference")
OUT = ROOT / "results/phase8/reference_correct"
BIN = Path("/home/ubuntu/repos/llama.cpp/build-cuda/bin/llama-perplexity")
CORE = Path("/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
PLE = Path("/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf")
CORPUS = ROOT / "results/phase6/downstream_aware/phase6_test_corpus.txt"
REF = Path("/home/ubuntu/data/phase6_downstream/ref_l10.kld")


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def vram_used_mib():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True, timeout=2)
        return max(int(x.strip()) for x in out.strip().splitlines() if x.strip())
    except Exception:
        return 0


def main():
    run_dir = DATA / "native_capture"
    run_dir.mkdir(parents=True, exist_ok=True)
    dump = run_dir / "native_moe_out_l10.f32"
    meta = Path(str(dump) + ".csv")
    tokens = run_dir / "tokens.csv"
    perturb = run_dir / "perturb_stats.csv"
    probe = run_dir / "probe_stats.csv"
    log = run_dir / "run.log"
    for p in (dump, meta, tokens, perturb, probe):
        p.unlink(missing_ok=True)
    env = os.environ.copy()
    env.update({
        "QWEN_NATIVE_OUT_DUMP_PATH": str(dump),
        "KLD_TOKEN_DUMP_PATH": str(tokens),
        "QWEN_PERTURB_LAYER": "10",
        "QWEN_PERTURB_KIND": "zero",
        "QWEN_PERTURB_EPS": "1",
        "QWEN_PERTURB_SEED": "20261209",
        "QWEN_PERTURB_CTX": "512",
        "QWEN_PERTURB_NSEQ": "4",
        "QWEN_PERTURB_STATS_PATH": str(perturb),
        "QWEN_PROBE_DIR": "/home/ubuntu/data/phase6_downstream/probe_refs_l10",
        "QWEN_PROBE_LAYERS": "11,20,30",
        "QWEN_PROBE_MODE": "compare",
        "QWEN_PROBE_STATS_PATH": str(probe),
    })
    env.pop("QWEN_PLE_MODE", None)
    env.pop("QWEN_PLE_UV_PATH", None)
    cmd = [
        str(BIN), "-m", str(CORE), "--ple", str(PLE), "-ngl", "99", "-cmoe",
        "-c", "512", "-t", "4", "-tb", "4", "--seed", "20261209",
        "-f", str(CORPUS), "--chunks", "5",
        "--kl-divergence", "--kl-divergence-base", str(REF),
    ]
    peak = vram_used_mib()
    stop = threading.Event()
    def poll():
        nonlocal peak
        while not stop.is_set():
            peak = max(peak, vram_used_mib())
            time.sleep(0.2)
    t0 = time.time()
    with log.open("w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        th = threading.Thread(target=poll, daemon=True)
        th.start()
        try:
            rc = proc.wait(timeout=240)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            rc = -999
    stop.set()
    th.join(timeout=1)
    wall = time.time() - t0
    if rc != 0:
        raise RuntimeError(f"native capture failed rc={rc}; see {log}")
    rows = sum(1 for _ in meta.open()) - 1
    result = {
        "capture": "native controlled-runtime moe_out before shared-expert addition at layer10 intervention point",
        "rows": rows,
        "shape": [rows, 2048],
        "wall_s": wall,
        "peak_vram_mib": peak,
        "files": {
            "native_dump": str(dump),
            "native_meta": str(meta),
            "tokens": str(tokens),
            "perturb_stats": str(perturb),
            "probe_stats": str(probe),
        },
        "hashes": {
            "native_dump_sha256": sha256_file(dump),
            "native_meta_sha256": sha256_file(meta),
            "tokens_sha256": sha256_file(tokens),
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "NATIVE_CAPTURE_RAW.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
