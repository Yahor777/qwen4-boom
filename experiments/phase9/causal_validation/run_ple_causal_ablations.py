#!/usr/bin/env python3
"""Run bounded PLE causal K/V ablations in the controlled runtime."""

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import subprocess
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/phase9/causal_validation"
DATA = Path("/home/ubuntu/data/phase9_causal/ple_causal")
BIN = Path("/home/ubuntu/repos/llama.cpp/build-cuda/bin/llama-perplexity")
CORE = Path("/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
PLE = Path("/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf")
CORPUS = ROOT / "data/phase8/independent_domains/phase8_balanced_corpus.txt"
REF = Path("/home/ubuntu/data/phase8_reference/mixed_ple/reference/phase8_ref.kld")
DOMAINS = ["english", "russian", "python_code", "math", "json_tool", "javascript", "polish"]
ARMS = ["exact_exact", "quantized_exact", "exact_quantized", "quantized_quantized"]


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


def percentile(vals, q):
    vals = sorted(vals)
    if not vals:
        return float("nan")
    pos = (len(vals) - 1) * q / 100.0
    lo = int(math.floor(pos)); hi = int(math.ceil(pos))
    if lo == hi:
        return vals[lo]
    return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)


def run_arm(name, chunks=7, timeout=120):
    run_dir = DATA / name
    run_dir.mkdir(parents=True, exist_ok=True)
    tokens = run_dir / "tokens.csv"
    log = run_dir / "run.log"
    tokens.unlink(missing_ok=True)
    env = os.environ.copy()
    env.update({
        "QWEN_PLE_MODE": "scalar1",
        "QWEN_PLE_CAUSAL_MODE": name,
        "KLD_TOKEN_DUMP_PATH": str(tokens),
    })
    for key in ("QWEN_PLE_ALLOC_PATH", "QWEN_PLE_ROW_DUMP_PATH", "QWEN_PERTURB_LAYER"):
        env.pop(key, None)
    cmd = [
        str(BIN), "-m", str(CORE), "--ple", str(PLE), "-ngl", "99", "-cmoe",
        "-c", "512", "-t", "4", "-tb", "4", "--seed", "20261209",
        "-f", str(CORPUS), "--chunks", str(chunks),
        "--kl-divergence", "--kl-divergence-base", str(REF),
    ]
    peak = vram_used_mib(); stop = threading.Event()
    def poll():
        nonlocal peak
        while not stop.is_set():
            peak = max(peak, vram_used_mib()); time.sleep(0.2)
    t0 = time.time()
    with log.open("w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        th = threading.Thread(target=poll, daemon=True); th.start()
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill(); proc.wait(); rc = -999
    stop.set(); th.join(timeout=1)
    wall = time.time() - t0
    if rc != 0:
        raise RuntimeError(f"{name} failed rc={rc}; see {log}")
    return {"name": name, "wall_s": wall, "peak_vram_mib": peak, "tokens": tokens, "log": str(log)}


def read_tokens(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def domain_for(pos):
    return DOMAINS[min((int(pos) + 1) // 512, len(DOMAINS) - 1)]


def summarize(rows):
    groups = {"ALL": rows}
    for row in rows:
        groups.setdefault(domain_for(row["global_pos"]), []).append(row)
    out = []
    for domain, vals in sorted(groups.items()):
        kld = [float(x["kld"]) for x in vals]
        dnll = [float(x["delta_nll"]) for x in vals]
        top = [float(x["same_top"]) for x in vals]
        out.append({
            "domain": domain,
            "sample_count": len(vals),
            "mean_kl": sum(kld) / len(kld),
            "median_kl": statistics.median(kld),
            "p90_kl": percentile(kld, 90),
            "p99_kl": percentile(kld, 99),
            "max_kl": max(kld),
            "mean_delta_nll_tail_biased": sum(dnll) / len(dnll),
            "top1": sum(top) / len(top),
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-gpu", action="store_true")
    args = ap.parse_args()
    runs = {}
    total_wall = 0.0
    for name in ARMS:
        tokens = DATA / name / "tokens.csv"
        if args.skip_gpu or tokens.exists():
            if not tokens.exists():
                raise RuntimeError(f"--skip-gpu requires existing capture for {name}")
            runs[name] = {"name": name, "wall_s": 0.0, "peak_vram_mib": 0, "tokens": tokens}
        else:
            runs[name] = run_arm(name)
        total_wall += runs[name]["wall_s"]

    rows_out = []
    per_arm = {}
    for name in ARMS:
        rows = read_tokens(runs[name]["tokens"])
        per_arm[name] = rows
        for s in summarize(rows):
            rows_out.append({"arm": name, **s})
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "PLE_CAUSAL_ABLATIONS.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader(); w.writerows(rows_out)

    exact_all = next(r for r in rows_out if r["arm"] == "exact_exact" and r["domain"] == "ALL")
    qq_all = next(r for r in rows_out if r["arm"] == "quantized_quantized" and r["domain"] == "ALL")
    qk_all = next(r for r in rows_out if r["arm"] == "quantized_exact" and r["domain"] == "ALL")
    qv_all = next(r for r in rows_out if r["arm"] == "exact_quantized" and r["domain"] == "ALL")
    summary = {
        "classification": "MEASURED controlled-surrogate diagnostic oracle; not deployable storage format and not full BF16 evidence",
        "gpu_wall_s": total_wall,
        "corpus_sha256": sha256_file(CORPUS),
        "reference_sha256": sha256_file(REF),
        "arms": {name: {"wall_s": runs[name]["wall_s"], "peak_vram_mib": runs[name]["peak_vram_mib"]} for name in ARMS},
        "controls": {
            "exact_exact_mean_kl": exact_all["mean_kl"],
            "exact_exact_top1": exact_all["top1"],
            "exact_exact_control_pass": exact_all["mean_kl"] <= 1e-4 and exact_all["top1"] >= 0.999,
            "quantized_quantized_mean_kl": qq_all["mean_kl"],
            "quantized_quantized_expected_scalar1_region": 0.2 < qq_all["mean_kl"] < 0.6,
        },
        "headline_effects": {
            "quantized_key_exact_value_mean_kl": qk_all["mean_kl"],
            "exact_key_quantized_value_mean_kl": qv_all["mean_kl"],
            "quantized_key_quantized_value_mean_kl": qq_all["mean_kl"],
            "key_only_fraction_of_joint": qk_all["mean_kl"] / qq_all["mean_kl"] if qq_all["mean_kl"] else None,
            "value_only_fraction_of_joint": qv_all["mean_kl"] / qq_all["mean_kl"] if qq_all["mean_kl"] else None,
            "additive_excess_over_joint": qk_all["mean_kl"] + qv_all["mean_kl"] - qq_all["mean_kl"],
        },
        "limitations": [
            "one independently reset 512-token document per domain; domain-generality claims remain limited",
            "exact-gate and convolution-only controls are not separately implemented",
            "reference NLL tail is quantized/clipped; KLD/top1 are primary quality metrics",
        ],
    }
    (OUT / "PLE_CAUSAL_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"gpu_wall_s": total_wall, "exact_control": summary["controls"]["exact_exact_control_pass"], "effects": summary["headline_effects"]}))


if __name__ == "__main__":
    main()
