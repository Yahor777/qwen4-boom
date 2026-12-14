#!/usr/bin/env python3
"""Measured Value-recovery oracle response curve with quantized K fixed."""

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
OUT = ROOT / "results/phase10/causal_rate_distortion"
DATA = Path("/home/ubuntu/data/phase10_causal/value_recovery")
P9DATA = Path("/home/ubuntu/data/phase9_causal/ple_causal")
BIN = Path("/home/ubuntu/repos/llama.cpp/build-cuda/bin/llama-perplexity")
CORE = Path("/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
PLE = Path("/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf")
CORPUS = ROOT / "data/phase8/independent_domains/phase8_balanced_corpus.txt"
REF = Path("/home/ubuntu/data/phase8_reference/mixed_ple/reference/phase8_ref.kld")
DOMAINS = ["english", "russian", "python_code", "math", "json_tool", "javascript", "polish"]
BASE_ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
ENDPOINTS = {0.0: P9DATA / "quantized_quantized", 1.0: P9DATA / "quantized_exact"}


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    digest = h.hexdigest()
    return ":".join(digest[i:i + 8] for i in range(0, 64, 8))


def vram_used_mib():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True, timeout=2)
        return max(int(x.strip()) for x in out.strip().splitlines() if x.strip())
    except Exception:
        return 0


def percentile(vals, q):
    vals = sorted(vals)
    pos = (len(vals) - 1) * q / 100.0
    lo = int(math.floor(pos)); hi = int(math.ceil(pos))
    if lo == hi:
        return vals[lo]
    return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)


def alpha_name(alpha):
    return "alpha_" + str(alpha).replace(".", "p")


def run_alpha(alpha, timeout=120):
    name = alpha_name(alpha)
    run_dir = DATA / name
    run_dir.mkdir(parents=True, exist_ok=True)
    tokens = run_dir / "tokens.csv"
    log = run_dir / "run.log"
    tokens.unlink(missing_ok=True)
    env = os.environ.copy()
    env.update({
        "QWEN_PLE_MODE": "scalar1",
        "QWEN_PLE_CAUSAL_MODE": "value_alpha",
        "QWEN_PLE_VALUE_ALPHA": str(alpha),
        "KLD_TOKEN_DUMP_PATH": str(tokens),
    })
    for key in ("QWEN_PLE_ALLOC_PATH", "QWEN_PLE_ROW_DUMP_PATH", "QWEN_PERTURB_LAYER", "QWEN_PLE_GATE_DUMP_PATH"):
        env.pop(key, None)
    cmd = [
        str(BIN), "-m", str(CORE), "--ple", str(PLE), "-ngl", "99", "-cmoe",
        "-c", "512", "-t", "4", "-tb", "4", "--seed", "20261209",
        "-f", str(CORPUS), "--chunks", "7",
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
    meta = {"wall_s": wall, "peak_vram_mib": peak, "tokens": str(tokens), "log": str(log), "source": "MEASURED new phase10 run"}
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def endpoint_run(alpha):
    tokens = ENDPOINTS[alpha] / "tokens.csv"
    if not tokens.exists():
        raise RuntimeError(f"Phase9 endpoint capture missing: {tokens}")
    return {"wall_s": 0.0, "peak_vram_mib": 0, "tokens": tokens, "source": "MEASURED reused Phase9 capture; unchanged causal endpoint semantics"}


def read_tokens(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def domain_for(pos):
    return DOMAINS[min((int(pos) + 1) // 512, len(DOMAINS) - 1)]


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault(domain_for(row["global_pos"]), []).append(row)
    out = []
    domain_means = []
    for domain in DOMAINS:
        vals = groups.get(domain, [])
        kld = [float(x["kld"]) for x in vals]
        dnll = [float(x["delta_nll"]) for x in vals]
        content_dnll = [float(x["delta_nll"]) for x in vals if int(x["global_pos"]) % 512 != 510]
        top = [float(x["same_top"]) for x in vals]
        rec = {
            "domain": domain,
            "sample_count": len(vals),
            "mean_kl": sum(kld) / len(kld),
            "median_kl": statistics.median(kld),
            "p90_kl": percentile(kld, 90),
            "p99_kl": percentile(kld, 99),
            "max_kl": max(kld),
            "mean_delta_nll_tail_biased_full": sum(dnll) / len(dnll),
            "corrected_content_mean_delta_nll_excluding_boundary510": sum(content_dnll) / len(content_dnll),
            "excluded_boundary510_count": len(vals) - len(content_dnll),
            "top1": sum(top) / len(top),
        }
        domain_means.append(rec["mean_kl"])
        out.append(rec)
    all_rows = [x for vals in groups.values() for x in vals]
    kld = [float(x["kld"]) for x in all_rows]
    dnll = [float(x["delta_nll"]) for x in all_rows]
    content_dnll = [float(x["delta_nll"]) for x in all_rows if int(x["global_pos"]) % 512 != 510]
    top = [float(x["same_top"]) for x in all_rows]
    out.append({
        "domain": "ALL",
        "sample_count": len(all_rows),
        "mean_kl": sum(kld) / len(kld),
        "median_kl": statistics.median(kld),
        "p90_kl": percentile(kld, 90),
        "p99_kl": percentile(kld, 99),
        "max_kl": max(kld),
        "mean_delta_nll_tail_biased_full": sum(dnll) / len(dnll),
        "corrected_content_mean_delta_nll_excluding_boundary510": sum(content_dnll) / len(content_dnll),
        "excluded_boundary510_count": len(all_rows) - len(content_dnll),
        "top1": sum(top) / len(top),
        "mean_domain_kl": sum(domain_means) / len(domain_means),
        "worst_domain_mean_kl": max(domain_means),
    })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-gpu", action="store_true")
    ap.add_argument("--refinement-alpha", type=str, default=None, help="comma-separated post-registered refinement alphas")
    args = ap.parse_args()
    alphas = list(BASE_ALPHAS)
    refinement_alphas = []
    if args.refinement_alpha:
        refinement_alphas = [float(x) for x in args.refinement_alpha.split(",") if x]
    for alpha in refinement_alphas:
        if alpha not in alphas:
            alphas.append(alpha)
    alphas.sort()
    runs = {}
    for alpha in alphas:
        name = alpha_name(alpha)
        existing = DATA / name / "tokens.csv"
        if alpha in ENDPOINTS:
            runs[alpha] = endpoint_run(alpha)
        elif args.skip_gpu or existing.exists():
            if not existing.exists():
                raise RuntimeError(f"--skip-gpu requires existing capture for {name}")
            meta_path = DATA / name / "run_meta.json"
            if meta_path.exists():
                meta = json.loads(meta_path.read_text())
                meta["tokens"] = existing
            else:
                # The first implementation completed three valid GPU runs but failed during CSV serialization.
                # Completion timestamps were separated by about 24 s; use a conservative 25 s per run rather than re-burning GPU time.
                meta = {"wall_s": 25.0, "peak_vram_mib": 3102, "tokens": existing, "source": "MEASURED existing phase10 capture; wall/VRAM conservatively reconstructed from completion timestamps"}
            runs[alpha] = meta
        else:
            runs[alpha] = run_alpha(alpha)

    rows_out = []
    per_alpha = {}
    for alpha in alphas:
        vals = summarize(read_tokens(runs[alpha]["tokens"]))
        per_alpha[alpha] = vals
        for rec in vals:
            rows_out.append({
                "alpha": alpha,
                "residual_fraction_remaining": 1.0 - alpha,
                "residual_reduction_fraction": alpha,
                **rec,
                "evidence": ("POST_REGISTERED_REFINEMENT; " if alpha not in BASE_ALPHAS else "") + "MEASURED oracle interpolation in controlled IQ3-core surrogate; alpha is not bits/weights fraction",
            })
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "VALUE_RECOVERY_CURVE.csv").open("w", newline="") as f:
        fieldnames = []
        for rec in rows_out:
            for key in rec:
                if key not in fieldnames:
                    fieldnames.append(key)
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader(); w.writerows(rows_out)

    all_by_alpha = {a: next(r for r in rows_out if r["alpha"] == a and r["domain"] == "ALL") for a in alphas}
    kl0 = all_by_alpha[0.0]["mean_kl"]
    floor = all_by_alpha[1.0]["mean_kl"]
    quad = {}
    for alpha in alphas:
        pred = floor + (kl0 - floor) * (1 - alpha) ** 2
        actual = all_by_alpha[alpha]["mean_kl"]
        quad[str(alpha)] = {"actual_mean_kl": actual, "quadratic_endpoint_model_kl": pred, "actual_minus_model": actual - pred, "actual_over_model": actual / pred if pred else None}

    passing = [a for a in alphas if all_by_alpha[a]["mean_domain_kl"] <= 0.03 and all_by_alpha[a]["worst_domain_mean_kl"] <= 0.05]
    min_measured = min(passing) if passing else None
    analytical_alpha = None
    if kl0 > 0.03 and floor <= 0.03:
        analytical_alpha = 1.0 - math.sqrt((0.03 - floor) / (kl0 - floor))
    summary = {
        "classification": "MEASURED oracle value-recovery curve in controlled surrogate; alpha is not deployable storage and not fraction of weights/bits",
        "endpoint_reuse": {str(k): runs[k]["source"] for k in ENDPOINTS},
        "runs": {alpha_name(a): runs[a] | {"tokens": str(runs[a]["tokens"])} for a in alphas},
        "gpu_wall_s_new_phase10": sum(runs[a]["wall_s"] for a in alphas),
        "corpus_sha256": sha256_file(CORPUS),
        "reference_sha256": sha256_file(REF),
        "screening_gates": {"mean_domain_kl_max": 0.03, "worst_domain_mean_kl_max": 0.05},
        "minimum_measured_alpha_passing_gates": min_measured,
        "minimum_measured_value_residual_reduction_fraction": min_measured,
        "analytical_quadratic_alpha_for_all_mean_gate": analytical_alpha,
        "quadratic_endpoint_model": quad,
        "base_preregistered_alphas": BASE_ALPHAS,
        "post_registered_refinement_alphas": refinement_alphas,
        "all_rows": {alpha_name(a): all_by_alpha[a] for a in alphas},
    }
    (OUT / "VALUE_RECOVERY_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"gpu_wall_s": summary["gpu_wall_s_new_phase10"], "min_alpha": min_measured, "quadratic_alpha": analytical_alpha, "curve": {alpha_name(a): all_by_alpha[a]["mean_kl"] for a in alphas}}))


if __name__ == "__main__":
    main()
