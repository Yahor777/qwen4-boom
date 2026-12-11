#!/usr/bin/env python3
"""Run Phase13 controlled downstream evaluation of exact external PLE replacement caches."""
from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import threading
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA = Path("/home/ubuntu/data/phase13_quality")
OUT = ROOT / "results/phase13/quality"
RESEARCH = ROOT / "research/phase13/quality"
BINP = Path("/home/ubuntu/repos/llama.cpp/build-cuda/bin/llama-perplexity")
CORE = Path("/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
PLE = Path("/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf")
CORPUS = ROOT / "data/phase8/independent_domains/phase8_balanced_corpus.txt"
REFSEQ = Path("/home/ubuntu/data/phase12_quality/phase8_ref_sequential.kld")
DOMAINS = ["english", "russian", "python_code", "math", "json_tool", "javascript", "polish"]
CHUNKS = 7


def sha256_file(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def vram_used_mib():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True)
        return int(out.strip().splitlines()[0])
    except Exception:
        return 0


def gpu_processes():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"], text=True)
        return [x.strip() for x in out.strip().splitlines() if x.strip()]
    except Exception:
        return []


def load_accounting():
    path = RESEARCH / "GPU_ACCOUNTING.json"
    return path, json.loads(path.read_text())


def save_accounting(add_wall=0.0, failed=0, peak=0, label=None):
    path, budget = load_accounting()
    acc = budget.setdefault("actual_execution_accounting", {})
    total = float(acc.get("total_gpu_wall_s", 0.0)) + float(add_wall)
    acc.update({
        "total_gpu_wall_s": total,
        "failed_gpu_launches": int(acc.get("failed_gpu_launches", 0)) + int(failed),
        "peak_vram_mib_observed": max(int(acc.get("peak_vram_mib_observed", 0)), int(peak)),
        "gpu_processes_after_completion": gpu_processes(),
        "updated_at_unix": time.time(),
    })
    if label:
        labels = acc.setdefault("completed_launches", [])
        labels.append({"label": label, "wall_s": float(add_wall), "peak_vram_mib": int(peak), "failed": int(failed)})
    path.write_text(json.dumps(budget, indent=2) + "\n")


def run_gpu(cmd, env, log, timeout, label):
    peak = vram_used_mib()
    stop = threading.Event()
    def poll():
        nonlocal peak
        while not stop.is_set():
            peak = max(peak, vram_used_mib())
            time.sleep(0.2)
    t0 = time.perf_counter()
    with Path(log).open("w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        th = threading.Thread(target=poll, daemon=True)
        th.start()
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill(); proc.wait(); rc = -999
        finally:
            stop.set(); th.join(timeout=1)
    wall = time.perf_counter() - t0
    save_accounting(wall, 0 if rc == 0 else 1, peak, label)
    if rc != 0:
        raise RuntimeError(f"{label} failed rc={rc}; see {log}")
    return {"wall_s": wall, "peak_vram_mib": peak}


@lru_cache(maxsize=1)
def runtime_fingerprint():
    files = [
        BINP,
        BINP.parent / "libllama-perplexity-impl.so",
        BINP.parent / "libllama.so.1",
    ]
    return {str(p): {"size": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns, "sha256": sha256_file(p)} for p in files if p.exists()}


def fingerprint(codec):
    manifest = json.loads((DATA / "PLE_REPLACEMENT_MANIFEST.json").read_text())
    return {
        "codec": codec,
        "replacement_sha256": manifest["codecs"][codec]["sha256"],
        "corpus_sha256": sha256_file(CORPUS),
        "reference_sha256": sha256_file(REFSEQ),
        "runtime_files": runtime_fingerprint(),
        "chunks": CHUNKS,
        "context_tokens": 512,
        "seed": 20261210,
        "position_semantics": "sequential global_pos=chunk_index*512+local_pos",
    }


def run_codec(codec: str, timeout=240, force=False):
    manifest = json.loads((DATA / "PLE_REPLACEMENT_MANIFEST.json").read_text())
    if codec not in manifest["codecs"]:
        raise KeyError(f"missing replacement cache for {codec}")
    run = DATA / "downstream" / codec
    fp = fingerprint(codec)
    fp_path = run / "fingerprint.json"
    if run.exists() and not force:
        try:
            if json.loads(fp_path.read_text()) == fp and (run / "tokens.csv").exists():
                return {"wall_s": 0.0, "peak_vram_mib": 0, "reused": True}
        except Exception:
            pass
    if run.exists():
        shutil.rmtree(run)
    run.mkdir(parents=True)
    env = os.environ.copy()
    env.update({
        "KLD_TOKEN_DUMP_PATH": str(run / "tokens.csv"),
        "QWEN_PLE_MODE": "external",
        "QWEN_PLE_EXTERNAL_PATH": manifest["codecs"][codec]["file"],
        "QWEN_PERTURB_CTX": "512",
        "QWEN_PERTURB_NSEQ": "1",
    })
    cmd = [
        str(BINP), "-m", str(CORE), "--ple", str(PLE), "-ngl", "99", "-cmoe",
        "-c", "512", "-b", "512", "-t", "4", "-tb", "4", "--seed", "20261210",
        "-f", str(CORPUS), "--chunks", str(CHUNKS), "--kl-divergence", "--kl-divergence-base", str(REFSEQ),
    ]
    result = run_gpu(cmd, env, run / "run.log", timeout, f"ple_downstream_{codec}")
    fp_path.write_text(json.dumps(fp, indent=2) + "\n")
    return result


def validate_metrics_only_run(codec: str):
    run = DATA / "downstream" / codec
    fp_path = run / "fingerprint.json"
    tokens_path = run / "tokens.csv"
    if not fp_path.exists() or not tokens_path.exists():
        raise RuntimeError(f"metrics-only run for {codec} is missing fingerprint or tokens.csv")
    stored = json.loads(fp_path.read_text())
    current = fingerprint(codec)
    if stored != current:
        raise RuntimeError(f"metrics-only run for {codec} has a stale fingerprint; rerun without --metrics-only")


def read_tokens(path: Path):
    rows = []
    with path.open() as f:
        for r in csv.DictReader(f):
            rows.append({"global_pos": int(r["global_pos"]), "kld": float(r["kld"]), "delta_nll": float(r["delta_nll"]), "same_top": int(r["same_top"]), "nll": float(r["nll"]), "nll_base": float(r["nll_base"])})
    return rows


def domain(pos):
    return DOMAINS[min(pos // 512, len(DOMAINS) - 1)]


def summarize(codec, exact_rows=None):
    rows = read_tokens(DATA / "downstream" / codec / "tokens.csv")
    if exact_rows is None:
        exact_rows = read_tokens(DATA / "downstream" / "bf16_exact" / "tokens.csv")
    exact_delta = {r["global_pos"]: r["delta_nll"] for r in exact_rows}
    for r in rows:
        r["delta_nll"] = r["delta_nll"] - exact_delta.get(r["global_pos"], 0.0)
    out = []
    means = []
    for dom in DOMAINS:
        vals = [r for r in rows if domain(r["global_pos"]) == dom]
        kl = np.array([r["kld"] for r in vals], dtype=np.float64)
        dn = np.array([r["delta_nll"] for r in vals], dtype=np.float64)
        means.append(float(kl.mean()))
        out.append({"codec": codec, "domain": dom, "sample_count": len(vals), "mean_kl": float(kl.mean()), "p90_kl": float(np.quantile(kl, 0.9)), "p99_kl": float(np.quantile(kl, 0.99)), "mean_delta_nll": float(dn.mean()), "ppl_ratio": float(np.exp(dn.mean())), "top1": float(np.mean([r["same_top"] for r in vals])), "evidence": "MEASURED controlled external replacement surrogate; delta_nll paired-corrected by exact control because reference has clipped positions; not integrated packed codec"})
    kl = np.array([r["kld"] for r in rows], dtype=np.float64)
    dn = np.array([r["delta_nll"] for r in rows], dtype=np.float64)
    out.append({"codec": codec, "domain": "ALL_POOLED", "sample_count": len(rows), "mean_kl": float(kl.mean()), "p90_kl": float(np.quantile(kl, 0.9)), "p99_kl": float(np.quantile(kl, 0.99)), "mean_delta_nll": float(dn.mean()), "ppl_ratio": float(np.exp(dn.mean())), "top1": float(np.mean([r["same_top"] for r in rows])), "evidence": "MEASURED controlled external replacement surrogate; delta_nll paired-corrected by exact control because reference has clipped positions; pooled mean is not canonical gate"})
    out.append({"codec": codec, "domain": "MEAN_OF_DOMAINS", "sample_count": len(rows), "mean_kl": float(np.mean(means)), "p90_kl": float(np.mean([r["p90_kl"] for r in out if r["domain"] in DOMAINS])), "p99_kl": float(np.mean([r["p99_kl"] for r in out if r["domain"] in DOMAINS])), "mean_delta_nll": float(np.mean([r["mean_delta_nll"] for r in out if r["domain"] in DOMAINS])), "ppl_ratio": float(np.exp(np.mean([r["mean_delta_nll"] for r in out if r["domain"] in DOMAINS]))), "top1": float(np.mean([r["top1"] for r in out if r["domain"] in DOMAINS])), "evidence": "MEASURED controlled external replacement surrogate; delta_nll paired-corrected by exact control because reference has clipped positions; canonical unweighted mean of domain means"})
    worst = max((r for r in out if r["domain"] in DOMAINS), key=lambda r: r["mean_kl"])
    return out, {"mean_domain_kld": float(np.mean(means)), "worst_domain": worst["domain"], "worst_domain_mean_kld": worst["mean_kl"], "pooled_mean_kld": float(kl.mean()), "top1": float(np.mean([r["same_top"] for r in rows])), "ppl_ratio_pooled": float(np.exp(dn.mean()))}


def paired_uncertainty(codec):
    exact = {r["global_pos"]: r for r in read_tokens(DATA / "downstream" / "bf16_exact" / "tokens.csv")}
    cand = {r["global_pos"]: r for r in read_tokens(DATA / "downstream" / codec / "tokens.csv")}
    diffs = []
    for dom in DOMAINS:
        vals = []
        for pos, r in cand.items():
            if domain(pos) == dom and pos in exact:
                vals.append(r["kld"] - exact[pos]["kld"])
        diffs.append(float(np.mean(vals)))
    arr = np.array(diffs)
    rng = np.random.default_rng(20261211)
    boots = []
    for _ in range(10000):
        boots.append(float(rng.choice(arr, size=len(arr), replace=True).mean()))
    return {"comparison": f"{codec}_minus_bf16_exact_mean_domain_kld", "observed_mean_domain_difference": float(arr.mean()), "ci95_low": float(np.quantile(boots, 0.025)), "ci95_high": float(np.quantile(boots, 0.975)), "domains": len(arr), "bootstrap_samples": 10000, "method": "paired cluster bootstrap by whole domain chunk; diagnostic corpus only"}


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader(); w.writerows(rows)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--codecs", default="bf16_exact,gguf_q8_0,gguf_iq4_nl,scalar_lloyd4_rms,scalar_lloyd3_rms,scalar_lloyd2_rms,pvq17_m17")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--metrics-only", action="store_true")
    args = ap.parse_args()
    codecs = [x.strip() for x in args.codecs.split(",") if x.strip()]
    if "bf16_exact" not in codecs:
        codecs.insert(0, "bf16_exact")
    runs = {}
    if args.metrics_only:
        for codec in codecs:
            validate_metrics_only_run(codec)
        runs = {codec: {"wall_s": 0.0, "peak_vram_mib": 0, "reused": True, "metrics_only": True} for codec in codecs}
    else:
        for codec in codecs:
            runs[codec] = run_codec(codec, force=args.force)
    all_rows = []
    summary = {"schema": "qwen4boom.phase13.ple-downstream.v1", "codecs": {}, "runs": runs, "evidence_boundary": "controlled teacher-forced external replacement on IQ3_XXS core; not full BF16 parity, not integrated packed codec, not RX570 speed evidence"}
    uncertainties = {}
    for codec in codecs:
        rows, s = summarize(codec)
        all_rows.extend(rows)
        summary["codecs"][codec] = s
        uncertainties[codec] = paired_uncertainty(codec)
    write_csv(OUT / "QUALITY_MATRIX.csv", all_rows)
    (OUT / "PLE_DOWNSTREAM_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    (OUT / "PAIRED_UNCERTAINTY.json").write_text(json.dumps(uncertainties, indent=2) + "\n")
    print(json.dumps({"event": "phase13_ple_downstream_complete", "codecs": codecs, "summary": {k: summary["codecs"][k] for k in codecs}}, indent=2))


if __name__ == "__main__":
    main()
