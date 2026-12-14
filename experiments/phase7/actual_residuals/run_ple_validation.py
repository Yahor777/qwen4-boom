#!/usr/bin/env python3
"""Run controlled PLE quantization/correction validation for Phase 7."""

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
OUT = ROOT / "results/phase7/actual_residuals"
DATA = Path("/home/ubuntu/data/phase7_actual")
BIN = Path("/home/ubuntu/repos/llama.cpp/build-cuda/bin/llama-perplexity")
CORE = Path("/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
PLE = Path("/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf")
CORPUS = ROOT / "results/phase6/downstream_aware/phase6_test_corpus.txt"
MANIFEST = ROOT / "results/phase6/downstream_aware/TEST_CORPUS_MANIFEST.json"
REF = Path("/home/ubuntu/data/phase6_downstream/ref_l10.kld")
UV = DATA / "embed_lowrank16_row_uv.f32"
ADAPTER = ROOT / "results/phase6/ple_sensitive_coding/PHASE5_FROZEN_ADAPTERS_BF16.npz"
EXPECTED_ADAPTER_SHA256 = "b09c38a5fd7d44cdd70e71d9175e22ee972ee932c7d51c39d8388888984211a0"


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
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
    if not vals:
        return None
    vals = sorted(vals)
    pos = (len(vals) - 1) * q / 100.0
    lo = int(math.floor(pos)); hi = int(math.ceil(pos))
    if lo == hi:
        return vals[lo]
    return vals[lo] * (hi - pos) + vals[hi] * (pos - lo)


def run_arm(name, mode, chunks, timeout=240):
    run_dir = DATA / "ple_validation" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    token_dump = run_dir / "tokens.csv"
    log = run_dir / "run.log"
    token_dump.unlink(missing_ok=True)
    env = os.environ.copy()
    env["KLD_TOKEN_DUMP_PATH"] = str(token_dump)
    if mode:
        env["QWEN_PLE_MODE"] = mode
    else:
        env.pop("QWEN_PLE_MODE", None)
    if "lowrank16" in mode:
        env["QWEN_PLE_UV_PATH"] = str(UV)
    else:
        env.pop("QWEN_PLE_UV_PATH", None)
    cmd = [
        str(BIN), "-m", str(CORE), "--ple", str(PLE), "-ngl", "99", "-cmoe",
        "-c", "512", "-t", "4", "-tb", "4", "--seed", "20261209",
        "-f", str(CORPUS), "--chunks", str(chunks),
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
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            rc = -999
    stop.set(); th.join(timeout=1)
    wall = time.time() - t0
    return {"name": name, "mode": mode, "rc": rc, "wall_s": wall, "peak_vram_mib": peak, "tokens": str(token_dump), "log": str(log)}


def read_token_rows(path):
    rows = []
    with path.open() as f:
        for row in csv.DictReader(f):
            rows.append({k: float(v) if k not in ("global_pos", "current_token", "target_token") else int(float(v)) for k, v in row.items()})
    return rows


def domain_for(pos, manifest):
    for r in manifest["token_ranges"]:
        if r["content_start"] <= pos < r["content_end"]:
            return r["domain"]
    return "other"


def summarize(rows, manifest):
    groups = {"ALL": rows}
    for row in rows:
        groups.setdefault(domain_for(row["global_pos"] + 1, manifest), []).append(row)
    out = []
    for domain, vals in sorted(groups.items()):
        if domain == "other" or not vals:
            continue
        kld = [x["kld"] for x in vals]
        dnll = [x["delta_nll"] for x in vals]
        nll = [x["nll"] for x in vals]
        bnll = [x["nll_base"] for x in vals]
        top = [x["same_top"] for x in vals]
        out.append({
            "domain": domain,
            "sample_count": len(vals),
            "mean_kl": sum(kld) / len(kld),
            "median_kl": statistics.median(kld),
            "p90_kl": percentile(kld, 90),
            "max_kl": max(kld),
            "mean_abs_kl": sum(abs(x) for x in kld) / len(kld),
            "delta_nll": sum(dnll) / len(dnll),
            "ppl_ratio": math.exp((sum(nll) / len(nll)) - (sum(bnll) / len(bnll))),
            "top1": sum(top) / len(top),
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=int, default=5)
    ap.add_argument("--budget-s", type=float, default=360)
    args = ap.parse_args()
    if sha256_file(ADAPTER) != EXPECTED_ADAPTER_SHA256:
        raise RuntimeError("frozen adapter sha256 mismatch")
    if not UV.exists():
        raise RuntimeError("run export_adapter_uv.py first")
    manifest = json.loads(MANIFEST.read_text())
    arms = [
        ("scalar1", "scalar1"),
        ("scalar1_lowrank16_row", "scalar1_lowrank16"),
        ("scalar2", "scalar2"),
    ]
    results = []
    wall_total = 0.0
    for name, mode in arms:
        if wall_total >= args.budget_s:
            break
        r = run_arm(name, mode, args.chunks, timeout=max(1, min(240, args.budget_s - wall_total)))
        results.append(r); wall_total += r["wall_s"]
        if r["rc"] != 0:
            raise RuntimeError(f"{name} failed rc={r['rc']}: {r['log']}")

    evidence = "MEASURED controlled surrogate: IQ3_XXS core + runtime-quantized/corrected PLE; SURROGATE relative to full BF16 teacher"
    rows = []
    tokenwise = []
    rows.append({
        "method": "exact_bf16_ple_reference", "domain": "ALL", "sample_count": 1275,
        "mean_kl": 0.0, "median_kl": 0.0, "p90_kl": 0.0, "max_kl": 0.0, "mean_abs_kl": 0.0,
        "delta_nll": 0.0, "ppl_ratio": 1.0, "top1": 1.0,
        "evidence": "REFERENCE controlled surrogate: identical reference arm; quantized uint16 reference noise documented separately",
    })
    for r in results:
        trs = read_token_rows(Path(r["tokens"]))
        for x in trs:
            tokenwise.append({
                "sequence_id": int(x["global_pos"]) // 512,
                "token_position": x["global_pos"],
                "domain": domain_for(x["global_pos"] + 1, manifest),
                "reference_id": "exact_bf16_ple_controlled",
                "candidate_id": r["name"],
                "local_residual_norm": "",
                "reference_norm": "",
                "kl": x["kld"],
                "delta_nll": x["delta_nll"],
                "same_top1": int(x["same_top"]),
            })
        for dom in summarize(trs, manifest):
            row = {"method": r["name"], **dom, "evidence": evidence}
            rows.append(row)

    fields = sorted({k for row in rows for k in row})
    with (OUT / "PLE_VALIDATION.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fields); w.writeheader(); w.writerows(rows)
    tfields = ["sequence_id", "token_position", "domain", "reference_id", "candidate_id", "local_residual_norm", "reference_norm", "kl", "delta_nll", "same_top1"]
    token_path = OUT / "TOKENWISE_LOGITS_QUALITY.csv"
    existing = []
    ple_ids = {name for name, _mode in arms}
    if token_path.exists():
        with token_path.open() as f:
            existing = [row for row in csv.DictReader(f) if row.get("candidate_id") not in ple_ids]
    with token_path.open("w", newline="") as f:
        w = csv.DictWriter(f, tfields); w.writeheader(); w.writerows(existing + tokenwise)

    domain_means = {}
    for row in rows:
        if row["domain"] not in ("ALL", "other") and row["method"] != "exact_bf16_ple_reference":
            domain_means.setdefault(row["method"], []).append(float(row["mean_kl"]))
    gates = {}
    for method, vals in domain_means.items():
        gates[method] = {
            "mean_domain_kl": sum(vals) / len(vals),
            "max_domain_kl": max(vals),
            "mean_domain_kl_le_0_03": sum(vals) / len(vals) <= 0.03,
            "max_domain_kl_le_0_05": max(vals) <= 0.05,
        }
    summary = {
        "runs": results,
        "wall_total_s": wall_total,
        "peak_vram_mib": max([r["peak_vram_mib"] for r in results] + [0]),
        "gates": gates,
        "reference": {"path": str(REF), "note": "existing Phase6 exact-BF16-PLE controlled reference, zero intervention, same corpus/chunks"},
        "adapter": {"path": str(ADAPTER), "sha256": EXPECTED_ADAPTER_SHA256, "uv_export": str(UV), "uv_sha256": sha256_file(UV)},
        "evidence_label": evidence,
    }
    (OUT / "PLE_VALIDATION_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"wall_total_s": wall_total, "gates": gates, "rows": len(rows), "tokenwise": len(tokenwise)}))


if __name__ == "__main__":
    main()
