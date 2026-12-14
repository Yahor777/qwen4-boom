#!/usr/bin/env python3
"""Replay reference-correct expert replacement deltas in the controlled downstream harness."""

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import subprocess
import threading
import numpy as np
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/phase8/reference_correct"
DATA = Path("/home/ubuntu/data/phase8_reference")
BIN = Path("/home/ubuntu/repos/llama.cpp/build-cuda/bin/llama-perplexity")
CORE = Path("/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
PLE = Path("/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf")
CORPUS = ROOT / "results/phase6/downstream_aware/phase6_test_corpus.txt"
MANIFEST = ROOT / "results/phase6/downstream_aware/TEST_CORPUS_MANIFEST.json"
REF = Path("/home/ubuntu/data/phase6_downstream/ref_l10.kld")


def file_sha256(path):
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
    if not vals:
        return None
    vals = sorted(vals)
    pos = (len(vals) - 1) * q / 100.0
    lo = int(math.floor(pos)); hi = int(math.ceil(pos))
    if lo == hi:
        return vals[lo]
    return vals[lo] * (hi - pos) + vals[hi] * (pos - lo)


def domain_for(pos, manifest):
    for r in manifest["token_ranges"]:
        if r["content_start"] <= pos < r["content_end"]:
            return r["domain"]
    return "other"


def fingerprint(path, chunks):
    h = hashlib.sha256()
    h.update(str(chunks).encode())
    h.update(file_sha256(CORPUS).encode())
    h.update(str(path).encode())
    h.update(file_sha256(path).encode())
    return h.hexdigest()


def replay_meta(path, chunks):
    return {"kind": "residual", "chunks": int(chunks), "corpus_sha256": file_sha256(CORPUS), "residual_sha256": file_sha256(path), "fingerprint": fingerprint(path, chunks)}


def meta_matches(run_dir, path, chunks):
    p = run_dir / "replay_meta.json"
    if not p.exists():
        return False
    try:
        return json.loads(p.read_text()) == replay_meta(path, chunks)
    except Exception:
        return False


def run_arm(name, residual_path, chunks, timeout=120):
    run_dir = DATA / "replacement_replay" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    token_dump = run_dir / "tokens.csv"
    perturb_stats = run_dir / "perturb_stats.csv"
    probe_stats = run_dir / "probe_stats.csv"
    log = run_dir / "run.log"
    for p in (token_dump, perturb_stats, probe_stats):
        p.unlink(missing_ok=True)
    env = os.environ.copy()
    env.update({
        "KLD_TOKEN_DUMP_PATH": str(token_dump),
        "QWEN_PERTURB_LAYER": "10",
        "QWEN_PERTURB_KIND": "residual",
        "QWEN_PERTURB_FILE": str(residual_path),
        "QWEN_PERTURB_EPS": "1",
        "QWEN_PERTURB_SEED": "20261209",
        "QWEN_PERTURB_CTX": "512",
        "QWEN_PERTURB_NSEQ": "4",
        "QWEN_PERTURB_STATS_PATH": str(perturb_stats),
        "QWEN_PROBE_DIR": "/home/ubuntu/data/phase6_downstream/probe_refs_l10",
        "QWEN_PROBE_LAYERS": "11,20,30",
        "QWEN_PROBE_MODE": "compare",
        "QWEN_PROBE_STATS_PATH": str(probe_stats),
    })
    env.pop("QWEN_NATIVE_OUT_DUMP_PATH", None)
    env.pop("QWEN_PLE_MODE", None)
    env.pop("QWEN_PLE_UV_PATH", None)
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
    if rc == 0:
        (run_dir / "replay_meta.json").write_text(json.dumps(replay_meta(residual_path, chunks), indent=2) + "\n")
    return {"name": name, "rc": rc, "wall_s": time.time() - t0, "peak_vram_mib": peak, "tokens": str(token_dump), "perturb_stats": str(perturb_stats), "probe_stats": str(probe_stats), "log": str(log)}


def read_tokens(path):
    with Path(path).open() as f:
        return [{k: float(v) if k not in ("global_pos", "current_token", "target_token") else int(float(v)) for k, v in row.items()} for row in csv.DictReader(f)]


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
            "domain": domain, "sample_count": len(vals),
            "mean_kl": sum(kld) / len(kld), "median_kl": statistics.median(kld), "p90_kl": percentile(kld, 90), "p99_kl": percentile(kld, 99), "max_kl": max(kld),
            "delta_nll": sum(dnll) / len(dnll),
            "ppl_ratio": math.exp((sum(nll) / len(nll)) - (sum(bnll) / len(bnll))),
            "top1": sum(top) / len(top),
        })
    return out


def summarize_probe(path):
    if not Path(path).exists() or Path(path).stat().st_size == 0:
        return {}
    dedup = {}
    with Path(path).open() as f:
        for row in csv.DictReader(f):
            dedup[(int(row["probe_layer"]), int(row["global_pos"]))] = float(row["hidden_relative_l2"])
    vals = {}
    for (layer, _pos), value in dedup.items():
        vals.setdefault(layer, []).append(value)
    out = {}
    for layer, xs in vals.items():
        out[f"hidden_l{layer}_mean_rel_l2"] = sum(xs) / len(xs)
        out[f"hidden_l{layer}_p90_rel_l2"] = percentile(xs, 90)
        out[f"hidden_l{layer}_max_rel_l2"] = max(xs)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=int, default=5)
    ap.add_argument("--budget-s", type=float, default=180)
    args = ap.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    residual_manifest = json.loads((OUT / "RESIDUAL_MANIFEST.json").read_text())
    methods = residual_manifest["methods"]
    order = ["native_iq3_replacement", "bf16_expert_replacement", "actual_qmoe_replacement", "direct_int4_replacement"]

    native_run = DATA / "native_capture"
    runs = [{"name": "zero_control", "rc": 0, "wall_s": json.loads((OUT / "NATIVE_CAPTURE_RAW.json").read_text())["wall_s"], "peak_vram_mib": json.loads((OUT / "NATIVE_CAPTURE_RAW.json").read_text())["peak_vram_mib"], "tokens": str(native_run / "tokens.csv"), "perturb_stats": str(native_run / "perturb_stats.csv"), "probe_stats": str(native_run / "probe_stats.csv"), "log": str(native_run / "run.log"), "reused_native_capture": True}]
    wall_total = 0.0
    for name in order:
        path = Path(methods[name]["file"])
        run_dir = DATA / "replacement_replay" / name
        if (run_dir / "tokens.csv").exists() and meta_matches(run_dir, path, args.chunks):
            runs.append({"name": name, "rc": 0, "wall_s": 0.0, "peak_vram_mib": 0, "tokens": str(run_dir / "tokens.csv"), "perturb_stats": str(run_dir / "perturb_stats.csv"), "probe_stats": str(run_dir / "probe_stats.csv"), "log": str(run_dir / "run.log"), "reused": True})
            continue
        remaining = args.budget_s - wall_total
        if remaining <= 0:
            raise RuntimeError(f"GPU budget exhausted before {name}: spent {wall_total:.3f}s of {args.budget_s:.3f}s")
        r = run_arm(name, path, args.chunks, timeout=max(1.0, min(120.0, remaining)))
        runs.append(r)
        wall_total += r["wall_s"]
        if r["rc"] != 0:
            raise RuntimeError(f"{name} failed rc={r['rc']}: {r['log']}")

    replacement_rows = []
    token_rows = []
    for r in runs:
        toks = read_tokens(r["tokens"])
        probe = summarize_probe(r["probe_stats"])
        method_meta = methods.get(r["name"], {})
        for summ in summarize(toks, manifest):
            row = {
                "layer": 10,
                "candidate_id": r["name"],
                "reference_id": "native_iq3_controlled_runtime",
                **summ,
                **probe,
                "physical_bytes": method_meta.get("physical_bytes", 1610612736 if r["name"].startswith("bf16") else ""),
                "bpw": method_meta.get("bpw", ""),
                "evidence": "MEASURED controlled isolated teacher-forced replacement; SURROGATE relative to full BF16/autoregressive integrated codec",
            }
            replacement_rows.append(row)
        arr = None
        if r["name"] in methods:
            arr = np.memmap(methods[r["name"]]["file"], dtype=np.float32, mode="r").reshape(-1, 2048)
        for x in toks:
            pos = int(x["global_pos"])
            local_norm = float(np.linalg.norm(arr[pos])) if arr is not None else 0.0
            ref_norm = None
            token_rows.append({
                "sequence_id": pos // 512,
                "token_position": pos,
                "domain": domain_for(pos + 1, manifest),
                "reference_id": "native_iq3_controlled_runtime",
                "candidate_id": r["name"],
                "local_residual_norm": local_norm,
                "reference_norm": ref_norm if ref_norm is not None else "",
                "kl": x["kld"],
                "delta_nll": x["delta_nll"],
                "same_top1": int(x["same_top"]),
            })

    fields = sorted({k for r in replacement_rows for k in r})
    with (OUT / "EXPERT_REPLACEMENT.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(replacement_rows)
    tfields = ["sequence_id", "token_position", "domain", "reference_id", "candidate_id", "local_residual_norm", "reference_norm", "kl", "delta_nll", "same_top1"]
    expert_candidates = {"zero_control", *order}
    preserved_rows = []
    token_path = OUT / "TOKENWISE_LOGITS_QUALITY.csv"
    if token_path.exists():
        with token_path.open() as f:
            preserved_rows = [row for row in csv.DictReader(f) if row["candidate_id"] not in expert_candidates]
    with token_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=tfields)
        w.writeheader(); w.writerows(preserved_rows + token_rows)

    summary = {"runs": runs, "gpu_wall_new_replays_s": wall_total, "rows": len(replacement_rows)}
    (OUT / "EXPERT_REPLACEMENT_RUNS.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"runs": [r["name"] for r in runs], "new_gpu_wall_s": wall_total, "rows": len(replacement_rows)}))


if __name__ == "__main__":
    main()
