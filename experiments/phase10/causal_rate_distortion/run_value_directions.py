#!/usr/bin/env python3
"""Run norm-matched Value residual direction diagnostics."""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import threading
import time
from pathlib import Path

from run_value_recovery import BIN, CORE, PLE, CORPUS, REF, OUT, read_tokens, summarize, sha256_file, vram_used_mib

DATA = Path("/home/ubuntu/data/phase10_causal/value_directions")
P9_ENDPOINT = Path("/home/ubuntu/data/phase9_causal/ple_causal/quantized_exact/tokens.csv")
DIRECTIONS = Path("/home/ubuntu/data/phase10_causal/directions/ple_scalar1_row_directions_k32.f32")
ARMS = {
    "actual_full_residual": {"causal": "quantized_exact", "endpoint": P9_ENDPOINT},
    "random_norm_matched": {"causal": "value_dir_random"},
    "dominant32_norm_matched": {"causal": "value_dir_dominant"},
    "remaining96_norm_matched": {"causal": "value_dir_remaining"},
    "dominant32_raw_projection": {"causal": "value_dir_dominant_raw"},
    "remaining96_raw_projection": {"causal": "value_dir_remaining_raw"},
}

QWEN_SOURCE = Path("/home/ubuntu/repos/llama.cpp/src/models/qwen4exp.cpp")


def raw_sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def capture_fingerprint(causal):
    h = hashlib.sha256()
    h.update(causal.encode())
    for label, path in [
        ("directions", DIRECTIONS),
        ("qwen_source", QWEN_SOURCE),
        ("binary", BIN),
        ("corpus", CORPUS),
        ("reference", REF),
    ]:
        h.update(label.encode())
        h.update(bytes.fromhex(raw_sha256_file(path)))
    return h.hexdigest()


def run_arm(name, causal, timeout=120):
    run_dir = DATA / name
    run_dir.mkdir(parents=True, exist_ok=True)
    tokens = run_dir / "tokens.csv"
    staged_tokens = run_dir / "tokens.next.csv"
    staged_tokens.unlink(missing_ok=True)
    env = os.environ.copy()
    env.update({
        "QWEN_PLE_MODE": "scalar1",
        "QWEN_PLE_CAUSAL_MODE": causal,
        "QWEN_PLE_DIRECTION_PATH": str(DIRECTIONS),
        "KLD_TOKEN_DUMP_PATH": str(staged_tokens),
    })
    for key in ("QWEN_PLE_VALUE_ALPHA", "QWEN_PLE_ALLOC_PATH", "QWEN_PLE_ROW_DUMP_PATH", "QWEN_PERTURB_LAYER", "QWEN_PLE_GATE_DUMP_PATH"):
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
    with (run_dir / "run.log").open("w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        th = threading.Thread(target=poll, daemon=True); th.start()
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill(); proc.wait(); rc = -999
    stop.set(); th.join(timeout=1)
    wall = time.time() - t0
    if rc != 0:
        staged_tokens.unlink(missing_ok=True)
        raise RuntimeError(f"{name} failed rc={rc}; see {run_dir/'run.log'}")
    if not staged_tokens.exists():
        raise RuntimeError(f"{name} completed without token dump; preserving previous capture")
    os.replace(staged_tokens, tokens)
    meta = {"wall_s": wall, "peak_vram_mib": peak, "tokens": str(tokens), "capture_fingerprint": capture_fingerprint(causal), "source": "MEASURED new phase10 direction run"}
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-gpu", action="store_true")
    args = ap.parse_args()
    runs = {}
    for name, spec in ARMS.items():
        if "endpoint" in spec:
            if not spec["endpoint"].exists():
                raise RuntimeError(f"missing endpoint {spec['endpoint']}")
            runs[name] = {"wall_s": 0.0, "peak_vram_mib": 0, "tokens": str(spec["endpoint"]), "source": "MEASURED reused Phase9 quantized_exact alpha=1 endpoint"}
            continue
        existing = DATA / name / "tokens.csv"
        meta_path = DATA / name / "run_meta.json"
        expected_fingerprint = capture_fingerprint(spec["causal"])
        reuse = False
        meta = None
        if existing.exists() and meta_path.exists():
            candidate = json.loads(meta_path.read_text())
            if candidate.get("capture_fingerprint") == expected_fingerprint:
                reuse = True
                meta = candidate
        if reuse:
            meta["tokens"] = str(existing)
            runs[name] = meta
        elif args.skip_gpu:
            raise RuntimeError(f"--skip-gpu requires a fingerprint-valid existing capture for {name}")
        else:
            if existing.exists():
                print(f"discarding stale or unfingerprinted direction capture for {name}")
            runs[name] = run_arm(name, spec["causal"])

    rows = []
    for name in ARMS:
        for rec in summarize(read_tokens(runs[name]["tokens"])):
            rows.append({
                "arm": name,
                "norm_matching": ("none; raw projection magnitude preserved" if name.endswith("raw_projection") else "actual full residual norm per row-position for random/dominant/remaining diagnostic arms"),
                **rec,
                "evidence": "MEASURED oracle direction-restricted Value residual in controlled surrogate; directions calibrated from frozen random PLE table rows, not evaluation documents",
            })
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "VALUE_DIRECTION_EFFECTS.csv").open("w", newline="") as f:
        fieldnames = []
        for rec in rows:
            for key in rec:
                if key not in fieldnames:
                    fieldnames.append(key)
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader(); w.writerows(rows)
    all_rows = {name: next(r for r in rows if r["arm"] == name and r["domain"] == "ALL") for name in ARMS}
    actual = all_rows["actual_full_residual"]["mean_kl"]
    effects = {
        "classification": "MEASURED direction diagnostic; norm-matched oracle interventions, not deployable codecs",
        "runs": runs,
        "gpu_wall_s_new_phase10": sum(r.get("wall_s", 0.0) for r in runs.values()),
        "all_rows": all_rows,
        "mean_kl_ratio_vs_actual_full_residual": {name: all_rows[name]["mean_kl"] / actual for name in ARMS},
        "interpretation_warning": "dominant/remaining arms are normalized to the full residual norm; they measure direction specificity, not the effect of the raw partial residual magnitude",
        "capture_reuse_policy": "reused direction captures require exact fingerprint of causal mode, direction artifact, qwen4exp source, runtime binary, corpus and reference",
        "direction_artifact_sha256": sha256_file(DIRECTIONS),
        "corpus_sha256": sha256_file(CORPUS),
        "reference_sha256": sha256_file(REF),
    }
    (OUT / "VALUE_DIRECTION_SUMMARY.json").write_text(json.dumps(effects, indent=2) + "\n")
    print(json.dumps({"gpu_wall_s": effects["gpu_wall_s_new_phase10"], "mean_kl": {k: v["mean_kl"] for k, v in all_rows.items()}}))


if __name__ == "__main__":
    main()
