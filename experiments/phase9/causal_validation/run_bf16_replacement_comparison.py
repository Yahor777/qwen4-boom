#!/usr/bin/env python3
"""Direct paired logits comparison against native-IQ3 and BF16 single-layer replacement references."""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/phase9/causal_validation"
DATA = Path("/home/ubuntu/data/phase9_causal/bf16_replacement")
PHASE8 = Path("/home/ubuntu/data/phase8_reference")
BIN = Path("/home/ubuntu/repos/llama.cpp/build-cuda/bin/llama-perplexity")
CORE = Path("/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
PLE = Path("/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf")
CORPUS = ROOT / "results/phase6/downstream_aware/phase6_test_corpus.txt"
REF = Path("/home/ubuntu/data/phase6_downstream/ref_l10.kld")

ARMS = {
    "native_iq3": PHASE8 / "native_iq3_replacement_delta_l10.f32",
    "bf16_expert": PHASE8 / "bf16_expert_replacement_delta_l10.f32",
    "qmoe": PHASE8 / "actual_qmoe_replacement_delta_l10.f32",
    "direct_int4": PHASE8 / "direct_int4_replacement_delta_l10.f32",
}
DOMAINS = ["english", "russian", "python_code", "math", "json_tool", "javascript", "polish"]


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def expected_fingerprint(name, residual, pos):
    pos_text = ",".join(str(x) for x in pos)
    return {
        "arm": name,
        "residual_path": str(residual),
        "residual_sha256": sha256_file(residual),
        "corpus_sha256": sha256_file(CORPUS),
        "reference_sha256": sha256_file(REF),
        "positions_sha256": hashlib.sha256(pos_text.encode()).hexdigest(),
    }


def write_fingerprint(run_dir, name, residual, pos, wall_s=0.0, peak_vram_mib=0, legacy=False):
    payload = expected_fingerprint(name, residual, pos)
    payload.update({"wall_s": wall_s, "peak_vram_mib": peak_vram_mib, "legacy_posthoc_provenance": legacy})
    (run_dir / "fingerprint.json").write_text(json.dumps(payload, indent=2) + "\n")


def valid_capture(run_dir, name, residual, pos):
    fp_path = run_dir / "fingerprint.json"
    if not fp_path.exists() or not (run_dir / "selected_logits.f32").exists() or not (run_dir / "tokens.csv").exists():
        return None
    try:
        fp = json.loads(fp_path.read_text())
    except json.JSONDecodeError:
        return None
    expected = expected_fingerprint(name, residual, pos)
    for key, value in expected.items():
        if fp.get(key) != value:
            return None
    return fp


def vram_used_mib():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True, timeout=2)
        return max(int(x.strip()) for x in out.strip().splitlines() if x.strip())
    except Exception:
        return 0


def positions(chunks=5):
    locals_ = list(range(256, 497, 16)) + [509, 510]
    return sorted(base + local for base in range(0, chunks * 512, 512) for local in locals_)


def run_arm(name, residual, pos, timeout=120):
    run_dir = DATA / name
    run_dir.mkdir(parents=True, exist_ok=True)
    logits = run_dir / "selected_logits.f32"
    tokens = run_dir / "tokens.csv"
    perturb = run_dir / "perturb_stats.csv"
    probe = run_dir / "probe_stats.csv"
    log = run_dir / "run.log"
    for p in (logits, Path(str(logits) + ".csv"), tokens, perturb, probe):
        p.unlink(missing_ok=True)
    env = os.environ.copy()
    env.update({
        "KLD_TOKEN_DUMP_PATH": str(tokens),
        "KLD_LOGIT_DUMP_PATH": str(logits),
        "KLD_LOGIT_DUMP_POSITIONS": ",".join(str(x) for x in pos),
        "QWEN_PERTURB_LAYER": "10",
        "QWEN_PERTURB_KIND": "residual",
        "QWEN_PERTURB_FILE": str(residual),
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
    env.pop("QWEN_NATIVE_OUT_DUMP_PATH", None)
    env.pop("QWEN_PLE_MODE", None)
    env.pop("QWEN_PLE_UV_PATH", None)
    cmd = [
        str(BIN), "-m", str(CORE), "--ple", str(PLE), "-ngl", "99", "-cmoe",
        "-c", "512", "-t", "4", "-tb", "4", "--seed", "20261209",
        "-f", str(CORPUS), "--chunks", "5",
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
    write_fingerprint(run_dir, name, residual, pos, wall, peak, legacy=False)
    return {"name": name, "wall_s": wall, "peak_vram_mib": peak, "logits": logits, "tokens": tokens, "log": str(log)}


def read_csv(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def load_logits(path):
    meta = read_csv(str(path) + ".csv")
    raw = np.fromfile(path, dtype="<f4")
    n_vocab = int(meta[0]["n_vocab"])
    if len(raw) != len(meta) * n_vocab:
        raise RuntimeError(f"bad logits size for {path}")
    out = {}
    for i, row in enumerate(meta):
        out[int(row["global_pos"])] = raw[i * n_vocab:(i + 1) * n_vocab].astype(np.float64)
    return out, meta, n_vocab


def logprobs(x):
    x = np.asarray(x, dtype=np.float64)
    m = float(np.max(x))
    z = m + np.log(np.sum(np.exp(x - m)))
    return x - z


def metrics(ref, cand, target):
    lp_ref = logprobs(ref)
    lp_cand = logprobs(cand)
    p = np.exp(lp_ref)
    kl = float(np.sum(p * (lp_ref - lp_cand)))
    return {
        "kl_ref_candidate": kl,
        "nll_reference": float(-lp_ref[target]),
        "nll_candidate": float(-lp_cand[target]),
        "delta_nll_candidate_minus_reference": float(-lp_cand[target] + lp_ref[target]),
        "same_top1": int(np.argmax(ref) == np.argmax(cand)),
    }


def analyze(runs, pos):
    loaded = {}
    targets = {}
    for name, run in runs.items():
        vals, meta, n_vocab = load_logits(run["logits"])
        if sorted(vals) != sorted(pos):
            raise RuntimeError(f"{name} positions mismatch")
        loaded[name] = vals
        tok = {int(r["global_pos"]): int(r["target_token"]) for r in read_csv(run["tokens"])}
        targets[name] = tok
    first = targets["native_iq3"]
    for name, tok in targets.items():
        if {p: tok[p] for p in pos} != {p: first[p] for p in pos}:
            raise RuntimeError(f"target token mismatch in {name}")

    rows = []
    for p in pos:
        target = first[p]
        domain = DOMAINS[min(p // 512, len(DOMAINS) - 1)]
        for reference in ("native_iq3", "bf16_expert"):
            for candidate in ARMS:
                m = metrics(loaded[reference][p], loaded[candidate][p], target)
                rows.append({
                    "global_pos": p,
                    "local_pos": p % 512,
                    "domain": domain,
                    "target_token": target,
                    "reference_id": reference,
                    "candidate_id": candidate,
                    **m,
                })
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "BF16_REPLACEMENT_COMPARISON.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    summary = {"classification": "MEASURED direct paired selected-position logits in controlled IQ3-core surrogate; isolated teacher-forced intervention, not integrated/autoregressive validation", "positions": len(pos), "arms": {}, "gpu_wall_s": sum(r["wall_s"] for r in runs.values()), "artifact_hashes": {"corpus_sha256": sha256_file(CORPUS)}}
    for reference in ("native_iq3", "bf16_expert"):
        for candidate in ARMS:
            sel = [r for r in rows if r["reference_id"] == reference and r["candidate_id"] == candidate]
            key = f"{candidate}_vs_{reference}"
            summary["arms"][key] = {
                "mean_kl": sum(r["kl_ref_candidate"] for r in sel) / len(sel),
                "p90_kl": float(np.quantile([r["kl_ref_candidate"] for r in sel], 0.9)),
                "max_kl": max(r["kl_ref_candidate"] for r in sel),
                "mean_delta_nll": sum(r["delta_nll_candidate_minus_reference"] for r in sel) / len(sel),
                "top1": sum(r["same_top1"] for r in sel) / len(sel),
            }
    for name, residual in ARMS.items():
        summary["artifact_hashes"][f"{name}_delta_sha256"] = sha256_file(residual)
    (OUT / "BF16_REPLACEMENT_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-gpu", action="store_true")
    args = ap.parse_args()
    pos = positions()
    runs = {}
    wall = 0.0
    for name, residual in ARMS.items():
        logits = DATA / name / "selected_logits.f32"
        tokens = DATA / name / "tokens.csv"
        fp = valid_capture(DATA / name, name, residual, pos)
        if fp is not None:
            runs[name] = {"name": name, "wall_s": float(fp.get("wall_s", 0.0)), "peak_vram_mib": fp.get("peak_vram_mib", 0), "logits": logits, "tokens": tokens}
        elif args.skip_gpu:
            raise RuntimeError(f"--skip-gpu requires fingerprint-matched capture for {name}")
        else:
            runs[name] = run_arm(name, residual, pos)
        wall += runs[name]["wall_s"]
    summary = analyze(runs, pos)
    print(json.dumps({"gpu_wall_s": wall, "qmoe_vs_bf16": summary["arms"]["qmoe_vs_bf16_expert"], "qmoe_vs_native": summary["arms"]["qmoe_vs_native_iq3"]}))


if __name__ == "__main__":
    main()
