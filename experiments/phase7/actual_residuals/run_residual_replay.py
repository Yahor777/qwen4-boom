#!/usr/bin/env python3
"""Replay actual QMoE residuals in the controlled downstream harness."""

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import numpy as np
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
ACTUAL = DATA / "qmoe_actual_residual_l10.f32"
RANDOM = DATA / "qmoe_random_matched_residual_l10.f32"
STATS = DATA / "qmoe_residual_token_stats_l10.csv"


def vram_used_mib():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True, timeout=2)
        return max(int(x.strip()) for x in out.strip().splitlines() if x.strip())
    except Exception:
        return 0



def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def replay_fingerprint(kind, residual_path, chunks):
    h = hashlib.sha256()
    h.update(str(kind).encode())
    h.update(str(int(chunks)).encode())
    h.update(file_sha256(CORPUS).encode())
    if residual_path is None:
        h.update(b"no-residual-file")
    else:
        residual_path = Path(residual_path)
        h.update(str(residual_path).encode())
        h.update(file_sha256(residual_path).encode() if residual_path.exists() else b"missing")
    return h.hexdigest()


def replay_meta(kind, residual_path, chunks):
    return {"kind": kind, "chunks": int(chunks), "fingerprint": replay_fingerprint(kind, residual_path, chunks)}


def replay_meta_matches(run_dir, kind, residual_path, chunks):
    path = run_dir / "replay_meta.json"
    if not path.exists():
        return False
    try:
        return json.loads(path.read_text()) == replay_meta(kind, residual_path, chunks)
    except Exception:
        return False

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


def run_arm(name, kind, residual_path, chunks, timeout=180):
    run_dir = DATA / "residual_replay" / name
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
        "QWEN_PERTURB_KIND": kind,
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
    if residual_path is not None:
        env["QWEN_PERTURB_FILE"] = str(residual_path)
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
            proc.kill(); rc = -999
    stop.set(); th.join(timeout=1)
    return {"name": name, "kind": kind, "rc": rc, "wall_s": time.time() - t0, "peak_vram_mib": peak, "tokens": str(token_dump), "perturb_stats": str(perturb_stats), "probe_stats": str(probe_stats), "log": str(log)}


def read_tokens(path):
    with path.open() as f:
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
            "mean_kl": sum(kld) / len(kld), "median_kl": statistics.median(kld), "p90_kl": percentile(kld, 90), "max_kl": max(kld),
            "delta_nll": sum(dnll) / len(dnll),
            "ppl_ratio": math.exp((sum(nll) / len(nll)) - (sum(bnll) / len(bnll))),
            "top1": sum(top) / len(top),
        })
    return out


def summarize_probe(path):
    if not path.exists() or path.stat().st_size == 0:
        return {}
    dedup = {}
    with path.open() as f:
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


def load_residual_stats():
    out = {}
    with STATS.open() as f:
        for row in csv.DictReader(f):
            out[int(row["position"])] = (float(row["local_residual_norm"]), float(row["reference_norm"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=int, default=5)
    ap.add_argument("--budget-s", type=float, default=240)
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    arms = [
        ("zero_control", "zero", None),
        ("actual_qmoe_residual", "residual", ACTUAL),
        ("random_norm_matched", "residual", RANDOM),
    ]
    direct_methods = {}
    missing_direct_inputs = []
    direct_manifest_path = OUT / "DIRECT_RATE_RESIDUAL_MANIFEST.json"
    if direct_manifest_path.exists():
        direct_methods = json.loads(direct_manifest_path.read_text()).get("methods", {})
        for method, meta in direct_methods.items():
            residual_file = Path(meta["file"])
            if residual_file.exists():
                arms.append((method, "residual", residual_file))
            else:
                missing_direct_inputs.append(method)
    if args.summarize_only:
        previous = json.loads((OUT / "RESIDUAL_REPLAY_SUMMARY.json").read_text())
        runs = previous["runs"]
        wall_total = float(previous.get("wall_total_s", 0.0))
    else:
        runs = []; wall_total = 0.0
        for name, kind, path in arms:
            run_dir = DATA / "residual_replay" / name
            if ((run_dir / "tokens.csv").exists() and (run_dir / "perturb_stats.csv").exists()
                    and replay_meta_matches(run_dir, kind, path, args.chunks)):
                runs.append({"name": name, "kind": kind, "rc": 0, "wall_s": 0.0, "tokens": str(run_dir / "tokens.csv"),
                             "perturb_stats": str(run_dir / "perturb_stats.csv"), "probe_stats": str(run_dir / "probe_stats.csv"),
                             "log": str(run_dir / "run.log"), "reused": True})
                continue
            if wall_total >= args.budget_s:
                break
            r = run_arm(name, kind, path, args.chunks, timeout=max(1, min(180, args.budget_s - wall_total)))
            runs.append(r); wall_total += r["wall_s"]
            if r["rc"] != 0:
                raise RuntimeError(f"{name} failed rc={r['rc']}: {r['log']}")
            (run_dir / "replay_meta.json").write_text(json.dumps(replay_meta(kind, path, args.chunks), indent=2) + "\n")

    physical = json.loads((ROOT / "results/phase5/gpu_functional_qat/PHYSICAL_STORAGE.json").read_text())
    physical_bytes = physical["physical_layer_totals_bits"]["total_bits"] / 8
    bpw = physical["mean_bits_per_original_expert_param"]
    evidence = "MEASURED controlled isolated teacher-forced intervention replay; SURROGATE relative to full BF16 teacher; not integrated codec/autoregressive validation"
    rd_rows = []
    token_rows = []
    res_stats = load_residual_stats()
    for r in runs:
        toks = read_tokens(Path(r["tokens"]))
        probe = summarize_probe(Path(r["probe_stats"]))
        direct_meta = direct_methods.get(r["name"], {})
        direct_norms = None
        if direct_meta:
            arr = np.memmap(direct_meta["file"], dtype=np.float32, mode="r").reshape(-1, 2048)
            direct_norms = np.linalg.norm(arr, axis=1)
        for x in toks:
            pos = int(x["global_pos"])
            rn, bn = res_stats.get(pos, (None, None))
            if direct_norms is not None and pos < len(direct_norms):
                rn = float(direct_norms[pos])
            token_rows.append({
                "sequence_id": int(x["global_pos"]) // 512,
                "token_position": x["global_pos"],
                "domain": domain_for(x["global_pos"] + 1, manifest),
                "reference_id": "exact_bf16_ple_controlled_zero_intervention",
                "candidate_id": r["name"],
                "local_residual_norm": "" if r["name"] == "zero_control" else rn,
                "reference_norm": "" if r["name"] == "zero_control" else bn,
                "kl": x["kld"], "delta_nll": x["delta_nll"], "same_top1": int(x["same_top"]),
            })
        direct_meta = direct_methods.get(r["name"], {})
        method_physical_bytes = direct_meta.get("physical_bytes", physical_bytes if r["name"] == "actual_qmoe_residual" else "")
        method_bpw = direct_meta.get("bpw", bpw if r["name"] == "actual_qmoe_residual" else "")
        for dom in summarize(toks, manifest):
            rd_rows.append({
                "layer": 10,
                "method": r["name"],
                "physical_bytes": method_physical_bytes,
                "bpw": method_bpw,
                **dom,
                **(probe if dom["domain"] == "ALL" else {}),
                "evidence": evidence + ("; physical storage ANALYTICAL exact packed-bit accounting" if direct_meta else "; physical storage byte-accounted in Phase5 QMoE audit" if r["name"] == "actual_qmoe_residual" else ""),
            })

    fields = ["layer", "method", "physical_bytes", "bpw", "domain", "sample_count", "mean_kl", "p90_kl", "delta_nll", "top1", "evidence",
              "median_kl", "max_kl", "ppl_ratio", "hidden_l11_mean_rel_l2", "hidden_l11_p90_rel_l2", "hidden_l11_max_rel_l2",
              "hidden_l20_mean_rel_l2", "hidden_l20_p90_rel_l2", "hidden_l20_max_rel_l2", "hidden_l30_mean_rel_l2", "hidden_l30_p90_rel_l2", "hidden_l30_max_rel_l2"]
    with (OUT / "LAYER_RATE_DISTORTION.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fields, extrasaction="ignore"); w.writeheader(); w.writerows(rd_rows)

    token_path = OUT / "TOKENWISE_LOGITS_QUALITY.csv"
    existing = []
    if token_path.exists():
        replay_ids = {name for name, _kind, _path in arms} | set(direct_methods)
        with token_path.open() as f:
            existing = [row for row in csv.DictReader(f) if row.get("candidate_id") not in replay_ids]
    tfields = ["sequence_id", "token_position", "domain", "reference_id", "candidate_id", "local_residual_norm", "reference_norm", "kl", "delta_nll", "same_top1"]
    with token_path.open("w", newline="") as f:
        w = csv.DictWriter(f, tfields); w.writeheader(); w.writerows(existing + token_rows)

    summary = {"runs": runs, "wall_total_s": wall_total, "rows": len(rd_rows), "token_rows_added": len(token_rows), "skipped_missing_direct_inputs": missing_direct_inputs}
    (OUT / "RESIDUAL_REPLAY_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"wall_total_s": wall_total, "rows": len(rd_rows), "token_rows": len(token_rows)}))


if __name__ == "__main__":
    main()
