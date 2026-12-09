#!/usr/bin/env python3
"""Run controlled downstream sensitivity interventions for Phase 6.

This is an isolated teacher-forced intervention harness. It is not an integrated
codec validation and not an autoregressive generation test.
"""

import argparse
import csv
import json
import math
import os
import shutil
import statistics
import subprocess
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/phase6/downstream_aware"
DATA = Path("/home/ubuntu/data/phase6_downstream")
BIN = Path("/home/ubuntu/repos/llama.cpp/build-cuda/bin/llama-perplexity")
CORE = Path("/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
PLE = Path("/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf")
CORPUS = OUT / "phase6_test_corpus.txt"
MANIFEST = OUT / "TEST_CORPUS_MANIFEST.json"


def vram_used_mib():
    try:
        out = subprocess.check_output([
            "nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"
        ], text=True, timeout=2)
        return max(int(x.strip()) for x in out.strip().splitlines() if x.strip())
    except Exception:
        return 0


def run_one(name, layer, kind, eps, seed, chunks, compare=True, probe_mode="compare", timeout=420, ref_path=None):
    run_dir = DATA / name
    run_dir.mkdir(parents=True, exist_ok=True)
    log = run_dir / "run.log"
    token_dump = run_dir / "tokens.csv"
    perturb_stats = run_dir / "perturb_stats.csv"
    probe_stats = run_dir / "probe_stats.csv"
    for output in (token_dump, perturb_stats, probe_stats):
        output.unlink(missing_ok=True)
    env = os.environ.copy()
    env.update({
        "QWEN_PERTURB_LAYER": str(layer),
        "QWEN_PERTURB_KIND": kind,
        "QWEN_PERTURB_EPS": str(eps),
        "QWEN_PERTURB_SEED": str(seed),
        "QWEN_PERTURB_CTX": "512",
        "QWEN_PERTURB_NSEQ": "4",
        "QWEN_PERTURB_STATS_PATH": str(perturb_stats),
        "QWEN_PROBE_DIR": str(DATA / f"probe_refs_l{layer}_c{chunks}"),
        "QWEN_PROBE_LAYERS": "11,20,30" if layer == 10 else "",
        "QWEN_PROBE_MODE": probe_mode,
        "QWEN_PROBE_STATS_PATH": str(probe_stats),
    })
    probe_active = layer == 10 and probe_mode == "capture" or layer == 10 and eps in (0.0, 0.10)
    if not probe_active:
        env.pop("QWEN_PROBE_LAYERS", None)
        env.pop("QWEN_PROBE_MODE", None)
    cmd = [
        str(BIN), "-m", str(CORE), "--ple", str(PLE), "-ngl", "99", "-cmoe",
        "-c", "512", "-t", "4", "-tb", "4", "--seed", "20261209",
        "-f", str(CORPUS), "--chunks", str(chunks),
    ]
    reference_path = Path(ref_path) if ref_path is not None else DATA / f"ref_l{layer}_c{chunks}.kld"
    if compare:
        env["KLD_TOKEN_DUMP_PATH"] = str(token_dump)
        cmd += ["--kl-divergence", "--kl-divergence-base", str(reference_path)]
    else:
        cmd += ["--kl-divergence-base", str(reference_path)]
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
    stop.set()
    th.join(timeout=1)
    wall = time.time() - t0
    return {
        "name": name, "layer": layer, "kind": kind, "eps": eps, "seed": seed,
        "rc": rc, "wall_s": wall, "peak_vram_mib": peak,
        "log": str(log), "token_dump": str(token_dump), "perturb_stats": str(perturb_stats),
        "probe_stats": str(probe_stats),
    }


def percentile(vals, q):
    if not vals:
        return None
    vals = sorted(vals)
    pos = (len(vals) - 1) * q / 100.0
    lo = int(math.floor(pos)); hi = int(math.ceil(pos))
    if lo == hi:
        return vals[lo]
    return vals[lo] * (hi - pos) + vals[hi] * (pos - lo)


def summarize_token_file(path, manifest):
    if not path.exists() or path.stat().st_size == 0:
        return []
    rows = []
    with path.open() as f:
        for row in csv.DictReader(f):
            rows.append({k: float(v) if k not in ("global_pos", "current_token", "target_token") else int(float(v)) for k, v in row.items()})
    ranges = manifest["token_ranges"]
    def domain_for(pos):
        for r in ranges:
            if r["content_start"] <= pos < r["content_end"]:
                return r["domain"]
        return "other"
    groups = {"ALL": rows}
    for row in rows:
        groups.setdefault(domain_for(row["global_pos"] + 1), []).append(row)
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
            "n_tokens": len(vals),
            "mean_kld": sum(kld) / len(kld),
            "median_kld": statistics.median(kld),
            "p90_kld": percentile(kld, 90),
            "max_kld": max(kld),
            "mean_abs_kld": sum(abs(x) for x in kld) / len(kld),
            "mean_delta_nll": sum(dnll) / len(dnll),
            "ppl_ratio": math.exp((sum(nll) / len(nll)) - (sum(bnll) / len(bnll))),
            "top1_agreement": sum(top) / len(top),
        })
    return out


def probe_domain(pos, manifest):
    for r in manifest["token_ranges"]:
        if r["content_start"] <= pos < r["content_end"]:
            return r["domain"]
    return "other"


def summarize_probe_file(path, manifest):
    if not path.exists() or path.stat().st_size == 0:
        return {}
    dedup = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            key = (int(row["probe_layer"]), int(row["global_pos"]))
            dedup[key] = float(row["hidden_relative_l2"])
    vals = {}
    for (layer, pos), value in dedup.items():
        vals.setdefault((layer, "ALL"), []).append(value)
        domain = probe_domain(pos, manifest)
        if domain != "other":
            vals.setdefault((layer, domain), []).append(value)
    grouped = {}
    for (layer, domain), xs in vals.items():
        grouped.setdefault(domain, {}).update({
            f"hidden_l{layer}_mean_rel_l2": sum(xs) / len(xs),
            f"hidden_l{layer}_p90_rel_l2": percentile(xs, 90),
            f"hidden_l{layer}_max_rel_l2": max(xs),
        })
    return grouped


def intervention_rel_stats(path):
    if not path.exists() or path.stat().st_size == 0:
        return {}
    vals = []
    with path.open() as f:
        for row in csv.DictReader(f):
            vals.append((float(row["mean_relative_l2"]), float(row["max_relative_l2"])))
    if not vals:
        return {}
    return {
        "local_mean_relative_l2": sum(x[0] for x in vals) / len(vals),
        "local_max_relative_l2": max(x[1] for x in vals),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=10)
    ap.add_argument("--chunks", type=int, default=5)
    ap.add_argument("--budget-s", type=float, default=780)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--eps010-only", action="store_true")
    args = ap.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text())
    runs = []
    wall_total = 0.0

    ref = DATA / f"ref_l{args.layer}_c{args.chunks}.kld"
    probe_dir = DATA / f"probe_refs_l{args.layer}_c{args.chunks}"
    if not ref.exists():
        ref_tmp = ref.with_name(ref.name + ".tmp")
        ref_tmp.unlink(missing_ok=True)
        if probe_dir.exists():
            shutil.rmtree(probe_dir)
        probe_dir.mkdir(parents=True, exist_ok=True)
        r = run_one(f"reference_l{args.layer}_c{args.chunks}", args.layer, "zero", 0, 20261209, args.chunks,
                    compare=False, probe_mode="capture", timeout=max(1, args.budget_s - wall_total),
                    ref_path=ref_tmp)
        runs.append(r); wall_total += r["wall_s"]
        if r["rc"] != 0:
            ref_tmp.unlink(missing_ok=True)
            raise RuntimeError(f"reference failed: {r['log']}")
        os.replace(ref_tmp, ref)

    configs = [
        ("zero", "zero", 0.0, 20261209),
        ("random_e001", "random", 0.01, 20261209),
        ("random_e005", "random", 0.05, 20261209),
        ("random_e010", "random", 0.10, 20261209),
        ("random_e010_s2", "random", 0.10, 20261210),
        ("self_e001", "self", 0.01, 20261209),
        ("self_e005", "self", 0.05, 20261209),
        ("self_e010", "self", 0.10, 20261209),
        ("roll_e001", "roll", 0.01, 20261209),
        ("roll_e005", "roll", 0.05, 20261209),
        ("roll_e010", "roll", 0.10, 20261209),
    ]
    if args.quick:
        configs = configs[:5]
    if args.eps010_only:
        configs = [c for c in configs if c[2] in (0.0, 0.10) and c[0] != "random_e010_s2"]
    completed = []
    for name, kind, eps, seed in configs:
        if wall_total >= args.budget_s:
            break
        rname = f"l{args.layer}_{name}"
        remaining = max(1, args.budget_s - wall_total)
        r = run_one(rname, args.layer, kind, eps, seed, args.chunks, compare=True, probe_mode="compare", timeout=min(420, remaining))
        runs.append(r); wall_total += r["wall_s"]
        if r["rc"] == 0:
            completed.append(r)

    csv_path = OUT / f"DOWNSTREAM_SENSITIVITY_L{args.layer}.csv"
    csv_path.unlink(missing_ok=True)

    rows = []
    quality = {"runs": runs, "wall_total_s": wall_total, "layer": args.layer, "chunks": args.chunks}
    for r in completed:
        base = {
            "layer": r["layer"], "intervention": r["name"].split("_", 1)[1] if "_l" not in r["name"] else r["name"],
            "kind": r["kind"], "eps": r["eps"], "seed": r["seed"], "rc": r["rc"],
            "wall_s": r["wall_s"], "peak_vram_mib": r["peak_vram_mib"],
        }
        base.update(intervention_rel_stats(Path(r["perturb_stats"])))
        hidden_by_domain = summarize_probe_file(Path(r["probe_stats"]), manifest)
        for dom in summarize_token_file(Path(r["token_dump"]), manifest):
            row = dict(base)
            row.update(dom)
            row.update(hidden_by_domain.get(dom["domain"], {}))
            rows.append(row)

    if rows:
        fields = sorted({k for row in rows for k in row})
        with csv_path.open("w", newline="") as f:
            w = csv.DictWriter(f, fields)
            w.writeheader(); w.writerows(rows)
    quality["summary_csv"] = str(csv_path)
    quality["n_completed"] = len(completed)
    qpath = OUT / f"LOGITS_QUALITY_L{args.layer}.json"
    qpath.write_text(json.dumps(quality, indent=2) + "\n")
    print(json.dumps({"csv": str(csv_path), "quality": str(qpath), "wall_total_s": wall_total, "completed": len(completed)}))


if __name__ == "__main__":
    main()
