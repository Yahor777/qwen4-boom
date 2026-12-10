#!/usr/bin/env python3
"""Run balanced independent-corpus validation of frozen mixed-rate PLE allocations."""

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/phase8/reference_correct"
DATA = Path("/home/ubuntu/data/phase8_reference")
BIN = Path("/home/ubuntu/repos/llama.cpp/build-cuda/bin/llama-perplexity")
CORE = Path("/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
PLE = Path("/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf")
CORPUS = ROOT / "data/phase8/independent_domains/phase8_balanced_corpus.txt"
CORPUS_MANIFEST = ROOT / "data/phase8/independent_domains/CORPUS_MANIFEST.json"
REF = DATA / "mixed_ple/reference/phase8_ref.kld"
DOMAINS = ["english", "russian", "python_code", "math", "json_tool", "javascript", "polish"]
PHYSICAL = {
    "exact_bf16_control": (40960917696, 16.0),
    "scalar1": (2901315056, 1.0),
    "scalar2": (5461372400, 2.0),
    "combined7": (3080519072, None),
    "combined10": (3157320784, None),
    "combined42": (3976539136, None),
    "random7": (3080519072, None),
    "random10": (3157320784, None),
    "random42": (3976539136, None),
}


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
    vals = sorted(vals)
    if not vals:
        return None
    pos = (len(vals) - 1) * q / 100.0
    lo = int(math.floor(pos)); hi = int(math.ceil(pos))
    if lo == hi:
        return vals[lo]
    return vals[lo] * (hi - pos) + vals[hi] * (pos - lo)


def run_process(name, mode, chunks, compare=True, alloc=None, row_dump=None, debug_out=None, timeout=150):
    run_dir = DATA / "mixed_ple" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    log = run_dir / "run.log"
    token_dump = run_dir / "tokens.csv"
    for p in (token_dump,):
        p.unlink(missing_ok=True)
    if row_dump:
        Path(row_dump).unlink(missing_ok=True)
    if debug_out:
        Path(debug_out).unlink(missing_ok=True)
    env = os.environ.copy()
    env["QWEN_PLE_MODE"] = mode
    env.pop("QWEN_PLE_UV_PATH", None)
    env.pop("QWEN_PERTURB_LAYER", None)
    env.pop("QWEN_NATIVE_OUT_DUMP_PATH", None)
    if alloc:
        env["QWEN_PLE_ALLOC_PATH"] = str(alloc)
    else:
        env.pop("QWEN_PLE_ALLOC_PATH", None)
    if row_dump:
        env["QWEN_PLE_ROW_DUMP_PATH"] = str(row_dump)
    else:
        env.pop("QWEN_PLE_ROW_DUMP_PATH", None)
    if debug_out:
        env["QWEN_PLE_DEBUG_OUT_PATH"] = str(debug_out)
    else:
        env.pop("QWEN_PLE_DEBUG_OUT_PATH", None)
    cmd = [
        str(BIN), "-m", str(CORE), "--ple", str(PLE), "-ngl", "99", "-cmoe",
        "-c", "512", "-t", "4", "-tb", "4", "--seed", "20261209",
        "-f", str(CORPUS), "--chunks", str(chunks),
    ]
    if compare:
        env["KLD_TOKEN_DUMP_PATH"] = str(token_dump)
        cmd += ["--kl-divergence", "--kl-divergence-base", str(REF)]
    else:
        cmd += ["--kl-divergence-base", str(REF)]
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
    return {"name": name, "mode": mode, "rc": rc, "wall_s": time.time() - t0, "peak_vram_mib": peak, "tokens": str(token_dump), "log": str(log)}


def read_tokens(path):
    with Path(path).open() as f:
        return [{k: float(v) if k not in ("global_pos", "current_token", "target_token") else int(float(v)) for k, v in row.items()} for row in csv.DictReader(f)]


def domain_for_pos(pos):
    idx = min(int(pos) // 512, len(DOMAINS) - 1)
    return DOMAINS[idx]


def summarize(rows):
    groups = {"ALL": rows}
    for row in rows:
        groups.setdefault(domain_for_pos(row["global_pos"] + 1), []).append(row)
    out = []
    for domain, vals in sorted(groups.items()):
        if not vals:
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


def reference_meta(chunks):
    return {
        "format": "phase8-balanced-reference-v1",
        "chunks": int(chunks),
        "corpus_sha256": file_sha256(CORPUS),
        "core_sha256": "6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033",
        "ple_sha256": "7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49",
    }


def allocations_current(row_dump, arms):
    meta_path = DATA / "ple_alloc_meta.json"
    if not meta_path.exists():
        return False
    try:
        meta = json.loads(meta_path.read_text())
    except Exception:
        return False
    if meta.get("format") != "phase8-mixed-allocation-v1" or meta.get("row_dump_sha256") != file_sha256(row_dump):
        return False
    table_hashes = meta.get("tables", {})
    for _name, _mode, alloc in arms:
        if alloc is None:
            continue
        path = Path(alloc)
        key = path.name.removeprefix("ple_alloc_").removesuffix(".csv")
        if not path.exists() or table_hashes.get(key) != file_sha256(path):
            return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=int, default=7)
    ap.add_argument("--budget-s", type=float, default=330)
    args = ap.parse_args()

    arms = [
        ("exact_bf16_control", "dumponly", None),
        ("scalar1", "scalar1", None),
        ("scalar2", "scalar2", None),
        ("combined7", "mixed_combined7", DATA / "ple_alloc_combined7.csv"),
        ("combined10", "mixed_combined10", DATA / "ple_alloc_combined10.csv"),
        ("combined42", "mixed_combined42", DATA / "ple_alloc_combined42.csv"),
        ("random7", "mixed_combined7", DATA / "ple_alloc_random7.csv"),
        ("random10", "mixed_combined10", DATA / "ple_alloc_random10.csv"),
        ("random42", "mixed_combined42", DATA / "ple_alloc_random42.csv"),
    ]

    ref_dir = DATA / "mixed_ple/reference"
    ref_dir.mkdir(parents=True, exist_ok=True)
    gpu_wall = 0.0
    reference_wall_current = 0.0
    runs = []
    row_dump = ref_dir / "ple_rows.csv"
    meta_path = ref_dir / "reference_meta.json"
    ref_run_path = ref_dir / "reference_run.json"
    expected_meta = reference_meta(args.chunks)
    reference_valid = REF.exists() and row_dump.exists() and meta_path.exists()
    if reference_valid:
        try:
            reference_valid = json.loads(meta_path.read_text()) == expected_meta
        except Exception:
            reference_valid = False
    if (REF.exists() or row_dump.exists() or meta_path.exists() or ref_run_path.exists()) and not reference_valid:
        for path in (REF, row_dump, meta_path, ref_run_path):
            path.unlink(missing_ok=True)
        for name, _mode, _alloc in arms:
            arm_dir = DATA / "mixed_ple" / name
            if arm_dir.exists():
                shutil.rmtree(arm_dir)
        for alloc in DATA.glob("ple_alloc_*.csv"):
            alloc.unlink()
        (DATA / "ple_alloc_meta.json").unlink(missing_ok=True)
        (DATA / "ple_quant_reference_sample.npz").unlink(missing_ok=True)
    if not REF.exists() or not row_dump.exists():
        r = run_process("reference", "dumponly", args.chunks, compare=False, row_dump=row_dump, timeout=max(1.0, min(180.0, args.budget_s)))
        runs.append(r); gpu_wall += r["wall_s"]
        if r["rc"] != 0:
            raise RuntimeError(f"reference generation failed: {r['log']}")
        meta_path.write_text(json.dumps(expected_meta, indent=2) + "\n")
        reference_wall_current = r["wall_s"]
        ref_run_path.write_text(json.dumps({"wall_s": r["wall_s"], "peak_vram_mib": r["peak_vram_mib"], "estimated_upper_bound": False}, indent=2) + "\n")
    if not ref_run_path.exists():
        ref_run_path.write_text(json.dumps({"wall_s": 180.0, "peak_vram_mib": None, "estimated_upper_bound": True, "note": "reference pre-existed without measured runtime metadata"}, indent=2) + "\n")
    ref_run = json.loads(ref_run_path.read_text())
    if not allocations_current(row_dump, arms):
        for alloc in DATA.glob("ple_alloc_*.csv"):
            alloc.unlink()
        (DATA / "ple_alloc_meta.json").unlink(missing_ok=True)
        (DATA / "ple_quant_reference_sample.npz").unlink(missing_ok=True)
    missing_allocations = [Path(alloc) for _name, _mode, alloc in arms if alloc is not None and not Path(alloc).exists()]
    if missing_allocations:
        builder = ROOT / "experiments/phase8/reference_correct/build_mixed_ple_allocations.py"
        subprocess.run([sys.executable, str(builder)], check=True, cwd=ROOT)
        still_missing = [str(p) for p in missing_allocations if not p.exists()]
        if still_missing:
            raise RuntimeError(f"allocation builder did not create required tables: {still_missing}")

    for name, mode, alloc in arms:
        remaining = args.budget_s - gpu_wall
        if remaining <= 0:
            raise RuntimeError(f"GPU budget exhausted before {name}: spent {gpu_wall:.3f}s of {args.budget_s:.3f}s")
        debug = DATA / "mixed_ple" / name / "ple_debug.bin" if name == "combined10" else None
        r = run_process(name, mode, args.chunks, compare=True, alloc=alloc, debug_out=debug, timeout=max(1.0, min(150.0, remaining)))
        runs.append(r); gpu_wall += r["wall_s"]
        if r["rc"] != 0:
            raise RuntimeError(f"{name} failed rc={r['rc']}: {r['log']}")

    rows_out = []
    token_rows = []
    for r in runs:
        if r["name"] == "reference" or not Path(r["tokens"]).exists():
            continue
        toks = read_tokens(r["tokens"])
        phys, scalar_bits = PHYSICAL[r["name"]]
        for s in summarize(toks):
            rows_out.append({
                "candidate_id": r["name"],
                "reference_id": "exact_bf16_ple_controlled_iq3_core",
                "physical_bytes": phys,
                "layout": "PR24 compact random-access mixed Scalar1/Scalar2; nominal full-table byte total" if r["name"].startswith(("combined", "random")) else "uniform scalar or exact BF16 control",
                **s,
                "evidence": "MEASURED controlled surrogate complete-model teacher-forced logits; not full BF16 model proof",
            })
        for x in toks:
            pos = int(x["global_pos"])
            token_rows.append({
                "sequence_id": pos // 512,
                "token_position": pos,
                "domain": domain_for_pos(pos + 1),
                "reference_id": "exact_bf16_ple_controlled_iq3_core",
                "candidate_id": r["name"],
                "local_residual_norm": "",
                "reference_norm": "",
                "kl": x["kld"],
                "delta_nll": x["delta_nll"],
                "same_top1": int(x["same_top"]),
            })

    fields = sorted({k for r in rows_out for k in r})
    with (OUT / "MIXED_PLE_VALIDATION.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows_out)

    token_path = OUT / "TOKENWISE_LOGITS_QUALITY.csv"
    existing = []
    ple_ids = {x[0] for x in arms}
    if token_path.exists():
        with token_path.open() as f:
            existing = [row for row in csv.DictReader(f) if row.get("candidate_id") not in ple_ids]
    tfields = ["sequence_id", "token_position", "domain", "reference_id", "candidate_id", "local_residual_norm", "reference_norm", "kl", "delta_nll", "same_top1"]
    with token_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=tfields)
        w.writeheader(); w.writerows(existing + token_rows)

    validation_runs_wall = gpu_wall - reference_wall_current
    reference_generation_wall = float(ref_run["wall_s"])
    summary = {"runs": runs, "validation_runs_wall_s": validation_runs_wall, "gpu_wall_total_including_reference_s": validation_runs_wall + reference_generation_wall, "reference_generation_wall_s": reference_generation_wall, "reference_generation_peak_vram_mib": ref_run.get("peak_vram_mib"), "reference_generation_estimated_upper_bound": bool(ref_run.get("estimated_upper_bound")), "rows": len(rows_out), "corpus_sha256": file_sha256(CORPUS), "reference_sha256": file_sha256(REF)}
    (OUT / "MIXED_PLE_RUNS.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"runs": [r["name"] for r in runs], "gpu_wall_s": gpu_wall, "rows": len(rows_out)}))


if __name__ == "__main__":
    main()
