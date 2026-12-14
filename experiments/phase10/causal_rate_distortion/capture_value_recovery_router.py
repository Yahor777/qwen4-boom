#!/usr/bin/env python3
"""Capture downstream layer11 router changes along the Value-recovery alpha curve."""

import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/phase10/causal_rate_distortion"
DATA = Path("/home/ubuntu/data/phase10_causal/router_value_recovery")
P9DATA = Path("/home/ubuntu/data/phase9_causal/router_causal")
BIN = Path("/home/ubuntu/repos/llama.cpp/build-cuda/bin/llama-imatrix")
CORE = Path("/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
PLE = Path("/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf")
CORPUS = ROOT / "data/phase8/independent_domains/phase8_balanced_corpus.txt"
LAYER = 11
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
ENDPOINTS = {0.0: P9DATA / "quantized_quantized", 1.0: P9DATA / "quantized_exact"}
BASELINE = P9DATA / "exact_exact"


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


def alpha_name(alpha):
    return "alpha_" + str(alpha).replace(".", "p")


def load_ids(path):
    lines = path.with_suffix(".csv").read_text().splitlines()
    ne0, ne1, nb0, nb1 = map(int, lines[1].split(","))
    raw = np.fromfile(path, dtype=np.uint8)
    out = np.empty((ne1, ne0), dtype=np.int32)
    for row in range(ne1):
        for idx in range(ne0):
            out[row, idx] = np.frombuffer(raw[row * nb1 + idx * nb0:row * nb1 + idx * nb0 + 4], dtype=np.int32)[0]
    return out


def load_dump(dump):
    chunks = []
    i = 0
    while (dump / f"blk_{LAYER}_ffn_gate_exps_weight_ids_chunk{i}.bin").exists():
        chunks.append(load_ids(dump / f"blk_{LAYER}_ffn_gate_exps_weight_ids_chunk{i}.bin"))
        i += 1
    if not chunks:
        raise RuntimeError(f"no router id chunks in {dump}")
    ids = np.concatenate(chunks, axis=0)
    x = np.array(np.memmap(dump / f"blk_{LAYER}_ffn_gate_exps_weight.bin", dtype=np.float32, mode="r").reshape(-1, 2048))
    return x, ids


def run_capture(alpha, timeout=180):
    name = alpha_name(alpha)
    dump = DATA / name
    if dump.exists():
        shutil.rmtree(dump)
    dump.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update({
        "QWEN_ACT_DUMP_DIR": str(dump),
        "QWEN_ACT_MAX_PER_TENSOR": "5000",
        "QWEN_ACT_NAME_FILTER": f"blk.{LAYER}.ffn_gate_exps",
        "QWEN_PLE_MODE": "scalar1",
        "QWEN_PLE_CAUSAL_MODE": "value_alpha",
        "QWEN_PLE_VALUE_ALPHA": str(alpha),
    })
    for key in ("QWEN_PLE_ALLOC_PATH", "QWEN_PERTURB_LAYER", "QWEN_PLE_GATE_DUMP_PATH"):
        env.pop(key, None)
    cmd = [
        str(BIN), "-m", str(CORE), "--ple", str(PLE), "-ngl", "99", "-cmoe",
        "-c", "512", "-t", "4", "-tb", "4", "--seed", "20261209",
        "-f", str(CORPUS), "--chunks", "7",
        "-o", f"/tmp/phase10_router_{name}.gguf", "--output-frequency", "1000",
    ]
    peak = vram_used_mib(); stop = threading.Event()
    def poll():
        nonlocal peak
        while not stop.is_set():
            peak = max(peak, vram_used_mib()); time.sleep(0.2)
    t0 = time.time()
    with (dump / "run.log").open("w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        th = threading.Thread(target=poll, daemon=True); th.start()
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill(); proc.wait(); rc = -999
    stop.set(); th.join(timeout=1)
    wall = time.time() - t0
    if rc != 0:
        raise RuntimeError(f"{name} router capture failed rc={rc}: {dump/'run.log'}")
    return {"wall_s": wall, "peak_vram_mib": peak, "source": "MEASURED new phase10 run"}


def router_weights(x, ids, router):
    logits = x @ router.T
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    weights = np.take_along_axis(probs, ids, axis=1).astype(np.float32)
    weights = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-30)
    recalc = np.argsort(-probs, axis=1)[:, :8]
    top1 = float(np.mean(recalc[:, 0] == ids[:, 0]))
    overlap = np.mean([len(set(recalc[i]) & set(ids[i])) / 8 for i in range(len(ids))])
    return weights, {"top1_agreement": top1, "top8_mean_overlap": float(overlap)}


def main():
    load_only = "--load-only" in sys.argv
    runs = {}
    dumps = {"exact_exact": BASELINE}
    runs["exact_exact"] = {"wall_s": 0.0, "peak_vram_mib": 0, "source": "MEASURED reused Phase9 exact control"}
    for alpha in ALPHAS:
        name = alpha_name(alpha)
        if alpha in ENDPOINTS:
            dumps[name] = ENDPOINTS[alpha]
            runs[name] = {"wall_s": 0.0, "peak_vram_mib": 0, "source": "MEASURED reused Phase9 endpoint capture"}
        else:
            dumps[name] = DATA / name
            if load_only:
                if not (DATA / name).exists():
                    raise RuntimeError(f"--load-only requires existing router capture for {name}")
                runs[name] = {"wall_s": 0.0, "peak_vram_mib": 0, "source": "MEASURED existing phase10 capture"}
            else:
                runs[name] = run_capture(alpha)

    arrays = {name: load_dump(path) for name, path in dumps.items()}
    n = arrays["exact_exact"][1].shape[0]
    for name in arrays:
        if arrays[name][1].shape[0] != n or arrays[name][0].shape[0] != n:
            raise RuntimeError(f"capture row count mismatch for {name}")

    sys.path.insert(0, "/home/ubuntu/repos/llama.cpp/gguf-py")
    from gguf import GGUFReader
    reader = GGUFReader(str(CORE))
    router = None
    for t in reader.tensors:
        if t.name == f"blk.{LAYER}.ffn_gate_inp.weight":
            router = np.array(t.data, dtype=np.float32)
            break
    if router is None:
        raise RuntimeError("router tensor not found")

    weights = {}
    checks = {}
    for name in arrays:
        weights[name], checks[name] = router_weights(*arrays[name], router)

    rows = []
    npz_payload = {}
    base_ids = arrays["exact_exact"][1]
    for alpha in ALPHAS:
        name = alpha_name(alpha)
        pert_ids = arrays[name][1]
        top1_same = (base_ids[:, 0] == pert_ids[:, 0]).astype(np.int8)
        overlap = np.array([len(set(base_ids[i]) & set(pert_ids[i])) / 8 for i in range(n)], dtype=np.float32)
        weight_l1 = np.empty(n, dtype=np.float32)
        for i in range(n):
            wa = {int(expert): float(weight) for expert, weight in zip(base_ids[i], weights["exact_exact"][i])}
            wb = {int(expert): float(weight) for expert, weight in zip(pert_ids[i], weights[name][i])}
            weight_l1[i] = sum(abs(wa.get(expert, 0.0) - wb.get(expert, 0.0)) for expert in set(wa) | set(wb))
        rows.append({
            "alpha": alpha,
            "residual_reduction_fraction": alpha,
            "positions": int(n),
            "top1_changed_fraction": float(1.0 - np.mean(top1_same)),
            "top8_overlap_mean": float(np.mean(overlap)),
            "top8_overlap_p10": float(np.quantile(overlap, 0.1)),
            "top8_overlap_min": float(np.min(overlap)),
            "routing_weight_l1_mean": float(np.mean(weight_l1)),
            "routing_weight_l1_p90": float(np.quantile(weight_l1, 0.9)),
            "routing_weight_l1_max": float(np.max(weight_l1)),
            "evidence": "MEASURED downstream layer11 router diagnostic in controlled surrogate; exact_exact baseline; raw row order exactly paired",
        })
        npz_payload[f"{name}_top8"] = pert_ids.astype(np.int32)
        npz_payload[f"{name}_top1_same_vs_exact"] = top1_same
        npz_payload[f"{name}_top8_overlap_vs_exact"] = overlap
        npz_payload[f"{name}_routing_weights"] = weights[name].astype(np.float32)

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "VALUE_RECOVERY_ROUTER.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader(); w.writerows(rows)
    np.savez_compressed(
        OUT / "VALUE_RECOVERY_ROUTER.npz",
        position_ids=np.arange(n, dtype=np.int32),
        layer_ids=np.full(n, LAYER, dtype=np.int16),
        exact_exact_top8=base_ids.astype(np.int32),
        exact_exact_routing_weights=weights["exact_exact"].astype(np.float32),
        **npz_payload,
    )
    summary = {
        "classification": "MEASURED downstream routing oracle diagnostic along Value recovery; raw llama-imatrix parallel-microbatch row order exactly paired",
        "layer": LAYER,
        "runs": runs,
        "router_reconstruction_checks": checks,
        "rows": rows,
        "gpu_wall_s_new_phase10": sum(r.get("wall_s", 0.0) for r in runs.values()),
        "hashes": {"corpus": sha256_file(CORPUS), "npz": sha256_file(OUT / "VALUE_RECOVERY_ROUTER.npz")},
        "note": "Rows are raw order, not corpus-order position identities; relative router-change statistics are valid because every arm uses identical ordering.",
    }
    (OUT / "VALUE_RECOVERY_ROUTER_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"gpu_wall_s": summary["gpu_wall_s_new_phase10"], "rows": rows}))


if __name__ == "__main__":
    main()
