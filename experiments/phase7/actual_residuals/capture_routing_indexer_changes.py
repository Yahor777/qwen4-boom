#!/usr/bin/env python3
"""Capture downstream router and indexer selection changes under actual residual replay."""

import csv
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/phase7/actual_residuals"
DATA = Path("/home/ubuntu/data/phase7_actual")
BIN = Path("/home/ubuntu/repos/llama.cpp/build-cuda/bin/llama-imatrix")
CORE = Path("/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
PLE = Path("/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf")
CORPUS = ROOT / "results/phase6/downstream_aware/phase6_test_corpus.txt"
RESIDUAL = DATA / "qmoe_actual_residual_l10.f32"


def load_ids(path):
    lines = path.with_suffix(".csv").read_text().splitlines()
    ne0, ne1, nb0, nb1 = map(int, lines[1].split(","))
    raw = np.fromfile(path, dtype=np.uint8)
    out = np.empty((ne1, ne0), dtype=np.int32)
    for row in range(ne1):
        for idx in range(ne0):
            out[row, idx] = np.frombuffer(raw[row * nb1 + idx * nb0:row * nb1 + idx * nb0 + 4], dtype=np.int32)[0]
    return out


def load_dump_ids(dump):
    return np.concatenate([load_ids(dump / f"blk_11_ffn_gate_exps_weight_ids_chunk{i}.bin") for i in range(5)], axis=0)


def run_capture(name, kind, chunks=5, timeout=150):
    dump = DATA / "routing_indexer" / name
    if dump.exists():
        import shutil
        shutil.rmtree(dump)
    dump.mkdir(parents=True, exist_ok=True)
    indexer_path = dump / "indexer_l11.csv"
    env = os.environ.copy()
    env.update({
        "QWEN_ACT_DUMP_DIR": str(dump),
        "QWEN_ACT_MAX_PER_TENSOR": "4000",
        "QWEN_ACT_NAME_FILTER": "blk.11.ffn_gate_exps",
        "QWEN_INDEXER_DUMP_LAYER": "11",
        "QWEN_INDEXER_DUMP_PATH": str(indexer_path),
        "QWEN_PERTURB_LAYER": "10",
        "QWEN_PERTURB_KIND": kind,
        "QWEN_PERTURB_EPS": "1",
        "QWEN_PERTURB_SEED": "20261209",
        "QWEN_PERTURB_CTX": "512",
        "QWEN_PERTURB_NSEQ": "4",
    })
    if kind == "residual":
        env["QWEN_PERTURB_FILE"] = str(RESIDUAL)
    cmd = [
        str(BIN), "-m", str(CORE), "--ple", str(PLE), "-ngl", "99", "-cmoe",
        "-c", "512", "-t", "4", "-tb", "4", "--seed", "20261209",
        "-f", str(CORPUS), "--chunks", str(chunks),
        "-o", f"/tmp/phase7_router_{name}.gguf", "--output-frequency", "1000",
    ]
    t0 = time.time()
    with (dump / "run.log").open("w") as lf:
        rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, timeout=timeout).returncode
    return {"name": name, "rc": rc, "wall_s": time.time() - t0, "dump": str(dump)}


def read_indexer(path):
    by_pos = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            pos = int(row["global_pos"])
            by_pos.setdefault(pos, set()).add(int(row["pool_index"]))
    return by_pos


def load_x(dump):
    return np.array(np.memmap(dump / "blk_11_ffn_gate_exps_weight.bin", dtype=np.float32, mode="r").reshape(-1, 2048))


def load_router11():
    import sys
    sys.path.insert(0, "/home/ubuntu/repos/llama.cpp/gguf-py")
    from gguf import GGUFReader
    reader = GGUFReader(str(CORE))
    for t in reader.tensors:
        if t.name == "blk.11.ffn_gate_inp.weight":
            return np.array(t.data, dtype=np.float32)
    raise RuntimeError("missing blk.11 router")


def probs_for(x, router, ids):
    z = x @ router.T
    z = z - z.max(axis=1, keepdims=True)
    sm = np.exp(z)
    sm /= sm.sum(axis=1, keepdims=True)
    p = np.take_along_axis(sm, ids, axis=1)
    p /= p.sum(axis=1, keepdims=True)
    return p.astype(np.float32)


def main():
    runs = []
    for name, kind in [("baseline_zero", "zero"), ("actual_residual", "residual")]:
        r = run_capture(name, kind)
        runs.append(r)
        if r["rc"] != 0:
            raise RuntimeError(f"capture {name} failed")
    base_dump = Path(runs[0]["dump"])
    pert_dump = Path(runs[1]["dump"])
    base_ids = load_dump_ids(base_dump)
    pert_ids = load_dump_ids(pert_dump)
    if base_ids.shape != pert_ids.shape:
        raise RuntimeError("router id shape mismatch")
    npos = base_ids.shape[0]

    xb = load_x(base_dump)
    xp = load_x(pert_dump)
    router = load_router11()
    base_probs = probs_for(xb, router, base_ids)
    pert_probs = probs_for(xp, router, pert_ids)

    same_top1 = (base_ids[:, 0] == pert_ids[:, 0]).astype(np.int8)
    overlap = np.array([len(set(base_ids[i]) & set(pert_ids[i])) / 8 for i in range(npos)], dtype=np.float32)
    positions = np.arange(npos, dtype=np.int32)
    layers = np.full(npos, 11, dtype=np.int16)
    np.savez_compressed(
        OUT / "ROUTER_CHANGES.npz",
        position_ids=positions,
        layer_ids=layers,
        baseline_top8=base_ids.astype(np.int32),
        perturbed_top8=pert_ids.astype(np.int32),
        routing_weights=pert_probs.astype(np.float32),
        baseline_routing_weights=base_probs.astype(np.float32),
        top1_same=same_top1,
        top8_overlap=overlap,
    )

    base_idx = read_indexer(base_dump / "indexer_l11.csv")
    pert_idx = read_indexer(pert_dump / "indexer_l11.csv")
    rows = []
    for pos in sorted(set(base_idx) & set(pert_idx)):
        a, b = base_idx[pos], pert_idx[pos]
        union = len(a | b)
        inter = len(a & b)
        rows.append({
            "layer": 11,
            "position": pos,
            "baseline_selected_count": len(a),
            "perturbed_selected_count": len(b),
            "baseline_perturbed_selected_overlap": inter,
            "jaccard_overlap": inter / max(union, 1),
            "overlap_fraction_of_baseline": inter / max(len(a), 1),
        })
    with (OUT / "INDEXER_CHANGES.csv").open("w", newline="") as f:
        fields = list(rows[0].keys())
        w = csv.DictWriter(f, fields); w.writeheader(); w.writerows(rows)

    summary = {
        "runs": runs,
        "router": {
            "positions": int(npos),
            "top1_same_fraction": float(same_top1.mean()),
            "top1_changed_fraction": float(1 - same_top1.mean()),
            "top8_overlap_mean": float(overlap.mean()),
            "top8_overlap_p10": float(np.quantile(overlap, 0.1)),
            "top8_overlap_min": float(overlap.min()),
        },
        "indexer": {
            "positions": int(len(rows)),
            "mean_jaccard_overlap": float(np.mean([r["jaccard_overlap"] for r in rows])) if rows else None,
            "p10_jaccard_overlap": float(np.quantile([r["jaccard_overlap"] for r in rows], 0.1)) if rows else None,
            "min_jaccard_overlap": float(np.min([r["jaccard_overlap"] for r in rows])) if rows else None,
        },
        "evidence": "MEASURED diagnostic downstream router/indexer selection changes in controlled surrogate; routing remains active",
    }
    (OUT / "ROUTER_INDEXER_CHANGE_SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
