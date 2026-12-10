#!/usr/bin/env python3
"""Build frozen document-independent calibration directions for Scalar1 PLE residuals."""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/phase10/causal_rate_distortion"
DATA = Path("/home/ubuntu/data/phase10_causal/directions")
PLE_GGUF = Path("/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf")
sys.path.insert(0, "/home/ubuntu/repos/llama.cpp/gguf-py")
from gguf import GGUFReader

CENTERS1 = np.array([-0.8020263314247131, 0.7969827055931091], dtype=np.float32)
HEAD_OFFSETS = np.array([0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747], dtype=np.uint64)
HEAD_VOCABS = np.array([10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339], dtype=np.uint64)
K = 32
SAMPLES_PER_HEAD = 768
SEED = 20261210


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    digest = h.hexdigest()
    return ":".join(digest[i:i + 8] for i in range(0, 64, 8))


def bf16_round_scalar(x):
    bits = np.array([x], dtype=np.float32).view(np.uint32).copy()
    bits = (bits + ((bits >> np.uint32(16)) & np.uint32(1)) + np.uint32(0x7fff)) & np.uint32(0xffff0000)
    return float(bits.view(np.float32)[0])


def bf16_u16_to_f32(arr):
    return (arr.astype(np.uint32) << 16).view(np.float32)


def scalar1_quantize_rows(exact):
    out = exact.astype(np.float32, copy=True)
    boundary = float((CENTERS1[0] + CENTERS1[1]) * 0.5)
    for i in range(exact.shape[0]):
        r = out[i]
        scale = bf16_round_scalar(float(np.sqrt(np.mean(r.astype(np.float64) ** 2))) + 1e-20)
        idx = (r / scale >= boundary).astype(np.int32)
        vals = CENTERS1[idx] * scale
        for j, x in enumerate(vals):
            r[j] = bf16_round_scalar(float(x))
    return out


def main():
    t0 = time.time()
    DATA.mkdir(parents=True, exist_ok=True)
    reader = GGUFReader(str(PLE_GGUF))
    table = reader.tensors[0].data
    rng = np.random.default_rng(SEED)
    dirs = np.empty((16, K, 128), dtype=np.float32)
    explained = []
    residual_mean_rel = []
    for head in range(16):
        ids = HEAD_OFFSETS[head] + rng.integers(0, int(HEAD_VOCABS[head]), size=SAMPLES_PER_HEAD, dtype=np.uint64)
        exact = np.empty((SAMPLES_PER_HEAD, 128), dtype=np.float32)
        for i, rid in enumerate(ids):
            exact[i] = bf16_u16_to_f32(table[int(rid)].view("<u2"))
        quant = scalar1_quantize_rows(exact)
        resid = exact - quant
        cov = resid.T @ resid / len(resid)
        vals, vecs = np.linalg.eigh(cov.astype(np.float64))
        order = np.argsort(vals)[::-1]
        vecs = vecs[:, order[:K]].T.astype(np.float32)
        # deterministic sign convention
        for j in range(K):
            pivot = np.argmax(np.abs(vecs[j]))
            if vecs[j, pivot] < 0:
                vecs[j] *= -1
        dirs[head] = vecs
        frac = vals[order[:K]].sum() / vals.sum()
        explained.append(float(frac))
        residual_mean_rel.append(float(np.mean(np.linalg.norm(resid, axis=1) / np.maximum(np.linalg.norm(exact, axis=1), 1e-30))))
    path = DATA / "ple_scalar1_row_directions_k32.f32"
    dirs.tofile(path)
    meta = {
        "classification": "ANALYTICAL calibration artifact; frozen random PLE-table row sample, independent of evaluation documents",
        "seed": SEED,
        "samples_per_head": SAMPLES_PER_HEAD,
        "k": K,
        "layout": "float32 [head=16][k=32][dim=128], row-major",
        "explained_residual_variance_fraction_top32": explained,
        "explained_mean": float(np.mean(explained)),
        "explained_min": float(np.min(explained)),
        "residual_mean_relative_l2_random_table_rows": residual_mean_rel,
        "source_sha256": sha256_file(PLE_GGUF),
        "artifact_sha256": sha256_file(path),
        "wall_cpu_s": time.time() - t0,
        "limitation": "uniform table-row calibration is not activation-frequency weighted; it is document-independent and does not fit/evaluate on the same documents",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "VALUE_DIRECTION_CALIBRATION.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({"artifact": str(path), "explained_mean": meta["explained_mean"], "explained_min": meta["explained_min"]}))


if __name__ == "__main__":
    main()
