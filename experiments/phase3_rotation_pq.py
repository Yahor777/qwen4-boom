#!/usr/bin/env python3
"""Rotation/PCA-balanced product quantization on the same Phase 3 rows."""
from __future__ import annotations

import csv
import json
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.cluster import MiniBatchKMeans

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))

import phase3_ple_compression as p3


def fast_kmeans(x: np.ndarray, k: int, seed: int) -> np.ndarray:
    km = MiniBatchKMeans(n_clusters=k, random_state=seed, batch_size=min(1024, len(x)), max_iter=30, n_init=1, reassignment_ratio=0.01).fit(x)
    return p3.bf16_round(km.cluster_centers_.astype(np.float32))


p3.kmeans = fast_kmeans


def random_rotation(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(p3.WIDTH, p3.WIDTH)).astype(np.float32))
    q *= np.sign(np.diag(r))[None, :]
    return q.astype(np.float32)


def pca_balanced_rotation(x: np.ndarray) -> np.ndarray:
    xc = x - x.mean(axis=0, keepdims=True)
    cov = (xc.T @ xc) / max(1, len(x) - 1)
    vals, vecs = np.linalg.eigh(cov.astype(np.float64))
    order = np.argsort(vals)[::-1]
    subdim = 4
    parts = p3.WIDTH // subdim
    perm = []
    for p in range(parts):
        for j in range(subdim):
            perm.append(int(order[p + parts * j]))
    return (vecs[:, perm]).astype(np.float32)


def transform_decode(zrec: np.ndarray, rot: np.ndarray) -> np.ndarray:
    # z = x @ rot, therefore x = z @ rot.T for an orthogonal rotation.
    return p3.bf16_round(zrec @ rot.T.astype(np.float32))


def main() -> None:
    t0 = time.time()
    outdir = ROOT / "results" / "phase3" / "cpu2"
    traces = p3.trace_domains()
    fit_ids, eval_ids, meta = p3.choose_rows(traces, 12288, 1536)
    all_ids = np.sort(np.unique(np.concatenate([fit_ids, eval_ids])))
    u16 = p3.fetch_rows(all_ids, workers=8)
    pos = {int(r): i for i, r in enumerate(all_ids.tolist())}
    fit_rows = p3.bf16_u16_to_f32(u16[[pos[int(r)] for r in fit_ids.tolist()]]).reshape(len(fit_ids), p3.WIDTH).copy()
    ev = p3.bf16_u16_to_f32(u16[[pos[int(r)] for r in eval_ids.tolist()]]).reshape(len(eval_ids), p3.WIDTH).copy()
    proj, hs, _, _ = p3.load_projections()
    counts_lookup = meta["counts"]
    domain_counts = counts_lookup["domains"]
    records = []
    state = {}

    rotations = {
        "rot": random_rotation(7331),
        "pcabal": pca_balanced_rotation(fit_rows),
    }
    fs_fit = p3.rms_scale(fit_rows).reshape(-1, 1)
    es = p3.rms_scale(ev).reshape(-1, 1)
    for rname, rot in rotations.items():
        zfit = (fit_rows / fs_fit) @ rot
        zev = (ev / es) @ rot
        for subdim, k in ((8, 1024), (4, 1024)):
            pq = p3.PQ(subdim, k).fit(zfit, 9100 + subdim * 100 + k + (0 if rname == "rot" else 17))
            idx = pq.encode(zev)
            zrec = pq.decode(idx)
            rec = transform_decode(zrec, rot) * es
            bits = (p3.WIDTH // subdim) * math.ceil(math.log2(k))
            name = f"scaled_{rname}pq{subdim}_k{k}"
            state[name] = {"pq": pq, "rotation": rot}
            records.append(p3.evaluate_method(
                name,
                "rotated balanced high-cardinality PQ",
                ev,
                p3.bf16_round(rec),
                eval_ids,
                counts_lookup,
                domain_counts,
                proj,
                hs,
                bits / 8 + 2,
                pq.codebook_bytes + rot.size * 2,
                0.0,
                "fixed_bit_offset_direct_row_dense_rotation_decode",
                "orthogonal rotation; decode requires one dense 128x128 matrix multiply per row",
            ))

    out = outdir / "ple_compression_rotation.csv"
    fieldnames = sorted({k for r in records for k in r})
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        w.writerows(records)
    state_path = outdir / "ple_rotation_codec_state.pkl"
    with state_path.open("wb") as f:
        pickle.dump({"rotpq": state}, f)
    print(json.dumps({"records": len(records), "wall_time_s": time.time() - t0, "out": str(out), "state": str(state_path)}, indent=2))


if __name__ == "__main__":
    main()
