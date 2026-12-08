#!/usr/bin/env python3
"""Distribution-adaptive scalar codebooks on the same rows."""
from __future__ import annotations

import csv
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))

import phase3_ple_compression as p3


def nearest1(x: np.ndarray, centers: np.ndarray) -> np.ndarray:
    return np.argmin(np.abs(x[..., None] - centers), axis=-1)


def main() -> None:
    t0 = time.time()
    outdir = ROOT / "results" / "phase3" / "cpu2"
    traces = p3.trace_domains()
    fit_ids, eval_ids, meta = p3.choose_rows(traces, 12288, 1536)
    all_ids = np.sort(np.unique(np.concatenate([fit_ids, eval_ids])))
    u16 = p3.fetch_rows(all_ids, workers=8)
    pos = {int(r): i for i, r in enumerate(all_ids.tolist())}
    fit = p3.bf16_u16_to_f32(u16[[pos[int(r)] for r in fit_ids.tolist()]]).reshape(len(fit_ids), p3.WIDTH).copy()
    ev = p3.bf16_u16_to_f32(u16[[pos[int(r)] for r in eval_ids.tolist()]]).reshape(len(eval_ids), p3.WIDTH).copy()
    proj, hs, _, _ = p3.load_projections()
    counts_lookup = meta["counts"]
    records = []
    state = {}

    def add(name, rec, bpr, cb, notes):
        records.append(p3.evaluate_method(
            name,
            "distribution-adaptive scalar codebook",
            ev,
            p3.bf16_round(rec),
            eval_ids,
            counts_lookup,
            counts_lookup["domains"],
            proj,
            hs,
            bpr,
            cb,
            0.0,
            "fixed_bit_offset_direct_row",
            notes,
        ))

    for bits in (3, 4, 5):
        k = 1 << bits
        # Row-affine normalization: store BF16 min and scale per row, train one global 1-D codebook in [0,1].
        flo = fit.min(axis=1, keepdims=True)
        fhi = fit.max(axis=1, keepdims=True)
        fscale = p3.bf16_round((fhi - flo) / max(1, k - 1) + 1e-30)
        # Centers are trained in units of the uniform affine step, so exact row scale remains BF16 minmax/levels.
        zfit = (fit - flo) / (fscale * max(1, k - 1))
        km = KMeans(n_clusters=k, random_state=4200 + bits, n_init=4, max_iter=100).fit(zfit.reshape(-1, 1))
        centers = np.sort(p3.bf16_round(km.cluster_centers_.reshape(-1).astype(np.float32)))
        elo = ev.min(axis=1, keepdims=True)
        ehi = ev.max(axis=1, keepdims=True)
        escale = p3.bf16_round((ehi - elo) / max(1, k - 1) + 1e-30)
        zev = (ev - elo) / (escale * max(1, k - 1))
        idx = nearest1(zev, centers)
        rec = elo + centers[idx] * escale * max(1, k - 1)
        name = f"scalar_cb_affine_row{bits}"
        state[name] = {"kind": "affine", "centers": centers, "bits": bits}
        add(name, rec, 16 * bits + 4, k * 2, f"global BF16 {k}-level 1-D KMeans codebook in row-normalized affine units")

        # Mean/RMS normalization: heavier concentration near zero, tails clamp to nearest extreme centroid.
        fmean = fit.mean(axis=1, keepdims=True)
        fs = p3.rms_scale(fit).reshape(-1, 1)
        zfit = (fit - fmean) / fs
        km = KMeans(n_clusters=k, random_state=5200 + bits, n_init=4, max_iter=100).fit(zfit.reshape(-1, 1))
        centers = np.sort(p3.bf16_round(km.cluster_centers_.reshape(-1).astype(np.float32)))
        emean = ev.mean(axis=1, keepdims=True)
        es = p3.rms_scale(ev).reshape(-1, 1)
        zev = (ev - emean) / es
        idx = nearest1(zev, centers)
        rec = emean + centers[idx] * es
        name = f"scalar_cb_meanrms_row{bits}"
        state[name] = {"kind": "meanrms", "centers": centers, "bits": bits}
        add(name, rec, 16 * bits + 4, k * 2, f"global BF16 {k}-level 1-D KMeans codebook in row mean/RMS units")

    out = outdir / "ple_compression_scalar_codebook.csv"
    fieldnames = sorted({k for r in records for k in r})
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        w.writerows(records)
    state_path = outdir / "ple_scalar_codebook_state.pkl"
    with state_path.open("wb") as f:
        pickle.dump(state, f)
    print(json.dumps({"records": len(records), "wall_time_s": time.time() - t0, "out": str(out), "state": str(state_path)}, indent=2))


if __name__ == "__main__":
    main()
