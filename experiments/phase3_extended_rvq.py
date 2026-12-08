#!/usr/bin/env python3
"""Extended multi-stage/high-cardinality codecs on the same Phase 3 rows."""
from __future__ import annotations

import csv
import json
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))

from sklearn.cluster import MiniBatchKMeans
import phase3_ple_compression as p3


def fast_kmeans(x: np.ndarray, k: int, seed: int) -> np.ndarray:
    km = MiniBatchKMeans(n_clusters=k, random_state=seed, batch_size=min(1024, len(x)), max_iter=30, n_init=1, reassignment_ratio=0.01).fit(x)
    return bf16_round(km.cluster_centers_.astype(np.float32))


p3.kmeans = fast_kmeans

from phase3_ple_compression import (
    WIDTH,
    PQ,
    bf16_round,
    bf16_u16_to_f32,
    choose_rows,
    encode_rvq,
    evaluate_method,
    fetch_rows,
    fit_rvq,
    head_of_rows,
    kmeans,
    load_projections,
    nearest,
    rms_scale,
    trace_domains,
)


def main() -> None:
    t0 = time.time()
    outdir = ROOT / "results" / "phase3" / "cpu2"
    traces = trace_domains()
    fit_ids, eval_ids, meta = choose_rows(traces, 12288, 1536)
    all_ids = np.sort(np.unique(np.concatenate([fit_ids, eval_ids])))
    u16 = fetch_rows(all_ids, workers=8)
    pos = {int(r): i for i, r in enumerate(all_ids.tolist())}
    fit_rows = bf16_u16_to_f32(u16[[pos[int(r)] for r in fit_ids.tolist()]]).reshape(len(fit_ids), WIDTH).copy()
    ev = bf16_u16_to_f32(u16[[pos[int(r)] for r in eval_ids.tolist()]]).reshape(len(eval_ids), WIDTH).copy()
    proj, hs, _, _ = load_projections()
    counts_lookup = meta["counts"]
    domain_counts = counts_lookup["domains"]
    records = []
    pq_state = {}

    def add(name, family, recon, bpr, cb, access="fixed_bit_offset_direct_row", notes=""):
        records.append(evaluate_method(name, family, ev, bf16_round(recon), eval_ids, counts_lookup, domain_counts, proj, hs, bpr, cb, 0.0, access, notes))

    # Higher-cardinality RVQ: index width is accounted exactly in bits.
    for k in (1024,):
        if len(fit_rows) < k:
            continue
        for stages in (4,):
            centers = fit_rvq(fit_rows, stages, k, 991 + k + stages)
            idx, rec = encode_rvq(ev, centers)
            bits = math.ceil(math.log2(k)) * stages
            add(f"rvq{stages}_k{k}", "high-cardinality residual vector quantization", rec, bits / 8, len(centers) * k * WIDTH * 2, notes=f"{stages} stages, {math.log2(k):.0f} bits/stage")
            fs = rms_scale(fit_rows).reshape(-1, 1)
            centers_s = fit_rvq(fit_rows / fs, stages, k, 1991 + k + stages)
            es = rms_scale(ev).reshape(-1, 1)
            idx_s, recn = encode_rvq(ev / es, centers_s)
            add(f"scaled_rvq{stages}_k{k}", "scaled high-cardinality RVQ", recn * es, bits / 8 + 2, len(centers_s) * k * WIDTH * 2, notes="BF16 RMS scale + high-cardinality residual stages")

    # Higher-cardinality PQ variants.
    for subdim, k in ((8, 1024), (4, 1024), (8, 4096), (4, 4096)):
        pq = PQ(subdim, k).fit(fit_rows, 3000 + subdim * 100 + k)
        idx = pq.encode(ev)
        rec = pq.decode(idx)
        bits = (WIDTH // subdim) * math.ceil(math.log2(k))
        pq_name = f"pq{subdim}_k{k}"
        pq_state[pq_name] = pq
        add(pq_name, "high-cardinality product quantization", rec, bits / 8, pq.codebook_bytes)
        fs = rms_scale(fit_rows).reshape(-1, 1)
        pqs = PQ(subdim, k).fit(fit_rows / fs, 4000 + subdim * 100 + k)
        es = rms_scale(ev).reshape(-1, 1)
        idxs = pqs.encode(ev / es)
        scaled_name = f"scaled_pq{subdim}_k{k}"
        pq_state[scaled_name] = pqs
        add(scaled_name, "scaled high-cardinality PQ", pqs.decode(idxs) * es, bits / 8 + 2, pqs.codebook_bytes)

    # Hybrid additive correction of a scaled PQ4 base with full-width residual VQ.
    fs = rms_scale(fit_rows).reshape(-1, 1)
    base_pq = PQ(4, 256).fit(fit_rows / fs, 5104)
    es = rms_scale(ev).reshape(-1, 1)
    base = base_pq.decode(base_pq.encode(ev / es)) * es
    fit_base = base_pq.decode(base_pq.encode(fit_rows / fs)) * fs
    fit_res = fit_rows - fit_base
    ev_res = ev - base
    for k, stages in ((256, 2), (256, 4), (1024, 2)):
        centers = fit_rvq(fit_res, stages, k, 6100 + k + stages)
        _, addrec = encode_rvq(ev_res, centers)
        rec = bf16_round(base + addrec)
        bits = stages * math.ceil(math.log2(k))
        add(f"scaled_pq4_rvq{stages}_k{k}", "PQ plus residual multi-stage hybrid", rec, 34 + bits / 8, base_pq.codebook_bytes + len(centers) * k * WIDTH * 2, notes="scaled PQ4 base plus additive full-width residual quantization")

    out = outdir / "ple_compression_extended.csv"
    fieldnames = sorted({k for r in records for k in r})
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        w.writerows(records)
    state_path = outdir / "ple_extended_codec_state.pkl"
    with state_path.open("wb") as f:
        pickle.dump({"pq": pq_state}, f)
    print(json.dumps({"records": len(records), "wall_time_s": time.time() - t0, "out": str(out), "state": str(state_path)}, indent=2))


if __name__ == "__main__":
    main()
