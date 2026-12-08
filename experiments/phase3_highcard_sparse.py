#!/usr/bin/env python3
"""Sparse residual correction over high-cardinality PQ on the same rows."""
from __future__ import annotations

import csv
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))

import phase3_ple_compression as p3
from phase3_endtoend_eval import scaled_pq_reconstruct, sparse_correct


def main() -> None:
    t0 = time.time()
    outdir = ROOT / "results" / "phase3" / "cpu2"
    traces = p3.trace_domains()
    fit_ids, eval_ids, meta = p3.choose_rows(traces, 12288, 1536)
    all_ids = np.sort(np.unique(np.concatenate([fit_ids, eval_ids])))
    u16 = p3.fetch_rows(all_ids, workers=8)
    pos = {int(r): i for i, r in enumerate(all_ids.tolist())}
    ev = p3.bf16_u16_to_f32(u16[[pos[int(r)] for r in eval_ids.tolist()]]).reshape(len(eval_ids), p3.WIDTH).copy()
    proj, hs, _, _ = p3.load_projections()
    counts_lookup = meta["counts"]
    with (outdir / "ple_extended_codec_state.pkl").open("rb") as f:
        state = pickle.load(f)
    pq = state["pq"]["scaled_pq4_k1024"]
    base = scaled_pq_reconstruct(ev, pq)
    records = []
    for k in (4, 8, 16):
        rec = sparse_correct(ev, base, k)
        name = f"scaled_pq4_k1024_sparse{k}"
        records.append(p3.evaluate_method(
            name,
            "high-cardinality PQ plus sparse residual correction",
            ev,
            rec,
            eval_ids,
            counts_lookup,
            counts_lookup["domains"],
            proj,
            hs,
            42 + 3 * k,
            pq.codebook_bytes,
            3 * k,
            "fixed_offset_direct_row_fixed_sparse_correction",
            "10-bit PQ4 subindices plus BF16 row scale and fixed top-k coordinate/value residual entries",
        ))
    out = outdir / "ple_compression_highcard_sparse.csv"
    fieldnames = sorted({k for r in records for k in r})
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        w.writerows(records)
    print(json.dumps({"records": len(records), "wall_time_s": time.time() - t0, "out": str(out)}, indent=2))


if __name__ == "__main__":
    main()
