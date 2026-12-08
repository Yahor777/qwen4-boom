#!/usr/bin/env python3
"""Clipped high-bit scalar quantization with optional sparse outlier correction."""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))

import phase3_ple_compression as p3
from phase3_endtoend_eval import sparse_correct


def clipped_affine_quantize(x: np.ndarray, bits: int, clip_q: float) -> np.ndarray:
    levels = (1 << bits) - 1
    if clip_q == 0:
        lo = x.min(axis=1, keepdims=True)
        hi = x.max(axis=1, keepdims=True)
    else:
        lo = np.quantile(x, clip_q, axis=1, keepdims=True)
        hi = np.quantile(x, 1.0 - clip_q, axis=1, keepdims=True)
    scale = p3.bf16_round((hi - lo) / levels + 1e-30)
    q = np.rint((x - lo) / scale).clip(0, levels)
    return p3.bf16_round(lo + q * scale)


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
    records = []

    def add(name, rec, bpr, residual, notes):
        records.append(p3.evaluate_method(
            name,
            "clipped scalar quantization hybrid",
            ev,
            rec,
            eval_ids,
            counts_lookup,
            counts_lookup["domains"],
            proj,
            hs,
            bpr,
            0,
            residual,
            "fixed_bit_offset_direct_row_fixed_sparse_correction" if residual else "fixed_bit_offset_direct_row",
            notes,
        ))

    for bits, base_bytes in ((3, 52.0), (4, 68.0)):
        for clip_q in (0.005, 0.02, 0.05):
            base = clipped_affine_quantize(ev, bits, clip_q)
            tag = str(clip_q).replace("0.", "p")
            add(f"scalar_affine_row{bits}_clip{tag}", base, base_bytes, 0.0, f"per-row affine min/max replaced by {clip_q}/{1-clip_q} quantile clipping")
            for sparse_k in (2, 4, 8):
                rec = sparse_correct(ev, base, sparse_k)
                add(f"scalar_affine_row{bits}_clip{tag}_sparse{sparse_k}", rec, base_bytes + 3 * sparse_k, 3 * sparse_k, "quantile-clipped affine scalar base plus fixed sparse exact residual entries")

    out = outdir / "ple_compression_scalar_clipped.csv"
    fieldnames = sorted({k for r in records for k in r})
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        w.writerows(records)
    print(json.dumps({"records": len(records), "wall_time_s": time.time() - t0, "out": str(out)}, indent=2))


if __name__ == "__main__":
    main()
