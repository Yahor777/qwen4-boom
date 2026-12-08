#!/usr/bin/env python3
"""High-bit scalar quantization baselines and grouped hybrids on the same rows."""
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


def affine_quantize(x: np.ndarray, bits: int, group: int | None = None) -> tuple[np.ndarray, float, int]:
    """Row or grouped affine uniform quantization; returns reconstruction and exact bytes."""
    levels = (1 << bits) - 1
    if group is None:
        lo = x.min(axis=1, keepdims=True)
        hi = x.max(axis=1, keepdims=True)
        scale = p3.bf16_round((hi - lo) / levels + 1e-30)
        q = np.rint((x - lo) / scale).clip(0, levels)
        rec = p3.bf16_round(lo + q * scale)
        payload = x.shape[1] * bits / 8
        overhead = 4.0  # BF16 zero point + BF16 scale per row
        return p3.bf16_round(rec), payload + overhead, 0

    parts = x.shape[1] // group
    rec = np.empty_like(x)
    for p in range(parts):
        sl = slice(p * group, (p + 1) * group)
        z = x[:, sl]
        lo = z.min(axis=1, keepdims=True)
        hi = z.max(axis=1, keepdims=True)
        scale = p3.bf16_round((hi - lo) / levels + 1e-30)
        q = np.rint((z - lo) / scale).clip(0, levels)
        rec[:, sl] = p3.bf16_round(lo + q * scale)
    payload = x.shape[1] * bits / 8
    overhead = parts * 4.0  # BF16 zero point + BF16 scale per group
    return p3.bf16_round(rec), payload + overhead, 0


def symmetric_quantize(x: np.ndarray, bits: int) -> tuple[np.ndarray, float, int]:
    qmax = (1 << (bits - 1)) - 1
    scale = p3.bf16_round((np.max(np.abs(x), axis=1, keepdims=True) / qmax) + 1e-30)
    q = np.rint(x / scale).clip(-qmax, qmax)
    rec = p3.bf16_round(q * scale)
    return rec, x.shape[1] * bits / 8 + 2.0, 0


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

    def add(name, rec, bpr, notes):
        records.append(p3.evaluate_method(
            name,
            "high-bit scalar quantization",
            ev,
            rec,
            eval_ids,
            counts_lookup,
            counts_lookup["domains"],
            proj,
            hs,
            bpr,
            0,
            0.0,
            "fixed_bit_offset_direct_row",
            notes,
        ))

    for bits in (3, 4, 5, 6):
        rec, bpr, _ = symmetric_quantize(ev, bits)
        add(f"scalar_symmetric{bits}", rec, bpr, "per-row BF16 absmax scale; signed fixed-width integers")
        rec, bpr, _ = affine_quantize(ev, bits)
        add(f"scalar_affine_row{bits}", rec, bpr, "per-row BF16 min and scale; unsigned fixed-width integers")
    for group in (32, 16):
        for bits in (3, 4):
            rec, bpr, _ = affine_quantize(ev, bits, group)
            add(f"scalar_affine_g{group}_b{bits}", rec, bpr, f"BF16 min+scale per {group}-dimensional group")

    out = outdir / "ple_compression_scalar.csv"
    fieldnames = sorted({k for r in records for k in r})
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        w.writerows(records)
    print(json.dumps({"records": len(records), "wall_time_s": time.time() - t0, "out": str(out)}, indent=2))


if __name__ == "__main__":
    main()
