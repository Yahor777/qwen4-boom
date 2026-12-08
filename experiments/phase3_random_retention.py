#!/usr/bin/env python3
"""Uniform random PLE row-retention ablations with exact storage accounting."""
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
from phase3_importance_retention import retained_exact_bytes


def keep_mask(ids: np.ndarray, pct: int) -> np.ndarray:
    x = ids.astype(np.uint64)
    mixed = (x * np.uint64(2862933555777941757) + np.uint64(3037000493)) & np.uint64((1 << 64) - 1)
    return (mixed % np.uint64(100)) < np.uint64(pct)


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
    records = []
    for pct in (50, 25, 10, 1):
        mask = keep_mask(eval_ids, pct)
        recon = np.zeros_like(ev)
        recon[mask] = ev[mask]
        nrows = int(round((pct / 100.0) * p3.TOTAL_ROWS))
        total, access = retained_exact_bytes(nrows)
        rec = p3.evaluate_method(
            f"random_retain{pct}_exact", "random deletion/retention", ev, recon, eval_ids,
            meta["counts"], meta["counts"]["domains"], proj, hs, total / p3.TOTAL_ROWS, 0, 0.0,
            access, f"deterministic mixed-row-id uniform retention; target retained {pct}%; sample retained {mask.mean():.4f}",
        )
        rec["total_bytes"] = float(total)
        rec["total_gib"] = float(total / 1024**3)
        rec["compression_vs_bf16"] = float((p3.TOTAL_ROWS * 256.0) / total)
        rec["target_retained_fraction"] = pct / 100.0
        rec["eval_sample_retained_fraction"] = float(mask.mean())
        records.append(rec)
    out = outdir / "ple_random_retention_results.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in records for k in r}), lineterminator="\n")
        w.writeheader()
        w.writerows(records)
    print(json.dumps({"records": len(records), "wall_time_s": time.time() - t0, "out": str(out)}, indent=2))


if __name__ == "__main__":
    main()
