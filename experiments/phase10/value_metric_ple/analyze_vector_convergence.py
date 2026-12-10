#!/usr/bin/env python3
"""Bounded convergence diagnostic for the equal-byte PVQ full-Gram block coordinate search."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "experiments" / "phase9" / "context_gated_ple"))
sys.path.insert(0, str(ROOT / "experiments" / "phase5" / "ple_compensation"))

from phase5_common import bf16_round_np  # noqa: E402
from explore_metric_vector_codebooks import continuous_scale_for_shape, exact_block_cd, exact_scale_index, fit_log_codebook, initial_assign, rms_scale, train_product_codebooks  # noqa: E402
from phase10_common import OUT, collect_teacher_rows, gram_blocks, value_metrics, write_csv  # noqa: E402


def main() -> None:
    t0 = time.time()
    rows = collect_teacher_rows()
    grams = gram_blocks()
    xall = rows["values"].astype(np.float64)
    per_head = []
    aggregate = {}
    for h in range(16):
        hm = rows["heads"] == h
        x = xall[hm]
        cal = rows["cal_counts"][hm] > 0
        unseen = (rows["val_counts"][hm] > 0) & (rows["cal_counts"][hm] == 0)
        g = grams["value"][h]
        xc = x[cal]
        base = rms_scale(xc)
        yc = xc / base[:, None]
        cb = train_product_codebooks(yc, 8, 256, g)
        shape_cal, assign_cal = initial_assign(yc, cb.astype(np.float64), g, 8)
        shape_cal, assign_cal, _ = exact_block_cd(yc, cb.astype(np.float64), assign_cal, g, 8, sweeps=2)
        scale_cb = fit_log_codebook(continuous_scale_for_shape(xc, shape_cal, g))
        xu = x[unseen]
        sc0 = rms_scale(xu)
        yu = xu / sc0[:, None]
        shape, assignment = initial_assign(yu, cb.astype(np.float64), g, 8)
        vb = grams["value_proj"][:, h * 128:(h + 1) * 128]
        for sweep in range(6):
            shape, assignment, info = exact_block_cd(yu, cb.astype(np.float64), assignment, g, 8, sweeps=1)
            _idx, sc = exact_scale_index(xu, shape, g, scale_cb)
            q = bf16_round_np((sc[:, None] * shape).astype(np.float32)).astype(np.float64)
            vm = value_metrics(xu, q, vb)
            mean = float(np.mean(vm["value_rel_l2"]))
            changes = info["changes_by_sweep"][0] if info["changes_by_sweep"] else 0
            per_head.append({
                "head": h,
                "sweep": sweep + 1,
                "validation_unseen_rows": int(np.sum(unseen)),
                "value_rel_l2_mean": mean,
                "accepted_block_changes": int(changes),
                "evidence": "MEASURED convergence diagnostic on validation-unseen rows only; codebook/scale fitting calibration-only; search remains local",
            })
            a = aggregate.setdefault(sweep + 1, [0.0, 0.0, 0])
            a[0] += mean * np.sum(unseen)
            a[1] += np.sum(unseen)
            a[2] += int(changes)
    rows_out = per_head + [{
        "head": "all_weighted",
        "sweep": sweep,
        "validation_unseen_rows": int(vals[1]),
        "value_rel_l2_mean": vals[0] / vals[1],
        "accepted_block_changes": vals[2],
        "evidence": "MEASURED weighted aggregate across heads; validation used only for evaluation",
    } for sweep, vals in sorted(aggregate.items())]
    write_csv(OUT / "VECTOR_CONVERGENCE_DIAGNOSTIC.csv", rows_out)
    print({"event": "phase10_vector_convergence", "wall_time_s": time.time() - t0})


if __name__ == "__main__":
    main()
