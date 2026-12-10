#!/usr/bin/env python3
"""Physical one-byte scale-index encoding for joint value+key optimized sign rows."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "experiments" / "phase9" / "context_gated_ple"))
sys.path.insert(0, str(ROOT / "experiments" / "phase5" / "ple_compensation"))

from analyze_representation import kmeans_1d  # noqa: E402
from phase5_common import bf16_round_np  # noqa: E402
from phase9_common import HEADS  # noqa: E402
from phase10_common import OUT, collect_teacher_rows, gram_blocks, objective_rows, rel_rows, unpack_signs, value_metrics, write_csv  # noqa: E402
from run_binary_metric_optimization import exact_scale_index  # noqa: E402

LAMBDAS = (0.01, 0.03, 0.1)


def fit_scale_cb(scales: np.ndarray) -> np.ndarray:
    centers = kmeans_1d(np.log2(np.maximum(scales.astype(np.float64), 1e-300)), 256)
    return bf16_round_np((2.0 ** centers).astype(np.float32)).astype(np.float32)


def main() -> None:
    t0 = time.time()
    rows = collect_teacher_rows()
    grams = gram_blocks()
    z = np.load(OUT / "BINARY_CODES.npz")
    xall = rows["values"].astype(np.float64)
    out_arrays = {}
    csv_rows = []
    for lam in LAMBDAS:
        tag = str(lam).replace('.', 'p')
        signs = unpack_signs(z[f"joint_lambda_{tag}_signs_packed"])
        cont = z[f"joint_lambda_{tag}_scale"].astype(np.float64)
        qout = np.zeros_like(xall)
        scale_idx = np.zeros(len(xall), dtype=np.uint8)
        cbs = []
        for h in range(HEADS):
            hm = rows["heads"] == h
            cal = hm & (rows["cal_counts"] > 0)
            gjoint = grams["joint_scaled"][lam][h]
            cb = fit_scale_cb(cont[cal])
            cbs.append(cb)
            idx, sc = exact_scale_index(xall[hm], signs[hm], gjoint, cb)
            q = bf16_round_np((sc[:, None] * signs[hm]).astype(np.float32)).astype(np.float64)
            qout[hm] = q
            scale_idx[hm] = idx
            vb = grams["value_proj"][:, h * 128:(h + 1) * 128]
            for split, mask in (
                ("all_unique", hm),
                ("validation_unseen_in_calibration", hm & (rows["val_counts"] > 0) & (rows["cal_counts"] == 0)),
            ):
                if not np.any(mask):
                    continue
                x = xall[mask]; q = qout[mask]
                vm = value_metrics(x, q, vb)
                obj = objective_rows(x, q, grams["value"][h])
                den = objective_rows(x, np.zeros_like(x), grams["value"][h]) + 1e-30
                csv_rows.append({
                    "variant": f"Fdiscrete_joint_value_key_lambda{tag}",
                    "head": h,
                    "split": split,
                    "rows": int(np.sum(mask)),
                    "payload_bytes_per_row": 17,
                    "row_rel_l2_mean": float(np.mean(rel_rows(x, q))),
                    "value_rel_l2_mean": float(np.mean(vm["value_rel_l2"])),
                    "value_rel_l2_p90": float(np.percentile(vm["value_rel_l2"], 90)),
                    "value_cosine_mean": float(np.mean(vm["value_cosine"])),
                    "value_objective_rel_mean": float(np.mean(obj / den)),
                    "evidence": "MEASURED physical discrete joint-criterion row encoding; scale codebook fitted on calibration rows only",
                })
        out_arrays[f"joint_lambda_{tag}_discrete_scale_index"] = scale_idx
        out_arrays[f"joint_lambda_{tag}_scale_codebooks"] = np.stack(cbs).astype(np.float32)
        out_arrays[f"joint_lambda_{tag}_decoded_f32"] = qout.astype(np.float32)
    np.savez_compressed(OUT / "JOINT_DISCRETE_CODES.npz", row_id=rows["ids"], head=rows["heads"], **out_arrays)
    write_csv(OUT / "JOINT_DISCRETE_ROW_METRICS.csv", csv_rows)
    print({"event": "phase10_joint_discrete", "rows": len(csv_rows), "wall_time_s": time.time() - t0})


if __name__ == "__main__":
    main()
