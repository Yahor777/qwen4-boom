#!/usr/bin/env python3
"""Predeclared train-size learning curve for the corrected layer10 recovery handoff."""
from __future__ import annotations

import json
import time

import numpy as np
import torch

from phase13_common import OUT, json_dump, write_csv
from recovery_joint_screen import DIM, NROWS, TRAIN_END, RankRecovery, MLPRecovery, load_f32, metrics, predict_torch, train_torch_model


def fit_diag(xstu: np.ndarray, ystu: np.ndarray, delta: np.ndarray, n: int) -> np.ndarray:
    params = np.zeros((DIM, 3), dtype=np.float64)
    for j in range(DIM):
        a = np.column_stack([ystu[:n, j], xstu[:n, j], np.ones(n)])
        params[j] = np.linalg.lstsq(a, delta[:n, j], rcond=None)[0]
    return ystu + ystu * params[:, 0] + xstu * params[:, 1] + params[:, 2]


def main() -> None:
    torch.set_num_threads(4)
    xstu = load_f32("student_input.f32")
    yref = load_f32("reference_moe_output.f32")
    ystu = load_f32("student_moe_output.f32")
    delta = yref - ystu
    records = []

    def add(candidate: str, train_rows: int, pred: np.ndarray, storage: int, flops: int, family: str, extra: dict | None = None) -> None:
        rec = {
            "candidate": candidate,
            "family": family,
            "train_rows": train_rows,
            "train_independent_document_note": "rows are token positions within only four calibration chunks; they are not fully independent documents",
            "storage_bytes": storage,
            "inference_multiplies_per_token_approx": flops,
            **metrics(pred, yref),
            "evidence": "MEASURED layer10 output reconstruction learning curve on corrected handoff; validation is not fitted; downstream NOT_MEASURED",
        }
        if extra:
            rec.update(extra)
        records.append(rec)
        print(json.dumps({"event": "phase13_recovery_curve", "candidate": candidate, "train_rows": train_rows, "val": rec["validation_rel_l2_mean"], "endpoint": rec["validation_endpoint_rel_l2_mean"]}, sort_keys=True))

    add("no_recovery", 0, ystu, 0, 0, "baseline")
    for n in (128, 256, 512, 1024, 2048):
        add(f"diag_affine_yx_train{n}", n, fit_diag(xstu, ystu, delta, n), DIM * 3 * 4, DIM * 3, "diag_affine")

    for n in (512, 1024, 2048):
        for family, factory, xin in [
            ("rank64_linear_y", lambda: RankRecovery(64), ystu),
            ("mlp64_y", lambda: MLPRecovery(DIM, 64), ystu),
        ]:
            torch.set_grad_enabled(True)
            model, info = train_torch_model(factory(), xin[:n], delta[:n], 120, 3e-3)
            torch.set_grad_enabled(False)
            corr = predict_torch(model, xin)
            storage = sum(p.numel() for p in model.parameters()) * 4
            flops = sum(p.numel() for p in model.parameters())
            add(f"{family}_train{n}", n, ystu + corr, storage, flops, family, info)

    write_csv(OUT / "RECOVERY_LEARNING_CURVE.csv", records)
    json_dump(OUT / "RECOVERY_LEARNING_CURVE_AUDIT.json", {
        "sizes": [0, 128, 256, 512, 1024, 2048],
        "split": "first n calibration rows only; validation rows2048..3583 never fitted",
        "note": "small handoff has only 2048 calibration rows from four chunks, so this is a bounded curve rather than a scaling proof",
    })
    print(json.dumps({"event": "phase13_recovery_curve_complete", "rows": len(records)}, sort_keys=True))


if __name__ == "__main__":
    main()
