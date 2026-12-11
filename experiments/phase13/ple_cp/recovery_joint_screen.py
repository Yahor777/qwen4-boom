#!/usr/bin/env python3
"""Calibration-only recovery/adaptation screen on corrected Phase12 layer10 handoff."""
from __future__ import annotations

import json
import time

import numpy as np
import torch

from phase13_common import LAYER10_HANDOFF, OUT, json_dump, write_csv

NROWS = 3584
DIM = 2048
TRAIN_END = 2048  # calibration chunks 0..3; validation chunks 4..6


def load_f32(name: str) -> np.ndarray:
    path = LAYER10_HANDOFF / name
    arr = np.fromfile(path, dtype=np.float32)
    if arr.size != NROWS * DIM:
        raise AssertionError(f"{name}: unexpected size {arr.size}")
    return arr.reshape(NROWS, DIM)


def rel_l2(x: np.ndarray, ref: np.ndarray) -> np.ndarray:
    return np.linalg.norm(x.astype(np.float64) - ref.astype(np.float64), axis=1) / (np.linalg.norm(ref.astype(np.float64), axis=1) + 1e-12)


def summarize(vals: np.ndarray, prefix: str) -> dict:
    return {
        f"{prefix}_mean": float(np.mean(vals)),
        f"{prefix}_p90": float(np.percentile(vals, 90)),
        f"{prefix}_max": float(np.max(vals)),
    }


def metrics(pred: np.ndarray, ref: np.ndarray) -> dict:
    rr = rel_l2(pred, ref)
    out = {}
    out.update(summarize(rr[TRAIN_END:], "validation_rel_l2"))
    out.update(summarize(rr[3072:], "validation_endpoint_rel_l2"))
    out.update(summarize(rr[:TRAIN_END], "calibration_rel_l2"))
    return out


def ridge_dual(x: np.ndarray, y: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray]:
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    xm = x.mean(axis=0)
    ym = y.mean(axis=0)
    xc = x - xm
    yc = y - ym
    gram = xc @ xc.T
    coef = np.linalg.solve(gram + lam * np.eye(len(gram)), yc)
    w = xc.T @ coef
    b = ym - xm @ w
    return w.astype(np.float32), b.astype(np.float32)


class MLPRecovery(torch.nn.Module):
    def __init__(self, in_dim: int, hidden: int):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(in_dim, hidden), torch.nn.GELU(), torch.nn.Linear(hidden, DIM))
        with torch.no_grad():
            self.net[-1].weight.zero_()
            self.net[-1].bias.zero_()

    def forward(self, x):
        return self.net(x)


class RankRecovery(torch.nn.Module):
    def __init__(self, rank: int):
        super().__init__()
        self.u = torch.nn.Parameter(torch.zeros(DIM, rank))
        self.v = torch.nn.Parameter(torch.zeros(rank, DIM))
        self.bias = torch.nn.Parameter(torch.zeros(DIM))
        with torch.no_grad():
            self.u.normal_(0.0, 0.02)

    def forward(self, x):
        return (x @ self.u) @ self.v + self.bias


def train_torch_model(model: torch.nn.Module, x: np.ndarray, delta: np.ndarray, epochs: int, lr: float) -> tuple[torch.nn.Module, dict]:
    torch.manual_seed(20261211)
    xt = torch.from_numpy(x.astype(np.float32))
    yt = torch.from_numpy(delta.astype(np.float32))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    t0 = time.perf_counter()
    for _ep in range(epochs):
        pred = model(xt)
        loss = torch.mean((pred - yt) ** 2)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return model.eval(), {"train_wall_time_s": time.perf_counter() - t0, "final_train_mse": float(loss), "epochs": epochs, "lr": lr}


def predict_torch(model: torch.nn.Module, x: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return model(torch.from_numpy(x.astype(np.float32))).numpy().astype(np.float32)


def main() -> None:
    torch.set_num_threads(4)
    xstu = load_f32("student_input.f32")
    yref = load_f32("reference_moe_output.f32")
    ystu = load_f32("student_moe_output.f32")
    delta = yref - ystu
    records = []

    def add(name: str, pred: np.ndarray, storage: int, flops: int, method: str, extra: dict | None = None) -> None:
        rec = {
            "candidate": name,
            "storage_bytes_bf16_or_fp32_as_specified": storage,
            "inference_multiplies_per_token_approx": flops,
            "method": method,
            **metrics(pred, yref),
            "evidence": "MEASURED corrected handoff layer10 output reconstruction; no final logits and no downstream KLD/PPL in this package",
        }
        if extra:
            rec.update(extra)
        records.append(rec)
        print(json.dumps({"event": "phase13_recovery_candidate", "candidate": name, "val": rec["validation_rel_l2_mean"], "endpoint": rec["validation_endpoint_rel_l2_mean"]}, sort_keys=True))

    add("no_recovery", ystu, 0, 0, "identity baseline")

    mean_delta = delta[:TRAIN_END].mean(axis=0, keepdims=True).astype(np.float32)
    add("calibration_mean_delta", ystu + mean_delta, DIM * 2, DIM, "constant bias fitted on calibration only")

    # Independent per-coordinate affine correction y += a*y + b*x + c.
    params = np.zeros((DIM, 3), dtype=np.float64)
    for j in range(DIM):
        a = np.column_stack([ystu[:TRAIN_END, j], xstu[:TRAIN_END, j], np.ones(TRAIN_END)])
        params[j] = np.linalg.lstsq(a, delta[:TRAIN_END, j], rcond=None)[0]
    pred = ystu + ystu * params[:, 0] + xstu * params[:, 1] + params[:, 2]
    add("diag_affine_yx", pred, DIM * 3 * 4, DIM * 3, "independent per-coordinate least squares on calibration; fp32 parameters")

    w_y, b_y = ridge_dual(ystu[:TRAIN_END], delta[:TRAIN_END], lam=1.0)
    pred = ystu + ystu @ w_y + b_y
    add("ridge_full_y_lambda1", pred, DIM * DIM * 2 + DIM * 2, DIM * DIM, "full linear ridge in dual form, predeclared lambda=1; bf16 storage accounting")

    xy_train = np.concatenate([ystu[:TRAIN_END], xstu[:TRAIN_END]], axis=1)
    xy_all = np.concatenate([ystu, xstu], axis=1)
    w_xy, b_xy = ridge_dual(xy_train, delta[:TRAIN_END], lam=1.0)
    pred = ystu + xy_all @ w_xy + b_xy
    add("ridge_full_xy_lambda1", pred, 2 * DIM * DIM * 2 + DIM * 2, 2 * DIM * DIM, "full linear ridge on student output+input, predeclared lambda=1; bf16 storage accounting")

    for name, model, xin, epochs, lr in [
        ("rank64_linear_y", RankRecovery(64), ystu, 160, 3e-3),
        ("mlp64_y", MLPRecovery(DIM, 64), ystu, 120, 3e-3),
        ("mlp64_xy", MLPRecovery(2 * DIM, 64), xy_all, 120, 3e-3),
    ]:
        model, info = train_torch_model(model, xin[:TRAIN_END], delta[:TRAIN_END], epochs, lr)
        corr = predict_torch(model, xin)
        storage = sum(p.numel() for p in model.parameters()) * 4
        flops = sum(p.numel() for p in model.parameters())
        add(name, ystu + corr, storage, flops, "calibration-only torch training; fixed architecture/hyperparameters, no validation fitting", info)

    write_csv(OUT / "RECOVERY_SCREEN.csv", records)
    json_dump(OUT / "RECOVERY_AUDIT.json", {
        "handoff": str(LAYER10_HANDOFF),
        "rows": NROWS,
        "dim": DIM,
        "split": "rows 0..2047 calibration chunks0-3; rows2048..3583 validation chunks4-6; endpoint rows3072..3583 chunk6",
        "negative_prior": "Phase12 rank16 independent/progressive adapters worsened validation endpoints and are not rerun",
        "limitation": "compact package lacks final logits and full consecutive hidden states; this is layer10 output reconstruction evidence only",
    })
    print(json.dumps({"event": "phase13_recovery_complete", "rows": len(records)}, sort_keys=True))


if __name__ == "__main__":
    main()
