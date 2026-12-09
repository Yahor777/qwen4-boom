#!/usr/bin/env python3
"""Reduced-width CARVQ-style corrective adaptor screen for additive PLE codes. CPU-only."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch

torch.set_num_threads(8)

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments" / "phase4" / "ple_shared"))

from ple_common import (
    TOTAL_ROWS,
    WIDTH,
    additive_decode,
    artifact_dir,
    bf16_round_np,
    domains,
    error_summary,
    json_dump,
    load_rows,
    load_trace_arrays,
    relative_errors,
    union_rows_and_counts,
)

SEED = 20261209


class CorrectiveNet(torch.nn.Module):
    def __init__(self, latent: int, hidden: int = 256):
        super().__init__()
        self.fc1 = torch.nn.Linear(WIDTH + latent, hidden)
        self.fc2 = torch.nn.Linear(hidden, hidden)
        self.fc3 = torch.nn.Linear(hidden, WIDTH)
        torch.nn.init.normal_(self.fc3.weight, std=1e-3)
        torch.nn.init.zeros_(self.fc3.bias)

    def forward(self, base: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        x = torch.cat([base, z], dim=1)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return base + self.fc3(x)


def weighted_loss(pred: torch.Tensor, target: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    se = ((pred - target) ** 2).sum(dim=1)
    return (weights * se).sum() / weights.sum()


def train_net(base: torch.Tensor, target: torch.Tensor, weights: torch.Tensor, latent: int, steps: int, batch: int, seed: int) -> tuple[CorrectiveNet, torch.Tensor, dict]:
    gen = torch.Generator().manual_seed(seed)
    net = CorrectiveNet(latent)
    z = torch.randn((len(base), latent), dtype=torch.float32, generator=torch.Generator().manual_seed(seed + 17)) * 0.01
    z.requires_grad_(True)
    params = list(net.parameters()) + [z]
    opt = torch.optim.Adam(params, lr=0.01)
    n = len(base)
    t0 = time.perf_counter()
    losses = []
    for step in range(steps):
        idx = torch.randperm(n, generator=gen)[:batch]
        opt.zero_grad(set_to_none=True)
        pred = net(base[idx], z[idx])
        loss = weighted_loss(pred, target[idx], weights[idx])
        loss.backward()
        opt.step()
        if step % max(1, steps // 10) == 0 or step == steps - 1:
            losses.append({"step": step, "loss": float(loss.detach())})
    return net, z.detach(), {"train_wall_time_s": time.perf_counter() - t0, "losses": losses, "steps": steps, "batch": batch}


def encode_latent(net: CorrectiveNet, base: torch.Tensor, target: torch.Tensor, latent: int, steps: int, lr: float) -> tuple[torch.Tensor, dict]:
    z = torch.zeros((len(base), latent), dtype=torch.float32, requires_grad=True)
    opt = torch.optim.Adam([z], lr=lr)
    weights = torch.ones(len(base), dtype=torch.float32)
    t0 = time.perf_counter()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        loss = weighted_loss(net(base, z), target, weights)
        loss.backward()
        opt.step()
    return z.detach(), {"encode_wall_time_s": time.perf_counter() - t0, "encode_steps": steps, "encode_final_mse": float(loss.detach())}


def cast_f16(module: CorrectiveNet) -> CorrectiveNet:
    out = CorrectiveNet(module.fc1.in_features - WIDTH)
    with torch.no_grad():
        for a, b in zip(out.parameters(), module.parameters()):
            a.copy_(b.float().half().float())
    return out


def predict_physical(net16: CorrectiveNet, base_np: np.ndarray, z_np: np.ndarray) -> np.ndarray:
    base = torch.from_numpy(base_np.astype(np.float32, copy=False))
    z = torch.from_numpy(z_np.astype(np.float32, copy=False))
    preds = []
    with torch.no_grad():
        for st in range(0, len(base), 8192):
            preds.append(net16(base[st:st + 8192], z[st:st + 8192]).numpy())
    return bf16_round_np(np.concatenate(preds, axis=0))


def evaluate(x: np.ndarray, rec: np.ndarray, ids: np.ndarray, weights: np.ndarray, arrays: dict[str, np.ndarray], calib_set: set[int]) -> dict:
    errors = relative_errors(x, rec)
    out = {"overall": error_summary(errors, weights)}
    seen = np.array([int(r) in calib_set for r in ids.tolist()], dtype=bool)
    out["seen_rows"] = int(seen.sum())
    out["unseen_rows"] = int((~seen).sum())
    out["seen_in_calibration"] = error_summary(errors[seen], weights[seen]) if seen.any() else {"rows": 0}
    out["unseen_in_calibration"] = error_summary(errors[~seen], weights[~seen]) if (~seen).any() else {"rows": 0}
    pos = {int(r): i for i, r in enumerate(ids.tolist())}
    out["per_domain"] = {}
    for domain in domains():
        dids = arrays[f"{domain}_validation_row_ids"].astype(np.uint32)
        dcnt = arrays[f"{domain}_validation_counts"].astype(np.float32)
        ii = np.array([pos[int(r)] for r in dids.tolist()], dtype=np.int64)
        out["per_domain"][domain] = error_summary(errors[ii], dcnt)
        out["per_domain"][domain]["rows"] = int(len(dids))
    return out


def physical_bytes(base_m: int, base_k: int, latent: int, param_count: int) -> dict:
    bits = int(round(math.log2(base_k)))
    index_bytes = TOTAL_ROWS * base_m * bits // 8
    codebook_bytes = base_m * base_k * WIDTH * 2
    coeff_bytes = TOTAL_ROWS * latent * 2
    network_bytes = param_count * 2
    header = 512
    unaligned = header + codebook_bytes + network_bytes + index_bytes + coeff_bytes
    total = (unaligned + 63) // 64 * 64
    return {
        "index_bytes_total": int(index_bytes),
        "coefficient_bytes_total": int(coeff_bytes),
        "codebook_bytes": int(codebook_bytes),
        "network_bytes_fp16": int(network_bytes),
        "header_bytes": header,
        "alignment_padding_bytes": int(total - unaligned),
        "physical_ple_bytes": int(total),
        "physical_ple_decimal_gb": total / 1e9,
        "physical_ple_gib": total / 1024**3,
        "effective_bytes_per_row_excluding_shared": (index_bytes + coeff_bytes) / TOTAL_ROWS,
        "layout": "fixed header; shared BF16 additive codebooks; shared FP16 corrective network; packed per-row codes; per-row FP16 latent coefficients",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="additive_m8_k256")
    ap.add_argument("--latents", default="1,2,4")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--encode-steps", type=int, default=80)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    arrays = load_trace_arrays()
    cal_ids, cal_w = union_rows_and_counts(arrays, "calibration")
    val_ids, val_w = union_rows_and_counts(arrays, "validation")
    print(json.dumps({"loading_rows": {"calibration": len(cal_ids), "validation": len(val_ids)}}), flush=True)
    x_cal = load_rows(cal_ids)
    x_val = load_rows(val_ids)
    artifact = artifact_dir() / f"{args.base}.npz"
    z0 = np.load(artifact)
    codebooks = z0["codebooks"].astype(np.float32)
    train_codes = z0["train_codes"]
    val_codes = z0["validation_codes"]
    base_m, base_k = int(codebooks.shape[0]), int(codebooks.shape[1])
    base_cal = additive_decode(train_codes, codebooks)
    base_val = additive_decode(val_codes, codebooks)
    calib_set = set(int(x) for x in cal_ids.tolist())
    target_cal_t = torch.from_numpy(x_cal)
    target_val_t = torch.from_numpy(x_val)
    base_cal_t = torch.from_numpy(base_cal)
    base_val_t = torch.from_numpy(base_val)
    w_cal_t = torch.from_numpy(cal_w.astype(np.float32))
    results = []
    details = {"evidence": "MEASURED reconstruction screen / PROJECTED full-table bytes", "seed": args.seed, "base": args.base, "configs": {}}
    outdir = artifact_dir()
    for latent in [int(x) for x in args.latents.split(",")]:
        name = f"corrective_{args.base}_z{latent}"
        print(json.dumps({"training": name}), flush=True)
        net, zcal, train_meta = train_net(base_cal_t, target_cal_t, w_cal_t, latent, args.steps, args.batch, args.seed + latent)
        net16 = cast_f16(net)
        zcal16 = zcal.half().numpy()
        zval, enc_meta = encode_latent(net16, base_val_t, target_val_t, latent, args.encode_steps, 0.05)
        zval16 = zval.half().numpy()
        rec = predict_physical(net16, base_val, zval16.astype(np.float32))
        metrics = evaluate(x_val, rec, val_ids, val_w, arrays, calib_set)
        train_rec = predict_physical(net16, base_cal, zcal16.astype(np.float32))
        train_errors = relative_errors(x_cal, train_rec)
        param_count = sum(p.numel() for p in net.parameters())
        pb = physical_bytes(base_m, base_k, latent, param_count)
        # Batched decode throughput: additive base is precomputed only once here; benchmark correction network separately and combined estimate.
        order = np.random.default_rng(args.seed).choice(len(base_val), size=min(4096, len(base_val)), replace=False)
        base_b = torch.from_numpy(base_val[order])
        zz = torch.from_numpy(zval16[order].astype(np.float32))
        with torch.no_grad():
            net16(base_b[:128], zz[:128])
            t0 = time.perf_counter()
            net16(base_b, zz)
            net_wall = time.perf_counter() - t0
        rows_per_s_net = len(order) / net_wall
        outartifact = outdir / f"{name}.npz"
        torch.save({"state_dict": {k: v.detach().cpu() for k, v in net16.state_dict().items()}, "latent": latent, "base": args.base}, outartifact.with_suffix(".pt"))
        np.savez_compressed(outartifact, zcal16=zcal16, zval16=zval16, validation_row_ids=val_ids)
        cfg = {
            "name": name,
            "latent": latent,
            "network_hidden": 256,
            "network_parameter_count": param_count,
            "physical": pb,
            "train": train_meta,
            "validation_encoding": enc_meta,
            "train_calibration_error": error_summary(train_errors, cal_w),
            "validation": metrics,
            "decode_benchmark": {"rows": int(len(order)), "correction_wall_time_s": net_wall, "correction_rows_per_s": rows_per_s_net, "note": "vectorized CPU MLP correction only; additive lookup adds a separate small lookup cost"},
            "artifact_local_path": str(outartifact),
            "artifact_local_bytes": outartifact.stat().st_size + outartifact.with_suffix(".pt").stat().st_size,
            "peak_rss_bytes_so_far": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        }
        details["configs"][name] = cfg
        results.append({
            "method": name,
            "latent": latent,
            "physical_ple_bytes": pb["physical_ple_bytes"],
            "effective_bytes_per_row_excluding_shared": pb["effective_bytes_per_row_excluding_shared"],
            **{f"validation_{k}": v for k, v in metrics["overall"].items()},
            "validation_unseen_mean": metrics["unseen_in_calibration"].get("mean", float("nan")),
            "validation_unseen_p90": metrics["unseen_in_calibration"].get("p90", float("nan")),
            "correction_rows_per_s": rows_per_s_net,
        })
        print(json.dumps({"done": name, "weighted_mean": metrics["overall"]["weighted_mean"], "p90": metrics["overall"]["p90"], "unseen_mean": metrics["unseen_in_calibration"]["mean"]}), flush=True)
    suffix = args.base.replace("additive_", "")
    csv_path = ROOT / "results" / "phase4" / "ple_shared" / f"CORRECTIVE_RESULTS_{suffix.upper()}.csv"
    keys = sorted({key for row in results for key in row})
    with csv_path.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        wr.writeheader()
        wr.writerows(results)
    details["csv"] = str(csv_path.relative_to(ROOT))
    json_dump(ROOT / "results" / "phase4" / "ple_shared" / f"corrective_details_{suffix}.json", details)
    print(json.dumps({"finished": "corrective", "base": args.base, "rows": len(results)}), flush=True)


if __name__ == "__main__":
    main()
