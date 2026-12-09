#!/usr/bin/env python3
"""Train/evaluate deterministic multi-hash shared PLE tables. CPU-only."""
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
MASK64 = np.uint64((1 << 64) - 1)
# Fixed splitmix64-style salts generated once from seed 20261209.
SALTS = np.array([
    0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9,
    0x85EBCA6B79A4B531, 0x27D4EB2F165667C5, 0xD6E8FEB86659FD93,
    0xA24BAED4963EE407, 0x94D049BB133111EB, 0xBF58476D1CE4E5B9,
    0x2545F4914F6CDD1D,
], dtype=np.uint64)


def splitmix64(x: np.ndarray) -> np.ndarray:
    z = x.astype(np.uint64, copy=True)
    z = (z + np.uint64(0x9E3779B97F4A7C15)) & MASK64
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def hash_slots(row_ids: np.ndarray, h: int, slots: int) -> np.ndarray:
    rows = row_ids.astype(np.uint64)
    out = np.empty((len(rows), h), dtype=np.int64)
    for j in range(h):
        mixed = splitmix64(rows + SALTS[j])
        out[:, j] = (mixed % np.uint64(slots)).astype(np.int64) + j * slots
    return out


def apply_normal(z: torch.Tensor, local_idx: torch.Tensor, weights: torch.Tensor, lam: float, chunk: int = 8192) -> torch.Tensor:
    out = z * lam
    h = local_idx.shape[1]
    for st in range(0, len(local_idx), chunk):
        ii = local_idx[st:st + chunk]
        y = z[ii].sum(dim=1) * weights[st:st + len(ii), None]
        for j in range(h):
            out.index_add_(0, ii[:, j], y)
    return out


def rhs_operator(x: torch.Tensor, local_idx: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    nslots = int(local_idx.max().item()) + 1
    out = torch.zeros((nslots, WIDTH), dtype=torch.float32)
    h = local_idx.shape[1]
    wx = x * weights[:, None]
    for j in range(h):
        out.index_add_(0, local_idx[:, j], wx)
    return out


def solve_linear_table(x_np: np.ndarray, flat_local: np.ndarray, w_np: np.ndarray, nslots: int, lam: float, maxiter: int, tol: float) -> tuple[np.ndarray, dict]:
    x = torch.from_numpy(x_np.astype(np.float32, copy=False))
    ii = torch.from_numpy(flat_local.astype(np.int64, copy=False))
    w = torch.from_numpy(w_np.astype(np.float32, copy=False))
    t0 = time.perf_counter()
    b = torch.zeros((nslots, WIDTH), dtype=torch.float32)
    wx = x * w[:, None]
    for j in range(ii.shape[1]):
        b.index_add_(0, ii[:, j], wx)
    z = torch.zeros_like(b)
    r = b.clone()
    p = r.clone()
    rs = float((r * r).sum())
    rs0 = max(rs, 1e-30)
    iterations = 0
    for it in range(1, maxiter + 1):
        q = apply_normal(p, ii, w, lam)
        pq = float((p * q).sum())
        if abs(pq) < 1e-30:
            break
        alpha = rs / pq
        z += alpha * p
        r -= alpha * q
        rs_new = float((r * r).sum())
        iterations = it
        if math.sqrt(rs_new / rs0) < tol:
            rs = rs_new
            break
        p = r + (rs_new / rs) * p
        rs = rs_new
    table = bf16_round_np(z.cpu().numpy())
    return table, {"cg_iterations": iterations, "solve_wall_time_s": time.perf_counter() - t0, "relative_residual_frobenius": math.sqrt(rs / rs0), "lambda": lam}


def gather_sum(table: np.ndarray, uniq_slots: np.ndarray, flat_global: np.ndarray) -> np.ndarray:
    out = np.zeros((flat_global.shape[0], WIDTH), dtype=np.float32)
    for st in range(0, len(flat_global), 8192):
        fg = flat_global[st:st + 8192].reshape(-1)
        pos = np.searchsorted(uniq_slots, fg)
        valid = pos < len(uniq_slots)
        clipped = np.clip(pos, 0, max(0, len(uniq_slots) - 1))
        valid &= uniq_slots[clipped] == fg
        vals = table[clipped] * valid[:, None].astype(np.float32)
        nrows = len(fg) // flat_global.shape[1]
        vals = vals.reshape(nrows, flat_global.shape[1], WIDTH)
        out[st:st + nrows] = vals.sum(axis=1)
    return bf16_round_np(out)


def physical_bytes(budget: int, h: int) -> dict:
    slots = budget // (h * WIDTH * 2)
    table_bytes = h * slots * WIDTH * 2
    header = 512
    total_unaligned = header + table_bytes
    total = (total_unaligned + 63) // 64 * 64
    return {
        "slots_per_hash": int(slots),
        "total_slots": int(h * slots),
        "table_bytes": int(table_bytes),
        "header_bytes": header,
        "alignment_padding_bytes": int(total - total_unaligned),
        "physical_ple_bytes": int(total),
        "physical_ple_decimal_gb": total / 1e9,
        "physical_ple_gib": total / 1024**3,
        "unused_budget_bytes": int(budget - table_bytes),
        "collision_ratio_full_table": TOTAL_ROWS / (h * slots),
        "layout": "512-byte fixed header with hashes/slots; H concatenated BF16 full-width shared tables; deterministic row-id hashes; zero per-row metadata",
    }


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budgets", default="1000000000,1500000000,2500000000")
    ap.add_argument("--hashes", default="4,8,10")
    ap.add_argument("--steps-or-cg", type=int, default=80)
    ap.add_argument("--lambda", dest="lam", type=float, default=0.01)
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--uniform-rows", type=int, default=0)
    ap.add_argument("--uniform-mass-fraction", type=float, default=0.0)
    ap.add_argument("--scale-slots-to-train-rows", action="store_true")
    ap.add_argument("--label", default="strict_calibration")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    arrays = load_trace_arrays()
    cal_ids, cal_w = union_rows_and_counts(arrays, "calibration")
    val_ids, val_w = union_rows_and_counts(arrays, "validation")
    print(json.dumps({"loading_rows": {"calibration": len(cal_ids), "validation": len(val_ids), "label": args.label}}), flush=True)
    x_cal = load_rows(cal_ids)
    x_val = load_rows(val_ids)
    train_ids = cal_ids.astype(np.uint32).copy()
    x_train = x_cal
    train_w = cal_w.astype(np.float32).copy()
    if args.uniform_rows > 0:
        rng = np.random.default_rng(args.seed)
        cand = rng.choice(TOTAL_ROWS, size=args.uniform_rows * 2, replace=False).astype(np.uint32)
        excluded = np.union1d(cal_ids, val_ids)
        mask = np.isin(cand, excluded, assume_unique=False, invert=True)
        uni_ids = cand[mask][:args.uniform_rows]
        x_uni = load_rows(uni_ids)
        cal_mass = float(train_w.sum())
        uni_mass = cal_mass * args.uniform_mass_fraction / max(1e-12, 1.0 - args.uniform_mass_fraction)
        uni_w = np.full(len(uni_ids), uni_mass / max(1, len(uni_ids)), dtype=np.float32)
        train_ids = np.concatenate([train_ids, uni_ids])
        x_train = np.concatenate([x_train, x_uni], axis=0)
        train_w = np.concatenate([train_w, uni_w])
    train_w = train_w * (len(train_w) / train_w.sum())
    calib_set = set(int(x) for x in cal_ids.tolist())
    val_flat_cache: dict[tuple[int, int], np.ndarray] = {}
    results = []
    details = {
        "evidence": "MEASURED reconstruction screen / PROJECTED full-table bytes",
        "seed": args.seed,
        "label": args.label,
        "uniform_rows": int(args.uniform_rows),
        "uniform_mass_fraction": float(args.uniform_mass_fraction),
        "configs": {},
    }
    outdir = artifact_dir()
    for budget in [int(x) for x in args.budgets.split(",")]:
        for h in [int(x) for x in args.hashes.split(",")]:
            pb = physical_bytes(budget, h)
            slots = pb["slots_per_hash"]
            if args.scale_slots_to_train_rows:
                slots = max(1, int(round(slots * len(train_ids) / TOTAL_ROWS)))
                pb["slots_per_hash_full_budget"] = pb["slots_per_hash"]
                pb["slots_per_hash"] = int(slots)
                pb["scaled_collision_model"] = True
                pb["total_slots"] = int(h * slots)
                pb["table_bytes"] = int(h * slots * WIDTH * 2)
                unaligned = pb["header_bytes"] + pb["table_bytes"]
                total = (unaligned + 63) // 64 * 64
                pb["alignment_padding_bytes"] = int(total - unaligned)
                pb["physical_ple_bytes"] = int(total)
                pb["physical_ple_decimal_gb"] = total / 1e9
                pb["physical_ple_gib"] = total / 1024**3
                pb["scaling_note"] = "slot count scaled by train_rows/TOTAL_ROWS to preserve full-table assignment collision pressure; physical bytes are the small diagnostic table, not the requested budget layout"
            else:
                pb["scaled_collision_model"] = False
            name = f"multihash_{args.label}_b{budget // 1000000}m_h{h}"
            print(json.dumps({"training": name, "slots_per_hash": slots}), flush=True)
            flat_global_train = hash_slots(train_ids, h, slots)
            uniq, inverse = np.unique(flat_global_train.reshape(-1), return_inverse=True)
            inverse = inverse.reshape(flat_global_train.shape)
            table, solve = solve_linear_table(x_train, inverse, train_w, len(uniq), args.lam, args.steps_or_cg, args.tol)
            key = (budget, h)
            if key not in val_flat_cache:
                val_flat_cache[key] = hash_slots(val_ids.astype(np.uint32), h, slots)
            rec = gather_sum(table, uniq, val_flat_cache[key])
            metrics = evaluate(x_val, rec, val_ids, val_w, arrays, calib_set)
            # Train reconstruction is a diagnostic only: validation is never part of optimization.
            train_rec = gather_sum(table, uniq, flat_global_train[:len(cal_ids)])
            train_errors = relative_errors(x_cal, train_rec)
            valid_positions = np.isin(val_flat_cache[key].reshape(-1), uniq)
            valid_per_row = valid_positions.reshape(val_flat_cache[key].shape).sum(axis=1)
            collision = {
                "trained_unique_slots": int(len(uniq)),
                "slot_occupancy_fraction": float(len(uniq) / (h * slots)),
                "mean_train_rows_per_touched_slot": float(flat_global_train.size / len(uniq)),
                "validation_trained_slot_hits_mean": float(valid_per_row.mean()),
                "validation_trained_slot_hits_p10": float(np.percentile(valid_per_row, 10)),
                "validation_trained_slot_hits_p90": float(np.percentile(valid_per_row, 90)),
                "validation_rows_with_zero_trained_hits": int((valid_per_row == 0).sum()),
                "validation_rows_with_zero_trained_hits_fraction": float((valid_per_row == 0).mean()),
            }
            artifact = outdir / f"{name}.npz"
            np.savez_compressed(artifact, table=table.astype(np.float32), uniq_slots=uniq.astype(np.int64), slots_per_hash=np.array([slots], dtype=np.int64), hashes=np.array([h], dtype=np.int64))
            cfg = {
                "name": name,
                "budget_request_bytes": budget,
                "hashes": h,
                "physical": pb,
                "solve": solve,
                "train_rows": int(len(train_ids)),
                "train_calibration_error": error_summary(train_errors, cal_w),
                "validation": metrics,
                "collision": collision,
                "artifact_local_path": str(artifact),
                "artifact_local_bytes": artifact.stat().st_size,
                "peak_rss_bytes_so_far": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            }
            details["configs"][name] = cfg
            results.append({
                "method": name,
                "budget_request_bytes": budget,
                "hashes": h,
                "physical_ple_bytes": pb["physical_ple_bytes"],
                "slots_per_hash": slots,
                "trained_unique_slots": len(uniq),
                "slot_occupancy_fraction": collision["slot_occupancy_fraction"],
                "validation_zero_hit_fraction": collision["validation_rows_with_zero_trained_hits_fraction"],
                "train_calibration_weighted_mean": float(np.average(train_errors, weights=cal_w.astype(np.float64))),
                **{f"validation_{k}": v for k, v in metrics["overall"].items()},
                "validation_unseen_mean": metrics["unseen_in_calibration"].get("mean", float("nan")),
                "validation_unseen_p90": metrics["unseen_in_calibration"].get("p90", float("nan")),
            })
            print(json.dumps({"done": name, "weighted_mean": metrics["overall"]["weighted_mean"], "p90": metrics["overall"]["p90"], "unseen_mean": metrics["unseen_in_calibration"]["mean"], "zero_hit": collision["validation_rows_with_zero_trained_hits_fraction"], "iters": solve["cg_iterations"]}), flush=True)
            del table, rec
    suffix = f"_{args.label}" if args.label != "strict_calibration" else ""
    csv_path = ROOT / "results" / "phase4" / "ple_shared" / f"MULTIHASH_RESULTS{suffix.upper()}.csv"
    keys = sorted({key for row in results for key in row})
    with csv_path.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        wr.writeheader()
        wr.writerows(results)
    details["csv"] = str(csv_path.relative_to(ROOT))
    json_dump(ROOT / "results" / "phase4" / "ple_shared" / f"multihash_details{suffix}.json", details)
    print(json.dumps({"finished": "multihash", "rows": len(results), "label": args.label}), flush=True)


if __name__ == "__main__":
    main()
