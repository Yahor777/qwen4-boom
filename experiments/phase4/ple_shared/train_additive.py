#!/usr/bin/env python3
"""Train and evaluate additive residual dictionaries for PLE rows. CPU-only."""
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
    additive_encode_greedy,
    artifact_dir,
    benchmark_additive_decode,
    bf16_round_np,
    domains,
    error_summary,
    json_dump,
    load_rows,
    load_trace_arrays,
    pack_codes,
    relative_errors,
    scalar_affine_row_quantize,
    scalar_rms_quantize,
    union_rows_and_counts,
    unpack_codes,
)

SEED = 20261209


def bf16_round_torch(x: torch.Tensor) -> torch.Tensor:
    arr = x.detach().cpu().numpy()
    return torch.from_numpy(bf16_round_np(arr)).to(x.device)


def nearest_indices(x: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
    half_c2 = (centers * centers).sum(dim=1) * 0.5
    out = torch.empty(len(x), dtype=torch.long)
    for st in range(0, len(x), 8192):
        xb = x[st:st + 8192]
        scores = xb @ centers.T - half_c2[None, :]
        out[st:st + len(xb)] = scores.argmax(dim=1)
    return out


def weighted_center_update(target: torch.Tensor, weights: torch.Tensor, idx: torch.Tensor, k: int, old: torch.Tensor) -> torch.Tensor:
    counts = torch.bincount(idx, weights=weights, minlength=k)
    sums = torch.zeros_like(old)
    sums.index_add_(0, idx, target * weights[:, None])
    new = torch.where(counts[:, None] > 0, sums / counts.clamp_min(1e-30)[:, None], old)
    return bf16_round_torch(new.float())


def weighted_kmeans(x: torch.Tensor, weights: torch.Tensor, k: int, iters: int, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    probs = (weights / weights.sum()).cpu().numpy()
    init = rng.choice(len(x), size=min(k, len(x)), replace=len(x) < k, p=probs)
    centers = x[torch.from_numpy(init.astype(np.int64))].clone()
    centers += torch.randn(centers.shape, generator=torch.Generator().manual_seed(seed)) * 1e-4
    idx = torch.zeros(len(x), dtype=torch.long)
    for _ in range(iters):
        idx = nearest_indices(x, centers)
        centers = weighted_center_update(x, weights, idx, k, centers)
    idx = nearest_indices(x, centers)
    centers = weighted_center_update(x, weights, idx, k, centers)
    return centers


def fit_rvq(x_np: np.ndarray, w_np: np.ndarray, m: int, k: int, iters: int, backfit: int, seed: int) -> tuple[np.ndarray, np.ndarray, dict]:
    x = torch.from_numpy(x_np.astype(np.float32, copy=False))
    w = torch.from_numpy(w_np.astype(np.float32, copy=False))
    residual = x.clone()
    books = []
    indices = []
    t0 = time.perf_counter()
    for j in range(m):
        cb = weighted_kmeans(residual, w, k, iters, seed + 97 * j)
        idx = nearest_indices(residual, cb)
        books.append(cb)
        indices.append(idx)
        residual = residual - cb[idx]
    recon = x - residual
    for _ in range(backfit):
        for j in range(m):
            cb = books[j]
            old_idx = indices[j]
            target = residual + cb[old_idx]
            new_idx = nearest_indices(target, cb)
            new_cb = weighted_center_update(target, w, new_idx, k, cb)
            new_idx = nearest_indices(target, new_cb)
            recon = recon - cb[old_idx] + new_cb[new_idx]
            residual = x - recon
            books[j] = new_cb
            indices[j] = new_idx
    codebooks = torch.stack(books).cpu().numpy().astype(np.float32)
    codes = torch.stack(indices, dim=1).cpu().numpy().astype(np.uint16)
    final_rec = additive_decode(codes, codebooks)
    err = relative_errors(x_np, final_rec)
    return codebooks, codes, {
        "fit_wall_time_s": time.perf_counter() - t0,
        "fit_error": error_summary(err, w_np),
    }


def physical_bytes(m: int, k: int) -> dict:
    bits = int(round(math.log2(k)))
    bits_per_row = m * bits
    assert bits_per_row % 8 == 0
    index_bytes = TOTAL_ROWS * bits_per_row // 8
    codebook_bytes = m * k * WIDTH * 2
    header_bytes = 64
    total_unaligned = header_bytes + codebook_bytes + index_bytes
    total = (total_unaligned + 63) // 64 * 64
    return {
        "index_bits_per_row": bits_per_row,
        "index_bytes_per_row": bits_per_row / 8,
        "index_bytes_total": index_bytes,
        "codebook_bytes": codebook_bytes,
        "header_bytes": header_bytes,
        "alignment_padding_bytes": total - total_unaligned,
        "physical_ple_bytes": total,
        "physical_ple_decimal_gb": total / 1e9,
        "physical_ple_gib": total / 1024**3,
        "layout": "64-byte fixed header; BF16 codebooks; fixed-width packed row codes indexed directly by row id",
    }


def eval_rows(x: np.ndarray, rec: np.ndarray, ids: np.ndarray, weights: np.ndarray, arrays: dict[str, np.ndarray], calib_set: set[int]) -> dict:
    errors = relative_errors(x, rec)
    out = {"overall": error_summary(errors, weights)}
    pos = {int(r): i for i, r in enumerate(ids.tolist())}
    seen = np.array([int(r) in calib_set for r in ids.tolist()], dtype=bool)
    out["seen_in_calibration"] = error_summary(errors[seen], weights[seen]) if seen.any() else {"rows": 0}
    out["unseen_in_calibration"] = error_summary(errors[~seen], weights[~seen]) if (~seen).any() else {"rows": 0}
    out["seen_rows"] = int(seen.sum())
    out["unseen_rows"] = int((~seen).sum())
    per_domain = {}
    for domain in domains():
        dids = arrays[f"{domain}_validation_row_ids"].astype(np.uint32)
        dcnt = arrays[f"{domain}_validation_counts"].astype(np.float32)
        ii = np.array([pos[int(r)] for r in dids.tolist()], dtype=np.int64)
        ee = errors[ii]
        per_domain[domain] = error_summary(ee, dcnt)
        per_domain[domain]["rows"] = int(len(dids))
    out["per_domain"] = per_domain
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--backfit", type=int, default=2)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    arrays = load_trace_arrays()
    cal_ids, cal_w = union_rows_and_counts(arrays, "calibration")
    val_ids, val_w = union_rows_and_counts(arrays, "validation")
    print(json.dumps({"loading_rows": {"calibration": len(cal_ids), "validation": len(val_ids)}}), flush=True)
    x_cal = load_rows(cal_ids)
    x_val = load_rows(val_ids)
    calib_set = set(int(x) for x in cal_ids.tolist())
    results = []
    details = {"evidence": "MEASURED reconstruction screen / PROJECTED full-table bytes", "seed": args.seed, "configs": {}}

    # Same-row scalar references. These are reconstruction baselines, not quality proof.
    for bits in (1, 2):
        rec = scalar_rms_quantize(x_val, bits)
        logical = (WIDTH * bits + 7) // 8 + 2
        results.append({
            "method": f"scalar{bits}_rms_reference",
            "family": "scalar baseline",
            "physical_ple_bytes": TOTAL_ROWS * logical,
            "bytes_per_row_before_table_alignment": logical,
            **{f"validation_{k}": v for k, v in error_summary(relative_errors(x_val, rec), val_w).items()},
        })
    rec = scalar_affine_row_quantize(x_val, 4)
    logical = WIDTH * 4 // 8 + 4
    results.append({
        "method": "scalar_affine_row4_reference",
        "family": "scalar baseline",
        "physical_ple_bytes": TOTAL_ROWS * logical,
        "bytes_per_row_before_table_alignment": logical,
        **{f"validation_{k}": v for k, v in error_summary(relative_errors(x_val, rec), val_w).items()},
    })

    configs = [(16, 512), (16, 1024), (8, 1024), (8, 256)]
    outdir = artifact_dir()
    for m, k in configs:
        name = f"additive_m{m}_k{k}"
        print(json.dumps({"training": name}), flush=True)
        codebooks, train_codes, train_meta = fit_rvq(x_cal, cal_w, m, k, args.iters, args.backfit, args.seed)
        val_codes = additive_encode_greedy(x_val, torch.from_numpy(codebooks).numpy())
        rec = additive_decode(val_codes, codebooks)
        metrics = eval_rows(x_val, rec, val_ids, val_w, arrays, calib_set)
        bits = int(round(math.log2(k)))
        packed = pack_codes(val_codes, bits)
        decoded_codes = unpack_codes(packed, np.arange(len(val_codes)), m, bits)
        roundtrip_exact = bool(np.array_equal(decoded_codes.astype(np.uint16), val_codes))
        bench = benchmark_additive_decode(packed, val_codes.shape, bits, torch.from_numpy(codebooks).numpy())
        pb = physical_bytes(m, k)
        artifact = outdir / f"{name}.npz"
        np.savez_compressed(artifact, codebooks=codebooks.astype(np.float32), validation_codes=val_codes, validation_row_ids=val_ids, train_codes=train_codes, train_row_ids=cal_ids)
        cfg = {
            "name": name,
            "m": m,
            "k": k,
            "physical": pb,
            "train": train_meta,
            "validation": metrics,
            "roundtrip_exact": roundtrip_exact,
            "decode_benchmark": bench,
            "artifact_local_path": str(artifact),
            "artifact_local_bytes": artifact.stat().st_size,
            "peak_rss_bytes_so_far": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        }
        details["configs"][name] = cfg
        results.append({
            "method": name,
            "family": "additive dictionary",
            "physical_ple_bytes": pb["physical_ple_bytes"],
            "bytes_per_row_before_table_alignment": pb["index_bytes_per_row"],
            **{f"validation_{k}": v for k, v in metrics["overall"].items()},
            "validation_unseen_mean": metrics["unseen_in_calibration"].get("mean", float("nan")),
            "validation_unseen_p90": metrics["unseen_in_calibration"].get("p90", float("nan")),
            "decode_rows_per_s": bench["rows_per_s"],
            "roundtrip_exact": roundtrip_exact,
        })
        print(json.dumps({"done": name, "weighted_mean": metrics["overall"]["weighted_mean"], "p90": metrics["overall"]["p90"], "unseen_mean": metrics["unseen_in_calibration"]["mean"]}), flush=True)

    csv_path = ROOT / "results" / "phase4" / "ple_shared" / "ADDITIVE_RESULTS.csv"
    keys = sorted({key for row in results for key in row})
    with csv_path.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        wr.writeheader()
        wr.writerows(results)
    details["csv"] = str(csv_path.relative_to(ROOT))
    json_dump(ROOT / "results" / "phase4" / "ple_shared" / "additive_details.json", details)
    print(json.dumps({"finished": "additive", "rows": len(results)}), flush=True)


if __name__ == "__main__":
    main()
