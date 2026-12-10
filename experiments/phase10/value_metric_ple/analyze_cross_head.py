#!/usr/bin/env python3
"""Experiment 3: exact diagonal/off-diagonal value-error decomposition and bounded coordination diagnostic."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "experiments" / "phase9" / "context_gated_ple"))
sys.path.insert(0, str(ROOT / "experiments" / "phase8" / "ple_deployment"))

from phase9_common import HEADS, WIDTH  # noqa: E402
from runtime_reference import scalar_scale  # noqa: E402
from phase5_common import SCALAR_LLOYD_CENTERS, bf16_round_np  # noqa: E402
from run_binary_metric_optimization import nearest_log_scale  # noqa: E402
from phase10_common import OUT, collect_teacher_rows, gram_blocks, unpack_signs, write_csv, json_dump  # noqa: E402


def canonical_compact_lookup(rows: dict) -> np.ndarray:
    cb = np.load(OUT / "METRIC_SCALE_CODEBOOKS.npz")["phase9_existing"]
    x = rows["values"].astype(np.float64)
    out = np.zeros_like(x)
    centers = SCALAR_LLOYD_CENTERS[1]
    boundary = (centers[0] + centers[1]) / 2.0
    for h in range(HEADS):
        m = rows["heads"] == h
        sc = scalar_scale(x[m]).reshape(-1)
        _idx, cbsc = nearest_log_scale(sc, cb[h])
        bits = (x[m] / sc[:, None] >= boundary).astype(np.int64)
        out[m] = bf16_round_np(centers[bits].astype(np.float32) * cbsc[:, None].astype(np.float32))
    return out


def decode_e(rows: dict) -> np.ndarray:
    z = np.load(OUT / "BINARY_CODES.npz")
    return z["metric_discrete_scale"].astype(np.float64)[:, None] * unpack_signs(z["metric_discrete_signs_packed"])


def projected_rows(values: np.ndarray, heads: np.ndarray, grams: dict) -> np.ndarray:
    """Batched Wv_h projection for unique rows, output shape [n,2048]."""
    out = np.zeros((len(values), grams["value_proj"].shape[0]), dtype=np.float64)
    for h in range(HEADS):
        m = heads == h
        if np.any(m):
            vb = grams["value_proj"][:, h * WIDTH:(h + 1) * WIDTH]
            out[m] = values[m] @ vb.T
    return out


def decompose_variant(rows: dict, grams: dict, qrows: np.ndarray, variant: str) -> tuple[list[dict], dict]:
    seqs = rows["sequences"]
    pos = rows["pos"]
    out = []
    token_residuals = {}
    xproj = projected_rows(rows["values"].astype(np.float64), rows["heads"], grams)
    qproj = projected_rows(qrows.astype(np.float64), rows["heads"], grams)
    dproj = qproj - xproj
    for split in ("calibration", "validation"):
        diag_e = []
        total_e = []
        exact_e = []
        cross_e = []
        for s in seqs:
            if s["split"] != split:
                continue
            idx = np.array([pos[int(r)] for r in s["rows"].reshape(-1)], dtype=np.int64)
            d = dproj[idx].reshape(256, HEADS, -1)
            xp = xproj[idx].reshape(256, HEADS, -1)
            diag = np.sum(d * d, axis=(1, 2))
            dv = np.sum(d, axis=1)
            vx = np.sum(xp, axis=1)
            total = np.sum(dv * dv, axis=1)
            exact = np.sum(vx * vx, axis=1)
            diag_e.extend(diag.tolist())
            total_e.extend(total.tolist())
            exact_e.extend(exact.tolist())
            cross_e.extend((total - diag).tolist())
            if split == "calibration":
                for t in range(256):
                    token_residuals[(s["index"], t)] = dv[t]
        diag_e = np.asarray(diag_e); total_e = np.asarray(total_e); exact_e=np.asarray(exact_e); cross_e=np.asarray(cross_e)
        out.append({
            "variant": variant,
            "split": split,
            "positions": len(diag_e),
            "exact_value_energy_mean": float(np.mean(exact_e)),
            "diagonal_error_energy_mean": float(np.mean(diag_e)),
            "total_error_energy_mean": float(np.mean(total_e)),
            "cross_term_energy_mean": float(np.mean(cross_e)),
            "cross_term_energy_p10": float(np.percentile(cross_e, 10)),
            "cross_term_energy_p90": float(np.percentile(cross_e, 90)),
            "cross_term_share_signed_mean": float(np.mean(cross_e / (diag_e + 1e-30))),
            "total_over_diagonal_mean": float(np.mean(total_e / (diag_e + 1e-30))),
            "evidence": "MEASURED exact linear decomposition DeltaV=sum_h Wv_h(q_h-x_h); negative cross terms mean cancellation",
        })
    return out, {"token_residuals": token_residuals, "qproj": qproj}

def first_flip_orientation_oracle(rows: dict, grams: dict, qrows: np.ndarray) -> list[dict]:
    """Calibration-only first-flip oracle for complementing all sign bits of a row.

    This is not a deployable optimized result and not iterative coordination.  It measures whether
    calibration co-occurrence admits any exact first-flip improvement when one serialized row code
    must be shared across all contexts.
    """
    seqs = [s for s in rows["sequences"] if s["split"] == "calibration"]
    pos = rows["pos"]
    xproj = projected_rows(rows["values"].astype(np.float64), rows["heads"], grams)
    qproj = projected_rows(qrows.astype(np.float64), rows["heads"], grams)
    dproj = qproj - xproj
    row_occ = {}
    token_r = {}
    for s in seqs:
        idx = np.array([pos[int(r)] for r in s["rows"].reshape(-1)], dtype=np.int64)
        d = dproj[idx].reshape(256, HEADS, -1)
        dv = np.sum(d, axis=1)
        for t in range(256):
            token_r[(s["index"], t)] = dv[t]
            for h in range(HEADS):
                rid = int(s["rows"][t, h])
                row_occ.setdefault(rid, []).append((s["index"], t, h, pos[rid]))
    rows_out = []
    deltas = []
    beneficial = 0
    for rid, occ in row_occ.items():
        total_delta = 0.0
        quad = 0.0
        for si, t, h, row_pos in occ:
            r = token_r[(si, t)]
            d = -2.0 * qproj[row_pos]
            total_delta += float(2.0 * np.dot(d, r) + np.dot(d, d))
            quad += float(np.dot(d, d))
        deltas.append(total_delta)
        beneficial += int(total_delta < -1e-10)
        rows_out.append({"row_id": rid, "occurrences": len(occ), "first_flip_delta": total_delta, "flip_quadratic_energy": quad})
    arr = np.asarray(deltas)
    return [{
        "variant": "E_value_metric_cd_signs_metric_scale_index",
        "diagnostic": "calibration_first_flip_complement_orientation_oracle",
        "candidate_rows": len(deltas),
        "rows_with_negative_first_flip_delta": beneficial,
        "negative_fraction": beneficial / max(1, len(deltas)),
        "sum_negative_first_flip_delta": float(np.sum(arr[arr < 0])) if len(arr) else 0.0,
        "mean_first_flip_delta": float(np.mean(arr)) if len(arr) else 0.0,
        "p10_first_flip_delta": float(np.percentile(arr, 10)) if len(arr) else 0.0,
        "evidence": "ANALYTICAL exact first-flip diagnostic on calibration occurrences only; not iterative, not deployable evidence, no validation co-occurrence used",
    }], {"row_oracle_rows": rows_out}

def main() -> None:
    t0 = time.time()
    rows = collect_teacher_rows()
    grams = gram_blocks()
    variants = {
        "A2_canonical_scalar1_phase9_scale_index": canonical_compact_lookup(rows),
        "E_value_metric_cd_signs_metric_scale_index": decode_e(rows),
    }
    out = []
    for name, q in variants.items():
        r, _ = decompose_variant(rows, grams, q, name)
        out.extend(r)
    oracle, detail = first_flip_orientation_oracle(rows, grams, variants["E_value_metric_cd_signs_metric_scale_index"])
    write_csv(OUT / "CROSS_HEAD_ERROR_DECOMPOSITION.csv", out)
    write_csv(OUT / "CROSS_HEAD_COORDINATION_ORACLE.csv", oracle)
    # Keep only aggregate row-oracle quantiles, not a giant CSV.
    vals = np.asarray([r["first_flip_delta"] for r in detail["row_oracle_rows"]], dtype=np.float64)
    json_dump(OUT / "CROSS_HEAD_COORDINATION_AUDIT.json", {
        "wall_time_s": time.time() - t0,
        "oracle_delta_p50": float(np.percentile(vals, 50)),
        "oracle_delta_p90": float(np.percentile(vals, 90)),
        "oracle_rows": len(vals),
        "interpretation": "negative first-flip delta would mean exact calibration energy improvement from complementing every sign bit of that row; iterative coordination is evaluated only if this oracle is material",
    })
    print({"event": "phase10_cross_head", "rows": len(out), "wall_time_s": time.time() - t0})


if __name__ == "__main__":
    main()
