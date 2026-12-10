#!/usr/bin/env python3
"""Analyze functional rate/distortion and scale metadata economy for Phase9."""
from __future__ import annotations

import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "experiments" / "phase5" / "ple_compensation"))
sys.path.insert(0, str(ROOT / "experiments" / "phase8" / "ple_deployment"))

from phase5_common import SCALAR_LLOYD_CENTERS, bf16_round_np  # noqa: E402
from runtime_reference import scalar_scale  # noqa: E402
from phase9_common import (  # noqa: E402
    HEADS,
    OUT,
    WIDTH,
    decomposed_ple_forward,
    load_teacher,
    load_weights,
    mixed_total_bytes,
    nominal_mixed_rows,
    quantized_embedding,
    rel_l2,
    row_stats,
)


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = sorted({k for r in rows for k in r})
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def scales_of(x: np.ndarray) -> np.ndarray:
    # Canonical Phase8 scale semantics: float64 left-to-right accumulation, then BF16 rounding.
    sh = x.shape
    flat = x.reshape(-1, WIDTH).astype(np.float32)
    return scalar_scale(flat).reshape(*sh[:-1], 1).astype(np.float32)


def scalar_quantize_with_scales(x: np.ndarray, scales: np.ndarray) -> np.ndarray:
    centers = SCALAR_LLOYD_CENTERS[1]
    boundaries = (centers[:-1] + centers[1:]) / 2
    idx = np.searchsorted(boundaries, x.astype(np.float32) / scales.astype(np.float32), side="right")
    return bf16_round_np(centers[idx].astype(np.float32) * scales.astype(np.float32))


def fixed_log_scales(scales: np.ndarray, step_divisor: int) -> np.ndarray:
    # One byte: q=round(log2(scale)*step_divisor+128).  With divisor 8/16/32 the
    # representable range is wide enough for observed positive row RMS scales.
    q = np.rint(np.log2(scales) * float(step_divisor) + 128.0)
    q = np.clip(q, 0.0, 255.0)
    return (2.0 ** ((q - 128.0) / float(step_divisor))).astype(np.float32)


def kmeans_1d(x: np.ndarray, k: int = 256, iters: int = 30) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    qs = (np.arange(k) + 0.5) / k
    centers = np.quantile(x, qs)
    for _ in range(iters):
        idx = np.argmin((x[:, None] - centers[None, :]) ** 2, axis=1)
        new = centers.copy()
        for j in range(k):
            vals = x[idx == j]
            if len(vals):
                new[j] = float(np.mean(vals))
        if np.max(np.abs(new - centers)) < 1e-12:
            break
        centers = new
    return centers.astype(np.float32)


def eval_scale_method(seqs: list[dict], w: dict[str, torch.Tensor], method: str, codebooks: list[np.ndarray] | None = None, frac_bits: int | None = None) -> dict:
    row_errs = []
    out_errs = []
    scale_rel = []
    domain_out = defaultdict(list)
    for s in seqs:
        rows = s["embedding"].reshape(-1, HEADS, WIDTH)
        orig_scales = scales_of(rows)
        if method == "bf16_scale_baseline":
            sc = orig_scales
        elif method.startswith("fixed_log"):
            sc = fixed_log_scales(orig_scales, int(frac_bits))
        elif method == "per_head_log_codebook256":
            sc = np.empty_like(orig_scales)
            for h in range(HEADS):
                cb = codebooks[h]
                vals = np.log2(orig_scales[:, h, :])
                lc = np.log2(cb)
                idx = np.argmin((vals - lc[None, :]) ** 2, axis=1)
                sc[:, h, :] = cb[idx][:, None]
        else:
            raise ValueError(method)
        qrows = scalar_quantize_with_scales(rows, sc)
        qemb = torch.from_numpy(qrows.reshape(len(rows), HEADS * WIDTH).astype(np.float32))
        exact = decomposed_ple_forward(torch.from_numpy(s["embedding"]), torch.from_numpy(s["hidden"]), w)
        qout = decomposed_ple_forward(qemb, torch.from_numpy(s["hidden"]), w)
        oe = rel_l2(qout["out"], exact["out"]).numpy()
        re = rel_l2(torch.from_numpy(qrows), torch.from_numpy(rows)).reshape(-1).numpy()
        row_errs.extend(re.tolist())
        out_errs.extend(oe.tolist())
        domain_out[s["domain"]].extend(oe.tolist())
        scale_rel.extend((np.abs(sc - orig_scales) / (orig_scales + 1e-30)).reshape(-1).tolist())
    return {
        "row_rel_mean": float(np.mean(row_errs)),
        "row_rel_p90": float(np.percentile(row_errs, 90)),
        "row_error_count": int(len(row_errs)),
        "output_position_count": int(len(out_errs)),
        "output_rel_mean": float(np.mean(out_errs)),
        "output_rel_p90": float(np.percentile(out_errs, 90)),
        "output_rel_max": float(np.max(out_errs)),
        "scale_rel_mean": float(np.mean(scale_rel)),
        "scale_rel_max": float(np.max(scale_rel)),
        "worst_domain_output_mean": float(max(np.mean(v) for v in domain_out.values())),
    }


def main() -> None:
    t0 = time.time()
    torch.set_grad_enabled(False)
    OUT.mkdir(parents=True, exist_ok=True)
    _z, seqs = load_teacher()
    w = load_weights()
    stats = row_stats()
    val_seqs = [s for s in seqs if s["split"] == "validation"]
    cal_seqs = [s for s in seqs if s["split"] == "calibration"]

    # Functional rate-distortion rows are sourced from the ablation CSV; add exact physical bytes.
    ab_rows = []
    ab_path = OUT / "KEY_VALUE_GATE_ABLATIONS.csv"
    if ab_path.exists():
        with ab_path.open(newline="", encoding="utf-8") as f:
            ab_rows = list(csv.DictReader(f))
    rate_rows = []
    for rep in sorted({r["representation"] for r in ab_rows if r.get("component") == "D_quantK_quantV" and r.get("scope") == "sequence"}):
        rows = [r for r in ab_rows if r["representation"] == rep and r.get("component") == "D_quantK_quantV" and r.get("scope") == "sequence" and r.get("split") == "validation"]
        vals = [float(r["output_rel_mean"]) for r in rows]
        bpr = float(rows[0]["bytes_per_row"])
        rate_rows.append({
            "representation": rep,
            "bytes_per_row": bpr,
            "total_ple_bytes_including_index": bpr * 160_003_584,
            "total_ple_decimal_gb": bpr * 160_003_584 / 1e9,
            "validation_mean_output_rel_l2": float(np.mean(vals)),
            "validation_p90_sequence_output_rel_l2": float(np.percentile(vals, 90)),
            "validation_worst_sequence_output_rel_l2": float(np.max(vals)),
            "evidence": "MEASURED bounded local PLE functional output, not downstream logits/KLD",
        })
    write_csv(OUT / "FUNCTIONAL_RATE_DISTORTION.csv", rate_rows)

    # Calibration-only per-head log-scale codebooks.
    cal_scale_rows = [[] for _ in range(HEADS)]
    for s in cal_seqs:
        rows = s["embedding"].reshape(-1, HEADS, WIDTH)
        sc = scales_of(rows)
        for h in range(HEADS):
            cal_scale_rows[h].append(np.log2(sc[:, h, 0]))
    codebooks = []
    for h in range(HEADS):
        x = np.concatenate(cal_scale_rows[h])
        cb_log = kmeans_1d(x, 256)
        codebooks.append(bf16_round_np((2.0 ** cb_log).astype(np.float32)).astype(np.float32))
    np.savez_compressed(OUT / "SCALE_CODEBOOKS.npz", codebook=np.stack(codebooks).astype(np.float32))

    scale_rows = []
    methods = [
        ("bf16_scale_baseline", None, 18.0, 0.0),
        ("fixed_log2_step8", 8, 17.0, 0.0),
        ("fixed_log2_step16", 16, 17.0, 0.0),
        ("fixed_log2_step32", 32, 17.0, 0.0),
        ("per_head_log_codebook256", None, 17.0, 16 * 256 * 2.0),
    ]
    baseline = None
    for method, fb, nominal_bpr, metadata_bytes in methods:
        res = eval_scale_method(val_seqs, w, method, codebooks=codebooks, frac_bits=fb)
        if method == "bf16_scale_baseline":
            baseline = res
        amortized = metadata_bytes / 160_003_584
        scale_rows.append({
            "method": method,
            "nominal_bytes_per_row": nominal_bpr,
            "metadata_bytes": metadata_bytes,
            "amortized_metadata_bytes_per_row": amortized,
            "total_bytes_per_row": nominal_bpr + amortized,
            "total_ple_decimal_gb": (nominal_bpr + amortized) * 160_003_584 / 1e9,
            **res,
            "output_increase_vs_baseline": None if baseline is None or method == "bf16_scale_baseline" else res["output_rel_mean"] - baseline["output_rel_mean"],
            "relative_output_increase_vs_baseline": None if baseline is None or method == "bf16_scale_baseline" else (res["output_rel_mean"] / baseline["output_rel_mean"] - 1.0),
            "evidence": "MEASURED validation bounded rows; codebooks fitted only on calibration teacher rows; diagnostic screen not end-to-end quality",
        })
    write_csv(OUT / "SCALE_METADATA_PARETO.csv", scale_rows)

    physical = {
        "evidence_class": "MEASURED exact decimal accounting for existing scalar/mixed layouts; low-rank/context-gated alternatives evaluated analytically, not deployed",
        "row_counts": {"total_rows": 160_003_584},
        "scalar1": {"payload_bytes_per_row": 18, "breakdown": {"indices_bits": 128, "indices_bytes": 16, "bf16_scale_bytes": 2}, "total_decimal_gb": 160_003_584 * 18 / 1e9},
        "scalar2": {"payload_bytes_per_row": 34, "breakdown": {"indices_bits": 256, "indices_bytes": 32, "bf16_scale_bytes": 2}, "total_decimal_gb": 160_003_584 * 34 / 1e9},
        "mixed_index": {"bitmap_bytes": 160_003_584 // 8, "rank_counter_bytes": 1_250_496, "total_index_bytes": 21_250_480, "header_bytes": 64},
        "mixed7_nominal": {"scalar2_rows": nominal_mixed_rows(0.07), "total_bytes": mixed_total_bytes(nominal_mixed_rows(0.07)), "bytes_per_row": mixed_total_bytes(nominal_mixed_rows(0.07)) / 160_003_584},
        "mixed10_nominal": {"scalar2_rows": nominal_mixed_rows(0.10), "total_bytes": mixed_total_bytes(nominal_mixed_rows(0.10)), "bytes_per_row": mixed_total_bytes(nominal_mixed_rows(0.10)) / 160_003_584},
        "scale_metadata_candidates": scale_rows,
        "gatereq_style_ladder_warning": "Any deeper residual bitplanes physically serialized for all rows must be counted even when read dynamically; dynamic read depth can reduce RAM/bandwidth, not total stored model bytes.",
    }
    (OUT / "PHYSICAL_LAYOUT.json").write_text(json.dumps(physical, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"event": "phase9_representation_analysis", "rate_rows": len(rate_rows), "scale_rows": len(scale_rows), "wall_time_s": time.time() - t0}))


if __name__ == "__main__":
    main()
