#!/usr/bin/env python3
"""Evaluate compact one-byte scales combined with frozen mixed Scalar1/Scalar2 allocation."""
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

from analyze_representation import fixed_log_scales, scales_of, write_csv  # noqa: E402
from phase5_common import SCALAR_LLOYD_CENTERS, bf16_round_np  # noqa: E402
from phase9_common import (  # noqa: E402
    HEADS,
    OUT,
    WIDTH,
    decomposed_ple_forward,
    load_teacher,
    load_weights,
    rel_l2,
    splitmix64,
)

INDEX_BYTES = 21_250_480 + 64
TOTAL_ROWS = 160_003_584


def quantize_bits_with_scales(x: np.ndarray, scales: np.ndarray, bits: int) -> np.ndarray:
    centers = SCALAR_LLOYD_CENTERS[bits]
    boundaries = (centers[:-1] + centers[1:]) / 2
    idx = np.searchsorted(boundaries, x.astype(np.float32) / scales.astype(np.float32), side="right")
    return bf16_round_np(centers[idx].astype(np.float32) * scales.astype(np.float32))


def quantize_nested_bits_with_scales(x: np.ndarray, scales: np.ndarray, bits: int) -> np.ndarray:
    """Exact nested sign-first Scalar1/Scalar2 codec required by a 16-byte upgrade bitplane.

    The first bitplane is the sign decision of the Scalar2 code.  Scalar1 therefore uses the
    sign-specific Lloyd center even in the tiny interval where the independently optimized
    Scalar1 boundary would choose the opposite sign.  This makes the first 16 bytes of a
    Scalar2 payload exactly the Scalar1 bitplane rather than an approximate reinterpretation.
    """
    c2 = SCALAR_LLOYD_CENTERS[2]
    y = x.astype(np.float32) / scales.astype(np.float32)
    sign_positive = y >= ((c2[1] + c2[2]) / 2)
    if bits == 1:
        centers = SCALAR_LLOYD_CENTERS[1]
        idx = sign_positive.astype(np.int64)
        return bf16_round_np(centers[idx].astype(np.float32) * scales.astype(np.float32))
    ay = np.abs(y)
    neg_boundary = (abs(float(c2[0])) + abs(float(c2[1]))) / 2
    pos_boundary = (float(c2[2]) + float(c2[3])) / 2
    mag = ay >= np.where(sign_positive, pos_boundary, neg_boundary)
    mag_index = np.where(sign_positive, mag, ~mag).astype(np.int64)
    idx = sign_positive.astype(np.int64) * 2 + mag_index
    return bf16_round_np(c2[idx].astype(np.float32) * scales.astype(np.float32))


def compact_scales(orig: np.ndarray, method: str, codebooks: np.ndarray | None) -> np.ndarray:
    if method == "fixed_log16":
        return fixed_log_scales(orig, 16)
    if method == "fixed_log32":
        return fixed_log_scales(orig, 32)
    if method == "head_codebook256":
        out = np.empty_like(orig)
        for h in range(HEADS):
            cb = codebooks[h]
            vals = np.log2(orig[:, h, :])
            lc = np.log2(cb)
            idx = np.argmin((vals - lc[None, :]) ** 2, axis=1)
            out[:, h, :] = cb[idx][:, None]
        return out
    raise ValueError(method)


def main() -> None:
    t0 = time.time()
    torch.set_grad_enabled(False)
    _z, seqs = load_teacher()
    w = load_weights()
    val_seqs = [s for s in seqs if s["split"] == "validation"]
    sensz = np.load(OUT / "ROW_KV_SENSITIVITY.npz")
    ids = sensz["row_id"].astype(np.int64)
    pos = {int(r): i for i, r in enumerate(ids)}
    freq_joint = sensz["frequency_joint"].astype(np.float64)
    random_mask = sensz["in_random_sample"].astype(bool)
    cb = np.load(OUT / "SCALE_CODEBOOKS.npz")["codebook"] if (OUT / "SCALE_CODEBOOKS.npz").exists() else None

    exact_cache = {}
    hidden_cache = {}
    for s in val_seqs:
        emb = torch.from_numpy(s["embedding"])
        hidden = torch.from_numpy(s["hidden"])
        exact_cache[s["index"]] = decomposed_ple_forward(emb, hidden, w)
        hidden_cache[s["index"]] = hidden

    cal_union = set(np.concatenate([s["rows"].reshape(-1) for s in seqs if s["split"] == "calibration"]).tolist())
    val_counts = {}
    cal_counts = {}
    for s in seqs:
        target = val_counts if s["split"] == "validation" else cal_counts
        for r in s["rows"].reshape(-1):
            target[int(r)] = target.get(int(r), 0) + 1

    rows = []
    for frac in (0.06, 0.07):
        ref = freq_joint[random_mask]
        thr = float(np.quantile(ref, 1.0 - frac, method="higher"))
        for selector in ("frequency_joint", "random"):
            for scale_method in ("fixed_log16", "fixed_log32", "head_codebook256"):
                seq_means = []
                domain_vals = defaultdict(list)
                pos_records = []
                strat_vals = {"majority_unseen_union": [], "mostly_unseen_75pct": [], "any_probe_singleton": []}
                for s in val_seqs:
                    rows3 = s["embedding"].reshape(256, HEADS, WIDTH)
                    flat_ids = s["rows"].reshape(-1)
                    if selector == "random":
                        bits = (splitmix64(flat_ids) < frac).astype(np.uint8) + 1
                    else:
                        idx = np.array([pos[int(r)] for r in flat_ids], dtype=np.int64)
                        bits = (freq_joint[idx] >= thr).astype(np.uint8) + 1
                    orig_scales = scales_of(rows3)
                    sc = compact_scales(orig_scales, scale_method, cb)
                    qrows = np.empty_like(rows3, dtype=np.float32)
                    bits2 = bits.reshape(256, HEADS)
                    for bit in (1, 2):
                        mask = bits2 == bit
                        if np.any(mask):
                            qrows[mask] = quantize_nested_bits_with_scales(rows3[mask], sc[mask], bit)
                    qemb = torch.from_numpy(qrows.reshape(256, HEADS * WIDTH).astype(np.float32))
                    q = decomposed_ple_forward(qemb, hidden_cache[s["index"]], w)
                    errs = rel_l2(q["out"], exact_cache[s["index"]]["out"]).numpy()
                    seq_means.append(float(errs.mean()))
                    domain_vals[s["domain"]].extend(errs.tolist())
                    pos_records.extend(errs.tolist())
                    seen_frac = np.mean([[int(r) in cal_union for r in rr] for rr in s["rows"]], axis=1)
                    probe_single = np.array([[((val_counts.get(int(r), 0) + cal_counts.get(int(r), 0)) == 1) for r in rr] for rr in s["rows"]]).any(axis=1)
                    strat_vals["majority_unseen_union"].extend(errs[seen_frac < 0.5].tolist())
                    strat_vals["mostly_unseen_75pct"].extend(errs[seen_frac <= 0.25].tolist())
                    strat_vals["any_probe_singleton"].extend(errs[probe_single].tolist())
                n2 = int(round(TOTAL_ROWS * frac))
                metadata = 8192.0 if scale_method == "head_codebook256" else 0.0
                total = TOTAL_ROWS * 17 + n2 * 16 + INDEX_BYTES + metadata
                rows.append({
                    "representation": f"compactscale_{scale_method}_mixed{int(frac*100)}_{selector}",
                    "selector": selector,
                    "target_scalar2_fraction": frac,
                    "frequency_joint_threshold": thr if selector == "frequency_joint" else None,
                    "scale_method": scale_method,
                    "bytes_per_row_exact_nominal": total / TOTAL_ROWS,
                    "total_ple_decimal_gb_exact_nominal": total / 1e9,
                    "validation_mean_output_rel_l2": float(np.mean(seq_means)),
                    "validation_token_mean_output_rel_l2": float(np.mean(pos_records)),
                    "validation_p90_position_output_rel_l2": float(np.percentile(pos_records, 90)),
                    "validation_worst_position_output_rel_l2": float(np.max(pos_records)),
                    "validation_p90_sequence_output_rel_l2": float(np.percentile(seq_means, 90)),
                    "validation_worst_sequence_output_rel_l2": float(np.max(seq_means)),
                    "validation_worst_domain_mean_output_rel_l2": float(max(np.mean(v) for v in domain_vals.values())),
                    "validation_majority_unseen_mean_output_rel_l2": float(np.mean(strat_vals["majority_unseen_union"])),
                    "validation_mostly_unseen_mean_output_rel_l2": float(np.mean(strat_vals["mostly_unseen_75pct"])),
                    "validation_probe_singleton_mean_output_rel_l2": float(np.mean(strat_vals["any_probe_singleton"])),
                    "physical_layout": "17 bytes/row Scalar1-compact base +16 bytes/row Scalar2 upgrade + frozen bitmap/rank index + optional 8192-byte shared scale codebook",
                    "evidence": "MEASURED bounded validation local PLE output; allocation threshold fitted without validation; no downstream KLD claim",
                })

    write_csv(OUT / "COMPACT_SCALE_MIXED.csv", rows)
    # Merge these candidates into the main functional rate/distortion artifact without discarding rows.
    fr_path = OUT / "FUNCTIONAL_RATE_DISTORTION.csv"
    existing = []
    if fr_path.exists():
        with fr_path.open(newline="", encoding="utf-8") as f:
            existing = list(csv.DictReader(f))
    existing = [r for r in existing if not str(r.get("representation", "")).startswith("compactscale_")]
    for r in rows:
        existing.append({
            "representation": r["representation"],
            "bytes_per_row": r["bytes_per_row_exact_nominal"],
            "total_ple_bytes_including_index": r["bytes_per_row_exact_nominal"] * TOTAL_ROWS,
            "total_ple_decimal_gb": r["total_ple_decimal_gb_exact_nominal"],
            "validation_mean_output_rel_l2": r["validation_mean_output_rel_l2"],
            "validation_p90_sequence_output_rel_l2": r["validation_p90_sequence_output_rel_l2"],
            "validation_worst_sequence_output_rel_l2": r["validation_worst_sequence_output_rel_l2"],
            "evidence": r["evidence"],
        })
    write_csv(fr_path, existing)
    print(json.dumps({"event": "phase9_compact_scale_mixed", "rows": len(rows), "wall_time_s": time.time() - t0}))


if __name__ == "__main__":
    main()
