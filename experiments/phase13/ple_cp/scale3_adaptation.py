#!/usr/bin/env python3
"""Calibration-only 3-bit integer scale adaptation and MLP denoiser for compact CP1."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import torch

from phase13_common import OUT, ROOT, json_dump, load_all
from cp_trellis import convert_bf16_cp_payload_to_log8, decode_cp_rows_native, load_hyb_lut
from run_cp_pareto import evaluate_functional, exact_forward_cache
from learned_decoder_screen import train_denoiser, apply_denoiser, row_holdout_metrics, export_model_npz

SCALE_LEVELS = 8


def fit_integer_scale_centers_dp(q_values: np.ndarray, fit_mask: np.ndarray, levels: int = SCALE_LEVELS) -> np.ndarray:
    """Exact weighted 1-D integer-center kmeans DP on calibration-only rows."""
    qf = q_values[fit_mask].astype(np.int64)
    xs, cts = np.unique(qf, return_counts=True)
    cnt = cts.astype(np.float64)
    n = len(xs)
    if n < levels:
        raise ValueError("fewer support values than levels")
    cost = np.full((n + 1, n + 1), np.inf)
    centchoice = np.zeros((n + 1, n + 1), dtype=np.int64)
    for a in range(n):
        sw = swx = swxx = 0.0
        for b in range(a, n):
            ww = float(cnt[b]); x = float(xs[b])
            sw += ww; swx += ww * x; swxx += ww * x * x
            mean = swx / sw
            cand = []
            for qq in sorted({int(np.floor(mean)), int(np.ceil(mean))}):
                cc = swxx - 2.0 * qq * swx + float(qq * qq) * sw
                cand.append((cc, qq))
            cc, qq = min(cand)
            cost[a, b + 1] = cc
            centchoice[a, b + 1] = qq
    dp = np.full((levels + 1, n + 1), np.inf)
    prev = np.zeros((levels + 1, n + 1), dtype=np.int64)
    dp[0, 0] = 0.0
    for k in range(1, levels + 1):
        for j in range(1, n + 1):
            for i in range(j):
                v = dp[k - 1, i] + cost[i, j]
                if v < dp[k, j]:
                    dp[k, j] = v
                    prev[k, j] = i
    centers = []
    j = n
    for k in range(levels, 0, -1):
        i = int(prev[k, j])
        centers.append(int(centchoice[i, j]))
        j = i
    centers = centers[::-1]
    if len(set(centers)) != levels:
        raise ValueError("degenerate integer scale centers")
    return np.array(centers, dtype=np.uint8)


def assign_integer_scale_indices(q_values: np.ndarray, centers: np.ndarray) -> np.ndarray:
    q = q_values.astype(np.int64)
    c = centers.astype(np.int64)
    ix = np.argmin(np.abs(q[:, None] - c[None, :]), axis=1)
    return ix.astype(np.uint8)


def main() -> None:
    torch.set_grad_enabled(False)
    rows, seqs, weights, _grams = load_all()
    centers0, lut = load_hyb_lut()
    cache = exact_forward_cache(seqs, weights)
    payload0 = convert_bf16_cp_payload_to_log8(np.load(OUT / "cp1p0_bf16_payload.npy"), 1.0)
    q = payload0[:, -1].astype(np.int64)
    fit_mask = rows["cal_counts"] > 0
    centers = fit_integer_scale_centers_dp(q, fit_mask, SCALE_LEVELS)
    indices = assign_integer_scale_indices(q, centers)
    payload = payload0.copy()
    payload[:, -1] = centers[indices.astype(np.int64)]
    base_dec = decode_cp_rows_native(payload, lut, 1.0, "log8", ROOT)

    torch.set_grad_enabled(True)
    model, train_info = train_denoiser(base_dec, rows["values"], rows["heads"].astype(np.int64), fit_mask, epochs=80)
    torch.set_grad_enabled(False)
    dec = apply_denoiser(model, base_dec, rows["heads"].astype(np.int64))
    export_model_npz(model, OUT / "cp1p0_s3_mlp_denoiser_weights.npz")
    np.savez(OUT / "cp1p0_s3_scale_indices.npz", indices_u8=indices, centers_u8=centers)

    fm = evaluate_functional(dec, rows, seqs, weights, cache)
    hm = row_holdout_metrics(rows["values"], dec, rows)
    raw = b"".join(v.detach().cpu().numpy().astype("<f4").tobytes() for v in model.state_dict().values())
    audit = {
        "candidate": "cp1p0_s3_mlp_denoiser",
        "scale_levels": SCALE_LEVELS,
        "scale_centers_u8_log8_q": [int(x) for x in centers],
        "scale_center_fit": "exact calibration-only integer-center MSE dynamic programming; validation/test not used",
        "scale_indices_sha256_u8": hashlib.sha256(indices.tobytes()).hexdigest(),
        "state_dict_concat_sha256_diagnostic": hashlib.sha256(raw).hexdigest(),
        "training": train_info,
        "row_metrics": hm,
        "functional_metrics": fm,
        "evidence": "MEASURED bounded exact-operator validation; downstream KLD/PPL NOT_MEASURED",
    }
    json_dump(OUT / "SCALE3_ADAPTATION_AUDIT.json", audit)
    print(json.dumps({"event": "scale3_adaptation_complete", "out": fm["validation_output_mean"], "unseen": fm["validation_majority_unseen_output_mean"], "centers": audit["scale_centers_u8_log8_q"]}, sort_keys=True))


if __name__ == "__main__":
    main()
