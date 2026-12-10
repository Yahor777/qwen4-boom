#!/usr/bin/env python3
"""Experiment 6 bounded calibration-only functional adaptation of Wk/Wv/gate for compact mixed PLE."""
from __future__ import annotations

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
from evaluate_compact_scale_mixed import quantize_nested_bits_with_scales  # noqa: E402
from phase9_common import HEADS, OUT, WIDTH, decomposed_ple_forward, load_teacher, load_weights, rel_l2  # noqa: E402

TOTAL_ROWS = 160_003_584
FRAC = 0.06


def compact_embedding(seq: dict, bits2: np.ndarray, codebook: np.ndarray) -> np.ndarray:
    rows = seq["embedding"].reshape(256, HEADS, WIDTH)
    orig = scales_of(rows)
    sc = np.empty_like(orig)
    for h in range(HEADS):
        cb = codebook[h]
        vals = np.log2(orig[:, h, :])
        lc = np.log2(cb)
        idx = np.argmin((vals - lc[None, :]) ** 2, axis=1)
        sc[:, h, :] = cb[idx][:, None]
    out = np.empty_like(rows, dtype=np.float32)
    for bit in (1, 2):
        mask = bits2 == bit
        if np.any(mask):
            out[mask] = quantize_nested_bits_with_scales(rows[mask], sc[mask], bit)
    return out.reshape(256, HEADS * WIDTH).astype(np.float32)


def ridge_factor(x: np.ndarray, y: np.ndarray, rank: int, ridge: float = 1e-2, weights: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return factors A[in,r], B[out,r] for X@A@B.T approximating ridge regression X->Y."""
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    if weights is not None:
        sw = np.sqrt(weights.astype(np.float64))[:, None]
        xw = x * sw
        yw = y * sw
    else:
        xw = x
        yw = y
    gram = xw.T @ xw
    gram[np.diag_indices_from(gram)] += ridge
    z = np.linalg.solve(gram, xw.T @ yw)
    u, sv, vt = np.linalg.svd(z, full_matrices=False)
    r = min(rank, len(sv))
    root = np.sqrt(sv[:r])
    a = (u[:, :r] * root[None, :]).astype(np.float32)
    b = (vt[:r, :].T * root[None, :]).astype(np.float32)
    return a, b


def apply_lowrank(x: torch.Tensor, a: np.ndarray, b: np.ndarray) -> torch.Tensor:
    return (x @ torch.from_numpy(a)) @ torch.from_numpy(b).t()


def main() -> None:
    t0 = time.time()
    torch.set_grad_enabled(False)
    _z, seqs = load_teacher()
    w = load_weights()
    val_seqs = [s for s in seqs if s["split"] == "validation"]
    cal_seqs = [s for s in seqs if s["split"] == "calibration"]
    sensz = np.load(OUT / "ROW_KV_SENSITIVITY.npz")
    ids = sensz["row_id"].astype(np.int64)
    pos = {int(r): i for i, r in enumerate(ids)}
    freq_joint = sensz["frequency_joint"].astype(np.float64)
    random_mask = sensz["in_random_sample"].astype(bool)
    thr = float(np.quantile(freq_joint[random_mask], 1.0 - FRAC, method="higher"))
    codebook = np.load(OUT / "SCALE_CODEBOOKS.npz")["codebook"]

    data = {}
    for s in seqs:
        idx = np.array([pos[int(r)] for r in s["rows"].reshape(-1)], dtype=np.int64)
        bits2 = (freq_joint[idx] >= thr).astype(np.uint8).reshape(256, HEADS) + 1
        qemb_np = compact_embedding(s, bits2, codebook)
        qemb = torch.from_numpy(qemb_np)
        hidden = torch.from_numpy(s["hidden"])
        exact = decomposed_ple_forward(torch.from_numpy(s["embedding"]), hidden, w)
        qbase = decomposed_ple_forward(qemb, hidden, w)
        data[s["index"]] = {"seq": s, "qemb": qemb, "hidden": hidden, "exact": exact, "qbase": qbase}

    xcal = torch.cat([data[s["index"]]["qemb"] for s in cal_seqs], dim=0).numpy().astype(np.float32)
    yv = torch.cat([data[s["index"]]["exact"]["value"] - data[s["index"]]["qbase"]["value"] for s in cal_seqs], dim=0).numpy().astype(np.float32)
    yk = torch.cat([data[s["index"]]["exact"]["key"] - data[s["index"]]["qbase"]["key"] for s in cal_seqs], dim=0).numpy().astype(np.float32)
    # Tail-aware regression weights from calibration baseline output error only.
    base_err_cal = torch.cat([rel_l2(data[s["index"]]["qbase"]["out"], data[s["index"]]["exact"]["out"]) for s in cal_seqs], dim=0).numpy().astype(np.float64)
    tail_w = 1.0 + base_err_cal / (np.mean(base_err_cal) + 1e-30)

    adapters = {}
    for rank in (8, 16, 32):
        adapters[f"value_rank{rank}_analytic"] = ("value", rank, ridge_factor(xcal, yv, rank), rank * (2048 + 2048) * 2, rank * (2048 + 2048))
    for rank in (16, 32):
        adapters[f"key_rank{rank}_analytic"] = ("key", rank, ridge_factor(xcal, yk, rank), rank * (2048 + 8192) * 2, rank * (2048 + 8192))
    adapters["value_rank16_tailweighted"] = ("value", 16, ridge_factor(xcal, yv, 16, weights=tail_w), 16 * (2048 + 2048) * 2, 16 * (2048 + 2048))

    # Gate affine regression per hyper-connection stream on signed-square-root pre-sigmoid gates.
    gate_coef = []
    for c in range(4):
        xq = torch.cat([data[s["index"]]["qbase"]["gate_pre"][:, c, 0] for s in cal_seqs]).numpy()
        ye = torch.cat([data[s["index"]]["exact"]["gate_pre"][:, c, 0] for s in cal_seqs]).numpy()
        amat = np.stack([xq, np.ones_like(xq)], axis=1)
        coef = np.linalg.lstsq(amat, ye, rcond=None)[0]
        gate_coef.append(coef.astype(np.float32))
    gate_coef = np.stack(gate_coef)

    # Output bias is the smallest shared residual adapter: mean calibration residual per channel.
    output_bias = torch.stack([data[s["index"]]["exact"]["out"] - data[s["index"]]["qbase"]["out"] for s in cal_seqs]).mean(dim=0).mean(dim=0).numpy().astype(np.float32)

    def eval_variant(name: str, value_factor=None, key_factor=None, gate_affine=False, bias=False) -> dict:
        seq_means = []
        domain_vals = defaultdict(list)
        all_pos = []
        for s in val_seqs:
            d = data[s["index"]]
            qemb = d["qemb"]
            key = d["qbase"]["key"]
            value = d["qbase"]["value"]
            if key_factor is not None:
                a, b = key_factor
                key = key + apply_lowrank(qemb, a, b)
            if value_factor is not None:
                a, b = value_factor
                value = value + apply_lowrank(qemb, a, b)
            gate_override = None
            if gate_affine:
                gp = d["qbase"]["gate_pre"]
                slope = torch.from_numpy(gate_coef[:, 0]).reshape(1, 4, 1)
                intercept = torch.from_numpy(gate_coef[:, 1]).reshape(1, 4, 1)
                gate_override = gp * slope + intercept
            outd = decomposed_ple_forward(qemb, d["hidden"], w, key_input=key, value_input=value, gate_override=gate_override)
            out = outd["out"]
            if bias:
                out = out + torch.from_numpy(output_bias).reshape(1, -1)
            errs = rel_l2(out, d["exact"]["out"]).numpy()
            seq_means.append(float(errs.mean()))
            domain_vals[s["domain"]].extend(errs.tolist())
            all_pos.extend(errs.tolist())
        return {
            "method": name,
            "validation_mean_output_rel_l2": float(np.mean(seq_means)),
            "validation_token_mean_output_rel_l2": float(np.mean(all_pos)),
            "validation_p90_position_output_rel_l2": float(np.percentile(all_pos, 90)),
            "validation_worst_position_output_rel_l2": float(np.max(all_pos)),
            "validation_worst_domain_mean_output_rel_l2": float(max(np.mean(v) for v in domain_vals.values())),
            "validation_worst_sequence_output_rel_l2": float(np.max(seq_means)),
        }

    rows = []
    base = eval_variant("no_adaptation")
    rows.append({**base, "adapter_bytes": 0, "extra_macs_per_token_unmerged": 0, "merge_note": "none"})
    for name, (kind, rank, factor, bytes_, macs) in adapters.items():
        r = eval_variant(name, value_factor=factor if kind == "value" else None, key_factor=factor if kind == "key" else None)
        rows.append({**r, "adapter_bytes": bytes_, "extra_macs_per_token_unmerged": macs, "merge_note": "rank factors can be merged into the existing dense projection offline; unmerged incremental MACs listed"})
    r = eval_variant("gate_affine8", gate_affine=True)
    rows.append({**r, "adapter_bytes": 4 * 2 * 4, "extra_macs_per_token_unmerged": 8, "merge_note": "cannot be merged into a linear projection because sigmoid is nonlinear"})
    vf16 = adapters["value_rank16_analytic"][2]
    r = eval_variant("gate_affine8_plus_value_rank16", value_factor=vf16, gate_affine=True)
    rows.append({**r, "adapter_bytes": 32 + 16 * (2048 + 2048) * 2, "extra_macs_per_token_unmerged": 8 + 16 * (2048 + 2048), "merge_note": "value adapter mergeable; gate affine remains nonlinear-runtime metadata"})
    r = eval_variant("output_bias8192", bias=True)
    rows.append({**r, "adapter_bytes": 8192 * 2, "extra_macs_per_token_unmerged": 8192, "merge_note": "additive bias cannot be merged into weight matrices without changing downstream architecture"})
    r = eval_variant("value_rank16_plus_output_bias", value_factor=vf16, bias=True)
    rows.append({**r, "adapter_bytes": 8192 * 2 + 16 * (2048 + 2048) * 2, "extra_macs_per_token_unmerged": 8192 + 16 * (2048 + 2048), "merge_note": "value adapter mergeable; output bias separate"})

    for r in rows:
        r["baseline_representation"] = "compactscale_head_codebook256_mixed6_frequency_joint"
        r["baseline_validation_mean_output_rel_l2"] = base["validation_mean_output_rel_l2"]
        r["delta_mean_vs_no_adaptation"] = r["validation_mean_output_rel_l2"] - base["validation_mean_output_rel_l2"]
        r["training_provenance"] = "calibration sequences only; analytic ridge/affine/bias; validation never fitted; bounded teacher chunks are not independent documents"
        r["evidence"] = "MEASURED bounded local functional output; no downstream KLD claim"
    write_csv(OUT / "ROBUST_ADAPTATION.csv", rows)
    print(json.dumps({"event": "phase9_robust_adaptation", "rows": len(rows), "wall_time_s": time.time() - t0}))


if __name__ == "__main__":
    main()
