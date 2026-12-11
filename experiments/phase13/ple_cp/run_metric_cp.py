#!/usr/bin/env python3
"""Functional-metric transformed CP/Trellis experiment.

Rows are transformed per head through the Cholesky factor of the exact joint K/V
operator Gram before trellis encoding. Decode applies the inverse transform. This
tests the distinct hypothesis that operator-metric incoherence is more important
than coordinate-system fidelity. Calibration/validation usage is unchanged: rows are
encoded from their own values only and no validation statistics fit the transform.
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch

from phase13_common import HEADS, OUT, ROOT, WIDTH, cp_payload_bytes, generic_direct_layout, json_dump, load_all, rel_l2_rows, write_csv
from cp_trellis import convert_bf16_cp_payload_to_log8, decode_cp_rows_native, encode_cp_rows_native, load_hyb_lut, unpack_scale_bf16, pack_scale_bf16
from run_cp_pareto import evaluate_functional, exact_forward_cache, payload_sha

LAMBDA = 0.1


def metric_transforms(grams: dict) -> tuple[list[np.ndarray], list[np.ndarray], dict]:
    fwd = []
    inv = []
    eigs = {}
    for h in range(HEADS):
        g = np.asarray(grams["joint_scaled"][LAMBDA][h], dtype=np.float64)
        ev = np.linalg.eigvalsh(g)
        l = np.linalg.cholesky(g)
        fwd.append(l.astype(np.float32))  # row-vector transform y = x @ L
        inv.append(np.linalg.inv(l).astype(np.float32))
        eigs[h] = {"min": float(ev[0]), "max": float(ev[-1]), "condition": float(ev[-1] / ev[0])}
    return fwd, inv, eigs


def transform_rows(values: np.ndarray, heads: np.ndarray, mats: list[np.ndarray]) -> np.ndarray:
    out = np.empty_like(values, dtype=np.float32)
    for h in range(HEADS):
        m = heads == h
        out[m] = values[m] @ mats[h]
    return out


def rewrite_scales_restore_xnorm(payload: np.ndarray, decoded_y: np.ndarray, original_x: np.ndarray, heads: np.ndarray, inv: list[np.ndarray], bits_per_value: float) -> np.ndarray:
    """Replace y-norm scale with scale that restores original x norm after inverse transform."""
    from phase13_common import cp_code_bytes

    out = payload.copy()
    base = transform_rows(decoded_y, heads, inv)
    code_len = cp_code_bytes(bits_per_value)
    for i in range(len(out)):
        old = unpack_scale_bf16(payload[i, code_len:code_len + 2])
        bn = float(np.linalg.norm(base[i].astype(np.float64)))
        xn = float(np.linalg.norm(original_x[i].astype(np.float64)))
        new = old * xn / bn if bn > 0 else 0.0
        out[i, code_len:code_len + 2] = pack_scale_bf16(new)
    return out


def metric_rel_errors(x: np.ndarray, q: np.ndarray, heads: np.ndarray, grams: dict) -> np.ndarray:
    out = np.zeros(len(x), dtype=np.float64)
    for h in range(HEADS):
        m = heads == h
        if not np.any(m):
            continue
        g = grams["joint_scaled"][LAMBDA][h]
        dx = (q[m] - x[m]).astype(np.float64)
        xx = x[m].astype(np.float64)
        num = np.sum((dx @ g) * dx, axis=1)
        den = np.sum((xx @ g) * xx, axis=1) + 1e-30
        out[m] = np.sqrt(num / den)
    return out


def load_or_encode_metric(values_t: np.ndarray, lut: np.ndarray, bpp: float) -> tuple[np.ndarray, float, bool]:
    path = OUT / f"cpmetric{str(bpp).replace('.', 'p')}_bf16_payload.npy"
    if path.exists():
        return np.load(path), 0.0, True
    payload, elapsed = encode_cp_rows_native(values_t, lut, bpp, "bf16", ROOT, threads=8)
    np.save(path, payload)
    return payload, elapsed, False


def main() -> None:
    torch.set_grad_enabled(False)
    rows, seqs, weights, grams = load_all()
    _centers, lut = load_hyb_lut()
    fwd, inv, eigs = metric_transforms(grams)
    values_t = transform_rows(rows["values"], rows["heads"], fwd)
    exact_cache = exact_forward_cache(seqs, weights)
    np.savez_compressed(OUT / "CP_METRIC_TRANSFORMS.npz", **{f"head{h}_inv_f32": inv[h] for h in range(HEADS)}, **{f"head{h}_fwd_f32": fwd[h] for h in range(HEADS)})

    records = []
    audit = {"lambda": LAMBDA, "metric": "joint value+key Gram from exact frozen operators; Cholesky row transform", "transform_eigs": eigs, "variants": {}}
    for bpp in (1.0, 2.0):
        payload0, encode_s, cache_hit = load_or_encode_metric(values_t, lut, bpp)
        decoded_y0 = decode_cp_rows_native(payload0, lut, bpp, "bf16", ROOT)
        variants = [("ynorm_bf16", payload0), ("ynorm_log8", convert_bf16_cp_payload_to_log8(payload0, bpp))]
        payload_x = rewrite_scales_restore_xnorm(payload0, decoded_y0, rows["values"], rows["heads"], inv, bpp)
        variants += [("xnorm_bf16", payload_x), ("xnorm_log8", convert_bf16_cp_payload_to_log8(payload_x, bpp))]
        for suffix, payload in variants:
            scale_format = "bf16" if suffix.endswith("bf16") else "log8"
            decoded_y = decode_cp_rows_native(payload, lut, bpp, scale_format, ROOT)
            decoded = transform_rows(decoded_y, rows["heads"], inv)
            row_rel = rel_l2_rows(rows["values"], decoded)
            met_rel = metric_rel_errors(rows["values"], decoded, rows["heads"], grams)
            fm = evaluate_functional(decoded, rows, seqs, weights, exact_cache)
            row_bytes = cp_payload_bytes(bpp, 2 if scale_format == "bf16" else 1)
            # Shared program: centers plus one bf16 inverse transform per head.
            metadata = [(4096 // HEADS) + WIDTH * WIDTH * 2] * HEADS
            layout = generic_direct_layout([float(row_bytes)] * HEADS, metadata)
            name = f"cpmetric{str(bpp).replace('.', 'p')}_{suffix}"
            rec = {
                "codec": name,
                "family": "conditional_program_metric_whitened_trellis",
                "bits_per_value_code": bpp,
                "scale_format": scale_format,
                "norm_restoration": "original_x_norm" if suffix.startswith("xnorm") else "metric_transformed_y_norm",
                "payload_bytes_per_row": row_bytes,
                "total_bytes_exact_direct_projection": layout["total_bytes"],
                "row_rel_l2_mean": float(np.mean(row_rel)),
                "row_rel_l2_p90": float(np.percentile(row_rel, 90)),
                "operator_metric_rel_mean": float(np.mean(met_rel)),
                "operator_metric_rel_p90": float(np.percentile(met_rel, 90)),
                **fm,
                "encode_rows_per_s_bounded_native8": len(rows["values"]) / encode_s if encode_s else None,
                "encode_cache_hit": cache_hit,
                "payload_sha256_bounded": payload_sha(payload),
                "size_evidence": "ANALYTICAL exact direct projection; includes centers and bf16 inverse transform per head",
                "quality_evidence": "MEASURED bounded exact-operator functional validation; downstream KLD/PPL NOT_MEASURED",
            }
            records.append(rec)
            audit["variants"][name] = {"payload_sha256_bounded": rec["payload_sha256_bounded"]}
            print(json.dumps({"event": "phase13_metric_cp_variant", "codec": name, "row_rel": rec["row_rel_l2_mean"], "metric": rec["operator_metric_rel_mean"], "out": rec["validation_output_mean"]}, sort_keys=True))

    write_csv(OUT / "CP_METRIC_TRELLIS_PARETO.csv", records)
    json_dump(OUT / "CP_METRIC_TRELLIS_AUDIT.json", audit)
    print(json.dumps({"event": "phase13_metric_cp_complete", "rows": len(records)}, sort_keys=True))


if __name__ == "__main__":
    main()
