#!/usr/bin/env python3
"""Evaluate llama-modchip Signed-Q2_0/VQ3_64 and constrained scalar rates on bounded PLE rows."""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "experiments"))

from external_formats import dequantize_signed_q2_0, dequantize_vq3_64, quantize_signed_q2_0, quantize_vq3_64  # noqa: E402
from runtime_reference import HEADS, scalar_quantize_rows, head_for_rows  # noqa: E402

OUT = ROOT / "results" / "phase8" / "ple_deployment"
TEACHER = ROOT / "data" / "phase5" / "ple_compensation" / "teacher_activations_s256_all.npz"
P7 = ROOT / "results" / "phase7" / "ple_variable_rate"

EXTRA_CENTERS = {
    3: np.array([-2.1427390575408936, -1.3400074243545532, -0.7544540762901306, -0.2451774626970291, 0.24209251999855042, 0.7465353012084961, 1.3225284814834595, 2.110214948654175], dtype=np.float32),
    4: np.array([-2.6734721660614014, -2.017662763595581, -1.570122480392456, -1.213599443435669, -0.9095219969749451, -0.6324242949485779, -0.37385034561157227, -0.1254761815071106, 0.12021120637655258, 0.36753836274147034, 0.6238990426063538, 0.8961058855056763, 1.198852777481079, 1.5489925146102905, 1.9896059036254883, 2.63468074798584], dtype=np.float32),
}


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = sorted({k for r in rows for k in r})
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def scalar_rows(rows: np.ndarray, bits: int) -> np.ndarray:
    if bits in (1, 2):
        return scalar_quantize_rows(rows, bits)
    centers = EXTRA_CENTERS[bits]
    from runtime_reference import scalar_scale, bf16_round_np
    x = rows.astype(np.float32)
    scale = scalar_scale(x)
    boundaries = (centers[:-1] + centers[1:]) / 2
    idx = np.searchsorted(boundaries, x / scale, side="right")
    return bf16_round_np(centers[idx].astype(np.float32) * scale)


def rel(rows: np.ndarray, rec: np.ndarray) -> np.ndarray:
    den = np.linalg.norm(rows.astype(np.float64), axis=1) + 1e-30
    return np.linalg.norm((rec - rows).astype(np.float64), axis=1) / den


def summarize(vals: np.ndarray) -> dict:
    return {"mean": float(np.mean(vals)), "p90": float(np.percentile(vals, 90)), "max": float(np.max(vals))}


def teacher_unique() -> tuple[np.ndarray, np.ndarray]:
    z = np.load(TEACHER)
    out = {}
    for key in sorted(k for k in z.files if k.endswith("_rows")):
        pfx = key[:-5]
        rows = z[key].reshape(-1)
        emb = z[f"{pfx}_ple_embedding"].reshape(-1, HEADS, 128).reshape(-1, 128)
        for rid, val in zip(rows, emb):
            out.setdefault(int(rid), val.astype(np.float32))
    ids = np.array(sorted(out), dtype=np.int64)
    return ids, np.stack([out[int(r)] for r in ids]).astype(np.float32)


def main() -> None:
    t0 = time.time()
    zr = np.load(ROOT / "data" / "phase6_random_rows.npz")
    random_ids = zr["ids"].astype(np.int64)
    random_x = (zr["u16"].astype(np.uint32) << 16).view(np.float32).copy()
    teach_ids, teach_x = teacher_unique()
    stats = np.load(P7 / "ROW_STATS.npz")
    stat_cal = dict(zip(stats["row_id"].astype(int).tolist(), stats["calibration_count"].astype(int).tolist()))
    stat_val = dict(zip(stats["row_id"].astype(int).tolist(), stats["in_validation_sample"].astype(int).tolist()))

    methods = [
        ("scalar1", 18, lambda x: scalar_rows(x, 1)),
        ("scalar2", 34, lambda x: scalar_rows(x, 2)),
        ("signed_q2_0_llama_modchip", 36, lambda x: quantize_signed_q2_0(x)[1]),
        ("vq3_64_llama_modchip", 48, lambda x: quantize_vq3_64(x)[1]),
        ("scalar3_constrained_extension", 50, lambda x: scalar_rows(x, 3)),
        ("scalar4_constrained_extension", 66, lambda x: scalar_rows(x, 4)),
    ]
    rows_out = []
    for name, payload, fn in methods:
        rec = fn(random_x)
        er = rel(random_x, rec)
        heads = head_for_rows(random_ids)
        head_means = [float(np.mean(er[heads == h])) for h in range(HEADS)]
        row = {"method": name, "row_payload_bytes": payload, "stratum": "stratified_random", "rows": len(er), **summarize(er), "head_mean_min": min(head_means), "head_mean_max": max(head_means), "evidence": "MEASURED bounded BF16 rows"}
        rows_out.append(row)

    # Validation/calibration strata on unique teacher rows.  These are bounded rows, not end-to-end quality.
    cal_mask = np.array([stat_cal.get(int(r), 0) > 0 for r in teach_ids])
    val_mask = np.array([stat_val.get(int(r), 0) == 1 for r in teach_ids])
    strata = {
        "calibration_observed_unique": cal_mask,
        "validation_unique_all": val_mask,
        "validation_unique_unseen_in_calibration": val_mask & ~cal_mask,
    }
    for stratum, mask in strata.items():
        ids = teach_ids[mask]
        x = teach_x[mask]
        for name, payload, fn in methods:
            rec = fn(x)
            er = rel(x, rec)
            rows_out.append({"method": name, "row_payload_bytes": payload, "stratum": stratum, "rows": len(er), **summarize(er), "head_mean_min": None, "head_mean_max": None, "evidence": "MEASURED bounded BF16 rows"})

    # Exact pack/depack checks on a deterministic subset.
    q2p, q2r = quantize_signed_q2_0(random_x[:512])
    vqp, vqr = quantize_vq3_64(random_x[:512])
    audit = {
        "signed_q2_0_pack_depack_exact": bool(np.array_equal(q2r, dequantize_signed_q2_0(q2p))),
        "vq3_64_pack_depack_exact": bool(np.array_equal(vqr, dequantize_vq3_64(vqp))),
        "source_revision": "synchopate/llama-modchip 8fbf10c docs v4.1.0; patch llama-modchip-v4.1.0.patch; pinned llama.cpp 017c3a785",
        "external_benchmarks_used": False,
        "width128_layout": "two independent 64-weight blocks per physical PLE row",
    }
    write_csv(OUT / "EXTERNAL_FORMAT_RATE.csv", rows_out)
    (OUT / "EXTERNAL_FORMAT_AUDIT.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"event": "phase8_external_formats", "rows": len(rows_out), "wall_time_s": time.time() - t0, **audit}))


if __name__ == "__main__":
    main()
