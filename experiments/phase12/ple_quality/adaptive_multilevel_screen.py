#!/usr/bin/env python3
"""Additional equal-budget multi-level row-adaptive screens.

These diagnostics test whether downgrading low-value rows can fund H33 protection
for high-value rows without losing to uniform M17. They use calibration frequency,
calibration causal head weights, row-local encoding gain and calibration-Gram metric gain.
"""
from __future__ import annotations

import json

import numpy as np

from phase12_common import OUT, VALID_ROW_END, align_section, json_dump, load_all, write_csv
from ple_codecs import decode_rows, encode_rows
from build_quality_curve import evaluate_functional
from adaptive_row_screen import selectors

TARGET = 2_721_198_080
# Exact minimal random-access 2-bit type map: packed type bits plus uint32 prefix
# counters for two of the three types every 512 rows; the third count is derived.
TYPE2_INDEX_BYTES = align_section(int(np.ceil(VALID_ROW_END * 2 / 8)) + int(np.ceil(VALID_ROW_END / 512)) * 8)
BINARY_INDEX_BYTES = 21_250_480  # user-fixed Phase7 bitmap+rank accounting, conservative versus raw minimum
X9_META_PER_HEAD = 512 + 16 * 16 * 8 * 2
L13_META_PER_HEAD = 512 + 16 * 64 * 8 * 2
M17_META_PER_HEAD = 512 + 16 * 256 * 8 * 2
H33_META_PER_HEAD = 512 + 32 * 256 * 4 * 2


def aligned_metadata_bytes(sizes: list[int]) -> int:
    offset = 0
    for _head in range(16):
        for size in sizes:
            offset = align_section(offset)
            offset += size
    return align_section(offset)


def budget(base_payload: float, high_payload: float, high_frac: float, mid_payload: float | None = None, down_payload: float | None = None, down_frac: float = 0.0, index_bytes: int = TYPE2_INDEX_BYTES, metadata_bytes: int = 0) -> int:
    if mid_payload is None:
        high_count = int(np.floor(VALID_ROW_END * high_frac))
        base_count = VALID_ROW_END - high_count
        payload = base_count * base_payload + high_count * high_payload
    else:
        high_count = int(np.floor(VALID_ROW_END * high_frac))
        down_count = int(np.floor(VALID_ROW_END * down_frac))
        mid_count = VALID_ROW_END - high_count - down_count
        payload = mid_count * mid_payload + high_count * high_payload + down_count * down_payload
    return int(4096 + index_bytes + metadata_bytes + np.ceil(payload))


def select_extremes(scores: np.ndarray, high_frac: float, down_frac: float) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-scores, kind="stable")
    high = np.zeros(len(scores), dtype=bool)
    down = np.zeros(len(scores), dtype=bool)
    nhigh = int(len(scores) * high_frac)
    ndown = int(len(scores) * down_frac)
    high[order[:nhigh]] = True
    if ndown:
        down[order[-ndown:]] = True
    return high, down


def main() -> None:
    rows, seqs, weights, _grams = load_all()
    pos = np.arange(len(rows["ids"]), dtype=np.int64)
    dec = {}
    for name in ["pvq9_x9", "pvq13_l13", "pvq17_m17", "pvq33_h33"]:
        dec[name] = decode_rows(name, encode_rows(name, rows["values"], rows["heads"], pos), rows["heads"])
    score_sets_x9 = selectors(rows, dec["pvq9_x9"], dec["pvq33_h33"], _grams)
    score_sets_l13 = selectors(rows, dec["pvq13_l13"], dec["pvq33_h33"], _grams)
    configs = []
    meta_lh = aligned_metadata_bytes([L13_META_PER_HEAD, H33_META_PER_HEAD])
    meta_lmh = aligned_metadata_bytes([L13_META_PER_HEAD, M17_META_PER_HEAD, H33_META_PER_HEAD])
    meta_xmh = aligned_metadata_bytes([X9_META_PER_HEAD, M17_META_PER_HEAD, H33_META_PER_HEAD])
    # binary L13/H33 with one-bit type accounting.
    f_lh = (TARGET - 4096 - BINARY_INDEX_BYTES - meta_lh) / VALID_ROW_END
    f_lh = (f_lh - 13.0) / 20.0
    configs.append({"name": "binary_l13_h33", "base": "pvq13_l13", "mid": None, "high": "pvq33_h33", "down": None, "high_frac": f_lh, "down_frac": 0.0, "metadata_bytes": meta_lh, "index_bytes": BINARY_INDEX_BYTES})
    # three-level L13/M17/H33 and X9/M17/H33 configurations.
    for down_payload, down_name, label, meta in [(13.0, "pvq13_l13", "l13_m17_h33", meta_lmh), (9.0, "pvq9_x9", "x9_m17_h33", meta_xmh)]:
        save = 17.0 - down_payload
        cost = 33.0 - 17.0
        target_mean = (TARGET - 4096 - TYPE2_INDEX_BYTES - meta) / VALID_ROW_END
        for down_frac in [0.05, 0.1, 0.2, 0.4]:
            high_frac = max(0.0, (save * down_frac + target_mean - 17.0) / cost)
            configs.append({"name": f"{label}_d{int(down_frac*100)}", "base": None, "mid": "pvq17_m17", "high": "pvq33_h33", "down": down_name, "high_frac": high_frac, "down_frac": down_frac, "metadata_bytes": meta, "index_bytes": TYPE2_INDEX_BYTES})
    rows_out = []
    for cfg in configs:
        for sel in ["random_control", "causal_head_frequency_gain", "causal_head_gain", "causal_head_metric_gain", "causal_head_frequency_metric_gain"]:
            score_sets = score_sets_l13 if cfg["base"] == "pvq13_l13" or cfg.get("down") == "pvq13_l13" else score_sets_x9
            scores = np.asarray(score_sets[sel], dtype=np.float64)
            high, down = select_extremes(scores, cfg["high_frac"], cfg["down_frac"])
            if cfg["mid"] is None:
                mixed = np.where(high[:, None], dec[cfg["high"]], dec[cfg["base"]])
                b = budget(13.0 if cfg["base"] == "pvq13_l13" else 9.0, 33.0, cfg["high_frac"], index_bytes=cfg["index_bytes"], metadata_bytes=cfg["metadata_bytes"])
            else:
                mixed = dec[cfg["mid"]].copy()
                mixed[down] = dec[cfg["down"]][down]
                mixed[high] = dec[cfg["high"]][high]
                down_payload = 13.0 if cfg["down"] == "pvq13_l13" else 9.0
                b = budget(0, 33.0, cfg["high_frac"], mid_payload=17.0, down_payload=down_payload, down_frac=cfg["down_frac"], index_bytes=cfg["index_bytes"], metadata_bytes=cfg["metadata_bytes"])
            fm = evaluate_functional(mixed, rows, seqs, weights)
            rows_out.append({
                "config": cfg["name"],
                "selector": sel,
                "high_fraction": float(high.mean()),
                "downgrade_fraction": float(down.mean()),
                "target_high_fraction": cfg["high_frac"],
                "target_downgrade_fraction": cfg["down_frac"],
                "total_bytes_conservative_projection": b,
                "fits_uniform_pvq17_budget": b <= TARGET,
                **fm,
                "evidence": "MEASURED bounded exact PLE functional metrics; calibration/own-error adaptive diagnostic; no validation usage statistics",
            })
            print(json.dumps({"event": "phase12_multi", "config": cfg["name"], "selector": sel, "out": fm["validation_output_mean"], "unseen": fm["validation_majority_unseen_output_mean"], "bytes": b}))
    write_csv(OUT / "ADAPTIVE_MULTILEVEL_PARETO.csv", rows_out)
    json_dump(OUT / "ADAPTIVE_MULTILEVEL_AUDIT.json", {"target_bytes": TARGET, "type2_index_bytes_aligned_exact_minimal": TYPE2_INDEX_BYTES, "binary_index_bytes_user_accounting": BINARY_INDEX_BYTES, "metadata_lh": meta_lh, "metadata_lmh": meta_lmh, "metadata_xmh": meta_xmh, "note": "diagnostic screen; exact production layout requires a variable-row index"})
    print(json.dumps({"event": "phase12_multi_done", "rows": len(rows_out)}))


if __name__ == "__main__":
    main()
