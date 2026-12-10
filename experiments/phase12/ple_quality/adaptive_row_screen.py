#!/usr/bin/env python3
"""Equal-budget row-adaptive PVQ screen: X9 base rows plus protected H33 rows."""
from __future__ import annotations

import json

import numpy as np

from phase12_common import OUT, RESEARCH, VALID_ROW_END, align_section, generic_direct_layout, json_dump, load_all, rel_l2_rows, write_csv
from ple_codecs import decode_rows, encode_rows
from build_quality_curve import evaluate_functional

TARGET_UNIFORM17_BYTES = 2_721_198_080
# User-provided Phase7 accounting: 1-bit bitmap plus prefix rank counters every 512 rows.
BITMAP_INDEX_BYTES = 21_250_480
X9_META_PER_HEAD = 512 + 16 * 16 * 8 * 2
H33_META_PER_HEAD = 512 + 32 * 256 * 4 * 2


def aligned_mixed_metadata_bytes() -> int:
    offset = 0
    for _head in range(16):
        for size in (X9_META_PER_HEAD, H33_META_PER_HEAD):
            offset = align_section(offset)
            offset += size
    return align_section(offset)


def adaptive_budget(selected_fraction: float) -> dict:
    # Logical full-table accounting with the same 4096-byte random-access alignment
    # discipline as the uniform direct layout. The packed bounded artifact has exact
    # entry-level accounting; this is a reproducible full-table projection.
    metadata = aligned_mixed_metadata_bytes()
    payload = VALID_ROW_END * (9.0 + 24.0 * selected_fraction)
    total = 4096 + metadata + BITMAP_INDEX_BYTES + int(np.ceil(payload))
    return {
        "total_bytes": int(total),
        "selected_fraction": selected_fraction,
        "mean_payload_bytes_per_row_before_bitmap_rank": 9.0 + 24.0 * selected_fraction,
        "bitmap_rank_index_bytes": BITMAP_INDEX_BYTES,
        "metadata_bytes_aligned": metadata,
    }


def max_fraction_for_budget() -> float:
    metadata = aligned_mixed_metadata_bytes()
    avail = TARGET_UNIFORM17_BYTES - 4096 - metadata - BITMAP_INDEX_BYTES
    return max(0.0, min(1.0, (avail / VALID_ROW_END - 9.0) / 24.0))


def exact_budgeted_high_fraction(frac: float) -> float:
    return int(np.floor(VALID_ROW_END * frac)) / VALID_ROW_END


def choose_mask(scores: np.ndarray, fraction: float) -> np.ndarray:
    count = int(np.floor(len(scores) * fraction))
    order = np.argsort(-scores, kind="stable")
    mask = np.zeros(len(scores), dtype=bool)
    mask[order[:count]] = True
    return mask


def selectors(rows: dict, x9: np.ndarray, h33: np.ndarray, grams: dict | None = None) -> dict[str, np.ndarray]:
    err_x9 = rel_l2_rows(rows["values"], x9)
    err_h33 = rel_l2_rows(rows["values"], h33)
    gain = np.maximum(err_x9 - err_h33, 0.0)
    freq = rows["cal_counts"].astype(np.float64)
    if grams is not None:
        x = rows["values"].astype(np.float64)
        ex = (x9 - rows["values"]).astype(np.float64)
        eh = (h33 - rows["values"]).astype(np.float64)
        mx = np.zeros(len(x), dtype=np.float64)
        mh = np.zeros(len(x), dtype=np.float64)
        mn = np.zeros(len(x), dtype=np.float64)
        for h in range(16):
            sel = np.where(rows["heads"] == h)[0]
            g = grams["value"][h].astype(np.float64)
            mx[sel] = np.sum((ex[sel] @ g) * ex[sel], axis=1)
            mh[sel] = np.sum((eh[sel] @ g) * eh[sel], axis=1)
            mn[sel] = np.sum((x[sel] @ g) * x[sel], axis=1) + 1e-30
        metric_x9 = np.sqrt(np.maximum(mx / mn, 0.0))
        metric_h33 = np.sqrt(np.maximum(mh / mn, 0.0))
        metric_gain = np.maximum(metric_x9 - metric_h33, 0.0)
    else:
        metric_gain = gain
    # Load Phase11 calibration-only causal weights from the committed research artifact.
    from pathlib import Path
    causal_path = Path(__file__).resolve().parents[3] / "research" / "phase11" / "working_model_rc1" / "HEAD_CAUSAL_SUMMARY.json"
    cs = json.loads(causal_path.read_text())
    hw = np.ones(16, dtype=np.float64)
    for r in cs["calibration_head_importance_ranking"]:
        hw[int(r["head"])] = float(r["output_rel_mean"])
    hw = hw / hw.mean()
    head_weight = hw[rows["heads"].astype(int)]
    rng = np.random.default_rng(20261210)
    return {
        "random_control": rng.random(len(gain)),
        "calibration_frequency": np.log1p(freq),
        "own_error_gain": gain,
        "frequency_times_gain": np.log1p(freq + 1.0) * (gain + 1e-9),
        "causal_head_frequency_gain": head_weight * np.log1p(freq + 1.0) * (gain + 1e-9),
        "causal_head_gain": head_weight * (gain + 1e-9),
        "metric_gain": metric_gain,
        "causal_head_metric_gain": head_weight * (metric_gain + 1e-9),
        "causal_head_frequency_metric_gain": head_weight * np.log1p(freq + 1.0) * (metric_gain + 1e-9),
    }


def main() -> None:
    rows, seqs, weights, _grams = load_all()
    positions = np.arange(len(rows["ids"]), dtype=np.int64)
    x9p = encode_rows("pvq9_x9", rows["values"], rows["heads"], positions)
    h33p = encode_rows("pvq33_h33", rows["values"], rows["heads"], positions)
    x9 = decode_rows("pvq9_x9", x9p, rows["heads"])
    h33 = decode_rows("pvq33_h33", h33p, rows["heads"])
    frac = max_fraction_for_budget()
    full_fraction = exact_budgeted_high_fraction(frac)
    out = []
    masks = {}
    for name, scores in selectors(rows, x9, h33, _grams).items():
        mask = choose_mask(np.asarray(scores, dtype=np.float64), frac)
        masks[name] = mask
        mixed = np.where(mask[:, None], h33, x9)
        fm = evaluate_functional(mixed, rows, seqs, weights)
        budget = adaptive_budget(full_fraction)
        out.append({
            "selector": name,
            "protected_fraction_bounded": float(mask.mean()),
            "target_protected_fraction": frac,
            "full_table_exact_quota_fraction": full_fraction,
            "total_bytes_conservative_projection": budget["total_bytes"],
            "fits_uniform_pvq17_budget": budget["total_bytes"] <= TARGET_UNIFORM17_BYTES,
            **fm,
            "evidence": "MEASURED bounded exact PLE functional metrics; selector uses calibration frequency, calibration causal head weights and/or each row's own encoding error; validation usage statistics not used",
        })
        print(json.dumps({"event": "phase12_adaptive", "selector": name, "out": fm["validation_output_mean"], "unseen": fm["validation_majority_unseen_output_mean"], "fraction": float(mask.mean())}))
    # Reference points evaluated in exactly the same bounded path.
    for label, dec in [("uniform_pvq17_reference", decode_rows("pvq17_m17", encode_rows("pvq17_m17", rows["values"], rows["heads"], positions), rows["heads"])), ("all_x9_lower_control", x9), ("all_h33_upper_diagnostic", h33)]:
        fm = evaluate_functional(dec, rows, seqs, weights)
        out.append({"selector": label, "protected_fraction_bounded": 1.0 if label == "all_h33_upper_diagnostic" else 0.0, "total_bytes_conservative_projection": TARGET_UNIFORM17_BYTES if label == "uniform_pvq17_reference" else adaptive_budget(1.0 if label == "all_h33_upper_diagnostic" else 0.0)["total_bytes"], "fits_uniform_pvq17_budget": label == "uniform_pvq17_reference", **fm, "evidence": "MEASURED bounded exact PLE functional metrics reference/control"})
    write_csv(OUT / "ADAPTIVE_ROW_PARETO.csv", out)
    sel_name = "causal_head_frequency_gain"
    np.savez_compressed(OUT / "ADAPTIVE_ROW_SELECTION.npz", row_id=rows["ids"].astype(np.uint32), head=rows["heads"].astype(np.uint8), protected=masks[sel_name].astype(np.uint8), selector=np.array([sel_name]))
    json_dump(OUT / "ADAPTIVE_ROW_AUDIT.json", {"target_fraction": frac, "selected": sel_name, "budget": adaptive_budget(frac), "validation_usage": "not used for scores, threshold, or quota"})
    print(json.dumps({"event": "phase12_adaptive_done", "rows": len(out), "target_fraction": frac}))


if __name__ == "__main__":
    main()
