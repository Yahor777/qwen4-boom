#!/usr/bin/env python3
"""Constrained 1/2/3/4-bit extension diagnostic using the existing combined selector."""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "experiments" / "phase7" / "ple_variable_rate"))
sys.path.insert(0, str(ROOT / "experiments"))

from mixed_rate_layout import HEADER_BYTES, index_overhead_bytes  # noqa: E402
from runtime_reference import HEADS, TOTAL_ROWS  # noqa: E402
from evaluate_external_formats import EXTRA_CENTERS, scalar_rows, teacher_unique  # noqa: E402

OUT = ROOT / "results" / "phase8" / "ple_deployment"
P7 = ROOT / "results" / "phase7" / "ple_variable_rate"
TARGETS = [0.07, 0.10, 0.20, 0.42]


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = sorted({k for r in rows for k in r})
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader(); w.writerows(rows)


def relerr(x, q):
    return np.linalg.norm((q - x).astype(np.float64), axis=1) / (np.linalg.norm(x.astype(np.float64), axis=1) + 1e-30)


def main() -> None:
    t0 = time.time()
    stats = np.load(P7 / "ROW_STATS.npz")
    stat_ids = stats["row_id"].astype(np.int64)
    pos = {int(r): i for i, r in enumerate(stat_ids.tolist())}
    random = stats["in_random_sample"] == 1
    counts_random = stats["calibration_count"][random].astype(np.float64)
    sens_random = stats["sensitivity_proxy"][random].astype(np.float64)
    score_random = (1.0 + np.log1p(counts_random)) * sens_random

    teach_ids, teach_x = teacher_unique()
    idx = np.array([pos[int(r)] for r in teach_ids], dtype=np.int64)
    counts = stats["calibration_count"][idx].astype(np.float64)
    sens = stats["sensitivity_proxy"][idx].astype(np.float64)
    score = (1.0 + np.log1p(counts)) * sens
    cal = counts > 0
    val = stats["in_validation_sample"][idx] == 1

    rows = []
    base = HEADER_BYTES + index_overhead_bytes(TOTAL_ROWS) + TOTAL_ROWS * 18
    for target_extra in TARGETS:
        for upgrade_bits in (2, 3, 4):
            row_fraction = target_extra / (upgrade_bits - 1)
            if row_fraction > 1:
                continue
            th = float(np.quantile(score_random, 1.0 - row_fraction, method="higher"))
            upgrade = score >= th
            q1 = scalar_rows(teach_x, 1)
            qhi = scalar_rows(teach_x, upgrade_bits)
            q = np.where(upgrade[:, None], qhi, q1)
            er = relerr(teach_x, q)
            nominal_upgrade_rows = int(round(TOTAL_ROWS * row_fraction))
            nominal_bytes = int(base + nominal_upgrade_rows * 16 * (upgrade_bits - 1))
            for stratum, mask in {
                "teacher_unique_all": np.ones(len(er), dtype=bool),
                "calibration_observed": cal,
                "validation_unseen": val & ~cal,
            }.items():
                vals = er[mask]
                if not len(vals):
                    continue
                rows.append({
                    "target_extra_bits_per_row": target_extra,
                    "upgrade_bits": upgrade_bits,
                    "selected_row_fraction_target": row_fraction,
                    "threshold": th,
                    "stratum": stratum,
                    "rows": int(len(vals)),
                    "measured_upgraded_fraction_in_stratum": float(np.mean(upgrade[mask])),
                    "mean_relative_l2": float(np.mean(vals)),
                    "p90_relative_l2": float(np.percentile(vals, 90)),
                    "max_relative_l2": float(np.max(vals)),
                    "nominal_upgrade_rows": nominal_upgrade_rows,
                    "nominal_payload_plus_existing_binary_index_bytes": nominal_bytes,
                    "note": "constrained binary base-vs-upgrade extension of existing combined selector; encoding values only, no validation allocation",
                })
    write_csv(OUT / "MULTIRATE_CONSTRAINED.csv", rows)
    print(json.dumps({"event": "phase8_multirate_constrained", "rows": len(rows), "wall_time_s": time.time() - t0}))


if __name__ == "__main__":
    main()
