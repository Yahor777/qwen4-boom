#!/usr/bin/env python3
"""Merge corrective z1/z2/z4 CSVs produced by incremental bounded runs."""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "results" / "phase4" / "ple_shared"


def main() -> None:
    rows = []
    for path in [RES / "CORRECTIVE_RESULTS_M8_K256_Z4.csv", RES / "CORRECTIVE_RESULTS_M8_K256.csv"]:
        if path.exists():
            rows.extend(list(csv.DictReader(path.open())))
    out = {}
    for row in rows:
        out.setdefault(row["method"], row)
    keys = sorted({k for row in out.values() for k in row})
    dest = RES / "CORRECTIVE_RESULTS.csv"
    with dest.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows([out[k] for k in sorted(out)])
    print(json.dumps({"written": str(dest), "rows": len(out)}, sort_keys=True))


if __name__ == "__main__":
    main()
