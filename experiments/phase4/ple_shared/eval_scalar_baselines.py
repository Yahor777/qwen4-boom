#!/usr/bin/env python3
"""Re-evaluate exact Phase 2/3 scalar baselines on the Phase 4 validation rows."""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments" / "phase4" / "ple_shared"))
from ple_common import TOTAL_ROWS, WIDTH, error_summary, json_dump, load_rows, load_trace_arrays, relative_errors, scalar_affine_row_quantize, scalar_rms_quantize, union_rows_and_counts

RES = ROOT / "results" / "phase4" / "ple_shared"


def main() -> None:
    t0 = time.time()
    arrays = load_trace_arrays()
    ids, weights = union_rows_and_counts(arrays, "validation")
    x = load_rows(ids)
    rows = []
    norms = np.linalg.norm(x.astype(np.float32), axis=1)
    nonzero = norms > 0.0

    def exact_physical(row_bytes: int, shared_bytes: int) -> int:
        unaligned = 64 + shared_bytes + TOTAL_ROWS * row_bytes
        return (unaligned + 63) // 64 * 64

    def scalar_row(method: str, definition: str, rec, logical: float, shared_bytes: int):
        errors = relative_errors(x, rec)
        return {
            "method": method,
            "definition": definition,
            "bytes_per_row_before_table_alignment": logical,
            "header_bytes": 64,
            "shared_center_bytes": shared_bytes,
            "physical_ple_bytes": exact_physical(int(logical), shared_bytes),
            "zero_reference_rows": int((~nonzero).sum()),
            **{f"validation_{k}": v for k, v in error_summary(errors, weights).items()},
            **{f"validation_nonzero_{k}": v for k, v in error_summary(errors[nonzero], weights[nonzero]).items()},
        }

    for bits in (1, 2):
        rec = scalar_rms_quantize(x, bits)
        logical = (WIDTH * bits + 7) // 8 + 2
        rows.append(scalar_row(f"scalar{bits}_rms_reference", "Phase 2 Lloyd centers plus per-row BF16 RMS scale", rec, logical, (1 << bits) * 2))
    rec = scalar_affine_row_quantize(x, 4)
    logical = WIDTH * 4 // 8 + 4
    rows.append(scalar_row("scalar_affine_row4_reference", "Phase 3 per-row BF16 min+scale affine uniform 4-bit", rec, logical, 0))
    out = RES / "SCALAR_BASELINE_RESULTS.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    json_dump(RES / "scalar_baselines_meta.json", {"evidence": "MEASURED reconstruction on Phase 4 validation rows / PROJECTED full-table bytes", "rows": len(ids), "wall_time_s": time.time() - t0})
    print(json.dumps({"out": str(out), "rows": len(rows), "validation_rows": len(ids)}, sort_keys=True))


if __name__ == "__main__":
    main()
