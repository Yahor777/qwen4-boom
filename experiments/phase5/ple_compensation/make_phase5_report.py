#!/usr/bin/env python3
"""Generate Phase 5 aggregate Pareto tables from raw domain/position results."""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results" / "phase5" / "ple_compensation"

ENDTOEND_BASELINE = {
    1: {"mean_domain_kld": 0.095, "max_domain_kld": 0.186},
    2: {"mean_domain_kld": 0.042, "max_domain_kld": 0.078},
}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f(x: str) -> float:
    return float(x) if x not in ("", "None", "nan") else float("nan")


def main() -> None:
    rows = read_rows(RESULTS / "DOMAIN_RESULTS.csv")
    out_rows = []
    groups = defaultdict(list)
    for r in rows:
        if r["split"] == "validation" and r["stratum"] == "all" and r["metric"] == "ple_output":
            groups[(int(r["bits"]), r["method"])].append(r)
    for (bits, method), vals in sorted(groups.items()):
        means = [f(x["mean"]) for x in vals]
        p90s = [f(x["p90"]) for x in vals]
        maxs = [f(x["max"]) for x in vals]
        first = vals[0]
        out_rows.append({
            "bits": bits,
            "method": method,
            "base_ple_bytes": first["base_ple_bytes"],
            "compensation_bytes": first["compensation_bytes"],
            "total_bytes": first["total_bytes"],
            "total_decimal_gb": first["total_decimal_gb"],
            "bytes_per_row_effective": first["bytes_per_row_effective"],
            "trainable_or_replacement_parameters": first["trainable_or_replacement_parameters"],
            "foldable_min_compensation_bytes": first.get("foldable_min_compensation_bytes", ""),
            "total_bytes_if_fully_folded": first.get("total_bytes_if_fully_folded", ""),
            "invariant_projection_replacement_bytes": first.get("invariant_projection_replacement_bytes", ""),
            "fits_2p9gb_evaluated_accounting": first.get("fits_2p9gb_evaluated_accounting", ""),
            "fits_2p9gb_fully_folded_accounting": first.get("fits_2p9gb_fully_folded_accounting", ""),
            "validation_mean_domain_ple_output_rel_l2": sum(means) / len(means),
            "validation_max_domain_mean_ple_output_rel_l2": max(means),
            "validation_max_domain_p90_ple_output_rel_l2": max(p90s),
            "validation_max_observed_position_ple_output_rel_l2": max(maxs),
            "pr15_scalar_controlled_surrogate_mean_domain_kld": ENDTOEND_BASELINE[bits]["mean_domain_kld"] if method == "none" else "",
            "pr15_scalar_controlled_surrogate_max_domain_kld": ENDTOEND_BASELINE[bits]["max_domain_kld"] if method == "none" else "",
            "evidence": "MEASURED(local functional screen); end-to-end KLD SURROGATE/BLOCKED",
        })
    path = RESULTS / "COMPENSATION_PARETO.csv"
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)
    print(json.dumps({"wrote": str(path), "rows": len(out_rows)}))


if __name__ == "__main__":
    main()
