#!/usr/bin/env python3
"""Structural validation for Phase 7 artifacts."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results" / "phase7" / "ple_variable_rate"
REQUIRED = ["PLE_RATE_DISTORTION.csv", "ROW_STATS.npz", "ALLOCATION_TRACE.csv", "POSITION_RESULTS.csv", "GRAM_BLOCKS.npz", "PHYSICAL_LAYOUT.json", "VARIABLE_RATE_AUDIT.json", "BINARY_ASSIGNMENT_DIAGNOSTIC.json", "DOMAIN_RESULTS.csv", "ALLOCATION_ACTUAL_VALIDATION.csv"]


def add(out: dict, name: str, ok: bool, detail: str = "") -> None:
    out["checks"].append({"name": name, "passed": bool(ok), "detail": detail})
    if not ok:
        out["failed"] += 1
    else:
        out["passed"] += 1


def main() -> None:
    out = {"passed": 0, "failed": 0, "checks": []}
    add(out, "required_files", all((RESULTS / x).exists() for x in REQUIRED), ",".join(x for x in REQUIRED if not (RESULTS / x).exists()))
    if out["failed"]:
        print(json.dumps(out))
        raise SystemExit(1)
    rate = list(csv.DictReader((RESULTS / "PLE_RATE_DISTORTION.csv").open()))
    pos = list(csv.DictReader((RESULTS / "POSITION_RESULTS.csv").open()))
    trace = list(csv.DictReader((RESULTS / "ALLOCATION_TRACE.csv").open()))
    domain = list(csv.DictReader((RESULTS / "DOMAIN_RESULTS.csv").open()))
    stats = np.load(RESULTS / "ROW_STATS.npz")
    audit = json.loads((RESULTS / "VARIABLE_RATE_AUDIT.json").read_text())
    physical = json.loads((RESULTS / "PHYSICAL_LAYOUT.json").read_text())
    binary = json.loads((RESULTS / "BINARY_ASSIGNMENT_DIAGNOSTIC.json").read_text())

    methods = {r["method"] for r in rate}
    add(out, "rate_method_count", len(methods) == 76 and len(rate) == 76, f"{len(methods)} methods {len(rate)} rows")
    add(out, "position_grid", len(pos) == 76 * 1792, str(len(pos)))
    add(out, "rate_p90_columns", all("validation_output_p90_position" in r and "validation_input_p90_position" in r for r in rate), "input/output position p90")
    add(out, "domain_grid", len(domain) == 76 * 7 * 7, str(len(domain)))
    add(out, "allocation_trace_grid", len(trace) == 6 * 8, str(len(trace)))
    mid = [r for r in trace if r["target_fraction"] not in ("0.0", "1.0")]
    add(out, "allocation_reference_counts", all(int(r["reference_rows"]) == 16384 and int(r["allocated_counts"]) > 0 for r in mid), f"{len(mid)} non-endpoint rows")
    fields = set(stats.files)
    need = {"row_id", "head", "calibration_count", "scalar1_error", "scalar2_error", "sensitivity_proxy", "added_bytes"}
    add(out, "row_stats_fields", need <= fields, str(sorted(need - fields)))
    add(out, "row_stats_errors", float(stats["scalar2_error"].mean()) < float(stats["scalar1_error"].mean()) and np.all(stats["added_bytes"] == 16), f"{float(stats['scalar1_error'].mean()):.6f}->{float(stats['scalar2_error'].mean()):.6f}")
    add(out, "index_overhead_exact", physical["bitmap_plus_rank_index_overhead_bytes"] == 21250480, str(physical["bitmap_plus_rank_index_overhead_bytes"]))
    scen = {x["scenario"]: x for x in physical["scenarios"]}
    add(out, "scenario_fractions", abs(scen["qmoe_0.907429_text"]["max_scalar2_fraction"] - 0.4263) < 0.001 and abs(scen["qmoe_0.907429_multimodal"]["max_scalar2_fraction"] - 0.0737) < 0.001 and abs(scen["phase6_vq_1.111_text"]["max_scalar2_fraction"] - 0.1059) < 0.001, json.dumps({k: v["max_scalar2_fraction"] for k, v in scen.items() if v.get("budget_bytes")}))
    add(out, "validation_not_used_for_selection", audit.get("validation_used_for_selector_or_threshold") is False, str(audit.get("validation_used_for_selector_or_threshold")))
    adapter_sha = hashlib.sha256((ROOT / "results/phase6/ple_sensitive_coding/PHASE5_FROZEN_ADAPTERS_BF16.npz").read_bytes()).hexdigest()
    add(out, "frozen_adapter_hash", audit["adapter"]["sha256"] == adapter_sha == "b09c38a5fd7d44cdd70e71d9175e22ee972ee932c7d51c39d8388888984211a0", adapter_sha[:16])
    add(out, "compensation_pairs", all(any(r["method"] == m + "__rank16frozen" for r in rate) for m in [r["method"] for r in rate if not r["method"].endswith("__rank16frozen")]), "every base has compensated pair")
    add(out, "gram_blocks", stats is not None and np.load(RESULTS / "GRAM_BLOCKS.npz")["gram_combined"].shape == (2048, 2048), "2048x2048")
    add(out, "binary_diagnostic", "pooled" in binary and "sweep5_unweighted_l2_rel_improvement" in binary["pooled"], str(binary.get("pooled", {}).get("sweep5_unweighted_l2_rel_improvement")))
    out_path = RESULTS / "PHASE7_AUDIT.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps(out))
    if out["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
