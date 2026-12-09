#!/usr/bin/env python3
"""Independent consistency/leakage audit for Phase 4 hybrid PLE outputs."""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments" / "phase4" / "ple_hybrid"))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))

import hybrid_ple_screen as screen  # noqa: E402


def main() -> None:
    outdir = ROOT / "results" / "phase4" / "ple_hybrid"
    manifest = json.loads((outdir / "RUN_MANIFEST.json").read_text())
    aggregate = list(csv.DictReader((outdir / "HYBRID_AGGREGATE.csv").open()))
    checks = []

    def add(name: str, passed: bool, detail: object) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    tokenizer = screen.ensure_tokenizer()
    traces, recomputed_manifest = screen.trace_domains(tokenizer)
    add(
        "dataset_hashes_and_split_recompute",
        recomputed_manifest["domains"] == manifest["domains"],
        {"recomputed_domains": len(recomputed_manifest["domains"]), "manifest_domains": len(manifest["domains"])},
    )

    heldout_union = set()
    for d in traces.values():
        heldout_union.update(int(x) for x in d["heldout"]["row_ids"].tolist())
    reference_blocks = int(manifest["reference_blocks"])
    rows_per_block = int(manifest["reference_rows_per_block"])
    raw_ref_ids, _ = screen.fetch_reference_blocks(reference_blocks, rows_per_block, workers=1)
    raw_overlap = sum(int(r) in heldout_union for r in raw_ref_ids.tolist())
    selection = list(csv.DictReader((outdir / "REFERENCE_SELECTION.csv").open()))
    target_ref_rows = [int(r["row_id"]) for r in selection if r["dictionary"] == "block_score65536"]
    selected_overlap = sum(r in heldout_union for r in target_ref_rows)
    expected_random_overlap = len(raw_ref_ids) * len(heldout_union) / screen.TOTAL_ROWS
    random_overlap_upper = max(100.0, 3.0 * expected_random_overlap)
    add(
        "random_block_references_are_nonempty_split_independent_sample",
        len(target_ref_rows) == 65536 and raw_overlap <= random_overlap_upper,
        {
            "reference_blocks": reference_blocks,
            "rows_per_block": rows_per_block,
            "candidate_rows": len(raw_ref_ids),
            "target_block_reference_rows": len(target_ref_rows),
            "raw_random_overlap_rows": raw_overlap,
            "selected_target_overlap_rows": selected_overlap,
            "expected_random_overlap_mean": expected_random_overlap,
            "random_overlap_upper_bound": random_overlap_upper,
        },
    )
    add(
        "reference_generation_parameters_and_overlap_match_manifest",
        len(raw_ref_ids) == int(manifest["reference_rows_candidate_pool"]) and raw_overlap == int(manifest["reference_rows_heldout_overlap_random"]),
        {
            "rows_expected": int(manifest["reference_rows_candidate_pool"]),
            "rows_got": len(raw_ref_ids),
            "overlap_expected": int(manifest["reference_rows_heldout_overlap_random"]),
            "overlap_got": raw_overlap,
        },
    )

    total_rows = 160_003_584
    bitmap = (total_rows + 7) // 8
    rank = ((total_rows + 4095) // 4096) * 4
    header = 64
    exact_fraction = 0.01
    refs = 65536
    k = 3
    exact_rows = int(math.floor(exact_fraction * total_rows + 0.5))
    exact_bytes = exact_rows * 256
    ref_bytes = refs * 256
    sparse_bytes = (total_rows - exact_rows) * (k * 2 + k * 2)
    expected_total = header + bitmap + rank + exact_bytes + ref_bytes + sparse_bytes
    expected_bpr = expected_total / total_rows
    target = [r for r in aggregate if r["method"] == "hybrid_locally_linear_k3_block_score65536_f0.01"]
    add("target_candidate_exists", len(target) == 1, {"matches": len(target)})
    if target:
        got_bpr = float(target[0]["bytes_per_row"])
        add("target_physical_bytes_independent_recompute", abs(got_bpr - expected_bpr) < 1e-9, {"expected": expected_bpr, "got": got_bpr, "total_bytes": expected_total})
        add("target_below_scalar1_18_bytes", got_bpr < 18.0, {"bytes_per_row": got_bpr})

    evidence = {"MEASURED", "PROJECTED", "ANALYTICAL", "SURROGATE"}
    bad_evidence = [r["method"] for r in aggregate if r.get("row_evidence_type") not in evidence or r.get("size_evidence_type") not in evidence]
    add("evidence_labels_valid", not bad_evidence, {"bad_methods": bad_evidence[:10]})
    forbidden = [r["method"] for r in aggregate if any(x in r for x in ("ppl", "mean_kld")) and r.get("row_evidence_type") == "MEASURED"]
    add("no_endtoend_metrics_mislabeled_as_row_screen", not forbidden, {"methods": forbidden[:10]})

    raw_count = sum(1 for _ in (outdir / "HYBRID_ROW_MEASUREMENTS.csv").open()) - 1
    add("raw_measurements_nonempty", raw_count > 0, {"raw_rows": raw_count})
    add("aggregate_nonempty", len(aggregate) > 0, {"aggregate_rows": len(aggregate)})

    passed = all(c["passed"] for c in checks)
    result = {"passed": passed, "checks": checks}
    (outdir / "AUDIT.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
