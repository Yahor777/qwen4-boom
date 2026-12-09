#!/usr/bin/env python3
"""Aggregate Phase 4 bounded expert-QAT screen outputs without changing evidence."""
from __future__ import annotations

import csv
import glob
import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results" / "phase4" / "expert_qat"
BF16_BYTES_TWO_MATRICES = 1024 * 2048 * 2 + 2048 * 512 * 2


def f(x: str) -> float:
    return float(x)


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def med(xs):
    return statistics.median(xs) if xs else None


def group_rows(rows, keys):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        groups.setdefault(key, []).append(row)
    return groups


def summarize() -> dict:
    ptq = list(csv.DictReader((OUT / "LOCAL_PTQ_SCREEN.csv").open()))
    qat = list(csv.DictReader((OUT / "LOCAL_QAT_SCREEN.csv").open()))
    manifest = json.loads((OUT / "local_qat_manifest.json").read_text())
    allocation = json.loads((OUT / "storage_allocation_analysis.json").read_text())
    decode = json.loads((OUT / "decode_benchmarks.json").read_text())

    ptq_summary = []
    for (kind, bits, group), rows in sorted(group_rows(ptq, ["kind", "bits", "group"]).items()):
        sq = [f(r["validation_relative_squared_error"]) for r in rows]
        rms = [f(r["validation_relative_rms_error"]) for r in rows]
        bytes_two = int(rows[0]["physical_bytes_two_matrices"])
        ptq_summary.append({
            "kind": kind,
            "bits": int(bits),
            "group": int(group),
            "experts": len(rows),
            "physical_bytes_two_matrices": bytes_two,
            "compression_vs_bf16_two_matrices": BF16_BYTES_TWO_MATRICES / bytes_two,
            "validation_relative_squared_error_mean": mean(sq),
            "validation_relative_squared_error_median": med(sq),
            "validation_relative_squared_error_max": max(sq),
            "validation_relative_rms_error_mean": mean(rms),
            "roundtrip_exact_all": all(r["roundtrip_exact"] == "True" for r in rows),
            "evidence_type": "SURROGATE",
        })

    qat_summary = []
    for (kind, bits, group), rows in sorted(group_rows(qat, ["kind", "bits", "group"]).items()):
        before = [f(r["ptq_validation.relative_squared_error"]) for r in rows]
        after = [f(r["qat_validation.relative_squared_error"]) for r in rows]
        cal_after = [f(r["qat_calibration.relative_squared_error"]) for r in rows]
        red = [f(r["validation_error_reduction_pct"]) for r in rows]
        qat_summary.append({
            "kind": kind,
            "bits": int(bits),
            "group": int(group),
            "experts": len(rows),
            "physical_bytes_two_matrices": int(rows[0]["physical_bytes_two_matrices"]),
            "ptq_validation_sq_err_mean": mean(before),
            "qat_validation_sq_err_mean": mean(after),
            "qat_validation_sq_err_median": med(after),
            "qat_validation_sq_err_max": max(after),
            "qat_calibration_sq_err_mean": mean(cal_after),
            "validation_error_reduction_pct_mean": mean(red),
            "validation_error_reduction_pct_min": min(red),
            "validation_error_reduction_pct_max": max(red),
            "experts_with_at_least_20pct_validation_reduction": sum(x >= 20.0 for x in red),
            "experts_improved": sum(a < b for a, b in zip(after, before)),
            "generalization_gap_validation_minus_calibration_mean": mean(after) - mean(cal_after),
            "roundtrip_exact_all": all(r["roundtrip_exact"] == "True" for r in rows),
            "train_wall_time_s_mean": mean([f(r["train_wall_time_s"]) for r in rows]),
            "evidence_type": "SURROGATE",
        })

    selected = manifest.get("selected_experts", [])
    split_files = []
    missing_split_files = []
    for item in selected:
        path = OUT / f"split_audit_l{item['layer']}_e{item['expert']}.json"
        if path.exists():
            split_files.append(path)
        else:
            missing_split_files.append(str(path))
    all_split_files = set(glob.glob(str(OUT / "split_audit_l*_e*.json")))
    stale_split_files = sorted(all_split_files - {str(p) for p in split_files})
    split_audits = [json.loads(p.read_text()) for p in split_files]
    q2_rows = [r for r in qat_summary if r["bits"] == 2]
    q2_promising = [r for r in q2_rows if r["validation_error_reduction_pct_mean"] >= 20.0]

    return {
        "manifest": manifest,
        "ptq_summary": ptq_summary,
        "qat_summary": qat_summary,
        "leakage_audit": {
            "split_files": len(split_files),
            "missing_split_files": missing_split_files,
            "stale_split_files_ignored": stale_split_files,
            "exact_row_overlap_max": max((x["exact_row_overlap"] for x in split_audits), default=None),
            "training_validation_row_overlap_max": max((x.get("training_validation_row_overlap", 0) for x in split_audits), default=None),
            "calibration_validation_row_overlap_max": max((x.get("calibration_validation_row_overlap", 0) for x in split_audits), default=None),
            "validation_used_for_training_any": any(x["validation_used_for_training"] for x in split_audits),
            "limitation": "splits are iid synthetic samples from the same diagonal aggregate-moment model, not independent real activation traces",
            "evidence_type": "MEASURED",
        },
        "bounded_gate": {
            "criterion": "at least 20% validation squared-output-error reduction at identical physical bytes",
            "q2_configs_meeting_mean_criterion": q2_promising,
            "overall_meeting_criterion": [r for r in qat_summary if r["validation_error_reduction_pct_mean"] >= 20.0],
            "interpretation": "this is only a local SURROGATE gate; it cannot establish end-to-end quality",
        },
        "storage_floor": allocation["complete_model_accounting"],
        "minimum_implemented_uniform_e256_gb_decimal": allocation["minimum_implemented_uniform_e256_gb_decimal"],
        "strict_budget_required_average_bits_per_param": allocation["strict_budget_required_average_bits_per_param"],
        "allocation_scenarios": allocation.get("allocation_scenarios", {}),
        "decode_benchmarks": decode,
        "teacher_end_to_end": {
            "available": False,
            "consequence": "no GO verdict is possible under the pre-registered Phase 4 gates",
        },
    }


def main() -> None:
    payload = summarize()
    out = OUT / "SUMMARY.json"
    out.write_text(json.dumps(payload, indent=2) + "\n")
    with (OUT / "GGUF_SIZE_ACCOUNTING.csv").open("w", newline="") as fh:
        fields = ["kind", "bits", "group", "physical_bytes_two_matrices", "effective_bits_per_param", "e256_total_bytes", "e256_total_gb_decimal", "native_gguf_plug_compatible", "nearest_native_family"]
        wr = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        wr.writeheader()
        allocation = json.loads((OUT / "storage_allocation_analysis.json").read_text())
        for row in allocation["uniform"]:
            wr.writerow({
                "kind": row["kind"],
                "bits": row["bits"],
                "group": row["group"],
                "physical_bytes_two_matrices": row["bytes_per_expert"],
                "effective_bits_per_param": row["effective_bits_per_param"],
                "e256_total_bytes": row["e256_total_bytes"],
                "e256_total_gb_decimal": row["e256_total_gb_decimal"],
                "native_gguf_plug_compatible": False,
                "nearest_native_family": "Q4_1/Q5_1 affine group32 or Q2_K/Q3_K/Q4_K superblocks; custom QATPACK requires a new type/conversion",
            })
    print(json.dumps({"out": str(out), "qat_configs": len(payload["qat_summary"])}, indent=2))


if __name__ == "__main__":
    main()
