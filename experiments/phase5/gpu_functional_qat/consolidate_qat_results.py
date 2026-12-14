#!/usr/bin/env python3
"""Consolidate arm-specific endpoint/STE QAT CSVs without overwriting experiment outputs."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/phase5/gpu_functional_qat"
PARAMS_PER_EXPERT = 3 * 512 * 2048


def add_endpoint(rows, path, arm):
    for r in csv.DictReader(open(path)):
        rows.append({
            "arm": arm,
            "layer": r["layer"],
            "expert": r["expert"],
            "steps": r["steps"],
            "batch_tokens": r["batch_tokens"],
            "bytes_rule": "fixed_codes_exactly_identical",
            "physical_bits": r["physical_bits"],
            "bits_per_param": r["bits_per_param"],
            "untrained_expert_output_error_mean": r["untrained_expert_output_error_mean"],
            "trained_expert_output_error_mean": r["trained_expert_output_error_mean"],
            "untrained_subset_joint_error_mean": r["untrained_subset_joint_error_mean"],
            "trained_subset_joint_error_mean": r["trained_subset_joint_error_mean"],
            "untrained_subset_joint_error_p90": r["untrained_subset_joint_error_p90"],
            "trained_subset_joint_error_p90": r["trained_subset_joint_error_p90"],
            "payload_within_baseline": "true",
            "extra": "endpoint magnitudes only",
        })


def add_ste(rows, path, arm):
    for r in csv.DictReader(open(path)):
        rows.append({
            "arm": arm,
            "layer": r["layer"],
            "expert": r["expert"],
            "steps": r["steps"],
            "batch_tokens": r["batch_tokens"],
            "bytes_rule": "trained_payload_pruned_below_baseline_then_padded_conservatively",
            "physical_bits": r["trained_effective_physical_bits_padded_to_baseline"],
            "bits_per_param": str(float(r["trained_effective_physical_bits_padded_to_baseline"]) / PARAMS_PER_EXPERT),
            "untrained_expert_output_error_mean": r["untrained_expert_output_error_mean"],
            "trained_expert_output_error_mean": r["trained_expert_output_error_mean"],
            "untrained_subset_joint_error_mean": r["untrained_subset_joint_error_mean"],
            "trained_subset_joint_error_mean": r["trained_subset_joint_error_mean"],
            "untrained_subset_joint_error_p90": r["untrained_subset_joint_error_p90"],
            "trained_subset_joint_error_p90": r["trained_subset_joint_error_p90"],
            "payload_within_baseline": r["payload_within_baseline"],
            "extra": f"lambda_sparse={r['lambda_sparse']}; pruned_gu={r['pruned_gu_weights']}; pruned_down={r['pruned_down_weights']}",
        })


def main():
    rows = []
    inputs = [
        ("endpoint", OUT / "ENDPOINT_QAT_RESULTS_S200_B128.csv", "endpoint_qat_s200_b128"),
        ("endpoint", OUT / "ENDPOINT_QAT_RESULTS.csv", "endpoint_qat_s1000_b512"),
        ("ste", OUT / "STE_QAT_RESULTS_L10.csv", "assignment_ste_lambda10"),
        ("ste", OUT / "STE_QAT_RESULTS.csv", "assignment_ste_lambda100"),
    ]
    missing = [str(path) for _kind, path, _arm in inputs if not path.exists()]
    if missing:
        raise FileNotFoundError("missing arm-specific QAT outputs: " + ", ".join(missing))
    for kind, path, arm in inputs:
        if kind == "endpoint":
            add_endpoint(rows, path, arm)
        else:
            add_ste(rows, path, arm)
    with open(OUT / "FUNCTIONAL_QAT_RESULTS.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {OUT / 'FUNCTIONAL_QAT_RESULTS.csv'}")


if __name__ == "__main__":
    main()
