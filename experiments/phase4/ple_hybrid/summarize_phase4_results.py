#!/usr/bin/env python3
"""Create compact machine-readable key results for the Phase 4 decision report."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments" / "phase4" / "ple_hybrid"))
import hybrid_ple_screen as screen  # noqa: E402

OUT = ROOT / "results" / "phase4" / "ple_hybrid"


def rows_by_method():
    return {r["method"]: r for r in csv.DictReader((OUT / "HYBRID_AGGREGATE.csv").open())}


def fnum(r, key):
    return float(r[key])


def exact_hit_breakdown():
    raw = list(csv.DictReader((OUT / "HYBRID_ROW_MEASUREMENTS.csv").open()))
    out = {}
    for prefix in ("exact_only_f", "exact_only_calib_coverage_upper_f"):
        for frac in ("0.001", "0.01", "0.1"):
            method = f"{prefix}{frac}"
            sub = [r for r in raw if r["method"] == method]
            if not sub:
                continue
            row = {}
            for label, pred in (
                ("all", lambda r: True),
                ("seen_calibration", lambda r: int(r["seen_in_calibration"]) == 1),
                ("unseen_calibration", lambda r: int(r["seen_in_calibration"]) == 0),
                ("heldout_singleton", lambda r: int(r["heldout_singleton"]) == 1),
            ):
                xs = [r for r in sub if pred(r)]
                row[label] = {"rows": len(xs), "exact_hit_rate": sum(int(r["is_exact_row"]) for r in xs) / max(1, len(xs))}
            out[method] = row
    return out


def overlap_stats():
    tokenizer = screen.ensure_tokenizer()
    traces, _ = screen.trace_domains(tokenizer)
    cal = set()
    held = set()
    per_domain = {}
    held_counts = {}
    for domain, x in traces.items():
        c = set(map(int, x["calibration"]["row_ids"]))
        h = set(map(int, x["heldout"]["row_ids"]))
        cal |= c
        held |= h
        per_domain[domain] = {
            "calibration_unique_rows": len(c),
            "heldout_unique_rows": len(h),
            "heldout_unique_seen_in_calibration_fraction": len(c & h) / len(h),
        }
        for r, cnt in zip(x["heldout"]["row_ids"], x["heldout"]["counts"]):
            held_counts[int(r)] = held_counts.get(int(r), 0) + int(cnt)
    access_overlap = sum(c for r, c in held_counts.items() if r in cal) / sum(held_counts.values())
    return {
        "calibration_union_unique_rows": len(cal),
        "heldout_union_unique_rows": len(held),
        "overlap_unique_rows": len(cal & held),
        "heldout_unique_seen_in_calibration_fraction": len(cal & held) / len(held),
        "heldout_accesses_seen_in_calibration_fraction": access_overlap,
        "per_domain": per_domain,
    }


def reference_overlap_sensitivity(method_names):
    refs = {
        int(r["row_id"])
        for r in csv.DictReader((OUT / "REFERENCE_SELECTION.csv").open())
        if r["dictionary"] == "block_score65536"
    }
    raw = list(csv.DictReader((OUT / "HYBRID_ROW_MEASUREMENTS.csv").open()))
    out = {}
    for method in method_names:
        sub = [r for r in raw if r["method"] == method]
        overlap_rows = [r for r in sub if int(r["row_id"]) in refs]
        clean = [r for r in sub if int(r["row_id"]) not in refs]

        def mean(rows, pred=lambda r: True):
            xs = [float(r["projection_relative"]) for r in rows if pred(r)]
            return sum(xs) / len(xs) if xs else None

        def weighted(rows):
            vals = [(float(r["projection_relative"]), max(1, int(r["heldout_count"]))) for r in rows]
            return sum(v * w for v, w in vals) / sum(w for _, w in vals) if vals else None

        out[method] = {
            "eval_rows": len(sub),
            "rows_in_reference_dictionary": len(overlap_rows),
            "unseen_rows_in_reference_dictionary": sum(int(r["seen_in_calibration"]) == 0 for r in overlap_rows),
            "excluding_reference_rows": {
                "projection_relative_mean": mean(clean),
                "frequency_weighted_projection": weighted(clean),
                "unseen_calibration_projection_mean": mean(clean, lambda r: int(r["seen_in_calibration"]) == 0),
                "singleton_heldout_projection_mean": mean(clean, lambda r: int(r["heldout_singleton"]) == 1),
            },
        }
    return out


def main():
    methods = rows_by_method()
    target = methods["hybrid_locally_linear_k3_block_score65536_f0.01"]
    scalar1 = methods["scalar_lloyd_1bit_rms"]
    scalar2 = methods["scalar_lloyd_2bit_rms"]
    scalar4 = methods["scalar_affine_row4"]
    exact1 = methods["exact_only_f0.01"]
    sparse = methods["sparse_locally_linear_k3_block_score65536"]
    nearest = methods["hybrid_nearest_uniform_k3_block_score65536_f0.01"]
    upper = methods["hybrid_locally_linear_k3_block_score65536_calib_coverage_upper_f0.01"]

    def pack(r):
        return {
            "bytes_per_row": fnum(r, "bytes_per_row"),
            "total_bytes": fnum(r, "total_bytes"),
            "projection_relative_mean": fnum(r, "projection_relative_mean"),
            "frequency_weighted_projection": fnum(r, "frequency_weighted_projection"),
            "unseen_calibration_projection_mean": fnum(r, "unseen_calibration_projection_mean"),
            "singleton_heldout_projection_mean": fnum(r, "singleton_heldout_projection_mean"),
            "worst_domain_projection_mean": fnum(r, "worst_domain_projection_mean"),
            "relative_l2_mean": fnum(r, "relative_l2_mean"),
        }

    scaling = {}
    for d in ("calib_fit4096", "block_score4096", "block_score16384", "block_score65536"):
        scaling[d] = pack(methods[f"hybrid_locally_linear_k3_{d}_f0.01"])
    k_scaling = {}
    for mode in ("locally_linear", "nearest_uniform"):
        k_scaling[mode] = {str(k): pack(methods[f"hybrid_{mode}_k{k}_block_score65536_f0.01"]) for k in (1, 2, 3)}
    fraction_scaling = {}
    for frac, name in ((0.0, "sparse_locally_linear_k3_block_score65536"), (0.001, "hybrid_locally_linear_k3_block_score65536_f0.001"), (0.01, "hybrid_locally_linear_k3_block_score65536_f0.01"), (0.1, "hybrid_locally_linear_k3_block_score65536_f0.1")):
        fraction_scaling[str(frac)] = pack(methods[name])

    domains = {}
    for key in sorted(k for k in target if k.startswith("domain_") and k.endswith("_projection_mean")):
        domain = key[len("domain_"):-len("_projection_mean")]
        domains[domain] = {
            "target_projection_mean": float(target[key]),
            "scalar1_projection_mean": float(scalar1[key]),
            "target_over_scalar1": float(target[key]) / float(scalar1[key]),
        }

    result = {
        "target_candidate": pack(target),
        "baselines": {
            "scalar_lloyd_1bit_rms": pack(scalar1),
            "scalar_lloyd_2bit_rms": pack(scalar2),
            "scalar_affine_row4": pack(scalar4),
            "exact_only_f0.01": pack(exact1),
            "sparse_only_locally_linear_k3": pack(sparse),
            "hybrid_nearest_uniform_k3": pack(nearest),
            "hybrid_calibration_coverage_upper_bound": pack(upper),
        },
        "target_vs_scalar1": {
            "bytes_ratio": fnum(target, "bytes_per_row") / fnum(scalar1, "bytes_per_row"),
            "frequency_weighted_projection_ratio": fnum(target, "frequency_weighted_projection") / fnum(scalar1, "frequency_weighted_projection"),
            "unseen_projection_ratio": fnum(target, "unseen_calibration_projection_mean") / fnum(scalar1, "unseen_calibration_projection_mean"),
            "singleton_projection_ratio": fnum(target, "singleton_heldout_projection_mean") / fnum(scalar1, "singleton_heldout_projection_mean"),
            "worst_domain_projection_ratio": fnum(target, "worst_domain_projection_mean") / fnum(scalar1, "worst_domain_projection_mean"),
        },
        "coverage_upper_bound_vs_scalar1": {
            "bytes_ratio": fnum(upper, "bytes_per_row") / fnum(scalar1, "bytes_per_row"),
            "frequency_weighted_projection_ratio": fnum(upper, "frequency_weighted_projection") / fnum(scalar1, "frequency_weighted_projection"),
            "unseen_projection_ratio": fnum(upper, "unseen_calibration_projection_mean") / fnum(scalar1, "unseen_calibration_projection_mean"),
            "singleton_projection_ratio": fnum(upper, "singleton_heldout_projection_mean") / fnum(scalar1, "singleton_heldout_projection_mean"),
            "worst_domain_projection_ratio": fnum(upper, "worst_domain_projection_mean") / fnum(scalar1, "worst_domain_projection_mean"),
        },
        "domain_comparison": domains,
        "reference_scaling_hybrid_f0.01_k3": scaling,
        "k_scaling_block_score65536_f0.01": k_scaling,
        "exact_fraction_scaling_locally_linear_k3": fraction_scaling,
        "exact_hit_breakdown": exact_hit_breakdown(),
        "reference_overlap_sensitivity": reference_overlap_sensitivity([
            "hybrid_locally_linear_k3_block_score65536_f0.01",
            "hybrid_locally_linear_k3_block_score65536_calib_coverage_upper_f0.01",
        ]),
        "coverage_overlap": overlap_stats(),
    }
    (OUT / "KEY_RESULTS.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result["target_vs_scalar1"], indent=2))


if __name__ == "__main__":
    main()
