#!/usr/bin/env python3
"""Analyze global rate allocation uncertainty from stratified random PLE row samples."""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "experiments" / "phase7" / "ple_variable_rate"))
sys.path.insert(0, str(ROOT / "experiments"))

from mixed_rate_layout import HEADER_BYTES, index_overhead_bytes  # noqa: E402
from ngram_trace_analysis import PLE_HEAD_VOCAB_SIZES  # noqa: E402
from runtime_reference import HEADS, TOTAL_ROWS, VALID_ROW_END, splitmix64_uniform  # noqa: E402

OUT = ROOT / "results" / "phase8" / "ple_deployment"
P7 = ROOT / "results" / "phase7" / "ple_variable_rate"
TARGET_FRACTIONS = [0.07, 0.10, 0.20, 0.42]
PER_HEAD = 1024
Z95 = 1.959963984540054


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = sorted({k for r in rows for k in r})
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def exact_hot_stratified_fraction(
    hot_include: np.ndarray,
    hot_heads: np.ndarray,
    unseen_include: np.ndarray,
    unseen_heads: np.ndarray,
    hot_total_by_head: np.ndarray,
) -> tuple[float, float, list[float]]:
    """Estimate total selected fraction using exact hot-row census plus random unseen rows."""
    sizes = np.array(PLE_HEAD_VOCAB_SIZES, dtype=np.float64)
    ph = []
    selected_count = 0.0
    var_count = 0.0
    for h in range(HEADS):
        hot_inc = float(np.count_nonzero(hot_include[hot_heads == h]))
        sample = unseen_include[unseen_heads == h].astype(np.float64)
        n = len(sample)
        if n == 0:
            raise ValueError(f"no unseen random rows for head {h}")
        p = float(np.mean(sample))
        unseen_total = float(sizes[h] - hot_total_by_head[h])
        head_count = hot_inc + unseen_total * p
        selected_count += head_count
        ph.append(float(head_count / sizes[h]))
        var_count += (unseen_total**2) * p * (1.0 - p) / n
    return float(selected_count / TOTAL_ROWS), float(math.sqrt(var_count) / TOTAL_ROWS), ph


def quality_lookup() -> tuple[dict, list[dict]]:
    overall = {}
    with (P7 / "PLE_RATE_DISTORTION.csv").open() as f:
        for r in csv.DictReader(f):
            if r["compensated"] == "False":
                overall[(r["selector"], float(r["scalar2_fraction"]))] = r
    domain_rows = []
    with (P7 / "DOMAIN_RESULTS.csv").open() as f:
        for r in csv.DictReader(f):
            if r["compensated"] == "False" and r["split"] == "validation":
                domain_rows.append(r)
    return overall, domain_rows


def main() -> None:
    t0 = time.time()
    stats = np.load(P7 / "ROW_STATS.npz")
    random = stats["in_random_sample"] == 1
    all_counts = stats["calibration_count"].astype(np.float64)
    hot = all_counts > 0
    unseen_random = random & ~hot

    ids = stats["row_id"][random].astype(np.int64)
    heads = stats["head"][random].astype(np.int8)
    counts = stats["calibration_count"][random].astype(np.float64)
    sens = stats["sensitivity_proxy"][random].astype(np.float64)
    scalar1_error = stats["scalar1_error"][random].astype(np.float64)
    unweighted = stats["unweighted_benefit_per_added_byte"][random].astype(np.float64)
    proj = stats["projection_benefit_per_added_byte"][random].astype(np.float64)

    hot_ids = stats["row_id"][hot].astype(np.int64)
    hot_heads = stats["head"][hot].astype(np.int8)
    hot_counts = stats["calibration_count"][hot].astype(np.float64)
    hot_sens = stats["sensitivity_proxy"][hot].astype(np.float64)
    hot_scalar1_error = stats["scalar1_error"][hot].astype(np.float64)
    hot_unweighted = stats["unweighted_benefit_per_added_byte"][hot].astype(np.float64)
    hot_proj = stats["projection_benefit_per_added_byte"][hot].astype(np.float64)
    hot_total_by_head = np.bincount(hot_heads.astype(np.int64), minlength=HEADS)

    unseen_ids = stats["row_id"][unseen_random].astype(np.int64)
    unseen_heads = stats["head"][unseen_random].astype(np.int8)
    unseen_counts = stats["calibration_count"][unseen_random].astype(np.float64)
    unseen_sens = stats["sensitivity_proxy"][unseen_random].astype(np.float64)
    unseen_scalar1_error = stats["scalar1_error"][unseen_random].astype(np.float64)
    unseen_unweighted = stats["unweighted_benefit_per_added_byte"][unseen_random].astype(np.float64)
    unseen_proj = stats["projection_benefit_per_added_byte"][unseen_random].astype(np.float64)

    score_defs = {
        "random": None,
        "calibration_frequency": None,
        "sensitivity_only": sens,
        "combined_frequency_sensitivity": (1.0 + np.log1p(counts)) * sens,
        "row_quantization_distortion": scalar1_error,
        "projected_benefit": unweighted,
        "oracle_encoding_projection": proj,
    }
    hot_score_defs = {
        "sensitivity_only": hot_sens,
        "combined_frequency_sensitivity": (1.0 + np.log1p(hot_counts)) * hot_sens,
        "row_quantization_distortion": hot_scalar1_error,
        "projected_benefit": hot_unweighted,
        "oracle_encoding_projection": hot_proj,
    }
    unseen_score_defs = {
        "sensitivity_only": unseen_sens,
        "combined_frequency_sensitivity": (1.0 + np.log1p(unseen_counts)) * unseen_sens,
        "row_quantization_distortion": unseen_scalar1_error,
        "projected_benefit": unseen_unweighted,
        "oracle_encoding_projection": unseen_proj,
    }
    quality, domain_quality = quality_lookup()
    rows = []
    uncertainty = {"method": "exact census of calibration-observed rows plus per-head stratified binomial sampling of unseen rows for fixed frozen thresholds; no validation usage", "per_head_sample": PER_HEAD, "target_fractions": {}, "notes": []}
    uncertainty["definitions"] = {
        "sampling_fraction": "estimated fraction over all 160003584 physical rows; calibration-observed row inclusion is exact, unseen-row inclusion is estimated per head, and 498 trailing padding rows are forced to Scalar1",
        "bytes_ci95": "sampling uncertainty interval for fixed frozen threshold; it is not a quality interval and not an exact-table byte guarantee",
        "cross_split": "deterministic within-head even/odd refit diagnostic on random unseen rows, with exact hot-row census evaluated under each refit threshold",
        "offline_exact_quota": "sort all valid row scores descending; select exactly nominal_scalar2_rows; break score ties by smaller row_id; trailing unaddressed rows ineligible",
        "threshold_semantics": "combined assigns Scalar2 iff score >= threshold; random applies splitmix uniform < target fraction exactly",
    }
    uncertainty["notes"].append("Trailing physical rows outside addressed head ranges are forced to Scalar1; offline exact quota selection should exclude them.")
    uncertainty["notes"].append("The interval is conditional sampling uncertainty of a fixed threshold over unseen rows, not quality uncertainty and not exact full-table measurement; observed-row inclusion has no sampling uncertainty because the calibration count table is an exact sparse census.")
    uncertainty["notes"].append("Because the frozen quantile threshold is fitted on the same random sample, the same-sample central rate is near the target by construction; use the even/odd cross-split rate difference as the threshold-refit instability diagnostic.")

    for frac in TARGET_FRACTIONS:
        nominal_rows = int(round(TOTAL_ROWS * frac))
        frecs = {}
        for sel, score in score_defs.items():
            if sel == "random":
                include_hot = splitmix64_uniform(hot_ids) < frac
                include_unseen = splitmix64_uniform(unseen_ids) < frac
                threshold = frac
            elif sel == "calibration_frequency":
                # Calibration-observed rows are an exact census and are selected first; only the
                # unseen deterministic-hash backfill needs sampling.  The denominator intentionally
                # keeps the frozen Phase7 TOTAL_ROWS convention so the published cutoff selects
                # the same rows as the functionally measured validation selector.  All Phase8
                # targets are much larger than the 22,614-row observed set.
                unique_cal = int(np.count_nonzero(hot))
                residual = max(0.0, (nominal_rows - unique_cal) / max(1, TOTAL_ROWS - unique_cal))
                include_hot = np.ones(len(hot_ids), dtype=bool)
                include_unseen = splitmix64_uniform(unseen_ids) < residual
                threshold = residual
            else:
                threshold = float(np.quantile(score, 1.0 - frac, method="higher"))
                include_hot = hot_score_defs[sel] >= threshold
                include_unseen = unseen_score_defs[sel] >= threshold
            est, se, ph = exact_hot_stratified_fraction(include_hot, hot_heads, include_unseen, unseen_heads, hot_total_by_head)
            lo = max(0.0, est - Z95 * se)
            hi = min(1.0, est + Z95 * se)
            base = HEADER_BYTES + index_overhead_bytes(TOTAL_ROWS) + TOTAL_ROWS * 18
            expected_bytes = int(round(base + TOTAL_ROWS * 16 * est))
            nominal_bytes = int(base + nominal_rows * 16)
            rec = {
                "selector": sel,
                "target_fraction": frac,
                "threshold": threshold,
                "estimated_full_table_scalar2_fraction": est,
                "fraction_ci95_low": lo,
                "fraction_ci95_high": hi,
                "fraction_standard_error": se,
                "fraction_minus_target": est - frac,
                "expected_bytes": expected_bytes,
                "bytes_ci95_low": int(round(base + TOTAL_ROWS * 16 * lo)),
                "bytes_ci95_high": int(round(base + TOTAL_ROWS * 16 * hi)),
                "nominal_exact_quota_bytes": nominal_bytes,
                "expected_minus_nominal_bytes": expected_bytes - nominal_bytes,
                "head_fraction_min": min(ph),
                "head_fraction_max": max(ph),
                "head_fraction_range": max(ph) - min(ph),
                "offline_exact_quota": "sort all row scores descending; select exactly nominal_scalar2_rows; break score ties by smaller row_id; trailing unaddressed rows ineligible",
                "nominal_scalar2_rows": nominal_rows,
            }
            # Sensitivity-only is an allocation decomposition diagnostic and was not
            # functionally evaluated in Phase 7; do not borrow combined-selector quality.
            quality_selector = {
                "row_quantization_distortion": "row_distortion",
            }.get(sel, sel)
            q = quality.get((quality_selector, frac))
            if q:
                rec.update({
                    "validation_output_mean": float(q["validation_output_mean"]),
                    "validation_output_worst_domain_mean": float(q["validation_output_worst_domain_mean"]),
                    "validation_probe_singleton_mean": float(q["validation_probe_singleton_mean"]),
                    "validation_majority_unseen_mean": float(q["validation_majority_unseen_mean"]),
                })
            # Deterministic within-head even/odd cross-split diagnostic.  It measures how much
            # a threshold fitted on one half of the stratified sample changes the applied rate on
            # the other half.  This is not validation data and does not tune the frozen threshold.
            fold_rates = []
            if sel not in ("random", "calibration_frequency"):
                # ROW_STATS ids are globally sorted, so construct deterministic within-head
                # ordinals explicitly rather than relying on artifact order.
                head_pos = np.zeros(len(ids), dtype=np.int64)
                for h in range(HEADS):
                    idx_h = np.flatnonzero(heads == h)
                    head_pos[idx_h] = np.arange(len(idx_h), dtype=np.int64)
                fold_scores = []
                random_unseen_mask = counts == 0
                for parity in (0, 1):
                    train = (head_pos % 2) == parity
                    test = ~train
                    th_fold = float(np.quantile(score[train], 1.0 - frac, method="higher"))
                    test_unseen = test & random_unseen_mask
                    inc_hot_fold = hot_score_defs[sel] >= th_fold
                    inc_unseen_fold = score[test_unseen] >= th_fold
                    est_fold, _se_fold, _ph_fold = exact_hot_stratified_fraction(
                        inc_hot_fold,
                        hot_heads,
                        inc_unseen_fold,
                        heads[test_unseen],
                        hot_total_by_head,
                    )
                    fold_rates.append(est_fold)
                    fold_scores.append(th_fold)
                rec["cross_split_thresholds"] = fold_scores
                rec["cross_split_estimated_fraction_mean"] = float(np.mean(fold_rates))
                rec["cross_split_estimated_fraction_abs_diff"] = float(abs(fold_rates[0] - fold_rates[1]))
            rows.append(rec)
            frecs[sel] = {k: rec[k] for k in ("threshold", "estimated_full_table_scalar2_fraction", "fraction_ci95_low", "fraction_ci95_high", "fraction_standard_error", "expected_bytes", "bytes_ci95_low", "bytes_ci95_high", "head_fraction_min", "head_fraction_max", "head_fraction_range", "expected_minus_nominal_bytes") if k in rec}
            for k in ("cross_split_thresholds", "cross_split_estimated_fraction_mean", "cross_split_estimated_fraction_abs_diff"):
                if k in rec:
                    frecs[sel][k] = rec[k]
        uncertainty["target_fractions"][str(frac)] = frecs

    # Domain and rare/unseen quality/rate rows for the measured deployable candidates and controls.
    quality_rows = []
    wanted_strata = {"all", "any_probe_singleton", "majority_unseen_union", "mostly_unseen_75pct"}
    for r in domain_quality:
        frac = float(r["fraction"])
        if frac not in TARGET_FRACTIONS or r["stratum"] not in wanted_strata:
            continue
        if r["selector"] not in ("random", "calibration_frequency", "combined_frequency_sensitivity", "row_distortion", "projected_benefit", "oracle_encoding_projection"):
            continue
        quality_rows.append({
            "selector": r["selector"],
            "target_fraction": frac,
            "domain": r["domain"],
            "stratum": r["stratum"],
            "positions": int(r["positions"]),
            "validation_input_mean": float(r["input_mean"]),
            "validation_output_mean": float(r["mean"]),
            "validation_output_p90": float(r["p90"]),
            "validation_output_max": float(r["max"]),
            "nominal_exact_quota_bytes": int(HEADER_BYTES + index_overhead_bytes(TOTAL_ROWS) + TOTAL_ROWS * 18 + int(round(TOTAL_ROWS * frac)) * 16),
        })

    write_csv(OUT / "PLE_GLOBAL_RATE.csv", rows)
    write_csv(OUT / "PLE_GLOBAL_DOMAIN_RATE.csv", quality_rows)
    (OUT / "ALLOCATION_UNCERTAINTY.json").write_text(json.dumps(uncertainty, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"event": "phase8_global_allocation", "rows": len(rows), "domain_rows": len(quality_rows), "wall_time_s": time.time() - t0}))


if __name__ == "__main__":
    main()
