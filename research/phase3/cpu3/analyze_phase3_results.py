#!/usr/bin/env python3
"""Analyze Phase 3 expert metrics and write required CSV/Markdown deliverables."""

from __future__ import annotations

import csv
import heapq
import json
import math
import numpy as np
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

OUT = Path(__file__).parent
ROOT = OUT.parents[2]
PARAMS_PER_EXPERT = 1024 * 2048 + 2048 * 512
GROUP_SIZE = 128
PRECISION_ORDER = ["ternary_twn_g128", "iq2like_nonuniform_g128", "q3_affine_g128", "q4_affine_g128"]
HIGHER_PRECISIONS = {
    "ternary_twn_g128": ["iq2like_nonuniform_g128", "q3_affine_g128", "q4_affine_g128"],
    "iq2like_nonuniform_g128": ["q3_affine_g128", "q4_affine_g128"],
    "q3_affine_g128": ["q4_affine_g128"],
    "q4_affine_g128": [],
}
EFF_BITS = {
    "ternary_twn_g128": math.log2(3) + 16.0 / GROUP_SIZE,
    "iq2like_nonuniform_g128": 2.0 + 16.0 / GROUP_SIZE,
    "q3_affine_g128": 3.0 + 32.0 / GROUP_SIZE,
    "q4_affine_g128": 4.0 + 32.0 / GROUP_SIZE,
}
NONEXPERT_EXCL_MTP_GB = 2.931159552
PLE_GB = {
    "bf16": 40.960917696,
    "scalar2": 5.440121856,
    "scalar1": 2.880064512,
    "vq4d4_logical": 2.560057344,
}
STRICT_TOTAL_GB = 10.0
REQUIRED_E = [256, 224, 192, 160]
EXTENDED_E = [256, 224, 192, 160, 128, 96, 64, 48, 32]


def expert_cost_bytes(precision: str) -> float:
    if precision == "bf16":
        return PARAMS_PER_EXPERT * 2.0
    return PARAMS_PER_EXPERT * EFF_BITS[precision] / 8.0


def load_rows() -> list[dict[str, Any]]:
    path = OUT / "expert_weight_metrics.jsonl"
    rows = [json.loads(line) for line in path.open()]
    if len(rows) != 40 * 256:
        raise ValueError(f"expected 10240 rows, got {len(rows)}; wait for full metrics run")
    return rows


def key(row: dict[str, Any]) -> tuple[int, int]:
    return int(row["layer"]), int(row["expert"])


def allocate_mixed(selected: list[dict[str, Any]], budget_bytes: float, layer_refs: dict[int, float] | None = None) -> dict[tuple[int, int], str]:
    """Greedy marginal-byte allocation over activation-weighted surrogate error.

    Every retained expert starts at ternary. Direct upgrades to any higher precision
    are considered because the codecs are not a strictly nested chain.
    """
    base = PRECISION_ORDER[0]
    allocation = {key(r): base for r in selected}
    base_cost = sum(expert_cost_bytes(base) for _ in selected)
    spent = base_cost
    heap: list[tuple[float, float, tuple[int, int], str]] = []

    def push(row: dict[str, Any], src: str) -> None:
        for dst in HIGHER_PRECISIONS[src]:
            scale = 1.0
            if layer_refs is not None:
                scale = 1.0 / max(layer_refs[int(row["layer"])], 1e-30)
            gain = scale * (float(row["quant_abs_err_surrogate"][src]) - float(row["quant_abs_err_surrogate"][dst]))
            dcost = expert_cost_bytes(dst) - expert_cost_bytes(src)
            if dcost > 0:
                # heapq is a min-heap; negative ratio makes largest benefit/byte first.
                heapq.heappush(heap, (-gain / dcost, -gain, key(row), src, dst))

    by_key = {key(r): r for r in selected}
    for row in selected:
        push(row, base)
    while heap:
        negratio, neggain, k, src, dst = heapq.heappop(heap)
        if allocation[k] != src:
            continue
        dcost = expert_cost_bytes(dst) - expert_cost_bytes(src)
        if spent + dcost > budget_bytes:
            continue
        if neggain >= 0.0:
            break
        allocation[k] = dst
        spent += dcost
        push(by_key[k], dst)
    return allocation


def summarize_error(rows: list[dict[str, Any]], allocation: dict[tuple[int, int], str], keep_e: int) -> dict[str, float]:
    total_ref = sum(float(r["down_ref_energy"]) for r in rows)
    selected = set(allocation)
    removal = sum(float(r["down_ref_energy"]) for r in rows if key(r) not in selected)
    quant = sum((0.0 if allocation[key(r)] == "bf16" else float(r["quant_abs_err_surrogate"][allocation[key(r)]])) for r in rows if key(r) in selected)
    layer_stats = []
    for layer in range(40):
        lr = [r for r in rows if int(r["layer"]) == layer]
        ref = sum(float(r["down_ref_energy"]) for r in lr)
        rem = sum(float(r["down_ref_energy"]) for r in lr if key(r) not in selected)
        q = sum((0.0 if allocation[key(r)] == "bf16" else float(r["quant_abs_err_surrogate"][allocation[key(r)]])) for r in lr if key(r) in selected)
        layer_stats.append((rem + q) / max(ref, 1e-30))
    return {
        "reference_energy": total_ref,
        "removal_sqerr_energy": removal,
        "quant_sqerr_energy_surrogate": quant,
        "total_sqerr_surrogate": (removal + quant) / max(total_ref, 1e-30),
        "total_rms_surrogate": math.sqrt((removal + quant) / max(total_ref, 1e-30)),
        "mean_layer_sqerr_surrogate": sum(layer_stats) / len(layer_stats),
        "max_layer_sqerr_surrogate": max(layer_stats),
        "mean_layer_rms_surrogate": sum(math.sqrt(x) for x in layer_stats) / len(layer_stats),
    }


def select_top(rows: list[dict[str, Any]], keep_e: int) -> list[dict[str, Any]]:
    selected = []
    for layer in range(40):
        lr = [r for r in rows if int(r["layer"]) == layer]
        lr.sort(key=lambda r: (float(r["down_ref_energy"]), float(r["count"])), reverse=True)
        selected.extend(lr[:keep_e])
    return selected


def storage_gb_for_allocation(allocation: dict[tuple[int, int], str]) -> float:
    return sum(expert_cost_bytes(p) for p in allocation.values()) / 1e9


def pruning_table(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    total_slots = sum(float(r["count"]) for r in rows)
    for keep in EXTENDED_E:
        selected = select_top(rows, keep)
        selkeys = {key(r) for r in selected}
        removed_count = sum(float(r["count"]) for r in rows if key(r) not in selkeys)
        count_share_removed = removed_count / total_slots
        layer_cov = []
        layer_infl = []
        for layer in range(40):
            lr = [r for r in rows if int(r["layer"]) == layer]
            ctot = sum(float(r["count"]) for r in lr)
            itot = sum(float(r["down_ref_energy"]) for r in lr)
            ck = sum(float(r["count"]) for r in lr if key(r) in selkeys)
            ik = sum(float(r["down_ref_energy"]) for r in lr if key(r) in selkeys)
            layer_cov.append(ck / max(ctot, 1e-30))
            layer_infl.append(1.0 - ik / max(itot, 1e-30))
        alloc_q3 = {key(r): "q3_affine_g128" for r in selected}
        err = summarize_error(rows, alloc_q3, keep)
        expert_gb = storage_gb_for_allocation(alloc_q3)
        out.append({
            "config_id": f"prune_e{keep}_top8_uniform_q3",
            "experts_per_layer": keep,
            "top_k": 8,
            "routing_recalculation": "not_computed_aggregate_imatrix_lacks_per_token_successor_assignments",
            "full_model_check": "not_run_no_end_to_end_runtime_or_per_token_trace",
            "count_coverage_mean": sum(layer_cov) / len(layer_cov),
            "count_coverage_min": min(layer_cov),
            "removed_count_share": count_share_removed,
            "removed_influence_share_mean": sum(layer_infl) / len(layer_infl),
            "removed_influence_share_max": max(layer_infl),
            "total_sqerr_surrogate_uniform_q3": err["total_sqerr_surrogate"],
            "total_rms_surrogate_uniform_q3": err["total_rms_surrogate"],
            "expert_storage_gb_uniform_q3": expert_gb,
            "total_storage_scalar2_gb": expert_gb + NONEXPERT_EXCL_MTP_GB + PLE_GB["scalar2"],
            "total_storage_vq4d_gb": expert_gb + NONEXPERT_EXCL_MTP_GB + PLE_GB["vq4d4_logical"],
            "status": "activation_weighted_first_order_surrogate_not_quality_measurement",
        })
    # Existing measured layer-level top-k results from Phase 2B.
    topk_files = [
        (0, ROOT / "results/phase2b/expert_functional_layer0_1024_independent.json"),
        (10, ROOT / "results/phase2b/expert_functional_layer10_512_independent.json"),
        (39, ROOT / "results/phase2b/expert_functional_layer39_512_independent.json"),
    ]
    for layer, path in topk_files:
        data = json.loads(path.read_text())["results"][0]
        for item in data["fixed_topk_results"]:
            out.append({
                "config_id": f"measured_layer{layer}_topk{item['k']}",
                "experts_per_layer": 256,
                "top_k": item["k"],
                "routing_recalculation": "renormalized selected top-k in layer-level measurement",
                "full_model_check": "not_run_layer_level_measurement_only",
                "count_coverage_mean": "",
                "count_coverage_min": "",
                "removed_count_share": "",
                "removed_influence_share_mean": "",
                "removed_influence_share_max": "",
                "total_sqerr_surrogate_uniform_q3": "",
                "total_rms_surrogate_uniform_q3": item["renormalized_joint_rel_err"],
                "expert_storage_gb_uniform_q3": "",
                "total_storage_scalar2_gb": "",
                "total_storage_vq4d_gb": "",
                "status": "local_measured_layer_level_direct_joint_relative_error; not end-to-end quality",
            })
    return out


def mixed_table(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    strict_vq_budget_bytes = (STRICT_TOTAL_GB - NONEXPERT_EXCL_MTP_GB - PLE_GB["vq4d4_logical"]) * 1e9
    strict_scalar_budget_bytes = (STRICT_TOTAL_GB - NONEXPERT_EXCL_MTP_GB - PLE_GB["scalar2"]) * 1e9
    budgets = {
        "strict10_vq4d_expert_budget": ("vq4d4_logical", strict_vq_budget_bytes),
        "strict10_scalar2_expert_budget": ("scalar2", strict_scalar_budget_bytes),
    }
    layer_refs = {
        layer: sum(float(r["down_ref_energy"]) for r in rows if int(r["layer"]) == layer)
        for layer in range(40)
    }

    def append_result(combination: str, budget_name: str, ple_variant: str, keep: int,
                      alloc: dict[tuple[int, int], str], budget: float | str, status: str,
                      allocation_objective: str) -> None:
        counts = Counter(alloc.values())
        err = summarize_error(rows, alloc, keep)
        expert_gb = storage_gb_for_allocation(alloc)
        base_cost = sum(expert_cost_bytes(PRECISION_ORDER[0]) for _ in alloc)
        budget_gb = budget / 1e9 if isinstance(budget, float) else ""
        out.append({
            "combination": combination,
            "allocation_objective": allocation_objective,
            "budget_name": budget_name,
            "ple_variant": ple_variant,
            "experts_per_layer": keep,
            "allocation_counts": json.dumps(dict(counts), sort_keys=True),
            "avg_effective_bits": sum((EFF_BITS.get(p, 16.0)) for p in alloc.values()) / len(alloc),
            "expert_storage_gb": expert_gb,
            "expert_budget_gb": budget_gb,
            "fits_budget": expert_gb <= budget / 1e9 if isinstance(budget, float) else "",
            "minimum_ternary_cost_gb": base_cost / 1e9,
            "feasible_even_before_upgrades": base_cost <= budget if isinstance(budget, float) else "",
            "removal_sqerr_energy": err["removal_sqerr_energy"],
            "quant_sqerr_energy_surrogate": err["quant_sqerr_energy_surrogate"],
            "total_sqerr_surrogate": err["total_sqerr_surrogate"],
            "total_rms_surrogate": err["total_rms_surrogate"],
            "mean_layer_sqerr_surrogate": err["mean_layer_sqerr_surrogate"],
            "mean_layer_rms_surrogate": err["mean_layer_rms_surrogate"],
            "max_layer_sqerr_surrogate": err["max_layer_sqerr_surrogate"],
            "total_storage_vq4d_gb": expert_gb + NONEXPERT_EXCL_MTP_GB + PLE_GB["vq4d4_logical"],
            "total_storage_scalar2_gb": expert_gb + NONEXPERT_EXCL_MTP_GB + PLE_GB["scalar2"],
            "status": status,
        })

    # Optimized mixed-precision rows. Both budgets are strict-total-10GB expert budgets
    # after fixing one of the available PLE storage representations.
    for budget_name, (ple_variant, budget) in budgets.items():
        for keep in EXTENDED_E:
            selected = select_top(rows, keep)
            for objective, refs in [("global_energy", None), ("layer_relative", layer_refs)]:
                alloc = allocate_mixed(selected, budget, refs)
                append_result(
                    "C_pruning_plus_mixed_precision" if keep != 256 else "B_only_mixed_precision",
                    budget_name, ple_variant, keep, alloc, budget,
                    "greedy activation-weighted first-order surrogate; PLE representation fixed by budget; not end-to-end quality measurement",
                    objective,
                )

    # Uniform-precision reference grid, useful for inspecting the raw error/storage curve.
    for keep in EXTENDED_E:
        selected = select_top(rows, keep)
        for precision in ["bf16"] + PRECISION_ORDER:
            alloc = {key(r): precision for r in selected}
            append_result(
                "uniform_precision_reference", "no_budget_uniform_reference", "not_fixed",
                keep, alloc, "", "uniform reference point; bf16 rows have zero quantization surrogate error; not end-to-end quality measurement",
                "none_uniform",
            )

    # Canonical strict-10GB comparison arms. Expert count is indivisible, so rows are
    # compared at the largest integer expert count not exceeding the same 10GB total budget.
    for budget_name, (ple_variant, budget) in budgets.items():
        for combination, precision in [
            ("A_only_pruning_no_expert_quantization", "bf16"),
            ("D_pruning_plus_ple_compression_uniform_q3", "q3_affine_g128"),
        ]:
            cost_per_layer_index = 40 * expert_cost_bytes(precision)
            # Never emit a canonical arm that cannot preserve the required top-8 routing.
            # If the byte budget fits fewer than eight experts, use eight anyway so the
            # row is correctly reported as over-budget/infeasible instead of silently
            # changing the routing constraint.
            keep = max(8, int(budget // cost_per_layer_index))
            selected = select_top(rows, keep)
            alloc = {key(r): precision for r in selected}
            append_result(
                combination, budget_name, ple_variant, keep, alloc, budget,
                "canonical strict-10GB arm at maximum integer experts per layer; surrogate only, not end-to-end quality measurement",
                "none_uniform",
            )
    return out

def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for k in row:
            if k not in fields:
                fields.append(k)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def write_importance(rows: list[dict[str, Any]]) -> None:
    fields = [
        "layer", "expert", "count", "frequency_per_token", "activation_slot_share",
        "router_probability_sum", "router_probability_mean", "output_influence_proxy",
        "output_influence_per_use_proxy", "exclusion_error_proxy_layer_share", "domain_specialization", "input_channel_entropy",
        "hidden_sum2_total", "down_sum2_total", "measurement_status",
    ]
    with (OUT / "EXPERT_IMPORTANCE.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for r in sorted(rows, key=lambda x: (int(x["layer"]), int(x["expert"]))):
            w.writerow({
                "layer": r["layer"],
                "expert": r["expert"],
                "count": r["count"],
                "frequency_per_token": r["frequency_per_token"],
                "activation_slot_share": r["activation_slot_share"],
                "router_probability_sum": "unavailable_in_aggregate_imatrix",
                "router_probability_mean": "unavailable_in_aggregate_imatrix",
                "output_influence_proxy": r["down_ref_energy"],
                "output_influence_per_use_proxy": float(r["down_ref_energy"]) / max(float(r["count"]), 1.0),
                "exclusion_error_proxy_layer_share": r["exclusion_error_proxy_layer_share"],
                "domain_specialization": "unavailable_no_domain_labels_in_aggregate_imatrix",
                "input_channel_entropy": r["input_channel_entropy"],
                "hidden_sum2_total": r["hidden_sum2_total"],
                "down_sum2_total": r["down_sum2_total"],
                "measurement_status": "real aggregate activation counts/second moments; proxy importance, not full-model measurement",
            })


def write_best_allocations(rows: list[dict[str, Any]]) -> None:
    budget = (STRICT_TOTAL_GB - NONEXPERT_EXCL_MTP_GB - PLE_GB["vq4d4_logical"]) * 1e9
    layer_refs = {
        layer: sum(float(r["down_ref_energy"]) for r in rows if int(r["layer"]) == layer)
        for layer in range(40)
    }
    specs = [
        ("E128_global_energy_strict10_vq4d", 128, None),
        ("E160_layer_relative_strict10_vq4d", 160, layer_refs),
    ]
    fields = ["candidate", "layer", "expert", "precision", "effective_bits", "count", "output_influence_proxy"]
    with (OUT / "BEST_ALLOCATION.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for candidate, keep, refs in specs:
            selected = select_top(rows, keep)
            alloc = allocate_mixed(selected, budget, refs)
            for row in sorted(selected, key=lambda x: (int(x["layer"]), int(x["expert"]))):
                precision = alloc[key(row)]
                w.writerow({
                    "candidate": candidate,
                    "layer": row["layer"],
                    "expert": row["expert"],
                    "precision": precision,
                    "effective_bits": EFF_BITS[precision],
                    "count": row["count"],
                    "output_influence_proxy": row["down_ref_energy"],
                })


def main() -> None:
    rows = load_rows()
    write_importance(rows)
    pr = pruning_table(rows)
    mp = mixed_table(rows)
    write_best_allocations(rows)
    write_csv(OUT / "PRUNING_RESULTS.csv", pr)
    write_csv(OUT / "MIXED_PRECISION.csv", mp)
    def compact(row: dict[str, Any]) -> dict[str, Any]:
        return {k: row[k] for k in [
            "combination", "allocation_objective", "budget_name", "experts_per_layer", "allocation_counts",
            "avg_effective_bits", "expert_storage_gb", "total_storage_vq4d_gb",
            "total_storage_scalar2_gb", "fits_budget", "total_sqerr_surrogate",
            "total_rms_surrogate", "mean_layer_sqerr_surrogate", "mean_layer_rms_surrogate",
            "max_layer_sqerr_surrogate", "status",
        ]}

    best = {}
    for budget_name in sorted({r["budget_name"] for r in mp if str(r["budget_name"]).startswith("strict10_")}):
        for objective in ["global_energy", "layer_relative"]:
            candidates = [
                r for r in mp
                if r["budget_name"] == budget_name
                and r.get("allocation_objective") == objective
                and r["combination"] in {"B_only_mixed_precision", "C_pruning_plus_mixed_precision"}
                and r["fits_budget"] is True
            ]
            if candidates:
                metric = "total_sqerr_surrogate" if objective == "global_energy" else "mean_layer_sqerr_surrogate"
                best[f"{budget_name}|{objective}"] = compact(min(candidates, key=lambda r: float(r[metric])))
    canonical = [compact(r) for r in mp if r["combination"].startswith(("A_only", "D_pruning"))]
    importance_diag = []
    for layer in range(40):
        lr = [r for r in rows if int(r["layer"]) == layer]
        cnt = np.array([float(r["count"]) for r in lr])
        inf = np.array([float(r["down_ref_energy"]) for r in lr])
        per_use = inf / np.maximum(cnt, 1.0)
        top_count = set(np.argsort(cnt)[-160:])
        top_inf = set(np.argsort(inf)[-160:])
        importance_diag.append({
            "count_influence_log_corr": float(np.corrcoef(np.log1p(cnt), np.log(inf + 1e-30))[0, 1]),
            "top160_count_influence_overlap": len(top_count & top_inf),
            "per_use_p90_p10_ratio": float(np.percentile(per_use, 90) / max(np.percentile(per_use, 10), 1e-30)),
        })
    quant_diag = {}
    for precision in PRECISION_ORDER:
        vals = np.array([float(r["quant_rel_sqerr"][precision]) for r in rows])
        quant_diag[precision] = {
            "mean_relative_squared_error": float(vals.mean()),
            "mean_relative_rms_error": float(np.sqrt(vals).mean()),
            "p90_relative_rms_error": float(np.percentile(np.sqrt(vals), 90)),
            "effective_bits_per_parameter": EFF_BITS[precision],
        }
    summary = {
        "quantization_diagnostics": quant_diag,
        "importance_diagnostics": {
            "count_influence_log_corr_mean": float(np.mean([x["count_influence_log_corr"] for x in importance_diag])),
            "count_influence_log_corr_min": float(np.min([x["count_influence_log_corr"] for x in importance_diag])),
            "top160_overlap_mean": float(np.mean([x["top160_count_influence_overlap"] for x in importance_diag])),
            "top160_overlap_min": int(np.min([x["top160_count_influence_overlap"] for x in importance_diag])),
            "per_use_p90_p10_ratio_mean": float(np.mean([x["per_use_p90_p10_ratio"] for x in importance_diag])),
        },
        "rows": len(rows),
        "pruning_rows": len(pr),
        "mixed_rows": len(mp),
        "best_mixed_by_budget": best,
        "canonical_strict_arms": canonical,
    }
    (OUT / "analysis_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
