#!/usr/bin/env python3
"""Extract section-level nonmatmul ceilings from existing artifacts.

No model execution is performed here. The script reparses committed Vulkan perf
stderr artifacts and combines them with the already measured fusion decisions.
"""
import hashlib
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).with_name("nonmatmul_ceiling_summary.json")


def sha256(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def parse_getrows_sections(path):
    text = (ROOT / path).read_text(errors="ignore")
    sections = text.split("----------------\nVulkan Timings:")[1:]
    outs = [i for i, s in enumerate(sections) if "MUL_MAT_VEC q5_K m=248320 n=1" in s]
    rows = []
    for oi, out in enumerate(outs):
        st = outs[oi - 1] + 1 if oi else 0
        en = out
        # Decode forwards have one query token. Earlier output-head sections are prompt chunks.
        if not any(re.search(r"^FLASH_ATTN.*q\(256,1,", sections[idx], re.M) for idx in range(st, en + 1)):
            continue
        rec = {
            "total_us": 0.0,
            "attention_indexer_sections_us": 0.0,
            "recurrent_sections_us": 0.0,
            "other_sections_us": 0.0,
            "attention_count": 0,
            "recurrent_count": 0,
            "other_count": 0,
        }
        for idx in range(st, en + 1):
            s = sections[idx]
            m = re.search(r"^GET_ROWS: (\d+) x [0-9.e+]+ us = ([0-9.e+]+) us", s, re.M)
            if not m:
                continue
            count = int(m.group(1))
            total = float(m.group(2))
            rec["total_us"] += total
            if "LIGHTNING_INDEXER" in s:
                rec["attention_indexer_sections_us"] += total
                rec["attention_count"] += count
            elif "GATED_DELTA_NET" in s:
                rec["recurrent_sections_us"] += total
                rec["recurrent_count"] += count
            else:
                rec["other_sections_us"] += total
                rec["other_count"] += count
        rows.append(rec)
    if not rows:
        raise RuntimeError(f"no decode forwards found in {path}")
    med = {}
    for key in rows[0]:
        med[key] = statistics.median(row[key] for row in rows)
    return {"forwards": rows, "median": med}


def main():
    priorities = json.loads((ROOT / "results/boom_final/production_vulkan_perf/nonmatmul_fusion_priorities.json").read_text())
    joint = json.loads((ROOT / "results/boom_final/joint_constraint_calibration/joint_constraint_calibration.json").read_text())
    scale = json.loads((ROOT / "results/boom_final/graph_fusion_analysis/scale_fusion_decision_summary.json").read_text())
    gdn = json.loads((ROOT / "results/boom_final/graph_fusion_analysis/gdn_qk_scale/gdn_qk_scale_fusion_decision_summary.json").read_text())

    labels = ["ctx512", "ctx4k", "ctx16k", "ctx32k"]
    getrows = {}
    for label in labels:
        rel = f"results/boom_final/context_scaling/{label}/run.err"
        getrows[label] = parse_getrows_sections(rel)
        getrows[label]["source"] = rel
        getrows[label]["source_sha256"] = sha256(rel)

    source_files = [
        "results/boom_final/production_vulkan_perf/nonmatmul_fusion_priorities.json",
        "results/boom_final/joint_constraint_calibration/joint_constraint_calibration.json",
        "results/boom_final/graph_fusion_analysis/scale_fusion_decision_summary.json",
        "results/boom_final/graph_fusion_analysis/gdn_qk_scale/gdn_qk_scale_fusion_decision_summary.json",
        "runtime/boom_final/patches/llama-vulkan-hc-scale-unary-fusion.patch",
        "runtime/boom_final/patches/llama-vulkan-gdn-qk-scale-fusion.patch",
    ]

    mechanisms = [
        {
            "mechanism": "HC split-scale plus SCALE->SIGMOID/SILU and HC_POST_GATE fusion",
            "measured_cost_or_target_us_per_token": 1622.336,
            "cost_note": "base SCALE 834.624 + SIGMOID 498.624 + SILU 289.088; raw cost is not removable upside",
            "exact_measured_reduction_us_per_token": 283.264,
            "diagnostic_gpu_total_reduction_us_per_token": 603.854,
            "exactness": "bounded logithash/greedy controls passed",
            "dependency_or_risk": "allocator/lifetime constrained; low-rank HC matmul boundaries remain; 51/80 SCALE_SILU pairs fused in the measured candidate",
            "verdict": "positive candidate but below the 1000 us/token single-mechanism implementation gate",
        },
        {
            "mechanism": "GDN q/k SCALE folded into scan-path GATED_DELTA_NET",
            "measured_cost_or_target_us_per_token": 452.304,
            "cost_note": "SCALE category before this fusion in the scale-fused baseline",
            "exact_measured_reduction_us_per_token": 224.544,
            "diagnostic_gpu_total_reduction_us_per_token": 183.603,
            "exactness": "bounded ub1/ub4 logithash controls passed",
            "dependency_or_risk": "legal only for in-place alias, zero bias, no non-GDN consumers, scan path n_tokens<64; allocator-dependent fallback",
            "verdict": "positive candidate but below the 1000 us/token single-mechanism implementation gate",
        },
        {
            "mechanism": "HC PRE/POST stream mixing",
            "measured_cost_or_target_us_per_token": 574.688,
            "cost_note": "DSV4_HC_PRE 267.008 + DSV4_HC_POST 307.680",
            "exact_measured_reduction_us_per_token": 0.0,
            "diagnostic_gpu_total_reduction_us_per_token": 0.0,
            "exactness": "already custom fused operators in the measured graph",
            "dependency_or_risk": " mathematically required stream mixing; separated by quantized low-rank matmuls, so exact monolithic fusion would be a high-risk numerical rewrite",
            "verdict": "no measured large legal upside",
        },
        {
            "mechanism": "MoE routing chain",
            "measured_cost_or_target_us_per_token": 447.904,
            "cost_note": "TOPK_MOE_EARLY_SOFTMAX_NORM fused chain",
            "exact_measured_reduction_us_per_token": 0.0,
            "diagnostic_gpu_total_reduction_us_per_token": 0.0,
            "exactness": "already fused",
            "dependency_or_risk": "must complete before expert selection and expert reads; cannot overlap the dependent expert matmul",
            "verdict": "even impossible complete removal is below 1000 us/token",
        },
        {
            "mechanism": "recurrent scan/conv/state persistence",
            "measured_cost_or_target_us_per_token": 986.72,
            "cost_note": "GATED_DELTA_NET 822.912 + SSM_CONV_SILU 163.808 in short-context hostcache profile",
            "exact_measured_reduction_us_per_token": 0.0,
            "diagnostic_gpu_total_reduction_us_per_token": 0.0,
            "exactness": "SSM_CONV+SILU already fused",
            "dependency_or_risk": "sequential recurrent state dependency; final state must persist across tokens",
            "verdict": "hard dependency floor in the current architecture",
        },
        {
            "mechanism": "short-context copy/layout class",
            "measured_cost_or_target_us_per_token": 1013.504,
            "cost_note": "GET_ROWS 333.888 + CPY 332.192 + CONCAT 230.720 + SET_ROWS 116.704 dominate; class total is heterogeneous",
            "exact_measured_reduction_us_per_token": 0.0,
            "diagnostic_gpu_total_reduction_us_per_token": 0.0,
            "exactness": "not a single mechanism",
            "dependency_or_risk": "a substantial share is persistent recurrent/KV/indexer state or layout materialization; fusing writes can remove launches but not the memory writes",
            "verdict": "cannot be counted as removable wholesale",
        },
        {
            "mechanism": "QSA pooled-key GET_ROWS/layout gather at long context",
            "measured_cost_or_target_us_per_token": 1006.72,
            "cost_note": "median GET_ROWS time inside attention/indexer sections at ctx32k; aggregate includes small top-k/member gathers as well as the large pooled-key gather",
            "exact_measured_reduction_us_per_token": 0.0,
            "diagnostic_gpu_total_reduction_us_per_token": 0.0,
            "exactness": "no elimination A/B exists",
            "dependency_or_risk": "possible contiguous-pool-view or indirect-indexer layout optimization, but correctness depends on sequence edits, shared cells, padding, graph reuse and cache write ordering; indexer still must read pooled keys",
            "verdict": "only measured aggregate near/above 1000 us at long context, but not an acceptable-risk proven upside; fail closed for this lane",
        },
    ]

    out = {
        "schema": "qwen4boom.nonmatmul-critical-path-ceiling.v1",
        "status": "FAIL_CLOSED_FOR_IMPLEMENTATION__NO_SINGLE_MEASURED_MECHANISM_GE_1MS_PER_TOKEN_WITH_ACCEPTABLE_RISK",
        "method": "analysis-only reparse of existing artifacts; no new model execution",
        "engineering_ceiling_ms_per_token": {
            "current_nonmatmul_sum_of_medians": 7.995904,
            "joint_calibrated_current_nonmatmul": 7.993776,
            "after_validated_direct_fusion_estimate": 7.485968,
            "after_optimistic_gpu_total_fusion_diagnostic": 7.206319,
            "non_elementwise_residue_if_all_elementwise_hc_were_free_unphysical": 3.195936,
            "matmul_alone_ms": 15.85491,
            "implication": "even zero nonmatmul cannot reach 100 tok/s in this T4 diagnostic because measured matmul alone exceeds 10 ms/token; nonmatmul reduction is necessary but not sufficient",
        },
        "mechanism_ceiling_table": mechanisms,
        "source_sha256": {p: sha256(p) for p in source_files},
        "short_context_class_us_per_token": priorities["class_medians_us_per_token"],
        "short_context_kernel_invocations_per_token_approx": {
            "nonmatmul": 1581,
            "matmul": 596,
            "note": "sum of per-op median invocation counts in vulkan_perf_hostcache_n32_parsed.json; fused node names count as one kernel",
        },
        "validated_fusion_measurements": {
            "hc_scale_unary": {
                "direct_scale_sigmoid_silu_delta_us": scale["performance"]["scale_sigmoid_silu_category_delta_us"],
                "gpu_total_delta_us_diagnostic": scale["performance"]["gpu_kernel_total_delta_us"],
                "status": scale["status"],
                "counts": scale["performance"]["kernel_counts_base_vs_split"],
            },
            "gdn_qk_scale": {
                "direct_scale_category_delta_us": gdn["performance"]["scale_category_delta_us"],
                "gpu_total_delta_us_diagnostic": gdn["performance"]["gpu_kernel_total_delta_us"],
                "gated_delta_net_delta_us": gdn["performance"]["gated_delta_net_median_delta_us"],
                "status": gdn["status"],
            },
            "joint_calibration_ms": {
                "measured_current_nonmatmul": joint["nonmatmul_critical_path"]["measured_current_ms_per_token"],
                "validated_direct_category_remaining_estimate": joint["nonmatmul_critical_path"]["remaining_nonmatmul_after_direct_category_fusion_ms_estimate"],
                "validated_direct_category_reduction_estimate": joint["nonmatmul_critical_path"]["validated_fusion_direct_category_reduction_ms_estimate"],
                "optimistic_total_upper_reduction_diagnostic": joint["nonmatmul_critical_path"]["validated_fusion_total_upper_reduction_ms_diagnostic"],
            },
        },
        "context_getrows_section_attribution": getrows,
        "context_scaling_fit_existing": joint["context_scaling_current_implementation"]["fits"]["get_rows"],
    }
    OUT.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(OUT)


if __name__ == "__main__":
    main()
