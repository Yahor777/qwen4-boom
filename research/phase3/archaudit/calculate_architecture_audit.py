#!/usr/bin/env python3
"""Deterministic architecture-audit calculations for Qwen4-35B-A3B experts.

CPU-only arithmetic using repository artifacts. No checkpoint download and no GPU.
Logical byte payloads are exact for the stated assumptions; physical GGUF totals use
the measured GGUF overhead proxy from the Phase 3 CPU1 audit because no replacement
serializer exists yet.

EXPERT_QUANT_SURROGATE.csv is the committed compact extraction of the Phase 3
CPU3 expert_weight_metrics run. Keeping that extracted input in the repository
makes these calculations deterministic without redownloading expert tensor slices.
"""

from __future__ import annotations

import csv
import heapq
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
CPU3 = ROOT / "research/phase3/cpu3"

LAYERS = 40
BASE_EXPERTS = 256
HIDDEN = 2048
TOP_K = 8
GATEUP_PARAMS_PER_EXPERT = 1024 * 2048
DOWN_PARAMS_PER_EXPERT = 2048 * 512
PARAMS_PER_EXPERT = GATEUP_PARAMS_PER_EXPERT + DOWN_PARAMS_PER_EXPERT  # fused gate_up + down MACs/elements
MACS_PER_EXPERT_EVAL = PARAMS_PER_EXPERT
TERNARY_PACKED5_WEIGHT_BYTES_PER_EXPERT = math.ceil(GATEUP_PARAMS_PER_EXPERT / 5) + math.ceil(DOWN_PARAMS_PER_EXPERT / 5)
BASE_TOTAL_EXPERT_PARAMS = LAYERS * BASE_EXPERTS * PARAMS_PER_EXPERT
BASE_ROUTER_PARAMS = LAYERS * BASE_EXPERTS * HIDDEN

# Exact bytes from the independently rechecked GGUF/tensor inventory in Phase 3 CPU1.
NONEXPERT_INCL_BASE_ROUTERS_BYTES = 2_931_159_552
BASE_ROUTER_FP32_BYTES = 83_886_080
NONEXPERT_EXCL_ROUTERS_BYTES = NONEXPERT_INCL_BASE_ROUTERS_BYTES - BASE_ROUTER_FP32_BYTES
PLE_VQ4D4_BYTES = 2_560_057_344
PLE_SCALAR2_BYTES = 5_440_121_856
GGUF_OVERHEAD_PROXY_BYTES = 11_006_752
MTP_COMPRESSED_BYTES = 486_792_192
VISION_BF16_BYTES = 893_142_496
STRICT_TARGET_BYTES = 10_000_000_000

TERNARY_PACKED5_EXTRA_BITS = 1.6 - math.log2(3)

EFF_BITS = {
    "bf16": 16.0,
    "ternary_twn_g128": math.log2(3) + 16.0 / 128.0,
    "iq2like_nonuniform_g128": 2.0 + 16.0 / 128.0,
    "q3_affine_g128": 3.0 + 32.0 / 128.0,
    "q4_affine_g128": 4.0 + 32.0 / 128.0,
}

PRECISION_ORDER = ["ternary_twn_g128", "iq2like_nonuniform_g128", "q3_affine_g128", "q4_affine_g128"]
HIGHER_PRECISIONS = {
    "ternary_twn_g128": ["iq2like_nonuniform_g128", "q3_affine_g128", "q4_affine_g128"],
    "iq2like_nonuniform_g128": ["q3_affine_g128", "q4_affine_g128"],
    "q3_affine_g128": ["q4_affine_g128"],
    "q4_affine_g128": [],
}


def gb(x: float) -> float:
    return x / 1e9


def load_importance() -> list[dict[str, object]]:
    rows = []
    with (CPU3 / "EXPERT_IMPORTANCE.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            rows.append({
                "layer": int(r["layer"]),
                "expert": int(r["expert"]),
                "count": float(r["count"]),
                "influence": float(r["output_influence_proxy"]),
            })
    return rows


def load_best_allocations() -> dict[str, list[dict[str, object]]]:
    out: dict[str, list[dict[str, object]]] = defaultdict(list)
    with (CPU3 / "BEST_ALLOCATION.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            out[r["candidate"]].append({
                "layer": int(r["layer"]),
                "expert": int(r["expert"]),
                "precision": r["precision"],
                "effective_bits": float(r["effective_bits"]),
                "count": float(r["count"]),
            })
    return dict(out)


def expert_bytes(total_experts: int, eff_bits: float) -> int:
    # Logical payload, ignoring bitstream padding/alignment; documented as such.
    return round(total_experts * PARAMS_PER_EXPERT * eff_bits / 8.0)


def router_bytes(total_router_rows: int, dtype: str = "fp32") -> int:
    # Current GGUF stores routers at FP32 effective width, while the original
    # safetensors checkpoint stores them BF16. Report both explicitly: FP32 is
    # the conservative current-runtime assumption; BF16 is original-precision
    # storage if a custom serializer/runtime upcasts at load.
    width = {"fp32": 4, "bf16": 2}[dtype]
    return total_router_rows * HIDDEN * width


def mixed_payload_bytes(rows: list[dict[str, object]]) -> tuple[int, float, dict[str, int]]:
    counts = Counter(str(r["precision"]) for r in rows)
    total = sum(PARAMS_PER_EXPERT * float(r["effective_bits"]) / 8.0 for r in rows)
    n = len(rows)
    return round(total), (total * 8.0 / (n * PARAMS_PER_EXPERT)), dict(sorted(counts.items()))


def variant_row(
    variant_id: str,
    family: str,
    total_experts: int,
    eff_bits: float,
    expert_payload: int,
    router_mode: str,
    router_rows: int,
    router_dtype: str,
    evidence_status: str,
    quality_surrogate: str = "",
    ternary_experts: int = 0,
) -> dict[str, object]:
    rb = router_bytes(router_rows, router_dtype)
    logical = NONEXPERT_EXCL_ROUTERS_BYTES + rb + PLE_VQ4D4_BYTES + expert_payload
    physical = logical + GGUF_OVERHEAD_PROXY_BYTES
    packed5_weight_bytes_per_expert = TERNARY_PACKED5_WEIGHT_BYTES_PER_EXPERT
    log2_weight_bytes_per_expert = PARAMS_PER_EXPERT * math.log2(3) / 8.0
    ternary_extra = round(ternary_experts * (packed5_weight_bytes_per_expert - log2_weight_bytes_per_expert))
    packed_physical = physical + ternary_extra
    router_macs = router_rows * HIDDEN
    active_expert_macs = LAYERS * TOP_K * MACS_PER_EXPERT_EVAL
    shared_macs = LAYERS * MACS_PER_EXPERT_EVAL
    total_macs = router_macs + active_expert_macs + shared_macs
    base_total_macs = BASE_ROUTER_PARAMS + LAYERS * TOP_K * MACS_PER_EXPERT_EVAL + shared_macs
    return {
        "variant_id": variant_id,
        "family": family,
        "experts_total": total_experts,
        "avg_experts_per_layer": total_experts / LAYERS,
        "expert_params": total_experts * PARAMS_PER_EXPERT,
        "avg_effective_bits_per_expert_param": eff_bits,
        "expert_payload_bytes": expert_payload,
        "router_mode": router_mode,
        "router_params": router_rows * HIDDEN,
        "router_dtype": router_dtype,
        "router_payload_bytes": rb,
        "nonexpert_without_router_bytes": NONEXPERT_EXCL_ROUTERS_BYTES,
        "ple_variant": "vq4d4_logical",
        "ple_payload_bytes": PLE_VQ4D4_BYTES,
        "logical_total_bytes_excl_mtp_vision": logical,
        "logical_total_gb_excl_mtp_vision": gb(logical),
        "gguf_proxy_total_bytes_excl_mtp_vision": physical,
        "gguf_proxy_total_gb_excl_mtp_vision": gb(physical),
        "strict_margin_bytes_gguf_proxy_excl_mtp_vision": STRICT_TARGET_BYTES - physical,
        "ternary_experts_counted": ternary_experts,
        "ternary_packed5_extra_bytes_vs_log2": ternary_extra,
        "gguf_proxy_total_bytes_packed5_ternary_excl_mtp_vision": packed_physical,
        "gguf_proxy_total_gb_packed5_ternary_excl_mtp_vision": gb(packed_physical),
        "strict_margin_bytes_packed5_ternary": STRICT_TARGET_BYTES - packed_physical,
        "strict_margin_bytes_if_mtp_included": STRICT_TARGET_BYTES - physical - MTP_COMPRESSED_BYTES,
        "strict_margin_bytes_if_mtp_and_bf16_vision_included": STRICT_TARGET_BYTES - physical - MTP_COMPRESSED_BYTES - VISION_BF16_BYTES,
        "active_routed_expert_flops_per_token_top8": 2 * active_expert_macs,
        "router_flops_per_token": 2 * router_macs,
        "moe_router_shared_flops_per_token": 2 * total_macs,
        "compute_change_vs_e256_top8_pct": 100.0 * (total_macs / base_total_macs - 1.0),
        "quality_surrogate": quality_surrogate,
        "evidence_status": evidence_status,
    }


def write_variants(importance: list[dict[str, object]], best: dict[str, list[dict[str, object]]]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for e in [256, 224, 192, 160, 128]:
        total = LAYERS * e
        for router_dtype in ["fp32", "bf16"]:
            rows.append(variant_row(
                f"uniform_e{e}_bf16_router{router_dtype}", "uniform_pruning_storage", total, 16.0,
                expert_bytes(total, 16.0), "native_reduced", total, router_dtype,
                "exact arithmetic only; BF16 storage far above target",
            ))
            rows.append(variant_row(
                f"uniform_e{e}_q3_g128_router{router_dtype}", "uniform_pruning_plus_uniform_precision", total, EFF_BITS["q3_affine_g128"],
                expert_bytes(total, EFF_BITS["q3_affine_g128"]), "native_reduced", total, router_dtype,
                "logical quantization payload; Phase3 activation-weighted first-order surrogate, not end-to-end quality",
            ))

    cand_meta = {
        "E128_global_energy_strict10_vq4d": ("mixed_e128_global_energy", "nominal Phase3 global-energy candidate; surrogate RMS 0.399410, mean-layer RMS 0.531753"),
        "E160_layer_relative_strict10_vq4d": ("mixed_e160_layer_relative", "conservative Phase3 layer-relative candidate; surrogate RMS 0.444908, mean-layer RMS 0.499196"),
    }
    for cand, (vid, quality) in cand_meta.items():
        payload, avg_bits, precision_counts = mixed_payload_bytes(best[cand])
        total = len(best[cand])
        for mode, router_rows in [
            ("native_reduced", total),
            ("masked_original_e256", BASE_ROUTER_PARAMS // HIDDEN),
        ]:
            for router_dtype in ["fp32", "bf16"]:
                rows.append(variant_row(
                    f"{vid}_{mode}_router{router_dtype}", "pruning_plus_per_expert_mixed_precision", total, avg_bits,
                    payload, mode, router_rows, router_dtype,
                    "logical mixed-precision payload; no bit-exact serializer; not end-to-end quality; precision counts " + json.dumps(precision_counts, sort_keys=True),
                    quality,
                    precision_counts.get("ternary_twn_g128", 0),
                ))
    return rows


def coverage_stats(importance: list[dict[str, object]], counts: dict[int, int]) -> dict[str, float]:
    by_layer: dict[int, list[dict[str, object]]] = defaultdict(list)
    for r in importance:
        by_layer[int(r["layer"])].append(r)
    global_keep = 0.0
    global_total = 0.0
    layer_ratios = []
    count_keep = 0.0
    count_total = 0.0
    for layer, rows in by_layer.items():
        rows = sorted(rows, key=lambda x: float(x["influence"]), reverse=True)
        total = sum(float(x["influence"]) for x in rows)
        keep = sum(float(x["influence"]) for x in rows[: counts[layer]])
        ctotal = sum(float(x["count"]) for x in rows)
        ckeep = sum(float(x["count"]) for x in rows[: counts[layer]])
        global_keep += keep
        global_total += total
        count_keep += ckeep
        count_total += ctotal
        layer_ratios.append(keep / total if total else 0.0)
    return {
        "global_influence_retained": global_keep / global_total,
        "mean_layer_influence_retained": sum(layer_ratios) / len(layer_ratios),
        "min_layer_influence_retained": min(layer_ratios),
        "global_count_retained": count_keep / count_total,
    }


def allocate_per_layer(
    importance: list[dict[str, object]],
    total_slots: int,
    minimum: int,
    objective: str,
) -> dict[int, int]:
    by_layer: dict[int, list[dict[str, object]]] = defaultdict(list)
    for r in importance:
        by_layer[int(r["layer"])].append(r)
    for layer in by_layer:
        by_layer[layer].sort(key=lambda x: float(x["influence"]), reverse=True)
    totals = {layer: sum(float(x["influence"]) for x in rows) for layer, rows in by_layer.items()}
    counts = {layer: minimum for layer in by_layer}
    remaining = total_slots - LAYERS * minimum
    if remaining < 0:
        raise ValueError("minimum infeasible")
    while remaining:
        best_layer = None
        best_gain = -1.0
        for layer, rows in by_layer.items():
            k = counts[layer]
            if k >= len(rows):
                continue
            gain = float(rows[k]["influence"])
            if objective == "layer_relative":
                gain /= totals[layer]
            elif objective != "global_energy":
                raise ValueError(objective)
            if gain > best_gain:
                best_gain = gain
                best_layer = layer
        if best_layer is None:
            raise ValueError("no layer can accept more experts")
        counts[best_layer] += 1
        remaining -= 1
    return counts


def per_layer_outputs(importance: list[dict[str, object]]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    by_layer: dict[int, list[dict[str, object]]] = defaultdict(list)
    for r in importance:
        by_layer[int(r["layer"])].append(r)
    scenarios = []
    detail = []
    for avg in [128, 160]:
        total_slots = avg * LAYERS
        uniform = {layer: avg for layer in by_layer}
        scenarios.append({
            "scenario": f"uniform_e{avg}", "total_slots": total_slots, "minimum_per_layer": avg,
            "objective": "uniform", **coverage_stats(importance, uniform),
        })
        for minimum in [32, 64]:
            for objective in ["global_energy", "layer_relative"]:
                counts = allocate_per_layer(importance, total_slots, minimum, objective)
                name = f"perlayer_total{avg*LAYERS}_min{minimum}_{objective}"
                scenarios.append({
                    "scenario": name, "total_slots": total_slots, "minimum_per_layer": minimum,
                    "objective": objective, **coverage_stats(importance, counts),
                })
                for layer in sorted(counts):
                    rows = sorted(by_layer[layer], key=lambda x: float(x["influence"]), reverse=True)
                    total = sum(float(x["influence"]) for x in rows)
                    ctotal = sum(float(x["count"]) for x in rows)
                    k = counts[layer]
                    detail.append({
                        "scenario": name,
                        "layer": layer,
                        "experts_kept": k,
                        "influence_retained_share": sum(float(x["influence"]) for x in rows[:k]) / total,
                        "count_retained_share": sum(float(x["count"]) for x in rows[:k]) / ctotal,
                    })
    for total_slots in [5440, 5760, 6080]:
        counts = allocate_per_layer(importance, total_slots, 64, "layer_relative")
        name = f"perlayer_total{total_slots}_min64_layer_relative"
        scenarios.append({
            "scenario": name, "total_slots": total_slots, "minimum_per_layer": 64,
            "objective": "layer_relative", **coverage_stats(importance, counts),
        })
        for layer in sorted(counts):
            rows = sorted(by_layer[layer], key=lambda x: float(x["influence"]), reverse=True)
            total = sum(float(x["influence"]) for x in rows)
            ctotal = sum(float(x["count"]) for x in rows)
            k = counts[layer]
            detail.append({
                "scenario": name,
                "layer": layer,
                "experts_kept": k,
                "influence_retained_share": sum(float(x["influence"]) for x in rows[:k]) / total,
                "count_retained_share": sum(float(x["count"]) for x in rows[:k]) / ctotal,
            })
    return scenarios, detail


def topk_rows() -> list[dict[str, object]]:
    rows = []
    measured = {
        0: {1: 1.3434953689575195, 2: 0.8590378761291504, 4: 0.42265766859054565, 6: 0.18207037448883057, 8: 8.34335480703885e-08},
        10: {1: 2.1863982677459717, 2: 1.327521800994873, 4: 0.661324143409729, 6: 0.32816386222839355, 8: 8.656689942654339e-08},
        39: {1: 1.8775612115859985, 2: 1.1634526252746582, 4: 0.5657339096069336, 6: 0.2617676556110382, 8: 8.44033110070086e-08},
    }
    base_router = BASE_ROUTER_PARAMS
    shared = LAYERS * MACS_PER_EXPERT_EVAL
    for k in [8, 6, 4, 2, 1]:
        routed = LAYERS * k * MACS_PER_EXPERT_EVAL
        total = routed + shared + base_router
        row = {
            "top_k": k,
            "routed_expert_flops_per_token": 2 * routed,
            "moe_router_shared_flops_per_token": 2 * total,
            "moe_compute_vs_top8": total / (LAYERS * 8 * MACS_PER_EXPERT_EVAL + shared + base_router),
            # Direct first-order estimate: only routed-expert MACs change with k.
            # Denominator 6 GFLOP/token is the approximate dense-equivalent cost of
            # the official ~3B active-parameter model, not a local measurement.
            "estimated_full_model_compute_reduction_pct_using_official_3b_active": 100.0 * (2 * (LAYERS * (8 - k) * MACS_PER_EXPERT_EVAL) / 6e9),
            "storage_change": 0.0,
            "layer0_measured_renormalized_rel_err": measured[0].get(k),
            "layer10_measured_renormalized_rel_err": measured[10].get(k),
            "layer39_measured_renormalized_rel_err": measured[39].get(k),
            "evidence_status": "layer-level measured error for fixed renormalized top-k; not end-to-end quality",
        }
        rows.append(row)
    return rows


def payload_bytes_per_expert(precision: str, effective_bits: float) -> float:
    groups = PARAMS_PER_EXPERT // 128
    if precision == "ternary_twn_g128":
        # Five trits per byte in separate gate_up/down bitstreams plus one BF16 scale per group of 128.
        return TERNARY_PACKED5_WEIGHT_BYTES_PER_EXPERT + groups * 2
    if precision == "iq2like_nonuniform_g128":
        return PARAMS_PER_EXPERT * 2.0 / 8.0 + groups * 2
    if precision == "q3_affine_g128":
        return PARAMS_PER_EXPERT * 3.0 / 8.0 + groups * 4
    if precision == "q4_affine_g128":
        return PARAMS_PER_EXPERT * 4.0 / 8.0 + groups * 4
    return PARAMS_PER_EXPERT * effective_bits / 8.0


def precision_traffic(best: dict[str, list[dict[str, object]]], importance: list[dict[str, object]]) -> list[dict[str, object]]:
    # Proportional-rerouting plug-in estimate: within each layer, removed probability mass
    # is redistributed proportionally across retained experts. This is a surrogate, not a
    # measured post-pruning router trace.
    denom: dict[int, float] = defaultdict(float)
    for r in importance:
        denom[int(r["layer"])] += float(r["count"])
    out = []
    for cand, rows in best.items():
        per_layer_bytes = {}
        total_bytes = 0.0
        counts_by_layer: dict[int, list[dict[str, object]]] = defaultdict(list)
        for r in rows:
            counts_by_layer[int(r["layer"])].append(r)
        for layer, lrows in counts_by_layer.items():
            selected_mass = sum(float(r["count"]) / denom[layer] for r in lrows)
            weighted_cost = sum((float(r["count"]) / denom[layer]) * payload_bytes_per_expert(str(r["precision"]), float(r["effective_bits"])) for r in lrows)
            # Normalize retained routing mass back to 8 activations/layer/token.
            b = TOP_K * weighted_cost / selected_mass
            per_layer_bytes[layer] = b
            total_bytes += b
        out.append({
            "candidate": cand,
            "expected_routed_expert_bytes_per_token_proportional_reroute_surrogate": total_bytes,
            "expected_routed_expert_mb_per_token": total_bytes / 1e6,
            "gbps_required_for_100toks": total_bytes * 100 / 1e9,
            "evidence_status": "packed-5 ternary/practical bit packing; proportional rerouting surrogate using aggregate counts; true masked-router distribution unavailable",
        })
    # Uniform q3 comparison: exact for any routing because every active expert costs the same.
    b = LAYERS * TOP_K * payload_bytes_per_expert("q3_affine_g128", EFF_BITS["q3_affine_g128"])
    out.append({
        "candidate": "uniform_q3_any_e",
        "expected_routed_expert_bytes_per_token_proportional_reroute_surrogate": b,
        "expected_routed_expert_mb_per_token": b / 1e6,
        "gbps_required_for_100toks": b * 100 / 1e9,
        "evidence_status": "exact logical active payload under uniform precision; independent of expert count",
    })
    return out


def corrected_precision_traffic(
    corrected_allocations: list[dict[str, object]],
    importance: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Traffic for corrected rows using the same proportional-rerouting surrogate."""
    denom: dict[int, float] = defaultdict(float)
    for r in importance:
        denom[int(r["layer"])] += float(r["count"])
    by_scenario: dict[str, list[dict[str, object]]] = defaultdict(list)
    for r in corrected_allocations:
        by_scenario[str(r["scenario"])].append(r)
    out = []
    for scenario, rows in by_scenario.items():
        counts_by_layer: dict[int, list[dict[str, object]]] = defaultdict(list)
        for r in rows:
            counts_by_layer[int(r["layer"])].append(r)
        total_bytes = 0.0
        for layer, lrows in counts_by_layer.items():
            selected_mass = sum(float(r["count"]) / denom[layer] for r in lrows)
            weighted_cost = sum((float(r["count"]) / denom[layer]) * float(r["practical_payload_cost_bytes"]) for r in lrows)
            total_bytes += TOP_K * weighted_cost / selected_mass
        out.append({
            "candidate": scenario,
            "expected_routed_expert_bytes_per_token_proportional_reroute_surrogate": total_bytes,
            "expected_routed_expert_mb_per_token": total_bytes / 1e6,
            "gbps_required_for_100toks": total_bytes * 100 / 1e9,
            "evidence_status": "corrected practical packing; proportional rerouting surrogate using aggregate counts; true masked-router distribution unavailable",
        })
    return out


def allocation_traffic_bytes(
    selected: list[dict[str, object]],
    allocation: dict[tuple[int, int], str],
    importance: list[dict[str, object]],
) -> float:
    denom: dict[int, float] = defaultdict(float)
    for r in importance:
        denom[int(r["layer"])] += float(r["count"])
    by_layer: dict[int, list[dict[str, object]]] = defaultdict(list)
    for r in selected:
        by_layer[int(r["layer"])].append(r)
    total = 0.0
    for layer, rows in by_layer.items():
        selected_mass = sum(float(r["count"]) / denom[layer] for r in rows)
        weighted_cost = 0.0
        for r in rows:
            precision = allocation[(int(r["layer"]), int(r["expert"]))]
            weighted_cost += (float(r["count"]) / denom[layer]) * practical_payload_cost(precision)
        total += TOP_K * weighted_cost / selected_mass
    return total


def expert_count_sweep(
    quant_rows: list[dict[str, object]],
    importance: list[dict[str, object]],
    reserve_bytes: int = 32_000_000,
) -> list[dict[str, object]]:
    """Equal-total-storage sweep between E128 and E160 under the reserve budget."""
    layer_refs = {
        layer: sum(float(r["down_ref_energy"]) for r in quant_rows if int(r["layer"]) == layer)
        for layer in range(LAYERS)
    }
    rows = []
    for total_slots in range(5120, 6401, 320):
        avg = total_slots // LAYERS
        budget = corrected_expert_budget_bytes(total_slots, "bf16") - reserve_bytes
        count_variants = {
            "uniform": {layer: avg for layer in range(LAYERS)},
            "perlayer_min64": allocate_per_layer(importance, total_slots, 64, "layer_relative"),
        }
        for shape, counts in count_variants.items():
            selected = select_top_by_energy(quant_rows, counts)
            alloc = allocate_practical_mixed(selected, budget, "layer_relative", layer_refs)
            precision_counts = Counter(alloc.values())
            payload = sum(practical_payload_cost(p) for p in alloc.values())
            rb = router_bytes(total_slots, "bf16")
            physical = NONEXPERT_EXCL_ROUTERS_BYTES + rb + PLE_VQ4D4_BYTES + payload + GGUF_OVERHEAD_PROXY_BYTES
            err = surrogate_error_summary(quant_rows, alloc)
            cov = coverage_stats(importance, counts)
            traffic_bytes = allocation_traffic_bytes(selected, alloc, importance)
            rows.append({
                "total_slots": total_slots,
                "avg_experts_per_layer": total_slots / LAYERS,
                "allocation_shape": shape,
                "min_experts_per_layer": min(counts.values()),
                "max_experts_per_layer": max(counts.values()),
                "reserve_bytes": reserve_bytes,
                "expert_payload_bytes_practical": payload,
                "unused_budget_bytes": budget - payload,
                "precision_counts": json.dumps(dict(sorted(precision_counts.items())), sort_keys=True),
                "avg_practical_bits_per_weight": sum(practical_payload_cost(p) * 8.0 / PARAMS_PER_EXPERT for p in alloc.values()) / len(alloc),
                "gguf_proxy_total_gb_excl_mtp_vision": gb(physical),
                "strict_margin_bytes_native_bf16_router": STRICT_TARGET_BYTES - physical,
                "strict_margin_bytes_native_fp32_router": STRICT_TARGET_BYTES - physical - total_slots * HIDDEN * 2,
                "expected_routed_expert_bytes_per_token_proportional_reroute_surrogate": traffic_bytes,
                "expected_routed_expert_mb_per_token": traffic_bytes / 1e6,
                **cov,
                **err,
                "evidence_status": "reserve32mb practical-packed first-order surrogate sweep; not end-to-end quality",
            })
    return rows


def merging_rows() -> list[dict[str, object]]:
    rows = []
    residual_params_per_expert = lambda r: r * (1024 + 2048) + r * (2048 + 512)
    for clusters in [160, 128]:
        base_params = LAYERS * clusters * PARAMS_PER_EXPERT
        for r in [0, 16, 32]:
            res_params = LAYERS * BASE_EXPERTS * residual_params_per_expert(r) if r else 0
            # Q3 logical payload for merged bases; BF16 residuals because a correction must
            # first prove it is meaningful before being quantized.
            base_bytes = round(base_params * EFF_BITS["q3_affine_g128"] / 8.0)
            res_bytes = res_params * 2
            rows.append({
                "clusters_per_layer": clusters,
                "residual_rank_per_original_expert": r,
                "merged_base_params": base_params,
                "residual_params": res_params,
                "merged_base_q3_payload_bytes": base_bytes,
                "residual_bf16_payload_bytes": res_bytes,
                "combined_payload_bytes": base_bytes + res_bytes,
                "combined_decimal_gb": gb(base_bytes + res_bytes),
                "evidence_status": "storage arithmetic only; no validated output-preserving merge exists",
            })
    return rows


def practical_payload_cost(precision: str) -> int:
    return round(payload_bytes_per_expert(precision, EFF_BITS[precision]))


def load_quant_surrogate() -> list[dict[str, object]]:
    rows = []
    with (OUT / "EXPERT_QUANT_SURROGATE.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            rows.append({
                "layer": int(r["layer"]),
                "expert": int(r["expert"]),
                "count": float(r["count"]),
                "down_ref_energy": float(r["down_ref_energy"]),
                "qerr": {
                    "ternary_twn_g128": float(r["qerr_ternary_twn_g128"]),
                    "iq2like_nonuniform_g128": float(r["qerr_iq2like_nonuniform_g128"]),
                    "q3_affine_g128": float(r["qerr_q3_affine_g128"]),
                    "q4_affine_g128": float(r["qerr_q4_affine_g128"]),
                },
            })
    return rows


def select_top_by_energy(rows: list[dict[str, object]], counts: dict[int, int]) -> list[dict[str, object]]:
    selected = []
    by_layer: dict[int, list[dict[str, object]]] = defaultdict(list)
    for r in rows:
        by_layer[int(r["layer"])].append(r)
    for layer, lrows in by_layer.items():
        lrows.sort(key=lambda x: float(x["down_ref_energy"]), reverse=True)
        selected.extend(lrows[: counts[layer]])
    return selected


def corrected_expert_budget_bytes(total_experts: int, router_dtype: str = "bf16") -> int:
    width = {"fp32": 4, "bf16": 2}[router_dtype]
    rb = total_experts * HIDDEN * width
    return STRICT_TARGET_BYTES - GGUF_OVERHEAD_PROXY_BYTES - NONEXPERT_EXCL_ROUTERS_BYTES - rb - PLE_VQ4D4_BYTES


def allocate_practical_mixed(
    selected: list[dict[str, object]],
    budget_bytes: int,
    objective: str,
    layer_refs: dict[int, float],
) -> dict[tuple[int, int], str]:
    """Greedy marginal-byte allocation using exact practical payload costs.

    This is the same first-order surrogate objective as Phase 3 CPU3, but with
    packed-5 ternary and exact scale/packing costs rather than the entropy-only
    log2(3) rate. It remains a surrogate objective, not an end-to-end quality proof.
    """
    base = "ternary_twn_g128"
    allocation = {(int(r["layer"]), int(r["expert"])): base for r in selected}
    base_cost = practical_payload_cost(base)
    spent = base_cost * len(selected)
    if spent > budget_bytes:
        raise ValueError(f"ternary floor exceeds budget: {spent} > {budget_bytes}")
    by_key = {(int(r["layer"]), int(r["expert"])): r for r in selected}
    heap: list[tuple[float, float, tuple[int, int], str, str]] = []

    def push(row: dict[str, object], src: str) -> None:
        scale = 1.0
        if objective == "layer_relative":
            scale = 1.0 / max(layer_refs[int(row["layer"])], 1e-30)
        elif objective != "global_energy":
            raise ValueError(objective)
        qerr = row["qerr"]
        for dst in HIGHER_PRECISIONS[src]:
            gain = scale * (float(qerr[src]) - float(qerr[dst]))
            dcost = practical_payload_cost(dst) - practical_payload_cost(src)
            if dcost > 0:
                heapq.heappush(heap, (-gain / dcost, -gain, (int(row["layer"]), int(row["expert"])), src, dst))

    for row in selected:
        push(row, base)
    while heap:
        negratio, neggain, k, src, dst = heapq.heappop(heap)
        if allocation[k] != src:
            continue
        dcost = practical_payload_cost(dst) - practical_payload_cost(src)
        if spent + dcost > budget_bytes:
            continue
        if neggain >= 0.0:
            break
        allocation[k] = dst
        spent += dcost
        push(by_key[k], dst)
    return allocation


def surrogate_error_summary(
    all_rows: list[dict[str, object]],
    allocation: dict[tuple[int, int], str],
) -> dict[str, float]:
    selected = set(allocation)
    total_ref = sum(float(r["down_ref_energy"]) for r in all_rows)
    removal = sum(float(r["down_ref_energy"]) for r in all_rows if (int(r["layer"]), int(r["expert"])) not in selected)
    quant = 0.0
    layer_stats = []
    for layer in range(LAYERS):
        lr = [r for r in all_rows if int(r["layer"]) == layer]
        ref = sum(float(r["down_ref_energy"]) for r in lr)
        rem = 0.0
        qsum = 0.0
        for r in lr:
            k = (int(r["layer"]), int(r["expert"]))
            if k in selected:
                qsum += float(r["qerr"][allocation[k]])
            else:
                rem += float(r["down_ref_energy"])
        layer_stats.append((rem + qsum) / max(ref, 1e-30))
    by_key = {(int(r["layer"]), int(r["expert"])): r for r in all_rows}
    for k, precision in allocation.items():
        quant += float(by_key[k]["qerr"][precision])
    return {
        "total_rms_surrogate": math.sqrt((removal + quant) / max(total_ref, 1e-30)),
        "mean_layer_rms_surrogate": sum(math.sqrt(x) for x in layer_stats) / len(layer_stats),
        "max_layer_sqerr_surrogate": max(layer_stats),
        "removal_sqerr_energy": removal,
        "quant_sqerr_energy_surrogate": quant,
    }


def corrected_mixed_outputs(
    quant_rows: list[dict[str, object]],
    importance: list[dict[str, object]],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    layer_refs = {
        layer: sum(float(r["down_ref_energy"]) for r in quant_rows if int(r["layer"]) == layer)
        for layer in range(LAYERS)
    }
    scenarios: list[tuple[str, int, dict[int, int], str, int]] = []
    for avg, objective in [(128, "global_energy"), (128, "layer_relative"), (160, "layer_relative")]:
        counts = {layer: avg for layer in range(LAYERS)}
        scenarios.append((f"corrected_uniform_e{avg}_{objective}_nativebf16", avg * LAYERS, counts, objective, 0))
    for avg in [128, 160]:
        total_slots = avg * LAYERS
        counts = allocate_per_layer(importance, total_slots, 64, "layer_relative")
        scenarios.append((f"corrected_perlayer_total{total_slots}_min64_layer_relative_nativebf16", total_slots, counts, "layer_relative", 0))

    for total_slots in [5760, 6080]:
        counts = allocate_per_layer(importance, total_slots, 64, "layer_relative")
        scenarios.append((f"reserve32mb_perlayer_total{total_slots}_min64_layer_relative_nativebf16", total_slots, counts, "layer_relative", 32_000_000))

    base_scenarios = list(scenarios)
    for scenario, total_slots, counts, objective, reserve in base_scenarios:
        if (
            scenario == "corrected_uniform_e128_global_energy_nativebf16"
            or scenario == "corrected_uniform_e160_layer_relative_nativebf16"
            or scenario == "corrected_perlayer_total6400_min64_layer_relative_nativebf16"
        ):
            scenarios.append((scenario.replace("corrected_", "reserve32mb_", 1), total_slots, dict(counts), objective, 32_000_000))

    summary = []
    allocation_rows = []
    for scenario, total_slots, counts, objective, reserve_bytes in scenarios:
        selected = select_top_by_energy(quant_rows, counts)
        budget = corrected_expert_budget_bytes(total_slots, "bf16") - reserve_bytes
        alloc = allocate_practical_mixed(selected, budget, objective, layer_refs)
        precision_counts = Counter(alloc.values())
        payload = sum(practical_payload_cost(p) for p in alloc.values())
        rb = router_bytes(total_slots, "bf16")
        logical = NONEXPERT_EXCL_ROUTERS_BYTES + rb + PLE_VQ4D4_BYTES + payload
        physical = logical + GGUF_OVERHEAD_PROXY_BYTES
        err = surrogate_error_summary(quant_rows, alloc)
        cov = coverage_stats(importance, counts)
        selected_keys = set(alloc)
        for r in selected:
            k = (int(r["layer"]), int(r["expert"]))
            precision = alloc[k]
            allocation_rows.append({
                "scenario": scenario,
                "layer": k[0],
                "expert": k[1],
                "precision": precision,
                "practical_payload_cost_bytes": practical_payload_cost(precision),
                "count": r["count"],
                "down_ref_energy": r["down_ref_energy"],
            })
        summary.append({
            "scenario": scenario,
            "total_slots": total_slots,
            "min_experts_per_layer": min(counts.values()),
            "max_experts_per_layer": max(counts.values()),
            "allocation_objective": objective,
            "dtype_compatibility_reserve_bytes": reserve_bytes,
            "router_mode": "native_reduced",
            "router_dtype": "bf16",
            "expert_budget_bytes": budget,
            "expert_payload_bytes_practical": payload,
            "unused_expert_budget_bytes": budget - payload,
            "precision_counts": json.dumps(dict(sorted(precision_counts.items())), sort_keys=True),
            "avg_practical_bits_per_weight": sum(practical_payload_cost(p) * 8.0 / PARAMS_PER_EXPERT for p in alloc.values()) / len(alloc),
            "logical_total_gb_excl_mtp_vision": gb(logical),
            "gguf_proxy_total_gb_excl_mtp_vision": gb(physical),
            "strict_margin_bytes": STRICT_TARGET_BYTES - physical,
            "strict_margin_bytes_if_router_fp32": STRICT_TARGET_BYTES - physical - total_slots * HIDDEN * 2,
            "strict_margin_bytes_if_masked_original_bf16_router": STRICT_TARGET_BYTES - physical - (BASE_EXPERTS * LAYERS - total_slots) * HIDDEN * 2,
            **cov,
            **err,
            "evidence_status": "activation-weighted first-order surrogate with practical packing costs; no end-to-end quality measurement",
        })
    return summary, allocation_rows


def feasibility_rows() -> list[dict[str, object]]:
    rows = []
    for router_mode in ["native_reduced", "masked_original_e256"]:
        for router_dtype in ["fp32", "bf16"]:
            router_width = 4 if router_dtype == "fp32" else 2
            fixed_router = (BASE_ROUTER_PARAMS * router_width) if router_mode == "masked_original_e256" else 0
            for pname, bits in [
                ("bf16", 16.0),
                ("ternary_twn_g128_log2_logical", EFF_BITS["ternary_twn_g128"]),
                ("ternary_twn_packed5_practical", 1.6 + 16.0 / 128.0),
                ("iq2like_nonuniform_g128", EFF_BITS["iq2like_nonuniform_g128"]),
                ("q3_affine_g128", EFF_BITS["q3_affine_g128"]),
                ("q4_affine_g128", EFF_BITS["q4_affine_g128"]),
            ]:
                if pname == "ternary_twn_packed5_practical":
                    per_expert = float(practical_payload_cost("ternary_twn_g128"))
                elif pname in {"iq2like_nonuniform_g128", "q3_affine_g128", "q4_affine_g128"}:
                    per_expert = float(practical_payload_cost(pname))
                else:
                    per_expert = PARAMS_PER_EXPERT * bits / 8.0
                per_router_row_expert = HIDDEN * router_width if router_mode == "native_reduced" else 0.0
                available = STRICT_TARGET_BYTES - GGUF_OVERHEAD_PROXY_BYTES - NONEXPERT_EXCL_ROUTERS_BYTES - fixed_router - PLE_VQ4D4_BYTES
                nmax = math.floor(available / (per_expert + per_router_row_expert))
                rows.append({
                    "router_mode": router_mode,
                    "router_dtype": router_dtype,
                    "precision": pname,
                    "effective_bits": bits,
                    "expert_payload_budget_bytes_after_fixed_components": available,
                    "max_total_experts": nmax,
                    "max_avg_experts_per_layer": nmax / LAYERS,
                    "max_uniform_experts_per_layer_integer": nmax // LAYERS,
                    "max_uniform_total_experts_integer": (nmax // LAYERS) * LAYERS,
                    "evidence_status": "pure arithmetic frontier under logical payload + GGUF-overhead proxy; says nothing about quality",
                })
    return rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    importance = load_importance()
    best = load_best_allocations()
    variants = write_variants(importance, best)
    scenarios, detail = per_layer_outputs(importance)
    tk = topk_rows()
    traffic = precision_traffic(best, importance)
    merging = merging_rows()
    feasibility = feasibility_rows()
    corrected_summary, corrected_allocations = corrected_mixed_outputs(load_quant_surrogate(), importance)
    corrected_traffic = corrected_precision_traffic(corrected_allocations, importance)
    sweep = expert_count_sweep(load_quant_surrogate(), importance)

    write_csv(OUT / "ARCHITECTURE_VARIANTS.csv", variants)
    write_csv(OUT / "PER_LAYER_ALLOCATION_SUMMARY.csv", scenarios)
    write_csv(OUT / "PER_LAYER_EXPERT_COUNTS.csv", detail)
    write_csv(OUT / "TOPK_COMPUTE_QUALITY.csv", tk)
    write_csv(OUT / "MIXED_PRECISION_TRAFFIC.csv", traffic)
    write_csv(OUT / "MERGING_STORAGE.csv", merging)
    write_csv(OUT / "FEASIBILITY_FRONTIER.csv", feasibility)
    write_csv(OUT / "CORRECTED_MIXED_SUMMARY.csv", corrected_summary)
    write_csv(OUT / "CORRECTED_MIXED_ALLOCATIONS.csv", corrected_allocations)
    write_csv(OUT / "CORRECTED_MIXED_TRAFFIC.csv", corrected_traffic)
    write_csv(OUT / "EXPERT_COUNT_SWEEP.csv", sweep)

    summary = {
        "constants": {
            "layers": LAYERS,
            "base_experts_per_layer": BASE_EXPERTS,
            "top_k": TOP_K,
            "params_per_expert": PARAMS_PER_EXPERT,
            "base_total_expert_params": BASE_TOTAL_EXPERT_PARAMS,
            "base_router_params": BASE_ROUTER_PARAMS,
            "nonexpert_excl_routers_bytes": NONEXPERT_EXCL_ROUTERS_BYTES,
            "base_router_fp32_bytes": BASE_ROUTER_FP32_BYTES,
            "ple_vq4d4_bytes": PLE_VQ4D4_BYTES,
            "ple_scalar2_bytes": PLE_SCALAR2_BYTES,
            "gguf_overhead_proxy_bytes": GGUF_OVERHEAD_PROXY_BYTES,
            "mtp_compressed_bytes": MTP_COMPRESSED_BYTES,
            "vision_bf16_bytes": VISION_BF16_BYTES,
        },
        "precision_effective_bits": EFF_BITS,
        "key_mixed_variants": [r for r in variants if r["family"] == "pruning_plus_per_expert_mixed_precision"],
        "per_layer_summary": scenarios,
        "traffic": traffic,
        "feasibility_frontier": feasibility,
        "corrected_mixed_summary": corrected_summary,
        "corrected_traffic": corrected_traffic,
        "expert_count_sweep": sweep,
    }
    (OUT / "architecture_calculations.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(OUT / "architecture_calculations.json")


if __name__ == "__main__":
    main()
