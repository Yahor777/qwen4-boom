#!/usr/bin/env python3
"""Feasibility arithmetic for lossless channel-unit repacking of q3_K experts.

Uses existing layer10 dynamic-selection clustering measurements and the exact q3_K
layout constants from the H7 direct-I/O artifact. This is not a quality or runtime proof.
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CLUSTER = ROOT / "dynamic_sparse_experts/channel_layout_clustering_l10.json"
LAYOUT = ROOT / "h7_q3k_directio_layout/h7_q3k_directio_layout.json"
MIXTURE = ROOT / "dynamic_sparse_experts/dynamic_mixture_error_l10.json"
OUT = Path(__file__).with_name("channel_unit_repack_feasibility.json")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    cluster = json.load(open(CLUSTER))
    layout = json.load(open(LAYOUT))
    mixture = json.load(open(MIXTURE))
    lc = layout["layout_constants"]
    full_pair = lc["full_expert_pair_bytes"]
    gate_up_expert = lc["gate_up_expert_bytes"]
    down_expert = lc["down_expert_bytes"]

    channels = 512
    gate_up_per_channel = gate_up_expert / channels
    down_per_channel = down_expert / channels
    total_per_channel = full_pair / channels

    # q3_K packs 256 input values in 96 bytes of low+high bits. The remaining
    # 14 bytes per 110-byte superblock are scales and the fp16 superblock scale.
    q3_data_bytes_per_16_per_row = 16 * 3 / 8
    q3_total_bytes_per_16_per_row = 110 / 16
    q3_metadata_bytes_per_16_per_row = q3_total_bytes_per_16_per_row - q3_data_bytes_per_16_per_row

    # A standalone exact 16-column unit must preserve the fp16 source superblock
    # scale and the 6-bit subgroup scale in addition to the 3-bit integer codes.
    # This is the bit-packed lower bound for independent units; larger clusters
    # amortize metadata but erase the intended fine granularity.
    custom_min_bytes_per_16_per_row = q3_data_bytes_per_16_per_row + 2.0 + 6 / 8
    metadata_factor = custom_min_bytes_per_16_per_row / q3_total_bytes_per_16_per_row
    down_repacked_per_channel = down_per_channel * metadata_factor
    repacked_per_channel = gate_up_per_channel + down_repacked_per_channel
    package_format_factor = repacked_per_channel / total_per_channel

    def format_factors(block_channels):
        # Exact custom units aligned to original 16-column scale groups. A unit
        # stores 3-bit codes, one fp16 source superblock scale, and 6 bits per
        # 16-column subgroup scale. Larger units amortize the fp16 scale.
        data = block_channels * 3 / 8
        scales = (block_channels / 16) * 6 / 8
        custom = data + scales + 2.0
        per16 = custom * 16 / block_channels
        down_factor = per16 / q3_total_bytes_per_16_per_row
        pair_factor = 1.0 + (down_expert / full_pair) * (down_factor - 1.0)
        return {
            "custom_exact_unit_bytes_per_block_per_down_row": custom,
            "custom_exact_unit_bytes_per_16_columns_per_down_row": per16,
            "down_metadata_format_factor": down_factor,
            "expert_pair_format_factor": pair_factor,
        }

    block_format_factors = {str(bs): format_factors(bs) for bs in (16, 32)}

    rows = []
    for kname, by_order in sorted(cluster["results"].items(), key=lambda kv: int(kv[0][1:])):
        k = int(kname[1:])
        selected_fraction = k / channels
        for order in ("natural", "frequency", "coactivation"):
            for block_key in ("b16", "b32"):
                measured = by_order[order][block_key]
                bs = int(block_key[1:])
                pair_factor = block_format_factors[str(bs)]["expert_pair_format_factor"]
                overfetch = measured["overfetch_ratio"]
                ideal_ratio = overfetch * selected_fraction
                exact_unit_ratio = ideal_ratio * pair_factor
                physical_upper_hint = exact_unit_ratio * 1.055  # measured 512B merged-read amplification multiplier from H7 artifact
                rows.append({
                    "k": k,
                    "order": order,
                    "block_channels": bs,
                    "selected_fraction": selected_fraction,
                    "measured_overfetch_ratio": overfetch,
                    "measured_touched_blocks": measured["touched_blocks"],
                    "logical_ratio_no_format_overhead": ideal_ratio,
                    "expert_pair_format_factor": pair_factor,
                    "logical_ratio_exact_independent_units": exact_unit_ratio,
                    "physical_ratio_hint_with_512b_alignment_amplification": physical_upper_hint,
                    "saves_bytes_before_quality_cost": exact_unit_ratio < 1.0,
                    "break_even_max_overfetch_at_this_k": 1.0 / (selected_fraction * pair_factor),
                })

    interesting = [r for r in rows if r["block_channels"] == 16 and r["order"] == "coactivation"]
    result = {
        "schema": "qwen4boom.channel-unit-repack-feasibility.v1",
        "status": "LOSSLESS_LAYOUT_ARITHMETIC_USING_EXISTING_DYNAMIC_SELECTION_MEASUREMENTS_NOT_RUNTIME_OR_QUALITY_PROOF",
        "inputs": {
            "channel_layout_clustering_l10": {"path": str(CLUSTER), "sha256": sha(CLUSTER), "status": cluster.get("status")},
            "h7_q3k_directio_layout": {"path": str(LAYOUT), "sha256": sha(LAYOUT), "status": layout.get("status")},
            "dynamic_mixture_error_l10": {"path": str(MIXTURE), "sha256": sha(MIXTURE), "status": mixture.get("status")},
        },
        "layout_constants": {
            "full_expert_pair_bytes": full_pair,
            "gate_up_expert_bytes": gate_up_expert,
            "down_expert_bytes": down_expert,
            "gate_up_bytes_per_intermediate_channel": gate_up_per_channel,
            "down_bytes_per_intermediate_channel": down_per_channel,
            "total_bytes_per_intermediate_channel": total_per_channel,
            "q3_data_bytes_per_16_columns_per_down_row": q3_data_bytes_per_16_per_row,
            "q3_total_bytes_per_16_columns_per_down_row": q3_total_bytes_per_16_per_row,
            "q3_metadata_bytes_per_16_columns_per_down_row": q3_metadata_bytes_per_16_per_row,
            "custom_exact_independent_unit_min_bytes_per_16_columns_per_down_row": custom_min_bytes_per_16_per_row,
            "down_metadata_format_factor": metadata_factor,
            "expert_pair_format_factor_for_independent_units": package_format_factor,
        },
        "mixture_error_context": {
            "k64_rel_mean": mixture.get("k64", {}).get("mixture_rel_mean"),
            "k128_rel_mean": mixture.get("k128", {}).get("mixture_rel_mean"),
            "k256_rel_mean": mixture.get("k256", {}).get("mixture_rel_mean"),
            "note": "layerwise mixture diagnostic only, not downstream quality proof",
        },
        "block_format_factors": block_format_factors,
        "coactivation_block16_summary": interesting,
        "all_rows": rows,
        "conclusion": {
            "k128_best_exact_unit_logical_ratio": min((r["logical_ratio_exact_independent_units"] for r in rows if r["k"] == 128 and r["block_channels"] == 16), default=None),
            "k256_best_exact_unit_logical_ratio": min((r["logical_ratio_exact_independent_units"] for r in rows if r["k"] == 256 and r["block_channels"] == 16), default=None),
            "decision": "FAIL_FOR_QUALITY_RELEVANT_K128_PLUS_AS_ORDER_OF_MAGNITUDE_BYTE_REDUCTION; K64_ONLY_MARGINAL_AND_QUALITY_BLOCKED",
        },
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"output": str(OUT), "sha256": sha(OUT)}, indent=2))


if __name__ == "__main__":
    main()
