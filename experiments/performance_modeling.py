#!/usr/bin/env python3
"""Generate first-order performance envelopes from measured checkpoint inventory."""

from __future__ import annotations

import json
from pathlib import Path

from qwen4boom.performance_model import RX570_POLARIS_ESTIMATE, T4_RESEARCH_ESTIMATE, TokenCost, estimate_tokens_per_second

GIB = 2**30


def cost_gpu_extreme(bytes_per_token: float, flops: float) -> TokenCost:
    return TokenCost(
        vram_bytes_per_token=0,
        ram_bytes_per_token=bytes_per_token,
        pcie_bytes_per_token=bytes_per_token,
        ssd_bytes_per_token=bytes_per_token,
        gpu_flops_per_token=flops,
        cpu_flops_per_token=0,
        kernel_launch_overhead_s=0.001,
    )


def cost_gpu_ram_resident(bytes_per_token: float, flops: float) -> TokenCost:
    return TokenCost(
        vram_bytes_per_token=0,
        ram_bytes_per_token=bytes_per_token,
        pcie_bytes_per_token=bytes_per_token,
        ssd_bytes_per_token=0,
        gpu_flops_per_token=flops,
        cpu_flops_per_token=0,
        kernel_launch_overhead_s=0.001,
    )


def cost_gpu_vram_resident(bytes_per_token: float, flops: float) -> TokenCost:
    return TokenCost(
        vram_bytes_per_token=bytes_per_token,
        ram_bytes_per_token=0,
        pcie_bytes_per_token=0,
        ssd_bytes_per_token=0,
        gpu_flops_per_token=flops,
        cpu_flops_per_token=0,
        kernel_launch_overhead_s=0.001,
    )


def cost_cpu_ram_resident(bytes_per_token: float, flops: float) -> TokenCost:
    return TokenCost(
        vram_bytes_per_token=0,
        ram_bytes_per_token=bytes_per_token,
        pcie_bytes_per_token=0,
        ssd_bytes_per_token=0,
        gpu_flops_per_token=0,
        cpu_flops_per_token=flops,
        serial_overhead_s=0.001,
    )


def main() -> None:
    inv = json.load(open("results/model_inventory.json"))
    cat = inv["by_category"]
    routed = cat["routed_experts"]["bytes"]
    shared = cat["shared_expert"]["bytes"]
    dense_recurrent = sum(cat[k]["bytes"] for k in ["full_attention", "gated_deltanet_linear_attention", "hyper_connection", "router"])
    output_head = cat["output_head"]["bytes"]
    # Text-generation active-weight traffic if all dense active weights and 8/256 routed experts are read once per token.
    active_bf16 = routed * (8 / 256) + shared + dense_recurrent + output_head
    embedding_lookup = 2048 * 2 + 16 * 128 * 2  # one token row + approximate n-gram row reads
    active_bf16 += embedding_lookup
    flops_per_token = 6.0e9  # approximately 2 FLOPs per parameter for 3B active parameters

    scenarios = []
    for name, scale, description in [
        ("bf16_exact_weights", 1.0, "exact BF16 active bytes; compression does not reduce arithmetic precision"),
        ("lossless_zstd_78_percent_before_decode", 0.78, "optimistic measured lossless byte reduction applied uniformly, but decoded weights still have BF16 compute cost"),
        ("hypothetical_4bit_active_weights", 0.25, "approximate 4-bit weights; quality not established"),
        ("hypothetical_2bit_active_weights", 0.125, "approximate 2-bit weights; quality not established"),
    ]:
        bytes_per_token = active_bf16 * scale
        pathways = {}
        for hardware_name, hw in [("rx570_target_estimate", RX570_POLARIS_ESTIMATE), ("t4_research_estimate", T4_RESEARCH_ESTIMATE)]:
            pathways[hardware_name] = {
                "gpu_extreme_ssd_streaming": estimate_tokens_per_second(hw, cost_gpu_extreme(bytes_per_token, flops_per_token)),
                "gpu_ram_resident": estimate_tokens_per_second(hw, cost_gpu_ram_resident(bytes_per_token, flops_per_token)),
                "gpu_vram_resident": estimate_tokens_per_second(hw, cost_gpu_vram_resident(bytes_per_token, flops_per_token)),
                "cpu_ram_resident": estimate_tokens_per_second(hw, cost_cpu_ram_resident(bytes_per_token, flops_per_token)),
            }
        core_text_bytes = sum(v["bytes"] for k, v in cat.items() if k not in ["vision", "mtp"])
        estimated_total_core_bytes = core_text_bytes * scale
        scenarios.append({
            "name": name,
            "description": description,
            "active_bytes_per_token": bytes_per_token,
            "active_gib_per_token": bytes_per_token / GIB,
            "estimated_total_core_text_model_gib_at_scale": estimated_total_core_bytes / GIB,
            "residency_feasibility": {
                "fits_rx570_8gib_vram": estimated_total_core_bytes < 8 * GIB,
                "fits_target_3gib_vram": estimated_total_core_bytes < 3 * GIB,
                "fits_target_2gib_ram": estimated_total_core_bytes < 2 * GIB,
                "note": "uniform scaling is only a rough bound; real formats have tensors at mixed precisions and metadata",
            },
            "assumed_flops_per_token": flops_per_token,
            "pathways": pathways,
        })

    out = {
        "method": "first-order upper-bound model; not measured end-to-end inference",
        "inventory_scope": "text generation; vision excluded; MTP excluded unless explicitly enabled; dense output head included",
        "active_bf16_bytes_per_token": active_bf16,
        "active_bf16_gib_per_token": active_bf16 / GIB,
        "components_bytes": {
            "routed_experts_total": routed,
            "routed_experts_active_8_of_256": routed * 8 / 256,
            "shared_experts": shared,
            "attention_linear_hyper_router": dense_recurrent,
            "output_head": output_head,
            "embedding_lookup_approx": embedding_lookup,
        },
        "scenarios": scenarios,
    }
    path = Path("results/performance_model.json")
    path.write_text(json.dumps(out, indent=2, sort_keys=True))
    summary = {}
    for s in scenarios:
        summary[s["name"]] = {
            mode: round(s["pathways"]["rx570_target_estimate"][mode]["tokens_per_second_upper_bound"], 3)
            for mode in s["pathways"]["rx570_target_estimate"]
        }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
