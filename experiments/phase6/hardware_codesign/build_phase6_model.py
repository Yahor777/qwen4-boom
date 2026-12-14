"""Build Phase 6 exact byte budgets and execution/latency model.

Storage inputs are measured GGUF/header facts plus a layer-10 measured QMoE
rate. Full-model QMoE storage is therefore PROJECTED, not measured. Latency
numbers are analytic schedule bounds/estimates, never target-hardware measurements.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research/phase6/hardware_codesign"

TARGET_BYTES = 10_000_000_000

# Exact measured/projectable storage inputs.
MAIN_EXPERT_PARAMS = 32_212_254_720
LAYER10_EXPERT_PARAMS = 805_306_368
LAYER10_QMOE_TOTAL_BITS = 730_758_704  # measured on layer 10, PR #17
QMOE_MAIN_BYTES = LAYER10_QMOE_TOTAL_BITS * (MAIN_EXPERT_PARAMS // LAYER10_EXPERT_PARAMS) // 8
UNSLOTH_METADATA_BYTES = 11_006_560
UNSLOTH_NONEXPERT_WITH_MTP_BYTES = 2_342_317_568
UNSLOTH_NONEXPERT_NO_MTP_BYTES = 1_855_525_376
MTP_BYTES = UNSLOTH_NONEXPERT_WITH_MTP_BYTES - UNSLOTH_NONEXPERT_NO_MTP_BYTES
SCALAR1_PLE_BYTES = 2_880_064_576
RANK16_COMPENSATION_BYTES = 131_136  # embed_lowrank16_row evaluated accounting
SCALAR1_RANK16_PLE_BYTES = SCALAR1_PLE_BYTES + RANK16_COMPENSATION_BYTES
VISION_BF16_BYTES = 902_822_144
TOKENIZER_AND_GGUF_METADATA_INCLUDED = UNSLOTH_METADATA_BYTES

# Runtime architecture facts measured from the UD-IQ1_S GGUF header.
N_MAIN_LAYERS = 40
N_FULL_ATTN_MAIN = 10
N_MTP_ATTN = 1
N_EXPERTS = 256
TOP_K = 8
EXPERT_BYTES_PER_LAYER_EXPERT_QMOE = QMOE_MAIN_BYTES / (N_MAIN_LAYERS * N_EXPERTS)
DENSE_WEIGHT_BYTES = 1_569_460_736  # Unsloth UD-IQ1_S non-expert dense tensors, excluding token embedding/MTP
DENSE_GFLOP_PER_TOKEN = 4.63358592
EXPERT_GFLOP_PER_TOKEN = 2.01326592
MTP_ROUTED_EXPERT_BYTES = 452_984_832
MTP_OTHER_BYTES = 33_807_360
MTP_ACTIVE_EXPERT_BYTES_PER_DRAFT = MTP_ROUTED_EXPERT_BYTES * TOP_K // N_EXPERTS
LM_HEAD_OUTPUT_WEIGHT_BYTES = 286_064_640
assert MTP_ROUTED_EXPERT_BYTES + MTP_OTHER_BYTES == MTP_BYTES

# GGUF/runtime facts from llama.cpp qwen4exp.cpp and header metadata.
ATTN_KV_HEADS = 2
ATTN_HEAD_DIM = 256
INDEXER_HEAD_DIM = 128
INDEXER_KPOOL_ROW = 2  # raw key | pooled key
INDEXER_TOP_K = 2048
INDEXER_COMPRESS_RATIO = 4
CACHE_BYTES_PER_ATTN_LAYER_TOKEN_F16 = (
    2 * ATTN_KV_HEADS * ATTN_HEAD_DIM * 2 + INDEXER_KPOOL_ROW * INDEXER_HEAD_DIM * 2
)
GDN_STATE_BYTES_READ_WRITE_PER_TOKEN = 30 * 128 * 128 * 32 * 4 * 2
PLE_LOOKUP_LOGICAL_BYTES_PER_TOKEN = 16 * 18
PLE_RANDOM_PAGE_AMPLIFICATION_BYTES_PER_TOKEN = 16 * 4096

# Hardware constants are optimistic analytical assumptions, not measurements.
RX570 = {
    "memory_bandwidth_bytes_per_s_peak": 224e9,
    "memory_bandwidth_bytes_per_s_sensitive": 0.65 * 224e9,
    "fp32_flops_per_s_peak": 5.1e12,
    "fp32_flops_per_s_sensitive": 0.50 * 5.1e12,
    "vram_bytes": 8 * 1024**3,
    "pcie_gen3_x16_theoretical_bytes_per_s": 15.754e9,
    "pcie_sensitive_bytes_per_s": 0.65 * 15.754e9,
}
RYZEN = {
    "dram_bytes_per_s_theoretical": 51.2e9,
    "dram_bytes_per_s_sensitive": 0.50 * 42e9,
    "fp32_flops_per_s_ideal": 672e9,
    "fp32_flops_per_s_sensitive": 0.50 * 672e9,
}
RAM_BYTES_TARGET = 24 * 1024**3
STRICT = {
    "ram_bytes": 2 * 1024**3,
    "vram_bytes": 3 * 1024**3,
    "cpu_cores": 2,
    "ssd_bytes_per_s": 100e6,
    "fp32_flops_per_s_ideal_2core": 224e9,
}


def cache_bytes(context: int, mtp: bool) -> dict[str, int]:
    layers = N_FULL_ATTN_MAIN + (N_MTP_ATTN if mtp else 0)
    per_token = layers * CACHE_BYTES_PER_ATTN_LAYER_TOKEN_F16
    return {
        "attention_layers_including_mtp" if mtp else "attention_layers_main_only": layers,
        "cache_bytes_per_token_f16_including_indexer": per_token,
        "cache_bytes_total_f16_including_indexer": per_token * context,
    }


def unique_experts_random(batch: int) -> float:
    # Analytical independence case. Real routing is correlated; this is not a measured routing model.
    return N_EXPERTS * (1.0 - (1.0 - TOP_K / N_EXPERTS) ** batch)


def scenario(context: int, verify_batch: int, accepted_per_step: float, cache_on_pcie: bool, mtp: bool = True) -> dict[str, float | int | bool]:
    """Return a simple serialized component schedule.

    Each component time is already optimistic. The sum is a conservative serialized
    estimate; max() is the ideal-overlap lower envelope. Real execution can be worse
    than both because of dependencies, synchronization and imperfect kernels.
    """
    n = verify_batch
    # ggml_get_rows materializes pooled F16 cache keys into an F32 buffer before
    # lightning_indexer scans that buffer. Charge cache read + F32 gather write + F32 scan read.
    indexer_pooled_key_bytes = INDEXER_HEAD_DIM * 2 + INDEXER_HEAD_DIM * 4 + INDEXER_HEAD_DIM * 4
    scan_per_position_layer = ((context + INDEXER_COMPRESS_RATIO - 1) // INDEXER_COMPRESS_RATIO) * indexer_pooled_key_bytes
    selected = min(INDEXER_TOP_K + INDEXER_COMPRESS_RATIO - 1, context)
    selected_per_position_layer = selected * 2 * ATTN_KV_HEADS * ATTN_HEAD_DIM * 2
    # The pinned Vulkan lightning-indexer kernel stages each key tile once for up to
    # eight query tokens (BT=8), so indexer cache traffic scales with token tiles,
    # not independently with every verification position.
    indexer_token_tiles = (n + 7) // 8
    idx_scan = indexer_token_tiles * N_FULL_ATTN_MAIN * scan_per_position_layer
    qsa_selected = n * N_FULL_ATTN_MAIN * selected_per_position_layer
    attn_bytes = idx_scan + qsa_selected
    draft_steps = max(0, n - 1) if mtp else 0
    draft_idx_scan = draft_steps * scan_per_position_layer
    draft_qsa_selected = draft_steps * selected_per_position_layer
    draft_attn_bytes = draft_idx_scan + draft_qsa_selected
    # The MTP catch-up hook decodes the accepted target batch through the draft layer
    # to refresh the separate draft cache. It can batch dense/nonexpert weights once,
    # but routed experts remain position-dependent.
    catchup_idx_scan = indexer_token_tiles * scan_per_position_layer if mtp else 0
    catchup_qsa_selected = n * selected_per_position_layer if mtp else 0
    catchup_attn_bytes = catchup_idx_scan + catchup_qsa_selected
    attn_bw = RX570["pcie_sensitive_bytes_per_s"] if cache_on_pcie else RX570["memory_bandwidth_bytes_per_s_sensitive"]

    u = unique_experts_random(n)
    expert_bytes = u * EXPERT_BYTES_PER_LAYER_EXPERT_QMOE * N_MAIN_LAYERS
    gpu_dense_time = max(
        DENSE_WEIGHT_BYTES / RX570["memory_bandwidth_bytes_per_s_sensitive"],
        n * DENSE_GFLOP_PER_TOKEN * 1e9 / RX570["fp32_flops_per_s_sensitive"],
    )
    cpu_expert_time = max(
        expert_bytes / RYZEN["dram_bytes_per_s_sensitive"],
        n * EXPERT_GFLOP_PER_TOKEN * 1e9 / RYZEN["fp32_flops_per_s_sensitive"],
    )
    # External recurrent-state memory traffic is charged once per sequence/layer batch.
    # The pinned ggml graph receives one input state and copies back one final state;
    # positions inside a verification batch are carried inside the kernel. Rollback/replay
    # can add acceptance-dependent traffic, so this is an optimistic external-memory term.
    gdn_state_bytes = GDN_STATE_BYTES_READ_WRITE_PER_TOKEN
    gdn_state_time = gdn_state_bytes / RX570["memory_bandwidth_bytes_per_s_sensitive"]
    attn_time = attn_bytes / attn_bw
    draft_attn_time = draft_attn_bytes / attn_bw
    catchup_attn_time = catchup_attn_bytes / attn_bw
    draft_weight_bytes = draft_steps * (MTP_OTHER_BYTES + MTP_ACTIVE_EXPERT_BYTES_PER_DRAFT + LM_HEAD_OUTPUT_WEIGHT_BYTES) if mtp else 0
    draft_time = draft_weight_bytes / RX570["memory_bandwidth_bytes_per_s_sensitive"]
    catchup_expert_bytes = u * MTP_ROUTED_EXPERT_BYTES / N_EXPERTS if mtp else 0
    catchup_weight_bytes = (MTP_OTHER_BYTES + catchup_expert_bytes) if mtp else 0
    catchup_weight_time = catchup_weight_bytes / RX570["memory_bandwidth_bytes_per_s_sensitive"]

    parts = {
        "gpu_dense_weight_or_compute_s": gpu_dense_time,
        "cpu_expert_weight_or_compute_s": cpu_expert_time,
        "gdn_recurrent_state_rw_s": gdn_state_time,
        "qsa_indexer_and_selected_kv_s": attn_time,
        "mtp_draft_attention_s": draft_attn_time,
        "mtp_draft_weight_s": draft_time,
        "mtp_catchup_attention_s": catchup_attn_time,
        "mtp_catchup_weight_s": catchup_weight_time,
    }
    serialized = sum(parts.values())
    overlap = max(parts.values())
    return {
        "context_tokens": context,
        "verify_batch_positions": n,
        "accepted_tokens_per_verification_step_assumed": accepted_per_step,
        "cache_assumed_offloaded_over_pcie": cache_on_pcie,
        "random_unique_experts_per_layer": u,
        "traffic_bytes_per_verification_step": {
            "dense_weights": DENSE_WEIGHT_BYTES,
            "expert_weights_random_unique": expert_bytes,
            "gdn_state_read_write_external_once_per_step": gdn_state_bytes,
            "qsa_indexer_scan": idx_scan,
            "qsa_selected_kv": qsa_selected,
            "mtp_draft_indexer_scan": draft_idx_scan,
            "mtp_draft_selected_kv": draft_qsa_selected,
            "mtp_draft_weights_including_reused_lm_head": draft_weight_bytes,
            "mtp_catchup_indexer_scan": catchup_idx_scan,
            "mtp_catchup_selected_kv": catchup_qsa_selected,
            "mtp_catchup_weights_excluding_lm_head": catchup_weight_bytes,
        },
        "optimistic_component_seconds": parts,
        "serialized_component_estimate_s_per_step": serialized,
        "ideal_overlap_envelope_s_per_step": overlap,
        "serialized_estimate_accepted_tok_per_s": accepted_per_step / serialized,
        "ideal_overlap_envelope_accepted_tok_per_s": accepted_per_step / overlap,
    }


def budget_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []

    def add(name: str, mtp: bool, vision: bool, evidence: str, quality: str) -> None:
        nonexpert = UNSLOTH_NONEXPERT_WITH_MTP_BYTES if mtp else UNSLOTH_NONEXPERT_NO_MTP_BYTES
        core = QMOE_MAIN_BYTES + nonexpert + UNSLOTH_METADATA_BYTES
        text = core + SCALAR1_RANK16_PLE_BYTES
        total = text + (VISION_BF16_BYTES if vision else 0)
        rows.append({
            "configuration": name,
            "evidence_type": evidence,
            "quality_evidence": quality,
            "qmoe_main_experts_projected_bytes": QMOE_MAIN_BYTES,
            "unsloth_nonexpert_bytes": nonexpert,
            "gguf_tokenizer_metadata_alignment_bytes": UNSLOTH_METADATA_BYTES,
            "scalar1_rank16_ple_bytes": SCALAR1_RANK16_PLE_BYTES,
            "text_only_total_bytes": text,
            "vision_bytes": VISION_BF16_BYTES if vision else 0,
            "multimodal_total_bytes": total,
            "margin_to_10gb_bytes": TARGET_BYTES - total,
            "fits_10gb": total <= TARGET_BYTES,
            "mtp_included": mtp,
            "vision_included": vision,
        })

    common_quality = (
        "NONE for this combination. PR #17 layer10 QMoE storage is measured but routed quality is catastrophic; "
        "PR #19 Scalar1+rank16 has only weak local compensation evidence and no end-to-end KLD/PPL."
    )
    evidence = "PROJECTED_STORAGE: exact layer10 QMoE rate scaled by exactly 40 layers; Unsloth/PLE/vision artifact bytes measured"
    add("projected_qmoe0.907429_unsloth_core_scalar1_rank16_mtp_text", True, False, evidence, common_quality)
    add("projected_qmoe0.907429_unsloth_core_scalar1_rank16_mtp_multimodal", True, True, evidence, common_quality)
    add("projected_qmoe0.907429_unsloth_core_scalar1_rank16_no_mtp_text", False, False, evidence, common_quality)
    add("projected_qmoe0.907429_unsloth_core_scalar1_rank16_no_mtp_multimodal", False, True, evidence, common_quality)
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = budget_rows()
    fields = list(rows[0])
    with (OUT / "GLOBAL_BUDGET.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    contexts = [8192, 131072, 1_048_576]
    cache = {str(c): {"no_mtp": cache_bytes(c, False), "with_mtp": cache_bytes(c, True)} for c in contexts}
    scenarios = []
    for c in [8192, 131072, 1_048_576]:
        for pcie in [False, True]:
            scenarios.append({**scenario(c, 1, 1.0, pcie, mtp=False), "name": f"normal_ctx{c}_pcie{int(pcie)}"})
            scenarios.append({**scenario(c, 3, 1.35, pcie), "name": f"mtp_b3_a1.35_ctx{c}_pcie{int(pcie)}"})
            scenarios.append({**scenario(c, 4, 1.50, pcie), "name": f"mtp_b4_a1.50_ctx{c}_pcie{int(pcie)}"})

    model = {
        "evidence_type": "ANALYTICAL_EXECUTION_SCHEDULE; no RX570 measurement on this VM",
        "storage_inputs": {
            "qmoe_layer10_measured_bits": LAYER10_QMOE_TOTAL_BITS,
            "qmoe_layer10_params": LAYER10_EXPERT_PARAMS,
            "qmoe_main_projected_bytes_exact_scaling": QMOE_MAIN_BYTES,
            "unsloth_nonexpert_with_mtp_bytes": UNSLOTH_NONEXPERT_WITH_MTP_BYTES,
            "unsloth_nonexpert_no_mtp_bytes": UNSLOTH_NONEXPERT_NO_MTP_BYTES,
            "scalar1_rank16_ple_bytes": SCALAR1_RANK16_PLE_BYTES,
            "vision_bf16_bytes": VISION_BF16_BYTES,
        },
        "architecture_facts": {
            "main_layers": N_MAIN_LAYERS,
            "gated_deltanet_layers": 30,
            "sparse_attention_main_layers": N_FULL_ATTN_MAIN,
            "mtp_attention_layers": N_MTP_ATTN,
            "experts_per_layer": N_EXPERTS,
            "top_k": TOP_K,
            "attention_kv_heads": ATTN_KV_HEADS,
            "attention_head_dim": ATTN_HEAD_DIM,
            "indexer_head_dim": INDEXER_HEAD_DIM,
            "indexer_top_k": INDEXER_TOP_K,
            "indexer_compress_ratio": INDEXER_COMPRESS_RATIO,
            "indexer_kpool_row": INDEXER_KPOOL_ROW,
            "cache_bytes_per_attention_layer_token_f16": CACHE_BYTES_PER_ATTN_LAYER_TOKEN_F16,
            "gdn_state_read_write_bytes_per_token_lower_bound": GDN_STATE_BYTES_READ_WRITE_PER_TOKEN,
            "ple_logical_lookup_bytes_per_token": PLE_LOOKUP_LOGICAL_BYTES_PER_TOKEN,
            "ple_random_page_amplification_bytes_per_token_conservative": PLE_RANDOM_PAGE_AMPLIFICATION_BYTES_PER_TOKEN,
        },
        "hardware_assumptions": {"rx570": RX570, "ryzen5600": RYZEN, "target_ram_bytes": RAM_BYTES_TARGET, "strict": STRICT},
        "cache_memory": cache,
        "scenarios": scenarios,
        "hard_memory_constraints": {
            "target_1m_cache_alone_with_mtp_bytes": cache["1048576"]["with_mtp"]["cache_bytes_total_f16_including_indexer"],
            "target_24gib_ram_bytes": RAM_BYTES_TARGET,
            "target_1m_cache_alone_exceeds_24gib_ram": cache["1048576"]["with_mtp"]["cache_bytes_total_f16_including_indexer"] > RAM_BYTES_TARGET,
            "strict_128k_cache_with_mtp_bytes": cache["131072"]["with_mtp"]["cache_bytes_total_f16_including_indexer"],
            "strict_128k_cache_alone_exceeds_2gib": cache["131072"]["with_mtp"]["cache_bytes_total_f16_including_indexer"] > STRICT["ram_bytes"],
        },
        "interpretation": {
            "serialized_estimate": "sum of optimistic component times; useful bottleneck decomposition, not a prediction of achievable throughput",
            "ideal_overlap_envelope": "max of optimistic component times; an unattainable upper-envelope when dependencies serialize",
            "gdn_state_batch_model": "one external state read+write per sequence/layer verification step, following the pinned ggml graph; rollback/replay can add traffic",
            "indexer_batch_model": "pooled indexer keys are charged once per eight verification positions per layer, following the pinned Vulkan lightning-indexer BT=8 tiling; each pooled key is charged as F16 cache read + F32 gather write + F32 scan read because ggml_get_rows materializes F32",
            "random_unique_experts": "independence model only; correlated routing can reduce expert weight traffic, adversarial routing can increase it to min(256,8n)",
        },
    }
    with (OUT / "LATENCY_MODEL.json").open("w") as handle:
        json.dump(model, handle, indent=2, sort_keys=True)

    print("QMOE_MAIN_BYTES", QMOE_MAIN_BYTES)
    for row in rows:
        print(row["configuration"], row["multimodal_total_bytes"], row["margin_to_10gb_bytes"])


if __name__ == "__main__":
    main()
