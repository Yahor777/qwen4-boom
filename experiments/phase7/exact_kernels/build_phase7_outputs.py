#!/usr/bin/env python3
"""Build Phase 7 cache/runtime deliverables from measured kernel CSV."""
import csv, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/phase7/exact_kernels"
RESEARCH = ROOT / "research/phase7/exact_kernels"

# Phase 6 architecture constants
N_MAIN_LAYERS = 40
N_FULL_ATTN_MAIN = 10
TOP_K = 8
N_EXPERTS = 256
ATTN_KV_HEADS = 2
ATTN_HEAD_DIM = 256
INDEXER_HEAD_DIM = 128
INDEXER_KPOOL_ROW = 2
CACHE_BYTES_PER_ATTN_LAYER_TOKEN_F16 = 2 * ATTN_KV_HEADS * ATTN_HEAD_DIM * 2 + INDEXER_KPOOL_ROW * INDEXER_HEAD_DIM * 2
GDN_STATE_RESIDENT_BYTES = 30 * 128 * 128 * 32 * 4
DENSE_WEIGHT_BYTES = 1_569_460_736
MODEL_RESIDENT_BYTES = 9_790_135_504  # Phase 6 projected MTP multimodal artifact; quality not established
QMOE_MAIN_BYTES = 3_653_793_520  # Phase 6 projected main routed experts at measured layer10 rate
RX570_VRAM = 8 * 1024**3
TARGET_RAM = 24 * 1024**3
STRICT_VRAM = 3 * 1024**3
STRICT_RAM = 2 * 1024**3

COMPONENT_DEPENDENCIES = {
    "cpu_expert_weight_or_compute_s": {
        "dependencies": ["router decisions", "activation vector", "expert weights resident in host memory"],
        "evidence": "MEASURED VM kernel scaling after substitution; synthetic control, not Ryzen evidence",
        "bandwidth_assumptions": "compressed QMoE expert payload plus activation operand loads; no hardware-counter measurement",
    },
    "gdn_recurrent_state_rw_s": {
        "dependencies": ["GDN recurrent state residency", "host/device memory placement"],
        "evidence": "ANALYTICAL PR20 sensitivity",
        "bandwidth_assumptions": "state read+write charged once per verification step at sensitive memory bandwidth",
    },
    "gpu_dense_weight_or_compute_s": {
        "dependencies": ["dense weights resident in VRAM", "RX570-compatible quantized dense kernels"],
        "evidence": "ANALYTICAL PR20 sensitivity; RX570 execution not measured",
        "bandwidth_assumptions": "145.6 GB/s sensitive RX570 bandwidth or compute roof, whichever is larger",
    },
    "mtp_catchup_attention_s": {
        "dependencies": ["target verification output rows", "MTP cache catch-up", "KV/indexer cache placement"],
        "evidence": "ANALYTICAL PR20 sensitivity",
        "bandwidth_assumptions": "cache traffic at 145.6 GB/s plus PCIe terms when offloaded",
    },
    "mtp_catchup_weight_s": {
        "dependencies": ["accepted verification rows", "MTP nonexpert weights", "dense weight residency"],
        "evidence": "ANALYTICAL PR20 sensitivity",
        "bandwidth_assumptions": "reused dense/lm_head weights are not double-counted where PR20 marks reuse",
    },
    "mtp_draft_attention_s": {
        "dependencies": ["sequential draft proposals", "draft KV/indexer cache"],
        "evidence": "ANALYTICAL PR20 sensitivity",
        "bandwidth_assumptions": "draft attention traffic at sensitive device bandwidth",
    },
    "mtp_draft_weight_s": {
        "dependencies": ["sequential draft proposals", "MTP draft weights", "dense weight residency"],
        "evidence": "ANALYTICAL PR20 sensitivity",
        "bandwidth_assumptions": "draft weight reads at 145.6 GB/s; lm_head reuse rules inherited from PR20",
    },
    "qsa_indexer_and_selected_kv_s": {
        "dependencies": ["pooled indexer keys", "top-k selected KV", "context length", "cache placement"],
        "evidence": "ANALYTICAL PR20 sensitivity; fused F16 indexer not measured on Vulkan",
        "bandwidth_assumptions": "current F32-materialized pooled-key traffic; PCIe added for offloaded cache scenarios",
    },
}


def load_measurement_metadata():
    path = OUT / "KERNEL_BENCHMARK.csv.meta.json"
    if not path.exists():
        raise RuntimeError(
            f"missing {path}: copy KERNEL_BENCHMARK.csv together with the .meta.json sidecar "
            "produced by qmoe_kernel_benchmark; refusing to invent measurement provenance"
        )
    return json.loads(path.read_text())

def load_rows():
    with (OUT / "KERNEL_BENCHMARK.csv").open() as f:
        return list(csv.DictReader(f))


def find(rows, kernel, threads, batch):
    return next(r for r in rows if r["kernel_id"] == kernel and int(r["threads"]) == threads and int(r["batch_size"]) == batch)


def unique_experts_random(batch):
    return N_EXPERTS * (1.0 - (1.0 - TOP_K / N_EXPERTS) ** batch)


def cache_budget():
    rows = []
    contexts = [8192, 131072, 1048576]
    types = [("f16", 1.0, "exact_storage_baseline"), ("q8_0_approx", 0.5, "approximate_not_lossless"), ("q4_0_approx", 0.25, "approximate_not_lossless")]
    for ctx in contexts:
        for typ, scale, label in types:
            main = round(ctx * N_FULL_ATTN_MAIN * CACHE_BYTES_PER_ATTN_LAYER_TOKEN_F16 * scale)
            mtp = round(ctx * CACHE_BYTES_PER_ATTN_LAYER_TOKEN_F16 * scale)
            state = GDN_STATE_RESIDENT_BYTES
            metadata = 4096
            total = main + mtp + state + metadata
            for profile, vram, ram in [("target", RX570_VRAM, TARGET_RAM), ("strict", STRICT_VRAM, STRICT_RAM)]:
                # Complete projected multimodal+MTP model residency is included in placement to make the constraint visible.
                resident = total + MODEL_RESIDENT_BYTES
                if resident <= vram:
                    gpu, host, disk = resident, 0, 0
                elif resident <= vram + ram:
                    gpu = min(resident, vram)
                    host = resident - gpu
                    disk = 0
                else:
                    gpu = vram
                    host = ram
                    disk = resident - gpu - host
                rows.append({
                    "context": ctx,
                    "cache_type": f"{typ}_{profile}",
                    "main_bytes": main,
                    "mtp_bytes": mtp,
                    "state_bytes": state,
                    "metadata_bytes": metadata,
                    "host_bytes": host,
                    "gpu_bytes": gpu,
                    "disk_bytes": disk,
                })
    with (OUT / "CACHE_BUDGET.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def runtime_components():
    rows = load_rows()
    def ns(kernel, threads, batch):
        return int(find(rows, kernel, threads, batch)["median_ns"])

    meta = load_measurement_metadata()
    shapes = {r["matrix_shape"] for r in rows}
    if len(shapes) != 1 or next(iter(shapes)) != meta.get("matrix_shape"):
        raise RuntimeError(f"CSV shapes {sorted(shapes)} do not match metadata shape {meta.get('matrix_shape')}")
    measured = {
        "hardware": meta.get("hardware", "unknown") + "; not Ryzen 5 5600 and not RX570 evidence unless the sidecar explicitly says so",
        "matrix_shape": meta.get("matrix_shape", "unknown") + " representative projection, synthetic QMoE zero fraction 0.8752225575347742",
        "measurement_metadata": meta,
        "kernels": {},
    }
    for kid in sorted({r["kernel_id"] for r in rows if r["kernel_id"].endswith("warm")}):
        measured["kernels"][kid] = {
            str(b): {str(t): ns(kid, t, b) for t in [1,2,4,6]} for b in [1,2,4,8]
        }

    # Use warm 6-thread measurements as the least noisy VM configuration. Batch-1 expert use is
    # the random-routing approximation because batch-3 verification has mean multiplicity near 1.
    qmoe_b1 = ns("qmoe_rowdecode_avx2_warm", 6, 1) / 1e9
    qmoe_b8 = ns("qmoe_rowdecode_avx2_warm", 6, 8) / 1e9
    qmoe_strict2_b1 = ns("qmoe_rowdecode_avx2_warm", 2, 1) / 1e9
    dense_gpu_s = DENSE_WEIGHT_BYTES / 145.6e9

    u1 = unique_experts_random(1)
    u3 = unique_experts_random(3)
    normal_expert_projections = N_MAIN_LAYERS * TOP_K * 3
    mtp_unique_projections = N_MAIN_LAYERS * u3 * 3
    normal_expert_s = normal_expert_projections * qmoe_b1
    mtp_expert_s = mtp_unique_projections * qmoe_b1
    draft_projection_count = 2 * TOP_K * 3
    catchup_projection_count = u3 * 3
    mtp_extra_expert_s = (draft_projection_count + catchup_projection_count) * qmoe_b1

    # Substitute the measured main routed-expert kernel into every PR20 schedule scenario.
    # Other components remain PR20 analytical sensitivity terms because this VM cannot measure RX570.
    phase6_path = ROOT / "research/phase6/hardware_codesign/LATENCY_MODEL.json"
    substituted_scenarios = []
    if phase6_path.exists():
        phase6 = json.loads(phase6_path.read_text())
        for scen in phase6["scenarios"]:
            n = int(scen["verify_batch_positions"])
            u = unique_experts_random(n)
            measured_cpu = N_MAIN_LAYERS * u * 3 * qmoe_b1
            parts = dict(scen["optimistic_component_seconds"])
            old_cpu = parts["cpu_expert_weight_or_compute_s"]
            parts["cpu_expert_weight_or_compute_s"] = measured_cpu
            serialized = sum(parts.values())
            overlap = max(parts.values())
            accepted = float(scen["accepted_tokens_per_verification_step_assumed"])
            substituted_scenarios.append({
                "name": scen["name"],
                "context_tokens": scen["context_tokens"],
                "verify_batch_positions": n,
                "accepted_tokens_per_verification_step_assumed": accepted,
                "cache_assumed_offloaded_over_pcie": scen["cache_assumed_offloaded_over_pcie"],
                "traffic_bytes_per_verification_step": scen["traffic_bytes_per_verification_step"],
                "optimistic_component_seconds_after_substitution": parts,
                "component_dependencies": {
                    key: COMPONENT_DEPENDENCIES.get(key, {
                        "dependencies": ["unspecified PR20 component"],
                        "evidence": "ANALYTICAL PR20 sensitivity",
                        "bandwidth_assumptions": "inherited from PR20",
                    }) for key in parts
                },
                "pr20_cpu_expert_weight_or_compute_s": old_cpu,
                "measured_main_routed_expert_cpu_s": measured_cpu,
                "measured_kernel_scope": "batch-1 QMoE rowdecode AVX2 per unique expert projection; correlated routing or batching could reduce this, but is unmeasured",
                "serialized_component_estimate_s_per_step": serialized,
                "ideal_overlap_envelope_s_per_step": overlap,
                "serialized_estimate_accepted_tok_per_s": accepted / serialized,
                "ideal_overlap_envelope_accepted_tok_per_s": accepted / overlap,
            })

    components = {
        "evidence_labels": {
            "kernel_times": "MEASURED on VM with synthetic QMoE-distribution controls; not target-hardware measurement",
            "expert_projection_scaling": "PROJECTED by multiplying one representative projection time by projection count",
            "gpu_dense_and_cache": "ANALYTICAL sensitivity assumptions inherited from PR20",
            "target_rx570": "BLOCKED: no Vulkan/GPU device on this VM",
        },
        "hardware": measured["hardware"],
        "measurement_scope": measured["matrix_shape"],
        "selected_kernel_medians_seconds": {
            "qmoe_rowdecode_avx2_b1_t6_warm": qmoe_b1,
            "qmoe_rowdecode_avx2_b8_t6_warm": qmoe_b8,
        },
        "execution_components": [
            {
                "component": "normal_batch1_main_routed_experts_qmoe_rowdecode_avx2",
                "dependencies": ["router output", "x activation", "expert weights resident"],
                "projection_count": normal_expert_projections,
                "measured_projection_time_s": qmoe_b1,
                "projected_component_s": normal_expert_s,
                "bandwidth_assumptions": "compressed weights mostly cache/DRAM resident; exact placement not measured",
            },
            {
                "component": "mtp_batch3_unique_main_routed_experts_qmoe_rowdecode_avx2",
                "dependencies": ["router output for verification batch", "CPU expert execution", "GPU dense verification"],
                "projection_count": mtp_unique_projections,
                "measured_projection_time_s": qmoe_b1,
                "projected_component_s": mtp_expert_s,
                "bandwidth_assumptions": "random unique expert model inherited from PR20; real routing correlation may reduce count",
            },
            {
                "component": "pessimistic_cpu_placement_mtp_draft_and_catchup_routed_expert_projections",
                "dependencies": ["target verification output rows", "draft cache catch-up", "sequential draft proposals"],
                "projection_count": draft_projection_count + catchup_projection_count,
                "measured_projection_time_s": qmoe_b1,
                "projected_component_s": mtp_extra_expert_s,
                "bandwidth_assumptions": "lm_head and nonexpert MTP weights charged separately in PR20",
            },
            {
                "component": "gpu_dense_weight_read_pr20_sensitivity",
                "dependencies": ["dense weights resident in VRAM", "RX570 memory bandwidth"],
                "projected_component_s": dense_gpu_s,
                "bandwidth_assumptions": "145.6 GB/s sensitive RX570 bandwidth, not measured here",
            },
        ],
        "derived_accepted_token_upper_views": {
            "normal_batch1_expert_kernel_only_tok_per_s": 1.0 / normal_expert_s,
            "mtp_batch3_main_unique_expert_kernel_only_accepted_tok_per_s_at_1.35": 1.35 / mtp_expert_s,
            "mtp_batch3_if_draft_catchup_experts_also_cpu_accepted_tok_per_s_at_1.35": 1.35 / (mtp_expert_s + mtp_extra_expert_s),
            "mtp_expert_placement_note": "The first MTP view matches the PR20 capacity layout in which the single MTP layer is GPU-resident; the second is a pessimistic CPU-placement sensitivity, not the substituted PR20 schedule.",
            "interpretation": "These are expert-kernel-only lower/upper views before dense GPU, attention, KV, GDN state, synchronization, PCIe and lm_head; they are not full-model predictions.",
        },
        "pr20_schedule_with_measured_main_expert_cpu": {
            "method": "replace only cpu_expert_weight_or_compute_s in PR20 scenarios with measured QMoE rowdecode AVX2 projection scaling; all attention/KV/indexer/GDN/MTP/dense/PCIe terms remain PR20 analytical sensitivities",
            "scenarios": substituted_scenarios,
        },
        "strict_profile_analysis": {
            "profile": "RAM<=2GiB, VRAM<=3GiB, CPU<=2 physical cores, SSD<=100MB/s, context 128K-1M",
            "measured_kernel_scope": "warm batch-1 qmoe_rowdecode_avx2 at 2 VM threads; not strict target hardware",
            "measured_projection_time_s": qmoe_strict2_b1,
            "normal_batch1_expert_kernel_only_s_per_token": normal_expert_projections * qmoe_strict2_b1,
            "normal_batch1_expert_kernel_only_tok_per_s": 1.0 / (normal_expert_projections * qmoe_strict2_b1),
            "expert_weight_bytes_per_normal_token_at_top8": QMOE_MAIN_BYTES * TOP_K / N_EXPERTS,
            "ssd100mbps_expert_streaming_only_s_per_token": (QMOE_MAIN_BYTES * TOP_K / N_EXPERTS) / 100e6,
            "ssd100mbps_expert_streaming_only_tok_per_s": 100e6 / (QMOE_MAIN_BYTES * TOP_K / N_EXPERTS),
            "memory_verdict": "complete projected model cannot fit strict RAM+VRAM; strict f16 128K/1M cache rows spill heavily to disk even before OS/runtime overhead",
        },
        "memory_residency": {
            "source": "CACHE_BUDGET.csv",
            "model_resident_bytes_multimodal_mtp_projected": MODEL_RESIDENT_BYTES,
            "note": "host/gpu/disk placement is a byte-capacity budget, not a proven tensor placement schedule",
        },
        "speculative_acceptance": {
            "values_are_assumptions_not_measurements": [1.0, 1.35, 1.5],
            "bitwise_exactness": "batched verification can alter FP accumulation order at near ties; strict deterministic kernels are unproven",
        },
        "measured_kernel_matrix": measured["kernels"],
    }
    (OUT / "RUNTIME_COMPONENTS.json").write_text(json.dumps(components, indent=2))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    RESEARCH.mkdir(parents=True, exist_ok=True)
    cache_budget()
    runtime_components()
    print("wrote", OUT / "CACHE_BUDGET.csv", OUT / "RUNTIME_COMPONENTS.json")

if __name__ == "__main__":
    main()
