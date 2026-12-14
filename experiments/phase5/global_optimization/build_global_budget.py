"""Build Phase 5 hardware-aware rate-distortion budgets from measured GGUF headers.

Storage inputs are MEASURED remote GGUF header/file-size facts. Hardware rates are
ANALYTICAL upper bounds; external benchmark observations are labelled separately.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
INV_PATH = ROOT / "results/phase5/global_optimization/gguf_inventory.json"
RAW_PATH = ROOT / "results/phase5/global_optimization/gguf_tensor_allocation_raw.csv"
OUT = ROOT / "research/phase5/global_optimization"

TARGET_BYTES = 10_000_000_000
PLE_ROWS = 160_003_584
PLE_DIM = 128
PLE_LOOKUPS_PER_TOKEN = 16
VOCAB_ROWS = 248_320
TOP_K = 8
EXPERTS = 256
ACTIVE_FRACTION = TOP_K / EXPERTS
MTP_VISION_BF16 = 902_822_144  # exact unsloth mmproj-BF16.gguf HF blob size

# Conservative analytical hardware constants. They are upper bounds, not measurements.
RX570 = {
    "gpu_peak_fp32_flops_per_s": 5.1e12,
    "gpu_memory_bandwidth_bytes_per_s": 224e9,
    "vram_bytes": 8 * 1024**3,
    "pcie_gen3_x16_theoretical_bytes_per_s": 15.754e9,
}
RYZEN5600 = {
    "cores": 6,
    "fp32_flops_per_core_cycle_avx2_fma": 32,
    "clock_hz_assumed": 3.5e9,
    "dram_theoretical_bytes_per_s": 51.2e9,
    "dram_measured_approx_bytes_per_s": 42e9,
}
RYZEN5600["peak_fp32_flops_per_s"] = (
    RYZEN5600["cores"] * RYZEN5600["fp32_flops_per_core_cycle_avx2_fma"] * RYZEN5600["clock_hz_assumed"]
)
STRICT = {
    "ram_bytes": 2 * 1024**3,
    "vram_bytes": 3 * 1024**3,
    "cpu_cores": 2,
    "ssd_bytes_per_s": 100e6,
}
STRICT["peak_fp32_flops_per_s"] = (
    STRICT["cpu_cores"] * RYZEN5600["fp32_flops_per_core_cycle_avx2_fma"] * RYZEN5600["clock_hz_assumed"]
)

QUALITY = {
    "unsloth_UD-IQ1_S": {"source": "Unsloth docs", "accuracy_percent": 89.6, "top1_agreement_percent": 80.10, "mean_kld": 0.3008, "evidence": "MEASURED_BY_VENDOR"},
    "unsloth_UD-IQ2_XXS": {"source": "Unsloth docs", "accuracy_percent": None, "top1_agreement_percent": None, "mean_kld": None, "evidence": "NO_PUBLIC_ROW_FOUND"},
    "unsloth_UD-IQ3_XXS": {"source": "Unsloth docs", "accuracy_percent": None, "top1_agreement_percent": None, "mean_kld": None, "evidence": "NO_PUBLIC_ROW_FOUND"},
    "unsloth_UD-Q4_K_XL": {"source": "Unsloth docs", "accuracy_percent": 95.0, "top1_agreement_percent": 93.20, "mean_kld": 0.0375, "evidence": "MEASURED_BY_VENDOR"},
    "gsq_rco_IQ2_S": {"source": "ISTA-DASLab model card", "task_recovery_percent": 95.3, "evidence": "MEASURED_BY_AUTHORS"},
    "gsq_rco_Q2_K_XL": {"source": "ISTA-DASLab model card", "task_recovery_percent": 96.0, "evidence": "MEASURED_BY_AUTHORS"},
    "gsq_rco_IQ3_XXS": {"source": "ISTA-DASLab model card", "task_recovery_percent": 100.2, "evidence": "MEASURED_BY_AUTHORS"},
    "gsq_rco_IQ3_S": {"source": "ISTA-DASLab model card", "task_recovery_percent": 98.4, "evidence": "MEASURED_BY_AUTHORS"},
}

ENGRAM = {
    "IQ4_NL": 11_520_258_240,
    "Q5_1": 15_360_344_256,
    "Q8_0": 21_760_487_616,
    "BF16": 40_960_917_696,
    "phase4_multihash_H8_exact": 1_000_000_000,
    "none_zero": 0,
}


def load_rows() -> list[dict[str, str]]:
    with RAW_PATH.open() as handle:
        return list(csv.DictReader(handle))


def comp_maps(rows: list[dict[str, str]]) -> dict[str, dict[str, dict[str, int]]]:
    out: dict[str, dict[str, dict[str, int]]] = defaultdict(lambda: defaultdict(lambda: {"bytes": 0, "elements": 0, "tensors": 0}))
    for row in rows:
        entry = out[row["model"]][row["component"]]
        entry["bytes"] += int(row["bytes"])
        entry["elements"] += int(row["elements"])
        entry["tensors"] += 1
    return out


def model_metrics(model: str, comps: dict[str, dict[str, int]], file_size: int) -> dict[str, float | int]:
    dense_components = [
        "gated_deltanet",
        "sparse_attention",
        "hyper_connections",
        "shared_experts",
        "routers",
        "lm_head",
        "ple_projections",
        "other_core",
    ]
    dense_bytes = sum(comps.get(c, {}).get("bytes", 0) for c in dense_components)
    dense_matrix_elements = sum(comps.get(c, {}).get("elements", 0) for c in dense_components)
    routed_bytes = comps["main_routed_experts"]["bytes"]
    routed_elements = comps["main_routed_experts"]["elements"]
    active_routed_bytes = routed_bytes * ACTIVE_FRACTION
    routed_active_flops = 2 * routed_elements * ACTIVE_FRACTION
    dense_flops = 2 * dense_matrix_elements
    total_flops = dense_flops + routed_active_flops
    return {
        "dense_weight_bytes_per_token": dense_bytes,
        "active_routed_bytes_per_token": active_routed_bytes,
        "normal_decode_weight_bytes_per_token": dense_bytes + active_routed_bytes,
        "dense_gflops_per_token": dense_flops / 1e9,
        "active_routed_gflops_per_token": routed_active_flops / 1e9,
        "total_linear_gflops_per_token": total_flops / 1e9,
        "file_size_gb": file_size / 1e9,
    }


def q1_gate_up_delta(rows: list[dict[str, str]], model: str) -> tuple[int, int]:
    """Return current and all-Q1_0 bytes for main gate/up expert tensors."""
    q1_tensor_bytes = (2048 * 512 * 256) * 18 // 128
    current = 0
    count = 0
    for row in rows:
        if row["model"] != model or row["component"] != "main_routed_experts":
            continue
        if ".ffn_gate_exps." in row["tensor"] or ".ffn_up_exps." in row["tensor"]:
            current += int(row["bytes"])
            count += 1
    return current, count * q1_tensor_bytes


def main() -> None:
    inventory = json.load(INV_PATH.open())["models"]
    rows = load_rows()
    components = comp_maps(rows)

    allocation_rows = []
    metrics = {}
    for model, comps in sorted(components.items()):
        file_size = inventory[model]["file_size_bytes"]
        metrics[model] = model_metrics(model, comps, file_size)
        for comp, entry in sorted(comps.items(), key=lambda kv: -kv[1]["bytes"]):
            if comp == "main_routed_experts":
                active_bytes = entry["bytes"] * ACTIVE_FRACTION
            elif comp == "token_embedding":
                active_bytes = entry["bytes"] / VOCAB_ROWS
            elif comp in {"mtp_routed_experts", "mtp_other"}:
                active_bytes = 0.0
            else:
                active_bytes = entry["bytes"]
            allocation_rows.append(
                {
                    "model": model,
                    "component": comp,
                    "tensor_count": entry["tensors"],
                    "elements": entry["elements"],
                    "storage_bytes": entry["bytes"],
                    "storage_fraction_of_file": entry["bytes"] / file_size,
                    "decode_read_bytes_per_token_no_mtp": round(active_bytes, 3),
                    "allocation_evidence": "MEASURED_REMOTE_GGUF_HEADER",
                }
            )

    # Analytical custom candidate: start from measured UD-IQ1_S allocation, force all
    # 80 main gate/up expert tensors to Q1_0, retain other tensor types unchanged.
    base = "unsloth_UD-IQ1_S"
    cur_gateup, q1_gateup = q1_gate_up_delta(rows, base)
    base_comps = {k: dict(v) for k, v in components[base].items()}
    saving = cur_gateup - q1_gateup
    custom_comps = {k: dict(v) for k, v in base_comps.items()}
    custom_comps["main_routed_experts"]["bytes"] -= saving
    custom_logical = sum(v["bytes"] for v in custom_comps.values())
    custom_file = custom_logical + inventory[base]["container_metadata_alignment_bytes"]
    custom_no_mtp_logical = sum(v["bytes"] for k, v in custom_comps.items() if not k.startswith("mtp"))
    custom_no_mtp_file = custom_no_mtp_logical + inventory[base]["container_metadata_alignment_bytes"]

    pareto_rows = []
    def add_pareto(config: str, evidence: str, quality: str, core_file: int, ple_file: int, mtp_included: bool, vision_included: bool, notes: str, model_key: str | None = None) -> None:
        total = core_file + ple_file + (MTP_VISION_BF16 if vision_included else 0)
        row = {
            "configuration": config,
            "evidence_type": evidence,
            "quality_evidence": quality,
            "core_file_bytes": core_file,
            "ple_engram_bytes": ple_file,
            "mtp_included": mtp_included,
            "vision_included": vision_included,
            "vision_bytes": MTP_VISION_BF16 if vision_included else 0,
            "total_bytes": total,
            "margin_to_10gb_bytes": TARGET_BYTES - total,
            "fits_10gb": total <= TARGET_BYTES,
            "notes": notes,
        }
        if model_key:
            row.update({k: round(v, 6) if isinstance(v, float) else v for k, v in metrics[model_key].items()})
        pareto_rows.append(row)

    for model in ["gsq_rco_IQ3_XXS", "gsq_rco_IQ2_S", "unsloth_UD-IQ1_S", "unsloth_UD-IQ2_XXS"]:
        inv = inventory[model]
        quality = json.dumps(QUALITY.get(model, {}), sort_keys=True)
        if model.startswith("gsq_rco_"):
            add_pareto(
                config=f"existing_{model}+BF16_engram+mtp",
                evidence="MEASURED_ARTIFACT_SIZE; quality external",
                quality=quality + "; measured_by_authors_with_BF16_engram",
                core_file=inv["file_size_bytes"],
                ple_file=ENGRAM["BF16"],
                mtp_included=True,
                vision_included=False,
                notes="Quality-matched complete GSQ artifact pair: the authors state that benchmark results were measured with the BF16 n-gram table.",
                model_key=model,
            )
            add_pareto(
                config=f"existing_{model}+Q8_engram+mtp_quality_not_measured",
                evidence="MEASURED_ARTIFACT_SIZE; quality NOT measured for this engram pairing",
                quality="NONE for Q8_0 engram pairing; author quality results used BF16 engram",
                core_file=inv["file_size_bytes"],
                ple_file=inv["engram_file_size_bytes"],
                mtp_included=True,
                vision_included=False,
                notes="Smaller storage point, but it must not be credited with the BF16-engram quality result.",
                model_key=model,
            )
        else:
            add_pareto(
                config=f"existing_{model}+shipped_engram+mtp",
                evidence="MEASURED_ARTIFACT_SIZE; quality external",
                quality=quality,
                core_file=inv["file_size_bytes"],
                ple_file=inv["engram_file_size_bytes"],
                mtp_included=True,
                vision_included=False,
                notes="Complete existing GGUF artifact pair; no custom compression claimed.",
                model_key=model,
            )

    add_pareto(
        "hypothetical_UD-IQ1S_all_gateup_Q1_0+1GB_PLE+MTP",
        "ANALYTICAL_FORMAT_SUBSTITUTION; no quality measurement",
        "NONE; Phase 4 compact-PLE evidence failed quality gates and Q1_0 expert quality is unknown",
        custom_file,
        ENGRAM["phase4_multihash_H8_exact"],
        True,
        False,
        "Exact byte arithmetic: replace all 80 main gate/up expert tensors by Q1_0 and use the exact 1,000,000,000-byte Phase 4 multi-hash PLE artifact. This is a rate point only, not a model-quality candidate.",
    )
    add_pareto(
        "hypothetical_UD-IQ1S_all_gateup_Q1_0+1GB_PLE_no_MTP",
        "ANALYTICAL_FORMAT_SUBSTITUTION; no quality measurement",
        "NONE; same unvalidated quality caveat",
        custom_no_mtp_file,
        ENGRAM["phase4_multihash_H8_exact"],
        False,
        False,
        "Smallest analytical variant, but removing MTP sacrifices the strongest measured runtime accelerator.",
    )

    # Fill the analytical custom rows with the joint runtime model. Quantization changes
    # bytes but not the linear-algebra operation count, so FLOPs remain those of UD-IQ1_S.
    ud = metrics[base]
    custom_active_bytes = custom_comps["main_routed_experts"]["bytes"] * ACTIVE_FRACTION
    for row in pareto_rows:
        if row["configuration"].startswith("hypothetical_UD-IQ1S_all_gateup_Q1_0"):
            row.update(
                {
                    "dense_weight_bytes_per_token": ud["dense_weight_bytes_per_token"],
                    "active_routed_bytes_per_token": custom_active_bytes,
                    "normal_decode_weight_bytes_per_token": ud["dense_weight_bytes_per_token"] + custom_active_bytes,
                    "dense_gflops_per_token": ud["dense_gflops_per_token"],
                    "active_routed_gflops_per_token": ud["active_routed_gflops_per_token"],
                    "total_linear_gflops_per_token": ud["total_linear_gflops_per_token"],
                }
            )

    # Hardware bounds for the smallest existing allocation and the analytical Q1 variant.
    dense = ud["dense_weight_bytes_per_token"]
    active_existing = ud["active_routed_bytes_per_token"]
    custom_active = custom_comps["main_routed_experts"]["bytes"] * ACTIVE_FRACTION
    routed_plus_shared_router_gflops = ud["active_routed_gflops_per_token"] + 0.25165824 + 0.04194304
    dense_bw_upper = RX570["gpu_memory_bandwidth_bytes_per_s"] / dense
    dense_bw_upper_65 = 0.65 * dense_bw_upper
    combined_bw_upper_q1 = RX570["gpu_memory_bandwidth_bytes_per_s"] / (dense + custom_active)
    cpu_expert_upper = RYZEN5600["peak_fp32_flops_per_s"] / (routed_plus_shared_router_gflops * 1e9)
    strict_cpu_expert_upper = STRICT["peak_fp32_flops_per_s"] / (routed_plus_shared_router_gflops * 1e9)
    strict_ssd_upper_from_prior = 100e6 / 59.78e6  # best optimistic 64-token Phase 2B fractional-LP traffic at 4 GiB

    hardware = {
        "evidence_type": "ANALYTICAL_UPPER_BOUNDS_PLUS_EXTERNAL_MEASURED_REFERENCES",
        "target_hardware": {
            **RX570,
            "cpu": RYZEN5600,
            "ram_bytes": 24 * 1024**3,
        },
        "strict_profile": STRICT,
        "decode_model": {
            "dense_weight_bytes_per_token_unsloth_iq1s": dense,
            "active_routed_bytes_per_token_unsloth_iq1s": active_existing,
            "active_routed_bytes_per_token_q1_hypothetical": custom_active,
            "normal_decode_weight_bytes_per_token_unsloth_iq1s": dense + active_existing,
            "normal_decode_weight_bytes_per_token_q1_hypothetical": dense + custom_active,
            "total_linear_gflops_per_token": ud["total_linear_gflops_per_token"],
            "cpu_side_routed_shared_router_gflops_per_token": routed_plus_shared_router_gflops,
            "token_embedding_logical_lookup_bytes_per_token_ud_iq1s": 1152,
            "ple_iq4_logical_lookup_bytes_per_token": PLE_LOOKUPS_PER_TOKEN * 72,
            "ple_random_read_page_amplification_bytes_per_token_conservative": PLE_LOOKUPS_PER_TOKEN * 4096,
        },
        "upper_bounds": {
            "rx570_dense_weights_only_100_percent_bw_tok_per_s": dense_bw_upper,
            "rx570_dense_weights_only_65_percent_bw_tok_per_s": dense_bw_upper_65,
            "rx570_combined_weights_q1_100_percent_bw_tok_per_s": combined_bw_upper_q1,
            "ryzen5600_cpu_expert_compute_100_percent_utilization_tok_per_s": cpu_expert_upper,
            "strict_2core_cpu_expert_compute_100_percent_utilization_tok_per_s": strict_cpu_expert_upper,
            "strict_ssd_prior_optimistic_cache_bound_tok_per_s": strict_ssd_upper_from_prior,
        },
        "unmodeled_costs_make_bounds_optimistic": [
            "KV/state traffic at 128K-1M context",
            "dequantization instructions and type conversion",
            "kernel launch, synchronization and PCIe latency",
            "router nonlinearities, sampling and tokenizer overhead",
            "OS/runtime memory allocator and page-cache interference",
            "imperfect GPU/CPU overlap",
        ],
        "external_measured_references": {
            "neuralangels_rx570_qwen36_35b_a3b": {
                "system": "RX570 8GB Vulkan/RADV, Ryzen 7 3700X, 28GB DDR4, experts in RAM",
                "decode_tok_per_s_mtp": [24.6, 27.9],
                "decode_tok_per_s_no_mtp": [17.8, 19.5],
                "context_tokens": 131072,
                "caveat": "Qwen3.6-35B-A3B, not Qwen4 and not this user's exact PC.",
            },
            "unsloth_qwen4_high_end": {
                "rtx5090_ud_q4kxl_decode_no_draft": [168.6, 174.9],
                "rtx5090_ud_q4kxl_depth1": [205.3, 224.0],
                "mtp_speedup": [1.22, 1.30],
                "caveat": "RTX 5090-class reference only; cannot be transferred to RX570.",
            },
            "ista_gsq_h200_mtp": {
                "accepted_drafted_tokens_fraction": [0.42, 0.76],
                "speedup": [0.9, 1.5],
                "caveat": "Three greedy prompts on one H200; small sample.",
            },
        },
        "conclusions": {
            "rx570_100tok_per_s": "NO-GO analytically: even the dense-path-only bandwidth ceiling is 142.7 tok/s at impossible 100% utilization and about 92.8 tok/s at 65%; CPU expert compute requires about 34% of idealized Ryzen 5600 peak before dequantization/overhead. External RX570 MoE measurement is only 24.6-27.9 tok/s.",
            "strict_profile": "NO-GO: 2-core idealized expert-only ceiling is about 97.1 tok/s at 100% utilization before all other compute, and prior optimistic SSD/cache bound is about 1.67 tok/s.",
            "storage": "A sub-10GB arithmetic rate point exists only with unvalidated Q1_0 experts plus the failed-quality 1GB PLE artifact; existing quality-measured complete artifacts are 21.27-56.50GB.",
        },
    }

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "TENSOR_ALLOCATION.csv").open("w", newline="") as handle:
        fields = ["model", "component", "tensor_count", "elements", "storage_bytes", "storage_fraction_of_file", "decode_read_bytes_per_token_no_mtp", "allocation_evidence"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(allocation_rows)

    pareto_fields = sorted({key for row in pareto_rows for key in row})
    with (OUT / "GLOBAL_PARETO.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=pareto_fields)
        writer.writeheader()
        writer.writerows(pareto_rows)

    with (OUT / "HARDWARE_BOUND.json").open("w") as handle:
        json.dump(hardware, handle, indent=2, sort_keys=True)

    print("wrote", OUT)
    for row in pareto_rows:
        print(row["configuration"], row["total_bytes"], row["margin_to_10gb_bytes"])


if __name__ == "__main__":
    main()
