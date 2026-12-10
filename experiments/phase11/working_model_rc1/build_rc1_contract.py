#!/usr/bin/env python3
"""Generate RC1 integration contract and byte ledger from measured inventories.

This script only uses metadata already present in this repository. It does not
invent component artifacts and it marks missing/quality-failed components as
blocked.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research" / "phase11" / "working_model_rc1"
INVENTORY = ROOT / "results" / "phase10" / "dflash_integration" / "input_evidence" / "DFLASH_GGUF_METADATA_INVENTORY.json"
PHASE10_BUDGET = ROOT / "research" / "phase10" / "dflash_integration" / "GLOBAL_BUDGET.json"


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(value, f, indent=2, sort_keys=False)
        f.write("\n")


def compact_tensor(tensor):
    return {
        "name": tensor["name"],
        "dims_gguf_order": tensor["dims"],
        "type": tensor["type_name"],
        "elements": tensor["elements"],
        "payload_bytes": tensor["payload_bytes"],
    }


def main():
    inv = load_json(INVENTORY)
    phase10_budget = load_json(PHASE10_BUDGET)
    target = inv["target_unsloth_ud_iq1_s_shard1"]
    q8 = inv["q8_0"]
    q4 = inv["q4_k_m"]

    target_tensors = [compact_tensor(t) for t in target["tensors"]]
    draft_tensors = [compact_tensor(t) for t in q8["tensors"]]

    contract = {
        "schema_version": "qwen4-boom.rc1-contract.v1",
        "contract_status": "BLOCKED_COMPONENTS_NO_QUALITY_PASS",
        "do_not_infer": [
            "presence of a byte-feasible configuration is not quality approval",
            "upstream DFlash2 compatibility is not RX570 performance evidence",
            "a bundle manifest is not a runnable compressed model unless every codec loader is implemented",
            "rejected speculative draft tokens are never counted as output tokens",
        ],
        "source_revisions": {
            "integration_base_sha": "b270ced4fb55080fe356c7da1788303fb55fdfef",
            "upstream_llamacpp_pr33695_inspected_sha": "a659fb2e6",
            "phase10_inventory": str(INVENTORY.relative_to(ROOT)),
        },
        "target_model": {
            "architecture": "qwen4exp",
            "hidden_size": 2048,
            "main_layers": 40,
            "gdn_layers": 30,
            "sparse_attention_layers": 10,
            "layer_indexing_note": "GGUF blocks use zero-based blk.N names. DFlash metadata target_layers [20,24,28,32,36] correspond to the five captured sparse-attention layer positions used by the converted draft; converter/source tap indexing must be validated before any acceptance benchmark.",
            "attention": {
                "full_attention_heads": 32,
                "full_attention_head_dim": 128,
                "sparse_indexer_heads": 4,
                "sparse_indexer_head_dim": 128,
                "sparse_indexer_kv_heads": 1,
                "indexer_compression_ratio_verified": 4,
                "selected_kv_budget": 2048,
            },
            "moe": {
                "experts_per_layer": 256,
                "router_topk": 8,
                "expert_intermediate_width_reference": 512,
                "router_semantics": "dense router logits from blk.N.ffn_gate_inp.weight [2048,256]; select top-8 expert indices per token per MoE layer; route input to gate/up/down tensors indexed by expert id; combine outputs using router weights. Shared expert tensors blk.N.ffn_*_shexp are unconditional and are not part of routed top-k selection.",
                "expert_tensor_mapping": {
                    "gate": "blk.{layer}.ffn_gate_exps.weight dims [2048,512,256] gguf-order",
                    "up": "blk.{layer}.ffn_up_exps.weight dims [2048,512,256] gguf-order",
                    "down": "blk.{layer}.ffn_down_exps.weight dims [512,2048,256] gguf-order",
                    "expert_dimension_note": "the final dimension is expert id 0..255 in the GGUF inventory",
                },
            },
            "ple": {
                "layers": [1],
                "key": "blk.1.ple_key.weight [2048,8192]",
                "value": "blk.1.ple_value.weight [2048,2048]",
                "conv": "blk.1.ple_conv1d.weight [4,8192]",
                "norms": ["blk.1.ple_norm_conv.weight", "blk.1.ple_norm_key.weight", "blk.1.ple_norm_query.weight"],
                "compression_status": "NO_DEPLOYABLE_QUALITY_PASS_ARTIFACT; mixed6 is byte-exact but only about 13% output-error reduction in Agent3 evidence; PVQ diagnostic also failed its 20% reduction gate",
            },
            "vision": {
                "status": "required capability; integration artifact absent in this branch",
                "reference_bytes": 902822144,
            },
            "reference_gguf_inventory": {
                "repo": target["repo"],
                "filename": target["filename"],
                "metadata_prefix_sha256": target["metadata_prefix_sha256"],
                "tensor_count": target["tensor_count"],
                "metadata_end_offset": target["metadata_end_offset"],
                "note": "this is a quantized baseline inventory, not the final compressed RC1 artifact",
            },
            "tensors": target_tensors,
        },
        "dflash2_draft": {
            "status": "runtime integration candidate exists upstream; compressed-target acceptance and RX570 execution are unverified",
            "hidden_size": 2048,
            "layers": 5,
            "vocab_size": 248320,
            "sliding_window": 2048,
            "heads": 16,
            "kv_heads": 2,
            "head_dim": 128,
            "intermediate_size": 6144,
            "target_layers_declared_in_gguf": [20, 24, 28, 32, 36],
            "mask_token": 248077,
            "selector": {"rank": 256, "topk": 16, "codebooks": ["selector_predecessor.weight", "selector_successor.weight"]},
            "feature_tap_contract": "draft GGUF declares target layer input metadata; runtime must honor the declared source rather than hard-code target architecture or layer indices",
            "embedding_lm_head": "draft does not own embedding/output head; it must reuse the exact target model embedding and LM head",
            "q8_reference": {
                "repo": q8["repo"],
                "filename": q8["filename"],
                "file_bytes": q8["file_size_bytes"],
                "metadata_prefix_sha256": q8["metadata_prefix_sha256"],
                "payload_bytes": q8["payload_total_bytes"],
            },
            "q4km_reference": {
                "repo": q4["repo"],
                "filename": q4["filename"],
                "file_bytes": q4["file_size_bytes"],
                "metadata_prefix_sha256": q4["metadata_prefix_sha256"],
                "payload_bytes": q4["payload_total_bytes"],
            },
            "tokenizer_compatibility_measured": inv["cross_artifact"],
            "tensors_q8_reference": draft_tensors,
        },
        "codec_versions": {
            "qmoe_experts_reference_layout": {
                "status": "REFERENCE_LAYOUT_ONLY_NO_QUALITY_APPROVAL",
                "payload_bytes": 3653793520,
                "note": "used only for byte-frontier accounting; PR36 independently closes expert dictionary/reduction directions and no deployable quality-passed expert artifact exists in this branch",
            },
            "ple_mixed6_exact_layout": {
                "status": "BYTE_EXACT_BUT_QUALITY_NO_GO",
                "bytes": 2894923104,
            },
            "ple_base17_fixedrow_minimal": {
                "status": "BYTE_EXACT_BASELINE_BUT_QUALITY_NO_GO",
                "bytes": 2720069184,
            },
            "ple_pvq_b8_k256_exact_fullgram": {
                "status": "DIAGNOSTIC_NO_GO_17_BYTES_PER_ROW",
                "nominal_bytes": 2721117760,
                "shared_metadata_bytes": 1056832,
                "conformance_vectors_sha256": "9260006903893493838c909a8c158b1deb279170d6cbc1992572c35fab590088",
                "conformance_vectors_source": "origin/devin/phase10-value-metric-ple:research/phase10/value_metric_ple/EXACT_CODEC_TEST_VECTORS.npz",
            },
        },
        "loader_api_contract": {
            "required_semantics": [
                "open_bundle(manifest_path) validates schema, sizes, sha256 and codec versions before exposing tensors",
                "iter_tensor_meta(component) streams metadata without loading tensor payloads",
                "read_tensor_slice(component, name, offset, length) performs bounded random access",
                "decode_expert(layer, expert_id, matrix) returns one expert matrix without materializing all experts",
                "decode_ple_rows(row_indices) performs random-access row decode without unpacking the full PLE tensor",
                "register_dflash_feature_tap(layer_index, tensor_sink) uses draft-declared metadata",
                "close() releases mmap/device resources deterministically",
            ],
            "forbidden_semantics": [
                "transparent full decompression to RAM/VRAM as a substitute for compressed execution",
                "silently substituting another target embedding/LM head/tokenizer",
                "changing sampling distribution or greedy outputs to improve measured speed",
            ],
        },
        "alignment_and_layout": {
            "gguf_alignment_reference": 32,
            "bundle_section_alignment_bytes": 4096,
            "little_endian": True,
            "random_access_required": True,
        },
        "physical_byte_budget": {
            "decimal_limit": 10000000000,
            "constants": phase10_budget["constants"],
            "configurations": phase10_budget["configurations"],
        },
        "conformance_vectors": {
            "layer10_expert_capture_sha256": "e045662a2c9514e592f64292a296ba3292775700674934030683178033fe0943",
            "layer10_expert_capture_path": "results/phase10/dflash_integration/input_evidence/layer10_expert_compact_capture.npz",
            "ple_pvq_exact_codec_sha256": "9260006903893493838c909a8c158b1deb279170d6cbc1992572c35fab590088",
            "ple_pvq_exact_codec_external_ref": "origin/devin/phase10-value-metric-ple:research/phase10/value_metric_ple/EXACT_CODEC_TEST_VECTORS.npz",
            "tokenizer_equality": inv["cross_artifact"],
        },
        "hardware_budget_inputs": {
            "target_machine": "Ryzen 5 5600 + RX570 8GB + 24GB DDR4 3200",
            "user_reported_local_vulkan_int4_logical_weight_throughput_GBps": {"min": 1.98, "max": 10.05},
            "user_reported_width512_batch4_64_matrices_ms": {"up": 5.10624, "down": 19.02384},
            "evidence_status": "USER_REPORTED_MEASURED_SUMMARY; raw CSV/artifact not present in this repository or attachment, so no independent verification is claimed",
            "forbidden_substitution": "145.6 GB/s is a theoretical memory-bandwidth assumption, not measured kernel throughput",
        },
        "joint_quality_evidence_pr40": {
            "source": "https://github.com/Yahor777/qwen4-boom/pull/40",
            "status": "MEASURED_SURROGATE_QUALITY_FAIL_NOT_INTEGRATED_RC1",
            "compressed_ple_only_mean_kld": 0.081654718,
            "compressed_moe_only_mean_kld": 0.063303020,
            "joint_mean_kld": 0.118875629,
            "joint_worst_domain_mean_kld": 0.289450966,
            "gates": {"mean_kld_max": 0.03, "worst_domain_mean_kld_max": 0.05},
            "interpretation": "partial subadditive interaction exists, but joint quality is catastrophic and worse than either component alone; this is not recovery evidence",
        },
        "rc1_status": {
            "BUILD_READY": False,
            "MODEL_GENERATES": False,
            "SIZE_PASS": "ANALYTICAL_ONLY",
            "SPEED_PASS": "UNVERIFIED_AND_KERNEL_EVIDENCE_ADVERSE",
            "QUALITY_PASS": "UNVERIFIED_AND_CURRENT_COMPONENTS_NO_GO",
            "blocking_components": [
                "quality-passed compressed expert artifact and loader",
                "quality-passed compressed PLE artifact and loader",
                "compressed target GGUF or runtime-native container compatible with DFlash feature taps",
                "end-to-end target-only generation",
                "greedy equivalence target-only vs speculative",
                "RX570 Vulkan application-level measurements",
            ],
        },
    }

    global_budget = {
        "schema_version": "qwen4-boom.global-budget.v2",
        "byte_limit_decimal": 10000000000,
        "basis": "single tensor-level decimal-byte ledger; no unavailable memory or unavailable weights counted as free",
        "storage_frontier": phase10_budget["configurations"],
        "user_reported_kernel_sensitivity": {
            "active_expert_payload_bytes_per_token_no_reuse": int(3653793520 / (40 * 256) * 8 * 40),
            "width8_layer10_measured_unique_mean": 26.171875,
            "active_expert_payload_bytes_per_width8_step_if_layer10_locality_holds_all_layers": int(3653793520 / (40 * 256) * 26.171875 * 40),
            "kernel_only_seconds_at_user_reported_10p05GBps": None,
            "kernel_only_seconds_at_user_reported_1p98GBps": None,
            "note": "these are sensitivity bounds for routed weight traffic only, not full-model throughput predictions",
        },
        "quality_gate": {
            "expert_component": "NO_GO_OR_MISSING_DEPLOYABLE_ARTIFACT",
            "ple_component": "NO_GO_OR_MISSING_DEPLOYABLE_ARTIFACT",
            "end_to_end": "BLOCKED",
        },
    }
    no_reuse = global_budget["user_reported_kernel_sensitivity"]["active_expert_payload_bytes_per_token_no_reuse"]
    reuse = global_budget["user_reported_kernel_sensitivity"]["active_expert_payload_bytes_per_width8_step_if_layer10_locality_holds_all_layers"]
    global_budget["user_reported_kernel_sensitivity"]["kernel_only_seconds_at_user_reported_10p05GBps"] = {
        "one_token_no_reuse": no_reuse / 10.05e9,
        "width8_step_layer10_locality_projection": reuse / 10.05e9,
    }
    global_budget["user_reported_kernel_sensitivity"]["kernel_only_seconds_at_user_reported_1p98GBps"] = {
        "one_token_no_reuse": no_reuse / 1.98e9,
        "width8_step_layer10_locality_projection": reuse / 1.98e9,
    }

    manifest = {
        "schema_version": "qwen4-boom.rc1-manifest.v1",
        "manifest_status": "TEMPLATE_INCOMPLETE_NO_MODEL_PAYLOAD_COMMITTED",
        "required_components": [
            {"component": "core", "required": True, "status": "MISSING_COMPRESSED_RUNTIME_ARTIFACT", "sha256": None},
            {"component": "experts", "required": True, "status": "MISSING_QUALITY_PASSED_COMPRESSED_ARTIFACT", "sha256": None},
            {"component": "ple", "required": True, "status": "MISSING_QUALITY_PASSED_COMPRESSED_ARTIFACT", "sha256": None},
            {"component": "vision", "required": True, "status": "MISSING_INTEGRATED_ARTIFACT", "sha256": None},
            {"component": "draft_q8_or_q4", "required": False, "status": "EXTERNAL_GGUF_AVAILABLE_METADATA_VERIFIED", "sha256_metadata_prefix_q8": q8["metadata_prefix_sha256"], "sha256_metadata_prefix_q4km": q4["metadata_prefix_sha256"]},
        ],
        "not_committed_by_policy": ["model weights", "checkpoint shards", "large binary payloads", "secrets", "local caches"],
    }

    write_json(OUT / "RC1_CONTRACT.json", contract)
    write_json(OUT / "GLOBAL_BUDGET.json", global_budget)
    write_json(OUT / "MANIFEST.json", manifest)


if __name__ == "__main__":
    main()
