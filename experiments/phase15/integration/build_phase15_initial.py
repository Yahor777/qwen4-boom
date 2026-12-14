#!/usr/bin/env python3
"""Initial Phase15 integration artifacts from exact remote metadata and Phase14 measurements."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research/phase15/integration"
SHARED = ROOT / "research/phase15/shared/agent1"
INV = json.loads((OUT / "HF_ARTIFACT_INVENTORY.json").read_text())
L20 = 20_000_000_000


def files(repo):
    return INV[repo]["files"]


def total(repo, prefix=None):
    return sum(e["size_bytes"] for e in files(repo) if prefix is None or e["path"].startswith(prefix))


def file_entry(repo, path):
    for e in files(repo):
        if e["path"] == path:
            return e
    raise KeyError((repo, path))

LAMQ118 = "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-11.8GB"
LAMQ114 = "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-11.4GB"
LAMQV = "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-vision"
LAMQM = "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-mtp"
ISTA = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
UNS = "unsloth/Qwen4-35B-A3B-GGUF"

vision25 = total(LAMQV, "2.5bpw/")
vision40 = total(LAMQV, "4.0bpw/")
vision55 = total(LAMQV, "5.5bpw/")
visionbf16 = total(LAMQV, "bf16/")
lamq118 = total(LAMQ118)
lamq114 = total(LAMQ114)
mtp = total(LAMQM)

# Exact artifact arithmetic. "package_bytes" includes every file in the text repository for safety,
# plus the selected vision tier directory. It is exact remote-file arithmetic, not an installed-size measurement.
candidates = {
    "lamq118_vision25_native_reference": {
        "route": "A_LAMQ_NATIVE",
        "status": "EXACT_SIZE20_ARITHMETIC_PASS__RUNTIME_WINDOWS_RX570_BLOCKED__QUALITY_UNREPRODUCED",
        "package_bytes": lamq118 + vision25,
        "headroom_bytes": L20 - (lamq118 + vision25),
        "components": {
            "text_repo_all_files_bytes": lamq118,
            "vision_2_5bpw_directory_bytes": vision25,
            "mtp_bytes_not_included": mtp,
        },
        "evidence_class": "EXACT_REMOTE_FILE_ARITHMETIC_NOT_INSTALLED_MODEL_VALIDATION",
    },
    "lamq118_vision40_native_reference": {
        "route": "A_LAMQ_NATIVE",
        "status": "EXACT_SIZE20_ARITHMETIC_PASS_WITH_ONLY_3_568_741_BYTES_HEADROOM__RUNTIME_WINDOWS_RX570_BLOCKED__QUALITY_UNREPRODUCED",
        "package_bytes": lamq118 + vision40,
        "headroom_bytes": L20 - (lamq118 + vision40),
        "components": {
            "text_repo_all_files_bytes": lamq118,
            "vision_4_0bpw_directory_bytes": vision40,
            "mtp_bytes_not_included": mtp,
        },
        "evidence_class": "EXACT_REMOTE_FILE_ARITHMETIC_NOT_INSTALLED_MODEL_VALIDATION",
    },
    "lamq114_vision40_mtp_native_reference": {
        "route": "A_LAMQ_NATIVE_OLDER_VARIANT",
        "status": "EXACT_SIZE20_ARITHMETIC_PASS__OLDER_RECIPE_AND_QUALITY_NOT_CONFLATED_WITH_11_8__RUNTIME_BLOCKED",
        "package_bytes": lamq114 + vision40 + mtp,
        "headroom_bytes": L20 - (lamq114 + vision40 + mtp),
        "components": {
            "text_repo_all_files_bytes": lamq114,
            "vision_4_0bpw_directory_bytes": vision40,
            "mtp_repo_all_files_bytes": mtp,
        },
        "evidence_class": "EXACT_REMOTE_FILE_ARITHMETIC_NOT_INSTALLED_MODEL_VALIDATION",
    },
    "boom_ready_ud_iq1s_phase14_fallback": {
        "route": "GGUF_LLAMACPP_READY_FALLBACK",
        "status": "RUNNABLE_CPU_VM__SIZE20_FAIL__NOT_PHASE15_COMPLIANT",
        "package_bytes": 22_175_156_768,
        "headroom_bytes": L20 - 22_175_156_768,
        "components": {
            "target_shard1": 9_752_076_384,
            "ple_shard2_iq4_nl": 11_520_258_240,
            "vision_mmproj_bf16": 902_822_144,
            "optional_dflash2_q4_k_m_omitted_from_default": 240_356_608,
        },
        "evidence_class": "MEASURED_RUNNABLE_PHASE14_CPU_VM_AND_EXACT_LOCAL_FILE_BYTES",
    },
    "gguf_custom_hybrid_b_target": {
        "route": "B_GGUF_COMPATIBLE_CUSTOM_PLE",
        "status": "TARGET_DESIGN_NO_COMPLETE_ARTIFACT_YET__SIZE_PROJECTION_ONLY",
        "package_bytes": None,
        "headroom_bytes": None,
        "components": {
            "example_gsq_iq2s_trunk_remote_shard1": file_entry(ISTA, "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf")["size_bytes"],
            "example_unsloth_iq1s_trunk_remote_shard1": file_entry(UNS, "UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf")["size_bytes"],
            "available_iq4nl_ple_too_large": file_entry(UNS, "engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file")["size_bytes"],
            "lamq_packed_ple_reference": file_entry(LAMQ118, "ple_ngram.bin")["size_bytes"],
            "ista_mmproj_bf16": file_entry(ISTA, "mmproj-Qwen4-35B-A3B-BF16.gguf")["size_bytes"],
        },
        "evidence_class": "PROJECTED_INCOMPLETE_REQUIRES_CUSTOM_PLE_FORMAT_AND_REAL_INFERENCE_INTEGRATION",
    },
}

acceptance = {
    "RUNNABLE": "UNVERIFIED_FOR_20G_CANDIDATE__READY_FALLBACK_RUNS_OVER20",
    "SIZE20_PASS": "ARITHMETIC_PASS_ONLY_FOR_LAMQ_NATIVE_REFERENCE__NO_VALIDATED_PC_BACKEND",
    "QUALITY_SCREEN_PASS": "UNVERIFIED_PUBLISHER_ONLY",
    "ORIGINAL_PARITY_PASS": "UNVERIFIED",
    "VISION_PASS": "UNVERIFIED_PUBLISHER_ONLY",
    "TARGET_HARDWARE_PASS": "UNVERIFIED_WINDOWS_RX570_NOT_RUN",
    "SPEED_SINGLE_100_PASS": "UNVERIFIED_LIKELY_BLOCKED_ON_CPU_ONLY_VM",
    "PARALLEL10_PASS": "UNVERIFIED_FOR_20G__PHASE14_READY_OVER20_PASSED_SHORT_CPU_ONLY",
    "SPEC_EXACT_PASS": "FAIL_FOR_DFLASH2_PHASE13_PHASE14_UPSTREAM_CONTROL__DISABLED_DEFAULT",
}

contract = {
    "schema": "qwen4boom.phase15.contract.v1",
    "owner": "agent1_integration_real_windows_release_throughput",
    "decimal_size_limit_bytes": L20,
    "pinned_input_revisions": {
        "lamq_code": "42cd33945fe88e9908b16f2dfe5f41d025f16cb0",
        "lamq_11_8_hf": "cbce1b22e6cbf9bf36058a934c7565c8da00c01b",
        "lamq_vision_hf": "36c564cb898919db32160ede13451944d0e1500b",
        "lamq_mtp_hf": "7cf7f0d15112f5cad4490372b5d62bc2093420af",
        "ista_gsq_hf": "5ad37d0645bfce69cab202c1077fad1243e25bed",
        "unsloth_hf": "3260a77d6f04ad2a5b227b1915b6a1d148140fad",
        "llama_cpp_upstream_native_control": "3118aeab4c604f6a9bb958e0230b377101ae1357",
        "llama_cpp_phase14_patched_runtime": "39e0748777b8a47d1cf513f5f094fe7fc27f62df + local patch sha256 82c9a69dbddff890bc8c5f0443cde547d86238acec4ee38a6c16aba256141839",
    },
    "backend_interface": {
        "production_target": "llama.cpp-derived localhost OpenAI-compatible server, CPU AVX2 correctness first, Vulkan/RX570 hybrid second",
        "api": "127.0.0.1 /v1/chat/completions, stream and nonstream, optional API key, no network at inference",
        "parallel_contract": "one server/model load, --parallel N --cont-batching, total context N*context_per_slot, active slots must be evidenced separately from queued HTTP clients",
        "ple_abi_required": "exact row-id/hash semantics, bounded row decode, no full BF16 materialization, no external teacher, per-tensor hashes and random row validation",
        "lamq_abi_observed": "opgraph/qwen packed safetensors plus ple_ngram.bin/index/meta; native implementations are MLX/Swift/CUDA, no RX570 Vulkan path established",
    },
    "candidates": candidates,
    "acceptance_status": acceptance,
    "hard_boundaries": [
        "size arithmetic is not a runnable size pass",
        "publisher benchmark results are unreproduced",
        "LAMQ CUDA/MLX/H100/M5 facts are not Windows/RX570 facts",
        "Ready fallback is over20GB and therefore not a Phase15 release",
        "DFlash2 speculative decoding remains diagnostic/off by default until exactness passes",
    ],
}

lock = {
    "schema": "qwen4boom.phase15.candidate_lock.v1",
    "status": "PROVISIONAL_NOT_QUALITY_LOCKED",
    "primary_route": {
        "id": "B_GGUF_COMPATIBLE_CUSTOM_PLE",
        "reason": "only plausible production path for existing Windows/CPU/Vulkan llama.cpp backend; artifact and runtime integration absent",
        "locked_weights": [],
        "blockers": ["complete compressed PLE artifact absent", "inference row fetch/decode integration absent", "quality unmeasured"],
    },
    "fallback_reference_route": {
        "id": "A_LAMQ_11_8_VISION25_OR_VISION40_NATIVE",
        "reason": "only exact complete under20GB external package found; use for decoder conformance/quality reference, not a Windows release until backend exists",
        "exact_size_bytes_vision25": lamq118 + vision25,
        "exact_size_bytes_vision40": lamq118 + vision40,
        "blockers": ["no RX570 Vulkan backend", "CUDA server serializes generation", "weight license metadata not explicit in HF card", "publisher quality unreproduced"],
    },
    "diagnostic_overbudget_fallback": "boom_ready_ud_iq1s_phase14_fallback",
}

budget = {
    "schema": "qwen4boom.phase15.global_budget.v1",
    "decimal_size_limit_bytes": L20,
    "candidates": candidates,
    "not_included_in_model_package": ["compiler/build scratch", "runtime cache", "downloaded original teacher checkpoint", "page cache", "benchmark outputs"],
    "must_be_reported_separately": ["installed model package bytes", "runtime/build scratch bytes", "process RSS/working set", "system commit/free RAM", "VRAM/heap", "SSD/page fault traffic"],
}

handoff = {
    "schema": "qwen4boom.phase15.agent1.handoff.v1",
    "branch": "devin/phase15-integration",
    "created_from": "devin/phase14-integration 6d19c2f334c970af9c80e9e86c5b278be41cd941",
    "immediate_facts": {
        "lamq118_exact_text_repo_bytes": lamq118,
        "lamq118_plus_vision25_exact_bytes": lamq118 + vision25,
        "lamq118_plus_vision40_exact_bytes": lamq118 + vision40,
        "lamq114_plus_vision40_plus_mtp_exact_bytes": lamq114 + vision40 + mtp,
        "ready_fallback_exact_bytes_without_optional_draft": 22_175_156_768,
    },
    "requests_to_agents": {
        "agent2": "publish all256 packed inventory/decoder vectors and exact expert byte ledger for GSQ/LAMQ routes",
        "agent3": "publish LAMQ ple_ngram.bin/index/meta row format, decoder vectors, row-id/hash/collision semantics and direct quality control feasibility",
        "agent4": "publish frozen downstream quality protocol/reference outputs and first small screens; do not tune on final test",
    },
    "agent1_next": ["correct streaming parallel benchmark", "LAMQ runtime portability audit", "exact manifest/downloader/pack validator", "real offline inference integration"],
}

for path, obj in [
    (OUT / "PHASE15_CONTRACT.json", contract),
    (OUT / "CANDIDATE_LOCK.json", lock),
    (OUT / "GLOBAL_BUDGET.json", budget),
    (SHARED / "AGENT1_HANDOFF.json", handoff),
]:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")

summary = {
    "status": "PHASE15_INITIAL_ARTIFACTS_BUILT",
    "lamq118_vision25_bytes": lamq118 + vision25,
    "lamq118_vision40_bytes": lamq118 + vision40,
    "headroom_vision40_bytes": L20 - (lamq118 + vision40),
}
print(json.dumps(summary))
