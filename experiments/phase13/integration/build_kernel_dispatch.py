#!/usr/bin/env python3
"""Build Phase13 kernel-dispatch policy and ingest the user-reported RX570 control measurements."""

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research" / "phase13" / "integration"

# Transcribed from the Phase13 task text. The referenced CSV file and its SHA256
# were not attached to this session, so these are user-reported controls, not
# file-hash-verified measurements.
USER_ROWS = [
    # engine, shader, format, replicas, shape, up_ms, down_ms
    ("phase9-naive-row-per-thread", "int4_routed_matvec.comp", "q4_0", 1, 2.08560, 0.53600),
    ("phase11-tiled", "int4_q4_0_tiled.comp", "q4_0", 1, 0.27008, 0.19760),
    ("phase11-q4p20-tiled", "int4_q4p20_tiled.comp", "q4p20", 1, 0.24912, 0.19680),
    ("phase11-q4p20-wave64", "int4_q4p20_wave64_subgroup.comp", "q4p20", 1, 0.23696, 0.21680),
    ("phase9-naive-row-per-thread", "int4_routed_matvec.comp", "q4_0", 64, 5.12192, 18.88640),
    ("phase11-tiled", "int4_q4_0_tiled.comp", "q4_0", 64, 19.20928, 6.94880),
    ("phase11-q4p20-tiled", "int4_q4p20_tiled.comp", "q4p20", 64, 15.33552, 6.71488),
    ("phase11-q4p20-wave64", "int4_q4p20_wave64_subgroup.comp", "q4p20", 64, 15.48400, 8.35408),
]


def pair_bytes(fmt, replicas):
    # width512 up: 512x2048; down: 2048x512. Both contain the same number of blocks.
    block_bytes = 18 if fmt == "q4_0" else 20
    per_expert = 512 * (2048 // 32) * block_bytes
    return per_expert * 2 * replicas


def choose_kernel(fmt, shape, unique_experts, subgroup64=False):
    if fmt == "q4p20":
        if subgroup64 and unique_experts == 1 and shape == "up":
            return {
                "kernel": "int4_q4p20_wave64_subgroup.comp",
                "status": "PROVISIONAL_MEASURED_ENDPOINT_ONLY",
                "reason": "fastest user-reported 1-expert up median, but warm p95 is noisy and subgroup64 is mandatory; tiled fallback required",
            }
        return {
            "kernel": "int4_q4p20_tiled.comp",
            "status": "SUPPORTED_PROVISIONAL",
            "reason": "best q4p20 pair at 64 experts and essentially tied at 1 expert; q4p20 carries +11.1% payload over q4_0",
        }
    if fmt == "q4_0":
        if unique_experts >= 32 and shape == "up":
            return {
                "kernel": "int4_routed_matvec.comp",
                "status": "PROVISIONAL_ENDPOINT_RULE",
                "reason": "user-reported 64-expert up median favors naive; crossover at 4/8/16/32 is unmeasured",
            }
        if unique_experts >= 32 and shape == "down":
            return {
                "kernel": "int4_q4_0_tiled.comp",
                "status": "PROVISIONAL_ENDPOINT_RULE",
                "reason": "user-reported 64-expert down median favors tiled; hybrid up/down pair is projected, not jointly measured",
            }
        return {
            "kernel": "int4_q4_0_tiled.comp",
            "status": "SUPPORTED_SMALL_WORKSET" if unique_experts <= 4 else "PROVISIONAL_UNMEASURED_CROSSOVER",
            "reason": "tiled dominates the 1-expert control; intermediate unique-expert counts require the Phase13 routed harness",
        }
    return {
        "kernel": "none",
        "status": "BLOCKED_FORMAT_UNSUPPORTED",
        "reason": "dispatcher has no matched kernel evidence for this codec; use upstream GGML/native measurements before selection",
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / "KERNEL_COMPARISON.csv"
    header = [
        "source_status","engine","shader","format","rows_per_matrix","expert_replicas","shape","routing","expert_count",
        "batch","iters","gpu_median_ms","wall_median_ms","logical_weight_bytes","payload_pair_bytes","pair_gpu_median_ms",
        "logical_pair_gbps","validation","device","status","evidence",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        for engine, shader, fmt, replicas, up_ms, down_ms in USER_ROWS:
            payload = pair_bytes(fmt, replicas)
            pair_ms = up_ms + down_ms
            gbps = payload / (pair_ms / 1000.0) / 1e9
            for shape, ms in (("up", up_ms), ("down", down_ms)):
                logical = payload // 2
                w.writerow([
                    "USER_MEASURED_TRANSCRIBED_FILE_NOT_ATTACHED", engine, shader, fmt, 512 if shape == "up" else 2048,
                    replicas, shape, "contiguous-replicas", replicas, 4, 100, f"{ms:.5f}", "", logical,
                    payload if shape == "up" else "", f"{pair_ms:.5f}" if shape == "up" else "",
                    f"{gbps:.3f}" if shape == "up" else "", "PASS_16_16_USER_REPORTED", "AMD Radeon RX 570",
                    "INGESTED_CONTROL", "values transcribed from Phase13 task; referenced CSV sha256 f5b76c14... could not be verified because file was not attached",
                ])
        for engine, shader, fmt in (
            ("phase9-naive-routed", "int4_routed_indexed_matvec.comp", "q4_0"),
            ("phase11-tiled-routed", "int4_q4_0_routed_tiled.comp", "q4_0"),
            ("phase11-q4p20-tiled-routed", "int4_q4p20_routed_tiled.comp", "q4p20"),
            ("upstream-llama-vulkan", "ggml-vulkan", "gguf-native"),
            ("fused-gate-up-swiglu-down", "none", "q4_0/q4p20"),
        ):
            w.writerow([
                "BLOCKED_NO_VULKAN_DEVICE_ON_AGENT1_VM", engine, shader, fmt, 512, 1, "up", "random-required", 256,
                4, 100, "", "", "", "", "", "", "NOT_RUN", "none", "BLOCKED",
                "new Phase13 harness prepared locally; no RX570 execution evidence invented",
            ])

    policies = []
    for fmt in ("q4_0", "q4p20"):
        for shape in ("up", "gate", "down"):
            for unique in (1, 4, 8, 16, 32, 64):
                policies.append({
                    "format": fmt,
                    "shape": shape,
                    "rows": 512 if shape in ("up", "gate") else 2048,
                    "cols": 2048 if shape in ("up", "gate") else 512,
                    "unique_experts": unique,
                    **choose_kernel(fmt, "up" if shape == "gate" else shape, unique),
                })
    dispatch = {
        "schema": "qwen4boom.phase13.kernel_dispatch.v1",
        "evidence_boundary": {
            "user_file_sha256_claimed": "f5b76c14cdf8a1ef75c30d64da29d2d96174b4b644d36759560c35453b794628",
            "user_file_verification": "NOT_VERIFIED_FILE_NOT_ATTACHED_TO_AGENT1_SESSION",
            "rx570_control": "16/16 PASS user-reported, batch4, width512, 100 iterations, 1 and64 contiguous replicas",
            "agent1_vm": "no Vulkan device; routed/upstream/fused rows are prepared but BLOCKED",
        },
        "routing_evidence": {
            "status": "MEASURED_LAYER10_ONLY_NOT_40_LAYER_PROOF",
            "source_capture_sha256": "e045662a2c9514e592f64292a296ba3292775700674934030683178033fe0943",
            "width8_unique_experts_mean": 26.171875,
            "width8_unique_experts_p90": 34.0,
            "width8_unique_experts_max": 43,
            "width4_unique_experts_mean": 17.85,
            "implication": "64-expert kernel controls are conservative for width8 in this capture; width1/2/4 need separate runtime evidence",
        },
        "measured_control_summary": {
            "q4_0_naive_pair_ms_64": 24.00832,
            "q4_0_tiled_pair_ms_64": 26.15808,
            "q4p20_tiled_pair_ms_64": 22.05040,
            "q4p20_wave64_pair_ms_64": 23.83808,
            "hybrid_q4_0_naive_up_tiled_down_projected_ms_64": 12.07072,
            "hybrid_status": "PROJECTED_BY_SUMMING_INDEPENDENT_ROWS_NOT_JOINTLY_MEASURED",
        },
        "rules": policies,
        "required_measurements_before_release": [
            "joint fused/unfused gate+up+SwiGLU+down wall time with router-weighted reduction",
            "random and ordered routed expert IDs in a full 256-expert tensor for unique counts 1/4/8/16/32/64",
            "batch1/2/4/8 and actual width512 shapes, cold/warm p50/p95 including transfers/barriers",
            "upstream GGML/Vulkan kernels in the same codec and shape, including actual IQ2/IQ3 or Agent2 winner",
            "CPU AVX2 fallback including host-device transfer cost",
            "double-accumulation independent reference, padding/normed-error conformance and real weight slices",
        ],
    }
    (OUT / "KERNEL_DISPATCH.json").write_text(json.dumps(dispatch, indent=2), encoding="utf-8")
    print(csv_path)
    print(OUT / "KERNEL_DISPATCH.json")


if __name__ == "__main__":
    main()
