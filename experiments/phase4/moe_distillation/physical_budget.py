#!/usr/bin/env python3
"""Analytical physical-byte budget for Phase 4 distillation candidates.

This script does not claim that a trained artifact exists.  It combines exact
parameter arithmetic with the corrected practical-packed mixed-precision rows
from the Phase 3 architecture audit and explicitly labels the result.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REF = Path(__file__).resolve().parent / "reference_inputs" / "CORRECTED_MIXED_SUMMARY.csv"
OUT_DIR = ROOT / "results" / "phase4" / "moe_distillation"
TARGET = 10_000_000_000
MTP_BYTES = 486_792_192
VISION_BYTES = 893_142_496
HIDDEN = 2048
INTERMEDIATE = 512
LORA_RANK = 8

SCENARIO_MAP = {
    "e128_pr8": "reserve32mb_uniform_e128_global_energy_nativebf16",
    "e160_pr8": "reserve32mb_uniform_e160_layer_relative_nativebf16",
    "perlayer_total5760_layer0": "reserve32mb_perlayer_total5760_min64_layer_relative_nativebf16",
    "perlayer_total6080_layer0": "reserve32mb_perlayer_total6080_min64_layer_relative_nativebf16",
}
EXPERT_COUNTS = {
    "e128_pr8": 128,
    "e160_pr8": 160,
    "perlayer_total5760_layer0": 140,  # layer0 allocation; whole-model scenario total is 5760/40 avg 144
    "perlayer_total6080_layer0": 144,  # layer0 allocation; whole-model scenario total is 6080/40 avg 152
}
WHOLE_MODEL_AVERAGE = {
    "e128_pr8": 128.0,
    "e160_pr8": 160.0,
    "perlayer_total5760_layer0": 144.0,
    "perlayer_total6080_layer0": 152.0,
}


def lora_params(expert_count: int) -> int:
    return expert_count * LORA_RANK * (INTERMEDIATE + HIDDEN)


def main() -> None:
    rows = {row["scenario"]: row for row in csv.DictReader(REF.open())}
    out = []
    for arch, scenario in SCENARIO_MAP.items():
        src = rows[scenario]
        total = int(round(float(src["gguf_proxy_total_gb_excl_mtp_vision"]) * 1_000_000_000))
        # LoRA can be merged into down_proj before quantization.  The unmerged
        # overhead is nevertheless shown because a training artifact that keeps
        # adapters separate must pay it physically.
        adapter_params_layer0 = lora_params(EXPERT_COUNTS[arch])
        adapter_params_projected_40 = int(round(lora_params(WHOLE_MODEL_AVERAGE[arch]) * 40))
        row = {
            "architecture": arch,
            "phase3_budget_scenario": scenario,
            "evidence_type": "ANALYTICAL byte accounting + PROJECTED Phase 3 mixed-precision packing; not a measured trained artifact",
            "complete_text_total_excl_mtp_vision_bytes": total,
            "margin_to_10gb_bytes": TARGET - total,
            "with_mtp_bytes": total + MTP_BYTES,
            "with_mtp_margin_bytes": TARGET - total - MTP_BYTES,
            "with_mtp_and_vision_bytes": total + MTP_BYTES + VISION_BYTES,
            "with_mtp_and_vision_margin_bytes": TARGET - total - MTP_BYTES - VISION_BYTES,
            "lora_rank": LORA_RANK,
            "layer0_unmerged_lora_params": adapter_params_layer0,
            "layer0_unmerged_lora_bf16_bytes": adapter_params_layer0 * 2,
            "projected_40layer_unmerged_lora_params": adapter_params_projected_40,
            "projected_40layer_unmerged_lora_bf16_bytes": adapter_params_projected_40 * 2,
            "projected_total_if_lora_not_merged_bytes": total + adapter_params_projected_40 * 2,
            "projected_margin_if_lora_not_merged_bytes": TARGET - total - adapter_params_projected_40 * 2,
            "adapter_merge_note": "LoRA delta is algebraically mergeable into down_proj before post-training quantization; then it adds no separate runtime tensor, but quantization must be redone after merging.",
            "phase3_scenario_mismatch_note": "Uniform E128/E160 byte scenarios are count-equivalent references; exact PR8 expert identities and precision assignments can alter quality but not dense parameter-count payload before mixed-precision allocation.",
        }
        out.append(row)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / "physical_budget.json"
    json_path.write_text(json.dumps({"target_bytes": TARGET, "rows": out}, indent=2, sort_keys=True) + "\n")
    csv_path = OUT_DIR / "physical_budget.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    print(json.dumps({"json": str(json_path), "csv": str(csv_path)}))


if __name__ == "__main__":
    main()
