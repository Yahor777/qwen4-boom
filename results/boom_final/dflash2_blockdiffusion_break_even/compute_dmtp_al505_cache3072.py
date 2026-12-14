#!/usr/bin/env python3
import json
from datetime import datetime, timezone
from pathlib import Path

OUT = Path(__file__).with_name("dmtp_al505_cache3072_addendum.json")

FIXED = {
    "shape": "correct-template longen cache3072, LLAMA_SERVER_SPEC_ADAPTIVE=0, denseC integrated target, fixed nmax7",
    "draft_tokens": 596,
    "verification_rounds": 87,
    "mean_generated_draft_width": 596 / 87,
    "plain_al": 2.18,
    "plain_warm_tps": 1.691,
    "nospec_warm_tps": 3.67,
    "plain_read_gb_decimal_per_192_outputs": 29.739,
    "plain_read_mb_decimal_per_output": 154.9,
    "nospec_read_mb_decimal_per_output": 79.2,
    "plain_read_mb_decimal_per_cycle": 341.8,
}
DMTP_AL_CLAIM = 5.05
EXTRA_COSTS = [0.0, 0.05, 0.10, 0.20, 0.50]

plain_speed_ratio = FIXED["plain_warm_tps"] / FIXED["nospec_warm_tps"]
time_cost = FIXED["plain_al"] / plain_speed_ratio
byte_cost_per_cycle = FIXED["plain_read_mb_decimal_per_cycle"] / FIXED["nospec_read_mb_decimal_per_output"]
plain_byte_ratio = FIXED["plain_read_mb_decimal_per_output"] / FIXED["nospec_read_mb_decimal_per_output"]

time_rows = []
for extra in EXTRA_COSTS:
    ratio = DMTP_AL_CLAIM / (time_cost + extra)
    time_rows.append({
        "extra_native_mtp_first_token_cost_ratio": extra,
        "dmtp_speed_ratio_vs_nospec": ratio,
        "dmtp_estimated_tps_using_warm_nospec": ratio * FIXED["nospec_warm_tps"],
        "dmtp_speed_ratio_vs_fixed_plain_nmax7": (ratio * FIXED["nospec_warm_tps"]) / FIXED["plain_warm_tps"],
    })

ideal_dmtp_bytes_mb = FIXED["plain_read_mb_decimal_per_cycle"] / DMTP_AL_CLAIM

out = {
    "schema": "qwen4boom.dmtp-al505-cache3072-addendum.v3-final",
    "generated_utc": datetime.now(timezone.utc).isoformat(),
    "status": "FAIL_CLOSED_FOR_THIS_STREAMING_TARGET__MEASURED_ROI_ECONOMICS_NEGATIVE__NOT_AN_EXACTNESS_OR_RUNTIME_IMPOSSIBILITY_CLAIM",
    "inputs": {
        "fixed_width_measurement": FIXED,
        "dmtp_sidecar_claimed_al_untrusted": DMTP_AL_CLAIM,
        "adaptive_width_preliminary_not_full_width_evidence": {
            "warm_tps": 2.65,
            "nospec_warm_tps": 3.67,
            "al": 1.98,
            "read_gb_decimal_per_192_outputs": 18.56,
            "read_mb_decimal_per_output": 18.56 * 1000 / 192,
            "note": "LLAMA_SERVER_SPEC_ADAPTIVE default reduced draft width; not fixed-width evidence",
        },
        "strict_byte_gate_mb_decimal_per_output": 14.0,
    },
    "derived_fixed_width_measurements": {
        "plain_fixed_nmax7_speed_ratio_vs_nospec": plain_speed_ratio,
        "plain_fixed_nmax7_time_cost_per_cycle_vs_single_token": time_cost,
        "plain_fixed_nmax7_read_byte_cost_per_cycle_vs_single_token": byte_cost_per_cycle,
        "plain_fixed_nmax7_bytes_per_output_ratio_vs_nospec": plain_byte_ratio,
    },
    "ideal_dmtp_al505_before_native_mtp_overhead": {
        "speed_ratio_vs_nospec": DMTP_AL_CLAIM / time_cost,
        "estimated_tps_using_warm_nospec": FIXED["nospec_warm_tps"] * DMTP_AL_CLAIM / time_cost,
        "bytes_reduction_ratio_vs_nospec": DMTP_AL_CLAIM / byte_cost_per_cycle,
        "estimated_mb_decimal_per_output": ideal_dmtp_bytes_mb,
        "bytes_ratio_vs_nospec": ideal_dmtp_bytes_mb / FIXED["nospec_read_mb_decimal_per_output"],
        "speed_ratio_vs_fixed_plain_nmax7": (FIXED["nospec_warm_tps"] * DMTP_AL_CLAIM / time_cost) / FIXED["plain_warm_tps"],
    },
    "native_mtp_overhead_speed_rows": time_rows,
    "required_acceptance_lengths": {
        "for_1p5x_time_speedup_zero_extra": 1.5 * time_cost,
        "for_2x_time_speedup_zero_extra": 2.0 * time_cost,
        "for_strict_14mb_output_at_measured_cycle_bytes": FIXED["plain_read_mb_decimal_per_cycle"] / 14.0,
    },
    "adaptive_width_caveat": {
        "summary": "adaptive width is a separate policy and may avoid worst fixed-width cost by reducing width, but preliminary adaptive data is not full-width evidence and still does not establish positive ROI",
        "preliminary_adaptive_speed_ratio_vs_nospec": 2.65 / 3.67,
        "preliminary_adaptive_bytes_ratio_vs_nospec": (18.56 * 1000 / 192) / 79.2,
    },
    "decision": {
        "result": "FAIL_CLOSED_FOR_THIS_STREAMING_TARGET",
        "reason": "even ideal untrusted DMTP AL5.05 gives only about 1.07x time or 1.17x bytes before native-MTP overhead, while realistic open-ended AL/target divergence and the need to beat existing width1 MTP make practical ROI negative",
        "not_claimed": "this is not a claim that exact speculative execution or a DFlash/DMTP runtime is impossible",
    },
    "limitations": [
        "coordinator-supplied single fixed-width warm repeat; no additional probes run here",
        "DMTP AL5.05 is external/untrusted and target divergence may lower it",
        "native MTP first-token cost is parameterized only for time; byte overhead is not measured",
        "adaptive-width preliminary result is not fixed-width evidence",
        "T4/Linux/cloud measurements are not RX570 proof",
    ],
}

OUT.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
print(OUT)
