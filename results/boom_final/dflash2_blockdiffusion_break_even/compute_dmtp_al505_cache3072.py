#!/usr/bin/env python3
import json
from datetime import datetime, timezone
from pathlib import Path

OUT = Path(__file__).with_name("dmtp_al505_cache3072_addendum.json")

DMTP_AL = 5.05
WIDTH8 = 8
NMAX3 = 3
EXTRA_MTP_COST_RATIOS = [0.0, 0.05, 0.10, 0.20]
CACHE3072_REFERENCE_BYTES_MIB = 104.341064

# Prior fixed-width byte lower evidence from the coordinator-supplied cache3584 production shape.
# No matched byte rows for the new cache3072 template matrix were supplied, so this is a proxy.
BYTE_W2_LOWER = 112.5 / 108.3
BYTE_PENALTY_W2 = BYTE_W2_LOWER - 1.0

PLAIN_ROWS = [
    {"domain": "math", "plain_al": 2.67, "plain_tps": 2.56, "nospec_tps": 2.19},
    {"domain": "code", "plain_al": 2.56, "plain_tps": 2.41, "nospec_tps": 2.58},
    {"domain": "en", "plain_al": 2.47, "plain_tps": 2.48, "nospec_tps": 2.75},
]

BYTE_SCENARIOS = {
    "optimistic_saturated_at_width2": {
        "plain_width3_cost": BYTE_W2_LOWER,
        "dmtp_width8_cost": BYTE_W2_LOWER,
    },
    "linear_width_extrapolation_uncertain": {
        "plain_width3_cost": 1.0 + (NMAX3 - 1) * BYTE_PENALTY_W2,
        "dmtp_width8_cost": 1.0 + (WIDTH8 - 1) * BYTE_PENALTY_W2,
    },
    "pessimistic_disjoint_expert_union": {
        "plain_width3_cost": float(NMAX3),
        "dmtp_width8_cost": float(WIDTH8),
    },
}

domain_rows = []
for row in PLAIN_ROWS:
    plain_ratio = row["plain_tps"] / row["nospec_tps"]
    c3_eff = row["plain_al"] / plain_ratio
    scenarios = {
        "optimistic_width8_cost_saturated_at_measured_nmax3": c3_eff,
        "linear_intercept_width8_extrapolation_uncertain": 1.0 + ((WIDTH8 - 1) / (NMAX3 - 1)) * (c3_eff - 1.0),
        "width_proportional_width8_upper_scaling": c3_eff * WIDTH8 / NMAX3,
    }
    scenario_rows = []
    for scenario, c8 in scenarios.items():
        extra_rows = []
        for extra in EXTRA_MTP_COST_RATIOS:
            dmtp_ratio = DMTP_AL / (c8 + extra)
            extra_rows.append({
                "extra_native_mtp_first_token_cost_ratio": extra,
                "dmtp_speed_ratio_vs_nospec": dmtp_ratio,
                "dmtp_estimated_tps_using_domain_nospec": dmtp_ratio * row["nospec_tps"],
                "dmtp_speed_ratio_vs_plain_dflash2": dmtp_ratio / plain_ratio,
            })
        scenario_rows.append({
            "scenario": scenario,
            "width8_effective_cycle_cost_ratio": c8,
            "zero_extra_dmtp_speed_ratio_vs_nospec": DMTP_AL / c8,
            "zero_extra_dmtp_speed_ratio_vs_plain_dflash2": (DMTP_AL / c8) / plain_ratio,
            "max_extra_cost_to_match_nospec": DMTP_AL - c8,
            "max_extra_cost_to_match_plain_dflash2": DMTP_AL / plain_ratio - c8,
            "extra_cost_rows": extra_rows,
        })
    byte_rows = []
    for scenario, costs in BYTE_SCENARIOS.items():
        plain_bytes = CACHE3072_REFERENCE_BYTES_MIB * costs["plain_width3_cost"] / row["plain_al"]
        dmtp_bytes = CACHE3072_REFERENCE_BYTES_MIB * costs["dmtp_width8_cost"] / DMTP_AL
        byte_rows.append({
            "scenario": scenario,
            "plain_width3_byte_cost_ratio": costs["plain_width3_cost"],
            "dmtp_width8_byte_cost_ratio": costs["dmtp_width8_cost"],
            "plain_estimated_mib_per_output": plain_bytes,
            "dmtp_estimated_mib_per_output": dmtp_bytes,
            "plain_bytes_reduction_vs_nospec": CACHE3072_REFERENCE_BYTES_MIB / plain_bytes,
            "dmtp_bytes_reduction_vs_nospec": CACHE3072_REFERENCE_BYTES_MIB / dmtp_bytes,
            "dmtp_bytes_ratio_vs_plain": dmtp_bytes / plain_bytes,
        })
    domain_rows.append({
        **row,
        "plain_measured_speed_ratio_vs_nospec": plain_ratio,
        "plain_effective_width3_cycle_cost_ratio_including_draft_and_overhead": c3_eff,
        "dmtp_width8_scenarios": scenario_rows,
        "byte_proxy_rows": byte_rows,
    })

macro_plain_ratio = (sum(r["plain_tps"] for r in PLAIN_ROWS) / len(PLAIN_ROWS)) / (sum(r["nospec_tps"] for r in PLAIN_ROWS) / len(PLAIN_ROWS))

out = {
    "schema": "qwen4boom.dmtp-al505-cache3072-addendum.v1",
    "generated_utc": datetime.now(timezone.utc).isoformat(),
    "status": "INCONCLUSIVE__DMTP_AL505_CAN_WIN_ONLY_IF_WIDTH8_COST_SATURATES_NEAR_MEASURED_NMAX3_COST__LINEAR_WIDTH_INFLATION_IS_NEGATIVE_EVEN_BEFORE_EXTRA_MTP_COST",
    "inputs": {
        "coordinator_measured_correct_template_cache3072_nmax3_exact_pass": PLAIN_ROWS,
        "dmtp_sidecar_claimed_al_width8_untrusted": DMTP_AL,
        "cache3072_reference_nospec_bytes_mib_per_output": CACHE3072_REFERENCE_BYTES_MIB,
        "cache3072_reference_bytes_source_sha256": "2119a2ab4b8f627e8e3f7b2f9b5126e4a521824c42db0790d4a9ff58089616d9",
        "byte_width2_lower_penalty_from_cache3584_production_inputs": BYTE_PENALTY_W2,
    },
    "model": {
        "plain_speed_ratio": "r_plain = plain_tps / nospec_tps",
        "effective_width3_cost": "C3 = AL_plain / r_plain; includes verification, draft and overhead because no isolated scan cost exists",
        "dmtp_speed_ratio": "r_dmtp = 5.05 / (C8 + f_extra), where f_extra is native-MTP first-token cost per block normalized to one nospec token cycle",
        "linear_width8_extrapolation": "C8 = 1 + 3.5*(C3-1), derived from C(w)=1+s(w-1) anchored at width3; uncertain and not measured",
        "bytes": "B = 104.341064 MiB * C_bytes(width) / AL; no matched cache3072 byte rows were supplied, so byte costs are proxy scenarios only",
    },
    "domain_rows": domain_rows,
    "summary": {
        "plain_mean_speed_ratio_macro_average": macro_plain_ratio,
        "plain_interpretation": "math positive but code/en negative; macro average approximately neutral/negative",
        "dmtp_positive_condition": "AL5.05 overcomes measured width inflation only if effective width8 cost stays near the measured nmax3 cost, roughly C8 2.28-2.74",
        "dmtp_negative_condition": "if width cost scales linearly from the measured nmax3 anchor, C8 becomes roughly 5.49-7.09 and even zero-extra DMTP is below nospec and below plain DFlash2",
    },
    "limitations": [
        "arithmetic addendum only; no implementation or probe duplication",
        "DMTP AL5.05 is an external claim on quantized IQ3_S and is untrusted for this runtime/target",
        "native MTP first-token cost is parameterized, not measured",
        "effective width3 cost includes draft and overhead, so width8 extrapolation is uncertain",
        "byte estimates use cache3584 width2 byte penalty and a reference cache3072 nospec byte floor, not matched per-domain byte measurements",
        "exact PASS applies only to the supplied plain corrected-template measurements, not to DMTP sidecar",
    ],
}

OUT.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
print(OUT)
