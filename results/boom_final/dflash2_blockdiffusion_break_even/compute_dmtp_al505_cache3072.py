#!/usr/bin/env python3
import json
from datetime import datetime, timezone
from pathlib import Path

OUT = Path(__file__).with_name("dmtp_al505_cache3072_addendum.json")

DMTP_AL = 5.05
EXTRA_MTP_COST_RATIOS = [0.0, 0.05, 0.10, 0.20]
AL_GAIN_SCENARIOS = [1.0, 1.2, 1.5, 2.0]
CACHE3072_REFERENCE_BYTES_MIB = 104.341064

CORRECT_TEMPLATE_NMAX3 = [
    {"domain": "math", "plain_al": 2.67, "plain_tps": 2.56, "nospec_tps": 2.19},
    {"domain": "code", "plain_al": 2.56, "plain_tps": 2.41, "nospec_tps": 2.58},
    {"domain": "en", "plain_al": 2.47, "plain_tps": 2.48, "nospec_tps": 2.75},
]

RAW_WIDTH_ANCHOR = {
    "domain": "math",
    "cache": 3072,
    "nospec_tps": 3.02,
    "nmax3_al": 2.19,
    "nmax3_tps": 2.26,
    "nmax7_tps": 1.83,
    "nmax7_al": None,
    "template": "raw/uncorrected for the width-scaling pair; nmax7 AL and exact byte delta were not supplied",
}
CACHE1024_CONTRAST = {"nospec_tps": 1.471, "nmax7_tps": 0.943}

plain_rows = []
for row in CORRECT_TEMPLATE_NMAX3:
    ratio = row["plain_tps"] / row["nospec_tps"]
    plain_rows.append({
        **row,
        "plain_speed_ratio_vs_nospec": ratio,
        "effective_width3_cycle_cost_ratio": row["plain_al"] / ratio,
    })

raw_r3 = RAW_WIDTH_ANCHOR["nmax3_tps"] / RAW_WIDTH_ANCHOR["nospec_tps"]
raw_c3 = RAW_WIDTH_ANCHOR["nmax3_al"] / raw_r3
# If AL7/AL3 >= 1, then T7/T3 = (AL7/AL3) * (S3/S7) >= S3/S7.
width7_cycle_time_inflation_lower = RAW_WIDTH_ANCHOR["nmax3_tps"] / RAW_WIDTH_ANCHOR["nmax7_tps"]
width7_cost_lower = raw_c3 * width7_cycle_time_inflation_lower

width7_rows = []
for gain in AL_GAIN_SCENARIOS:
    c7 = width7_cost_lower * gain
    extra_rows = []
    for extra in EXTRA_MTP_COST_RATIOS:
        ratio = DMTP_AL / (c7 + extra)
        tps = ratio * RAW_WIDTH_ANCHOR["nospec_tps"]
        extra_rows.append({
            "extra_native_mtp_first_token_cost_ratio": extra,
            "dmtp_speed_ratio_vs_raw_nospec": ratio,
            "dmtp_estimated_tps_using_raw_math_nospec": tps,
            "dmtp_speed_ratio_vs_plain_nmax3_raw": tps / RAW_WIDTH_ANCHOR["nmax3_tps"],
            "dmtp_speed_ratio_vs_plain_nmax7_raw": tps / RAW_WIDTH_ANCHOR["nmax7_tps"],
        })
    width7_rows.append({
        "assumed_al7_over_al3_gain": gain,
        "width7_effective_cost_ratio": c7,
        "zero_extra_dmtp_speed_ratio_vs_raw_nospec": extra_rows[0]["dmtp_speed_ratio_vs_raw_nospec"],
        "zero_extra_dmtp_estimated_tps": extra_rows[0]["dmtp_estimated_tps_using_raw_math_nospec"],
        "zero_extra_dmtp_speed_ratio_vs_plain_nmax3_raw": extra_rows[0]["dmtp_speed_ratio_vs_plain_nmax3_raw"],
        "zero_extra_dmtp_speed_ratio_vs_plain_nmax7_raw": extra_rows[0]["dmtp_speed_ratio_vs_plain_nmax7_raw"],
        "max_extra_cost_to_match_raw_nospec": DMTP_AL - c7,
        "extra_cost_rows": extra_rows,
    })

# Byte proxy retained only as a cold/steady-state uncertainty illustration.  It is not an exact nmax7 measurement.
BYTE_W2_LOWER = 112.5 / 108.3
BYTE_PENALTY_W2 = BYTE_W2_LOWER - 1.0
byte_proxy = {
    "cache3072_reference_nospec_mib_per_output": CACHE3072_REFERENCE_BYTES_MIB,
    "optimistic_saturated_width7_cost": BYTE_W2_LOWER,
    "linear_width7_cost_uncertain": 1.0 + 6.0 * BYTE_PENALTY_W2,
    "pessimistic_disjoint_width7_cost": 7.0,
    "optimistic_dmtp_al505_mib_per_output": CACHE3072_REFERENCE_BYTES_MIB * BYTE_W2_LOWER / DMTP_AL,
    "linear_dmtp_al505_mib_per_output": CACHE3072_REFERENCE_BYTES_MIB * (1.0 + 6.0 * BYTE_PENALTY_W2) / DMTP_AL,
    "pessimistic_dmtp_al505_mib_per_output": CACHE3072_REFERENCE_BYTES_MIB * 7.0 / DMTP_AL,
}

out = {
    "schema": "qwen4boom.dmtp-al505-cache3072-addendum.v2",
    "generated_utc": datetime.now(timezone.utc).isoformat(),
    "status": "INCONCLUSIVE__EXACT_NMAX7_FULL_WIDTH_ANCHOR_REPLACES_EXTRAPOLATION__DMTP_POSITIVE_ONLY_FOR_LOW_WIDTH7_ACCEPTANCE_GAIN_OR_COST_SATURATION__COLD_CACHE_BYTES_NOT_STEADY_STATE",
    "inputs": {
        "correct_template_cache3072_nmax3_exact_pass": CORRECT_TEMPLATE_NMAX3,
        "raw_cache3072_width_anchor": RAW_WIDTH_ANCHOR,
        "cache1024_nmax7_contrast": CACHE1024_CONTRAST,
        "dmtp_sidecar_claimed_al_width7or8_untrusted": DMTP_AL,
        "metadata_correction": "public DFlash2 q4 metadata/loader reports block_size=8, so existing nmax7 is the exact full-width verification shape relevant to DMTP width7 rather than an extrapolated width",
    },
    "derived_width_anchor": {
        "raw_nmax3_speed_ratio_vs_nospec": raw_r3,
        "raw_nmax3_effective_cycle_cost": raw_c3,
        "nmax7_vs_nmax3_cycle_time_inflation_lower_bound": width7_cycle_time_inflation_lower,
        "nmax7_effective_cost_lower_bound": width7_cost_lower,
        "lower_bound_assumption": "AL7/AL3 >= 1; if deeper verification accepts more tokens, true width7 cost is higher by the same gain factor",
        "cache1024_nmax7_speed_ratio_vs_nospec": CACHE1024_CONTRAST["nmax7_tps"] / CACHE1024_CONTRAST["nospec_tps"],
    },
    "correct_template_nmax3_rows": plain_rows,
    "dmtp_width7_anchor_rows": width7_rows,
    "critical_acceptance_gain_threshold": {
        "max_al7_over_al3_gain_for_zero_extra_dmtp_to_match_nospec": DMTP_AL / width7_cost_lower,
        "meaning": "if actual AL7/AL3 exceeds this factor, even zero-extra-cost DMTP cannot match nospec under the measured width-cost lower-bound scaling",
    },
    "byte_proxy_not_exact": {
        **byte_proxy,
        "cold_start_vs_steady_state_warning": "the underlying harness rows are cold-cache and only 48 output tokens; frequency-cache warmup likely overstates steady-state bytes, and the exact nmax7 read-byte delta was not supplied in the coordinator anchor",
    },
    "summary": {
        "plain_correct_template_interpretation": "math positive but code/en negative; exact PASS does not make plain DFlash economically strong",
        "dmtp_positive_condition": "claimed AL5.05 beats nospec under the exact width7 lower-bound cost only when the true width7 acceptance gain over nmax3 is modest enough that C7 remains below 5.05 before native-MTP cost",
        "dmtp_negative_condition": "if AL7/AL3 is around 1.5, zero-extra DMTP is already only about 0.93x nospec; at gain 2.0 about 0.70x",
    },
    "limitations": [
        "arithmetic update only; no implementation or probes",
        "nmax7 AL and exact read-byte delta were not supplied, so width7 cost is a lower bound plus acceptance-gain scenarios, not a complete measurement decomposition",
        "raw width-scaling pair uses raw/uncorrected template; correct-template nmax3 rows are separate evidence and should not be treated as the same run",
        "cold-cache 48-token harness rows can overstate steady-state bytes because frequency-cache warmup is included",
        "DMTP AL5.05 is an external quantized IQ3_S claim and exactness/runtime integration are unproven",
        "native MTP first-token cost is parameterized, not measured",
    ],
}

OUT.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
print(OUT)
