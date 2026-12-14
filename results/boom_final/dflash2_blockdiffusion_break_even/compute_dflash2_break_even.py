#!/usr/bin/env python3
import json
from datetime import datetime, timezone
from pathlib import Path

OUT = Path(__file__).with_name("dflash2_break_even_summary.json")

R1 = 7.485
R2_FIXED = 6.787
R2_ADAPTIVE = 7.584
B1_MIB = 108.3
B2_FIXED_MIB = 112.5
B2_ADAPTIVE_MIB = 109.8
STRICT_TOK_S = 100.0
STRICT_BYTES_PER_TOKEN = 14_000_000
STRICT_MIB_PER_TOKEN = STRICT_BYTES_PER_TOKEN / (1024 * 1024)

# Coordinator-supplied production width measurements.  They are end-to-end accepted-output
# measurements, not isolated kernel/scan costs, so the cost factors below are optimistic lower evidence.
TIME_W2_LOWER = R1 / R2_FIXED
TIME_PENALTY_W2 = TIME_W2_LOWER - 1.0
BYTES_W2_LOWER = B2_FIXED_MIB / B1_MIB
BYTES_PENALTY_W2 = BYTES_W2_LOWER - 1.0

# Bounded local cache3584 nmax1 diagnostic: 41 accepted draft tokens over 52 draft generations.
# It is not the exact ub4 coordinator shape; use only for sensitivity calibration.
LOCAL_WIDTH1_MEANLEN = 1.0 + 41.0 / 52.0

WIDTH = 8
ACCEPTANCE_LENGTHS = [1.5, 2.0, 3.0, 4.664, 8.0]
DRAFT_COST_RATIOS = [0.0, 0.05, 0.10]

SCENARIOS = {
    "optimistic_saturated_at_width2": {
        "time_cost_width8": TIME_W2_LOWER,
        "bytes_cost_width8": BYTES_W2_LOWER,
        "description": "width8 assumed to cost no more than the optimistic width2 lower evidence; very optimistic",
    },
    "linear_width_extrapolation_uncertain": {
        "time_cost_width8": 1.0 + (WIDTH - 1) * TIME_PENALTY_W2,
        "bytes_cost_width8": 1.0 + (WIDTH - 1) * BYTES_PENALTY_W2,
        "description": "linear extrapolation of the width1/width2 lower evidence to width8; flagged uncertain, not measured",
    },
    "pessimistic_disjoint_expert_union": {
        "time_cost_width8": float(WIDTH),
        "bytes_cost_width8": float(WIDTH),
        "description": "worst-case width8 expert union/verification cost proportional to width",
    },
}

rows = []
for al in ACCEPTANCE_LENGTHS:
    for scenario_name, scenario in SCENARIOS.items():
        ct = scenario["time_cost_width8"]
        cb = scenario["bytes_cost_width8"]
        for draft_cost in DRAFT_COST_RATIOS:
            speedup_ceiling = al / (ct + draft_cost)
            calibrated_speedup = speedup_ceiling / LOCAL_WIDTH1_MEANLEN
            bytes_ceiling = B1_MIB * cb / al
            calibrated_bytes = bytes_ceiling * LOCAL_WIDTH1_MEANLEN
            rows.append({
                "acceptance_length_tokens_per_cycle": al,
                "verification_cost_scenario": scenario_name,
                "verification_time_cost_width8_vs_width1": ct,
                "verification_bytes_cost_width8_vs_width1": cb,
                "draft_forward_cost_ratio_vs_width1_cycle": draft_cost,
                "speedup_ceiling_if_current_width1_meanlen_were_1": speedup_ceiling,
                "accepted_tok_s_ceiling_if_current_width1_meanlen_were_1": R1 * speedup_ceiling,
                "speedup_sensitivity_calibrated_to_local_width1_meanlen_1p788": calibrated_speedup,
                "accepted_tok_s_sensitivity_calibrated_to_local_width1_meanlen_1p788": R1 * calibrated_speedup,
                "bytes_per_output_mib_ceiling_zero_recurrent_draft_reads": bytes_ceiling,
                "bytes_per_output_mib_sensitivity_calibrated_to_local_width1_meanlen_1p788": calibrated_bytes,
                "bytes_per_output_bytes_ceiling_zero_recurrent_draft_reads": bytes_ceiling * 1024 * 1024,
            })

perfect_rows = [r for r in rows if r["acceptance_length_tokens_per_cycle"] == 8.0 and r["draft_forward_cost_ratio_vs_width1_cycle"] == 0.0]
strict_speed_ratio = STRICT_TOK_S / R1
strict_bytes_reduction_ratio = (B1_MIB * 1024 * 1024) / STRICT_BYTES_PER_TOKEN

required_al_speed_no_cost_increase = STRICT_TOK_S / R1
required_al_bytes_optimistic_width1_meanlen1 = strict_bytes_reduction_ratio
required_al_bytes_calibrated = strict_bytes_reduction_ratio * LOCAL_WIDTH1_MEANLEN

out = {
    "schema": "qwen4boom.dflash2-blockdiffusion-break-even.v1",
    "generated_utc": datetime.now(timezone.utc).isoformat(),
    "status": "CEILING_SCREEN_ONLY__NO_IMPLEMENTATION__STRICT_100_TOKS_AND_STRICT_BYTES_IMPOSSIBLE_FROM_CURRENT_PRODUCTION_WIDTH8_SHAPE",
    "inputs": {
        "coordinator_supplied_production_width1_mtp_cache3584_ub4_mathcode": {
            "accepted_tok_s": R1,
            "process_read_mib_per_accepted_output": B1_MIB,
        },
        "fixed_width2": {
            "accepted_tok_s": R2_FIXED,
            "process_read_mib_per_accepted_output": B2_FIXED_MIB,
        },
        "adaptive_width2_context_only_not_used_for_fixed_cost": {
            "accepted_tok_s": R2_ADAPTIVE,
            "process_read_mib_per_accepted_output": B2_ADAPTIVE_MIB,
        },
        "strict_gates": {
            "accepted_tok_s": STRICT_TOK_S,
            "bytes_per_accepted_output": STRICT_BYTES_PER_TOKEN,
            "mib_per_accepted_output": STRICT_MIB_PER_TOKEN,
        },
        "dflash2_q4km": {
            "file_bytes": 240356608,
            "sha256": "a03cca1d7211e663fd032689fe8c128c7d7e8cb47f19632747875fa75cee0cac",
            "verification_width": WIDTH,
            "published_greedy_acceptance_length_untrusted_for_this_runtime": 4.664,
        },
        "local_width1_meanlen_sensitivity": {
            "value": LOCAL_WIDTH1_MEANLEN,
            "source": "cache3584 nmax1 diagnostic: 41 accepted draft tokens / 52 generated draft tokens; ub2/n48, not exact ub4 coordinator shape",
        },
        "reference_artifact_sha256": {
            "densec_integrated_mtp_pacer_cache3584_summary": "e349f8025aac1ae9972e05262c53427e97311126b2273b63ecdc17778509d074",
            "host_tier_slope_analysis": "52b087200e90370b66c4a7f68a51bb3d6dba0cf33b7f7d7bc27585e53ceef9d3",
            "phase10_dflash_decision": "c333ba874eb7d7fa8a586f41bc9f6cdcbf8d62ee83868d5f231a40e60c820d81",
            "phase13_width8_benchmark": "a044126fccf5a2910ad604fabb9bf4f74e98fb5d5f59512d84d21692714300e8",
        },
    },
    "derived_width_evidence": {
        "time_width2_lower_cost_ratio": TIME_W2_LOWER,
        "time_width2_lower_penalty": TIME_PENALTY_W2,
        "bytes_width2_lower_cost_ratio": BYTES_W2_LOWER,
        "bytes_width2_lower_penalty": BYTES_PENALTY_W2,
        "warning": "fixed width2 already has positive acceptance, so isolated verification cost growth is greater than or equal to these end-to-end ratios; using them is optimistic",
    },
    "model": {
        "cycle_time_normalized": "T = C8_time + f, where f is one DFlash2 block-draft forward as a fraction of the width1 production cycle",
        "speedup_ceiling": "S = AL / T; this assumes current width1 mean length 1 and is therefore an upper ceiling when current width1 already benefits from MTP",
        "bytes_per_output_ceiling": "B = 108.3 * C8_bytes / AL, with zero recurrent draft SSD reads because q4 draft is device-resident after load",
        "calibrated_sensitivity": "divide speedup and multiply bytes by local width1 mean length 1.788461538 to account for existing nmax1 MTP output/cycle; this is sensitivity, not exact ub4 evidence",
    },
    "verification_cost_scenarios": SCENARIOS,
    "acceptance_length_rows": rows,
    "strict_gate_analysis": {
        "strict_speed_ratio_required_over_width1_reference": strict_speed_ratio,
        "strict_speed_impossible_reason": "with current width1 meanlen m>=1 and cycle time T1, ideal width8 speedup over current width1 is <=8/m<=8 even with zero draft cost and no width8 cost increase; absolute upper bound is 59.88 tok/s",
        "perfect_al8_zero_draft_rows": perfect_rows,
        "absolute_upper_tok_s_if_width1_meanlen1_and_no_width_cost_increase": R1 * WIDTH,
        "upper_tok_s_calibrated_to_local_width1_meanlen_and_no_width_cost_increase": R1 * WIDTH / LOCAL_WIDTH1_MEANLEN,
        "required_acceptance_length_for_100toks_even_with_zero_extra_verification_cost_width1meanlen1": required_al_speed_no_cost_increase,
        "strict_bytes_reduction_ratio_required": strict_bytes_reduction_ratio,
        "required_acceptance_length_for_strict_bytes_zero_width_inflation_width1meanlen1": required_al_bytes_optimistic_width1_meanlen1,
        "required_acceptance_length_for_strict_bytes_zero_width_inflation_calibrated_width1meanlen1p788": required_al_bytes_calibrated,
        "strict_bytes_impossible_reason": "because current width1 meanlen m>=1, perfect AL8 with zero width8 byte inflation has the lowest possible bytes/output bound 108.3/8 = 13.5375 MiB, above strict 13.35144 MiB; measured width penalties and real m>1 only worsen it",
    },
    "memory_note": {
        "draft_file_mib": 240356608 / (1024 * 1024),
        "cache3584_text_shape_measured_process_vram_mib": 5184,
        "cache3584_text_shape_headroom_to_6gib_mib": 960,
        "coordinator_quoted_vision_capable_process_vram_mib": 5765,
        "coordinator_quoted_vision_capable_headroom_to_6gib_mib": 379,
        "device_residency": "229.22MiB draft file nominally fits both headrooms, but activation/scratch/kv memory is not included; no production memory pass is claimed",
    },
    "limitations": [
        "arithmetic ceiling screen only; no implementation, no model download, no RX570 inference",
        "width1/width2 production inputs are end-to-end accepted-output measurements, not isolated verification scan costs",
        "linear width8 extrapolation is uncertain because expert-union overlap can be sublinear or superlinear depending routing/cache state",
        "published AL4.664 is external/untrusted for this runtime; prior local Phase13 greedy exactness for DFlash2 was FAIL/diagnostic-only",
        "draft forward cost is parameterized, not measured; q4 file size does not determine kernel latency",
        "one-time draft load/package bytes are not amortized in per-output streaming bytes",
    ],
}

OUT.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
print(OUT)
