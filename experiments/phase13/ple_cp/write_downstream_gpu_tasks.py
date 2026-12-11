#!/usr/bin/env python3
"""Write bounded downstream handoff matrix and Agent4 GPU task queue."""
from __future__ import annotations

import csv
import json

from phase13_common import OUT, json_dump
from cp_format import cp_direct_layout
from cps3_format import cps3_direct_layout

PHASE12_NONPLE_RC1_BYTES = 7_224_631_632
TOTAL_BUDGET = 10_000_000_000


def read_csv(name):
    with (OUT / name).open() as f:
        return list(csv.DictReader(f))


def metric(rows, candidate):
    return next(r for r in rows if r["candidate"] == candidate)


def downstream_row(name, role, payload_b, direct_total, control, m, status="READY_FOR_CONTROLLED_GPU_EVALUATION"):
    complete = PHASE12_NONPLE_RC1_BYTES + int(direct_total)
    return {
        "candidate": name,
        "role": role,
        "payload_bytes_per_row": payload_b,
        "direct_format_total_bytes_including_decoder_metadata": int(direct_total),
        "complete_projection_with_substitute_phase12_nonple_bytes": complete,
        "margin_to_10gb_with_substitute_nonple": TOTAL_BUDGET - complete,
        "validation_output_mean": m["validation_output_mean"],
        "validation_majority_unseen_output_mean": m["validation_majority_unseen_output_mean"],
        "validation_worst_domain_output_mean": m["validation_worst_domain_output_mean"],
        "calibration_unseen_row_rel_l2_mean": m["calibration_unseen_row_rel_l2_mean"],
        "equal_byte_control": control or "none_measured",
        "downstream_mean_domain_kld": "NOT_MEASURED",
        "downstream_worst_domain_kld": "NOT_MEASURED",
        "downstream_ppl_ratio": "NOT_MEASURED",
        "generation_quality": "NOT_MEASURED",
        "agent4_status": status,
        "evidence": "local exact-operator MEASURED; downstream NOT_MEASURED; complete projection uses substitute Phase12 non-PLE ledger because final Agent1/Agent2 Phase13 bytes are not yet fixed",
    }


def main() -> None:
    learned = read_csv("LEARNED_DECODER_PARETO.csv")
    records = []

    s3audit = json.loads((OUT / "SCALE3_ADAPTATION_AUDIT.json").read_text())
    s3layout = cps3_direct_layout((OUT / "cp1p0_s3_mlp_denoiser.cpmlp13").stat().st_size)
    s3metrics = {
        "validation_output_mean": s3audit["functional_metrics"]["validation_output_mean"],
        "validation_majority_unseen_output_mean": s3audit["functional_metrics"]["validation_majority_unseen_output_mean"],
        "validation_worst_domain_output_mean": s3audit["functional_metrics"]["validation_worst_domain_output_mean"],
        "calibration_unseen_row_rel_l2_mean": s3audit["row_metrics"]["calibration_unseen_row_rel_l2_mean"],
    }
    records.append(downstream_row("cp1p0_s3_mlp_denoiser", "compact_candidate", f"{s3layout['payload_bytes_per_row_effective']:.9f}", s3layout["total_bytes"], "pvq17_m17", s3metrics))

    cp1_total = cp_direct_layout(1.0, "log8", (OUT / "cp1p0_mlp_denoiser.cpmlp13").stat().st_size)["total_bytes"]
    records.append(downstream_row("cp1p0_log8_mlp_denoiser", "compact_fallback_higher_bytes", 17, cp1_total, "pvq17_m17", metric(learned, "cp1p0_log8_mlp_denoiser"), "SECONDARY_ONLY_IF_S3_FORMAT_REJECTED"))

    cp15_total = cp_direct_layout(1.5, "log8", (OUT / "cp1p5_mlp_denoiser.cpmlp13").stat().st_size)["total_bytes"]
    records.append(downstream_row("cp1p5_log8_mlp_denoiser", "intermediate_if_agent2_budget_allows", 25, cp15_total, "none_measured", metric(learned, "cp1p5_log8_mlp_denoiser")))

    cp2_total = cp_direct_layout(2.0, "log8", (OUT / "cp2p0_mlp_denoiser.cpmlp13").stat().st_size)["total_bytes"]
    records.append(downstream_row("cp2p0_log8_mlp_denoiser", "high_rate_reference", 33, cp2_total, "pvq33_h33", metric(learned, "cp2p0_log8_mlp_denoiser")))

    for control, payload_b, outmean, unseen, worst in [
        ("pvq17_m17", 17, "0.373953", "0.398287", "0.408345"),
        ("pvq33_h33", 33, "0.203177", "0.218247", "0.225592"),
    ]:
        records.append({
            "candidate": control,
            "role": "equal_byte_control",
            "payload_bytes_per_row": payload_b,
            "direct_format_total_bytes_including_decoder_metadata": "see Phase12 exact layout",
            "complete_projection_with_substitute_phase12_nonple_bytes": "see Phase12",
            "margin_to_10gb_with_substitute_nonple": "see Phase12",
            "validation_output_mean": outmean,
            "validation_majority_unseen_output_mean": unseen,
            "validation_worst_domain_output_mean": worst,
            "calibration_unseen_row_rel_l2_mean": "",
            "equal_byte_control": "self",
            "downstream_mean_domain_kld": "0.37608584328982536" if control == "pvq17_m17" else "NOT_MEASURED_IN_PHASE13",
            "downstream_worst_domain_kld": "1.1911370084592159" if control == "pvq17_m17" else "NOT_MEASURED_IN_PHASE13",
            "downstream_ppl_ratio": "1.263734456238201" if control == "pvq17_m17" else "NOT_MEASURED_IN_PHASE13",
            "generation_quality": "toy prompts passed despite catastrophic KLD; not quality proof" if control == "pvq17_m17" else "NOT_MEASURED_IN_PHASE13",
            "agent4_status": "MEASURED_CONTROLLED_SURROGATE_PR50_CATASTROPHIC_FAIL" if control == "pvq17_m17" else "CONTROL_REQUIRED_FOR_PAIRED_COMPARISON",
            "evidence": "Agent4 PR50 controlled teacher-forced external replacement surrogate measured catastrophic quality fail; not local Agent3 measurement; not integrated packed codec" if control == "pvq17_m17" else "local exact-operator control; downstream NOT_MEASURED",
        })
    keys = list(records[0].keys())
    with (OUT / "PLE_DOWNSTREAM.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, keys, lineterminator="\n")
        w.writeheader(); w.writerows(records)

    tasks = {
        "schema": "phase13.agent3_gpu_tasks.v1",
        "queue_owner": "Agent4",
        "do_not_start_without_agent4_queue": True,
        "preparation_tasks": [
            {
                "task_id": "full_table_cps3_encoding_or_cpu_cluster_dispatch",
                "priority": 0,
                "purpose": "produce semantic full-table CPS3 payloads from original PLE rows; bounded Agent3 VM lacks the full checkpoint/table",
                "measured_cpu_pilot": "optimized exact-output CP1 streaming encoder measured 2135 rows/s on 8 VM cores for first4096 canonical GGUF rows (direct-encode median1858 rows/s); linear full-table projection about21-24 hours of 8-core CPU time, so GPU preparation or distributed CPU is still recommended",
                "output_format": "CPS3E13 row_id+17B transport stream (16B CP1 code + uint8 3-bit scale index), then cps3_format.build_cps3_direct_container",
            }
        ],
        "primary_protocol": [
            {
                "task_id": "ple_cps3mlp_vs_pvq17_compact",
                "priority": 1,
                "candidates": ["cp1p0_s3_mlp_denoiser", "pvq17_m17"],
                "purpose": "measure compact lower-byte CPS3 candidate downstream KLD/PPL/generation; PVQ17 control was already measured catastrophic in Agent4 PR50, so reuse that exact control rather than rerunning it unless exactness differs",
                "known_control_result": {"candidate": "pvq17_m17", "mean_domain_kld": 0.37608584328982536, "worst_domain_kld": 1.1911370084592159, "ppl_ratio": 1.263734456238201, "source": "Agent4 PR50 controlled surrogate"},
                "required_outputs": ["mean_domain_kld", "worst_domain_kld", "ppl_ratio", "accepted_generation_examples", "rejection/identity controls"],
            },
            {
                "task_id": "ple_cp2mlp_vs_pvq33_equal33",
                "priority": 2,
                "candidates": ["cp2p0_log8_mlp_denoiser", "pvq33_h33"],
                "purpose": "high-rate reference ceiling and independent confirmation that CP gain survives downstream",
                "required_outputs": ["mean_domain_kld", "worst_domain_kld", "ppl_ratio"],
            },
        ],
        "optional_ablation": {
            "task_id": "ple_cp1s3_base_vs_cp1s3mlp",
            "condition": "run only if primary compact result is positive or ambiguous",
            "purpose": "separate trellis representation gain from learned denoiser adaptation",
        },
        "inputs": {
            "candidate_manifest": "research/phase13/ple_cp/PLE_CANDIDATE.json",
            "compact_transport_stream": "research/phase13/ple_cp/cp1p0_s3_bounded.cpenc13",
            "compact_scale_table": "research/phase13/ple_cp/cp1p0_s3_scale_table.bin",
            "compact_test_vectors": "research/phase13/ple_cp/CPS3_TEST_VECTORS.npz",
            "test_vectors": "research/phase13/ple_cp/CP_TRELLIS_TEST_VECTORS.npz",
            "bounded_sparse_artifacts": ["research/phase13/ple_cp/cp1p0_log8_bounded.plecp13", "research/phase13/ple_cp/cp2p0_log8_bounded.plecp13"],
            "decoder_weights": ["research/phase13/ple_cp/cp1p0_s3_mlp_denoiser.cpmlp13", "research/phase13/ple_cp/cp2p0_mlp_denoiser.cpmlp13"],
            "runtime_spec": "research/phase13/ple_cp/HANDOFF.md",
        },
        "hard_requirements": [
            "use exact original row-id hash semantics; no rehashing",
            "verify CPS3 scale-index bitpacking and scale table [29,32,33,34,35,36,39,44] against CPS3_TEST_VECTORS",
            "verify selected row ids and decoded vectors against CP_TRELLIS_TEST_VECTORS before quality evaluation",
            "do not train or tune on validation/test during downstream evaluation",
            "report insufficient statistical power as INCONCLUSIVE rather than GO",
        ],
    }
    json_dump(OUT / "GPU_TASKS.json", tasks)
    print(json.dumps({"event": "phase13_downstream_gpu_tasks", "rows": len(records)}, sort_keys=True))


if __name__ == "__main__":
    main()
