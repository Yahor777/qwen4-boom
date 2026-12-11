#!/usr/bin/env python3
"""Write bounded downstream handoff matrix and Agent4 GPU task queue."""
from __future__ import annotations

import csv
import json

from phase13_common import OUT, json_dump
from cp_format import cp_direct_layout
from cps3_format import cps3_direct_layout

PHASE13_COORDINATED_NONPLE_BYTES = 7_263_259_232
TOTAL_BUDGET = 10_000_000_000


def read_csv(name):
    with (OUT / name).open() as f:
        return list(csv.DictReader(f))


def metric(rows, candidate):
    return next(r for r in rows if r["candidate"] == candidate)


def downstream_row(name, role, payload_b, direct_total, control, m, status="READY_FOR_CONTROLLED_GPU_EVALUATION"):
    complete = PHASE13_COORDINATED_NONPLE_BYTES + int(direct_total)
    return {
        "candidate": name,
        "role": role,
        "payload_bytes_per_row": payload_b,
        "direct_format_total_bytes_including_decoder_metadata": int(direct_total),
        "complete_projection_with_phase13_coordinated_nonple_bytes": complete,
        "margin_to_10gb_with_phase13_coordinated_nonple": TOTAL_BUDGET - complete,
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
        "evidence": "local exact-operator MEASURED; downstream NOT_MEASURED; complete projection uses coordinated Phase13 non-PLE ledger from Agent1 theoretical recipe (core excl MTP + PR49 experts + vision + DFlash2 + metadata); it is still a projection, not an integrated artifact",
    }


def main() -> None:
    learned = read_csv("LEARNED_DECODER_PARETO.csv")
    records = []

    functional = read_csv("FUNCTIONAL_DECODER_SCREEN.csv")
    warm = metric(functional, "cp1p0_s3_coordinate_warm_functional_mlp_denoiser")
    s3layout = cps3_direct_layout((OUT / "cp1p0_s3_mlp_denoiser.cpmlp13").stat().st_size)
    s3metrics = {
        "validation_output_mean": warm["validation_output_mean"],
        "validation_majority_unseen_output_mean": warm["validation_majority_unseen_output_mean"],
        "validation_worst_domain_output_mean": warm["validation_worst_domain_output_mean"],
        "calibration_unseen_row_rel_l2_mean": warm["calibration_unseen_row_rel_l2_mean"],
    }
    exc_audit = json.loads((OUT / "EXCEPTION_ARTIFACT_AUDIT.json").read_text())
    exc_pareto = read_csv("EXCEPTION_MEMORY_PARETO.csv")
    exc_metrics_raw = metric(exc_pareto, "cps3_functional_plus_exact_exceptions22614")
    exc_metrics = {
        "validation_output_mean": float(exc_metrics_raw["validation_output_mean"]),
        "validation_majority_unseen_output_mean": float(exc_metrics_raw["validation_majority_unseen_output_mean"]),
        "validation_worst_domain_output_mean": float(exc_metrics_raw["validation_worst_domain_output_mean"]),
        "calibration_unseen_row_rel_l2_mean": s3metrics["calibration_unseen_row_rel_l2_mean"],
    }
    combined_total = int(s3layout["total_bytes"]) + int(exc_audit["size_bytes"])
    combined_effective = float(s3layout["payload_bytes_per_row_effective"]) + int(exc_audit["size_bytes"]) / 160003086
    records.append(downstream_row("cp1p0_s3_mlp_exact_exceptions_allcal", "compact_candidate", f"{combined_effective:.9f}", combined_total, "pvq17_m17", exc_metrics))
    records[-1]["evidence"] = "local exact-operator MEASURED for hybrid fallback+exact exceptions; downstream NOT_MEASURED; complete projection uses coordinated Phase13 non-PLE ledger and remains a projection, not an integrated artifact"
    records.append(downstream_row("cp1p0_s3_mlp_denoiser", "compact_fallback_no_exceptions", f"{s3layout['payload_bytes_per_row_effective']:.9f}", s3layout["total_bytes"], "pvq17_m17", s3metrics))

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
            "complete_projection_with_phase13_coordinated_nonple_bytes": "see Phase12",
            "margin_to_10gb_with_phase13_coordinated_nonple": "see Phase12",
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
                "purpose": "produce semantic full-table CPS3 payloads from canonical PLE rows; input table is available/reproducible, but exact CPU encoding remains a multi-hour compute job",
                "measured_cpu_pilot": "optimized exact-output CP1 streaming encoder measured 2135 rows/s on 8 VM cores for first4096 canonical GGUF rows (direct-encode median1858 rows/s); linear full-table projection about21-24 hours of 8-core CPU time. A batched exact PyTorch Viterbi backend is implemented and CPU-exactness-tested, but CUDA throughput is NOT_MEASURED; run a small pilot before committing to full-table encoding.",
                "output_format": "CPS3E13 row_id+17B transport stream (16B CP1 code + uint8 3-bit scale index), then cps3_format.build_cps3_direct_container",
                "recommended_command": "streaming_cp_encoder.py <canonical-ngram.gguf> <output.cpenc13> --bits-per-value 1.0 --scale-format log8 --scale3-table 29,32,33,34,35,36,39,44 --input-offset 192 --chunk-rows 1024 --checkpoint-dir <checkpoint-dir> --backend torch --device cuda --torch-batch-rows 64",
            }
        ],
        "primary_protocol": [
            {
                "task_id": "ple_cps3mlp_exc_vs_pvq17_compact",
                "priority": 1,
                "candidates": ["cp1p0_s3_mlp_exact_exceptions_allcal", "pvq17_m17"],
                "purpose": "measure compact lower-byte CPS3+exact-exception candidate downstream KLD/PPL/generation; PVQ17 control was already measured catastrophic in Agent4 PR50, so reuse that exact control rather than rerunning it unless exactness differs",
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
            "purpose": "separate trellis representation gain, exact-exception coverage and learned denoiser adaptation; primary decoder is coordinate-warm exact-operator functional fine-tune, with coordinate-only weights retained as ablation",
            "coordinate_decoder": "cp1p0_s3_coordinate_mlp_denoiser.cpmlp13 is coordinate-only ablation; primary cpmlp13 is coordinate-warm functional fine-tune; never count both in release size",
            "coordinate_decoder_input": "research/phase13/ple_cp/cp1p0_s3_coordinate_mlp_denoiser.cpmlp13",
        },
        "inputs": {
            "candidate_manifest": "research/phase13/ple_cp/PLE_CANDIDATE.json",
            "compact_transport_stream": "research/phase13/ple_cp/cp1p0_s3_bounded.cpenc13",
            "compact_scale_table": "research/phase13/ple_cp/cp1p0_s3_scale_table.bin",
            "compact_test_vectors": "research/phase13/ple_cp/CPS3_TEST_VECTORS.npz",
            "exception_memory": "research/phase13/ple_cp/cp1p0_s3_exact_exceptions.pleexc13",
            "exception_test_vectors": "research/phase13/ple_cp/EXCEPTION_TEST_VECTORS.npz",
            "test_vectors": "research/phase13/ple_cp/CP_TRELLIS_TEST_VECTORS.npz",
            "bounded_sparse_artifacts": ["research/phase13/ple_cp/cp1p0_log8_bounded.plecp13", "research/phase13/ple_cp/cp2p0_log8_bounded.plecp13"],
            "decoder_weights": ["research/phase13/ple_cp/cp1p0_s3_mlp_denoiser.cpmlp13", "research/phase13/ple_cp/cp2p0_mlp_denoiser.cpmlp13"],
            "runtime_spec": "research/phase13/ple_cp/HANDOFF.md",
        },
        "hard_requirements": [
            "use exact original row-id hash semantics; no rehashing",
            "verify CPS3 scale-index bitpacking and scale table [29,32,33,34,35,36,39,44] against CPS3_TEST_VECTORS",
            "verify exact exception row ids, binary-search hits/misses and BF16 decode against EXCEPTION_TEST_VECTORS; exception rows bypass CPMLP while fallback rows use CPS3+denoiser",
            "verify selected row ids and decoded vectors against CP_TRELLIS_TEST_VECTORS before quality evaluation",
            "do not train or tune on validation/test during downstream evaluation",
            "report insufficient statistical power as INCONCLUSIVE rather than GO",
            "if using the torch/CUDA preparation backend, compare a bounded sample against the native CPU encoder and report exact-match rate plus decoded-row relL2; CUDA bitwise parity is NOT_ASSUMED",
        ],
    }
    json_dump(OUT / "GPU_TASKS.json", tasks)
    print(json.dumps({"event": "phase13_downstream_gpu_tasks", "rows": len(records)}, sort_keys=True))


if __name__ == "__main__":
    main()
