#!/usr/bin/env python3
"""Independent artifact-consistency validator for committed Phase13 Agent3 outputs."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments" / "phase13" / "ple_cp"))
from cp_format import read_sparse_container, decode_sparse_rows
from cps3_format import cps3_direct_layout, pack_scale_indices3, unpack_scale_indices3  # noqa: E402
from cp_trellis import decode_cp_payload, expand_hyb_lut  # noqa: E402
from mlp_decoder_format import PARAM_BYTES, read_mlp_raw  # noqa: E402
from ngram_trace_analysis import PLE_HEAD_VOCAB_SIZES  # noqa: E402
from phase13_common import VALID_ROW_END, sha256_file  # noqa: E402

RESEARCH = ROOT / "research" / "phase13" / "ple_cp"

REQUIRED = [
    "CP_TRELLIS_PARETO.csv",
    "CP_METRIC_TRELLIS_PARETO.csv",
    "LEARNED_DECODER_PARETO.csv",
    "CP_PAIRED_SIGNIFICANCE.csv",
    "ROW_COVERAGE.csv",
    "COMPOSITIONAL_MEMORY_PARETO.csv",
    "RECOVERY_LEARNING_CURVE.csv",
    "PLE_DOWNSTREAM.csv",
    "LOOKUP_BENCHMARK.csv",
    "LARGE_STORAGE_LOOKUP_BENCHMARK.csv",
    "LARGE_STORAGE_CPS3_LOOKUP_BENCHMARK.csv",
    "PLE_CANDIDATE.json",
    "GPU_TASKS.json",
    "FULL_TABLE_ENCODING_AUDIT.json",
    "CP_TRELLIS_TEST_VECTORS.npz",
    "CPS3_LOOKUP_BENCHMARK.csv",
    "CPS3_ARTIFACT_AUDIT.json",
    "SCALE3_ADAPTATION_AUDIT.json",
    "FUNCTIONAL_DECODER_SCREEN.csv",
    "FUNCTIONAL_DECODER_AUDIT.json",
    "EXCEPTION_MEMORY_PARETO.csv",
    "EXCEPTION_ARTIFACT_AUDIT.json",
    "EXCEPTION_LOOKUP_BENCHMARK.csv",
    "EXCEPTION_TEST_VECTORS.npz",
    "cp1p0_s3_exact_exceptions.pleexc13",
    "CPS3_TEST_VECTORS.npz",
    "cp1p0_s3_bounded.cpenc13",
    "cp1p0_s3_mlp_denoiser.cpmlp13",
    "cp1p0_s3_coordinate_mlp_denoiser.cpmlp13",
    "cp1p0_s3_scale_table.bin",
    "cp1p0_log8_bounded.plecp13",
    "cp1p0_mlp_denoiser.cpmlp13",
    "cp2p0_log8_bounded.plecp13",
    "cp2p0_mlp_denoiser.cpmlp13",
    "cp1p5_mlp_denoiser.cpmlp13",
    "cp_hyb_codebook.npz",
    "HANDOFF.md",
    "DECISION.md",
    "REPRODUCE.md",
]


def readcsv(name: str) -> list[dict]:
    return list(csv.DictReader((RESEARCH / name).open()))


def close(a, b, tol=2e-6):
    return abs(float(a) - float(b)) <= tol


def main() -> None:
    checks = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, bool(ok)))
        if not ok:
            raise AssertionError(f"{name}: {detail}")

    for name in REQUIRED:
        check(f"required:{name}", (RESEARCH / name).exists())

    check("inventory", sum(int(x) for x in PLE_HEAD_VOCAB_SIZES) == VALID_ROW_END == 160003086)

    cp = {r["codec"]: r for r in readcsv("CP_TRELLIS_PARETO.csv")}
    check("cp2_beats_pvq33", float(cp["cp2p0_log8"]["validation_output_mean"]) < float(cp["pvq33_h33"]["validation_output_mean"]))
    check("cp1_unseen_beats_pvq17", float(cp["cp1p0_log8"]["validation_majority_unseen_output_mean"]) < float(cp["pvq17_m17"]["validation_majority_unseen_output_mean"]))
    check("cp1_exact17", int(float(cp["cp1p0_log8"]["payload_bytes_per_row"])) == 17)
    check("cp2_exact33", int(float(cp["cp2p0_log8"]["payload_bytes_per_row"])) == 33)

    learned = {r["candidate"]: r for r in readcsv("LEARNED_DECODER_PARETO.csv")}
    check("learned_rows", len(learned) == 18)
    check("cp1_mlp_quality", close(learned["cp1p0_log8_mlp_denoiser"]["validation_output_mean"], 0.3502860120497644) and close(learned["cp1p0_log8_mlp_denoiser"]["validation_majority_unseen_output_mean"], 0.3580144910682073))
    check("cp2_mlp_quality", close(learned["cp2p0_log8_mlp_denoiser"]["validation_output_mean"], 0.17285460179430498))
    check("cp15_mlp_quality", close(learned["cp1p5_log8_mlp_denoiser"]["validation_output_mean"], 0.2445219255293653))
    check("ridge_unseen_overfits", float(learned["cp1p0_log8_ridge_postprocess"]["calibration_unseen_row_rel_l2_mean"]) > float(learned["cp1p0_log8_base"]["calibration_unseen_row_rel_l2_mean"]))

    paired = readcsv("CP_PAIRED_SIGNIFICANCE.csv")
    pkey = {(r["candidate"], r["control"], r["subset"]): r for r in paired}
    r = pkey[("cp1p0_log8_mlp_denoiser", "pvq17_m17", "majority_unseen")]
    check("paired_cp1_unseen_significant", float(r["t95_high"]) < 0)
    r = pkey[("cp1p0_s3_mlp_denoiser", "pvq17_m17", "majority_unseen")]
    check("paired_cps3_unseen_significant", float(r["t95_high"]) < 0)
    r = pkey[("cp2p0_log8_mlp_denoiser", "pvq33_h33", "all")]
    check("paired_cp2_all_significant", float(r["t95_high"]) < 0)
    r = pkey[("cp1p0_s3_mlp_exact_exceptions_allcal", "cp1p0_s3_mlp_denoiser", "all")]
    check("paired_exception_all_docs_negative", r["all_docs_negative"] == "True" and float(r["mean_difference_candidate_minus_control"]) < 0)
    check("paired_ci_low_power_documented", all(int(x["doc_n"]) == 7 for x in paired))

    metric = readcsv("CP_METRIC_TRELLIS_PARETO.csv")
    base2 = float(cp["cp2p0_log8"]["validation_output_mean"])
    check("metric_whitening_not_better", all(float(x["validation_output_mean"]) > base2 for x in metric if x["codec"].startswith("cpmetric2p0")))

    coverage = readcsv("ROW_COVERAGE.csv")
    check("coverage_rows", len(coverage) == 368)
    audit = json.loads((RESEARCH / "ROW_COVERAGE_AUDIT.json").read_text())
    check("coverage_teacher_rows_exact", audit["teacher_lookup_mismatches"] == 0)
    val0 = next(x for x in coverage if x["scope"] == "split" and x["head"] == "0" and x["split"] == "validation")
    check("coverage_unseen_fraction", close(val0["unseen_bucket_access_fraction_vs_calibration"], 0.7734375, 1e-9))

    comp = {r["candidate"]: r for r in readcsv("COMPOSITIONAL_MEMORY_PARETO.csv")}
    check("compositional_no_go", float(comp["hashcomp32_mlp128"]["unseen_row_rel_l2_mean"]) > float(comp["mean_head_fallback"]["unseen_row_rel_l2_mean"]))
    check("compositional_collision_exact_memory", close(comp["exact_train_ngram_memory_plus_mean_fallback"]["validation_hit_fraction"], 0.17703683035714285, 1e-9))

    rec = {r["candidate"]: r for r in readcsv("RECOVERY_LEARNING_CURVE.csv")}
    check("recovery_curve_monotone_diag", float(rec["diag_affine_yx_train128"]["validation_rel_l2_mean"]) > float(rec["diag_affine_yx_train2048"]["validation_rel_l2_mean"]))
    check("recovery_not_solved", float(rec["diag_affine_yx_train2048"]["validation_rel_l2_mean"]) > 0.9)

    candidate = json.loads((RESEARCH / "PLE_CANDIDATE.json").read_text())
    hashes = candidate["artifact_hashes"]
    for name, item in hashes.items():
        check(f"artifact_sha:{name}", sha256_file(RESEARCH / name) == item["sha256"])
        check(f"artifact_size:{name}", (RESEARCH / name).stat().st_size == item["size_bytes"])

    compact_candidate = candidate["compact_candidate"]
    fallback_candidate = candidate["compact_fallback_no_exceptions"]
    layout = compact_candidate["base_direct_layout"]
    expected = cps3_direct_layout((RESEARCH / "cp1p0_s3_mlp_denoiser.cpmlp13").stat().st_size)
    check("candidate_schema_v2", candidate["schema"] == "phase13.ple_candidate.v2")
    check("candidate_is_hybrid_cps3_exceptions", compact_candidate["codec"] == "cp1p0_s3_mlp_exact_exceptions_allcal")
    check("hybrid_preserves_fallback_decoder_fields", compact_candidate["decoder_weights"]["sha256"] == "911489352fef77965a2697f527b13bb585b42b7f3054ac35b6b7be9ce7837405" and compact_candidate["encoded_stream"]["sha256"] == "795b2a25c1be54ab9da004f7919a08a2d45b2fbe66e1233b823d2af914bf187b")
    check("candidate_layout_exact", layout["total_bytes"] == expected["total_bytes"] == 2620235776)
    check("candidate_layout_closure", layout["total_bytes"] == 4096 + layout["metadata_len"] + layout["payload_len"])
    check("candidate_effective_bytes", abs(float(compact_candidate["payload_bytes_per_row_effective"]) - 16.412008803095) < 1e-9)
    check("candidate_combined_bytes", int(compact_candidate["physical_bytes_including_decoder_metadata_and_exceptions"]) == 2626119512)
    check("scale_table_exact", fallback_candidate["scale_table_u8_log8_q"] == [29, 32, 33, 34, 35, 36, 39, 44])
    check("scale_bitpack_roundtrip", np.array_equal(unpack_scale_indices3(pack_scale_indices3(np.arange(8, dtype=np.uint8))), np.arange(8, dtype=np.uint8)))
    check("decoder_raw_size", (RESEARCH / "cp1p0_s3_mlp_denoiser.cpmlp13").stat().st_size == 16 + PARAM_BYTES)
    weights = read_mlp_raw(RESEARCH / "cp1p0_s3_mlp_denoiser.cpmlp13")
    check("decoder_weight_shapes", weights["net__0__weight"].shape == (128, 136) and weights["net__2__weight"].shape == (128, 128))
    cps3audit = json.loads((RESEARCH / "CPS3_ARTIFACT_AUDIT.json").read_text())
    check("cps3_direct_zero_mismatch", cps3audit["direct_builder_mismatches_first64"] == 0)
    check("cps3_native_zero_mismatch", cps3audit["native_decodes3_mismatches_all_rows"] == 0)
    s3audit = json.loads((RESEARCH / "SCALE3_ADAPTATION_AUDIT.json").read_text())
    check("scale3_metrics", close(s3audit["functional_metrics"]["validation_output_mean"], 0.35044160521439544) and close(s3audit["functional_metrics"]["validation_majority_unseen_output_mean"], 0.3582883059043131))
    functional = {x["candidate"]: x for x in readcsv("FUNCTIONAL_DECODER_SCREEN.csv")}
    warm = functional["cp1p0_s3_coordinate_warm_functional_mlp_denoiser"]
    check("functional_warm_metrics", close(warm["validation_output_mean"], 0.34373515223601964) and close(warm["validation_majority_unseen_output_mean"], 0.3561466622178431) and close(warm["validation_worst_domain_output_mean"], 0.36785117752151564))
    check("coordinate_ablation_sha", sha256_file(RESEARCH / "cp1p0_s3_coordinate_mlp_denoiser.cpmlp13") == "3d3cc6f62ce4c51aa30dedd624d7b424014eb8c613f158be6a6dfc7240d2a61d")
    exca = json.loads((RESEARCH / "EXCEPTION_ARTIFACT_AUDIT.json").read_text())
    check("exception_artifact_exact", exca["row_count"] == 22614 and exca["size_bytes"] == 5883736 and exca["roundtrip_mismatches"] == 0 and exca["native_roundtrip_mismatches"] == 0 and exca["canonical_gguf_value_mismatches"] == 0)
    check("exception_margin", exca["margin_to_10gb_with_phase13_coordinated_nonple"] == 110621256)
    exccp = {x["candidate"]: x for x in readcsv("EXCEPTION_MEMORY_PARETO.csv")}
    exall = exccp["cps3_functional_plus_exact_exceptions22614"]
    check("exception_hybrid_metrics", close(exall["validation_output_mean"], 0.29158581523084387) and close(exall["validation_majority_unseen_output_mean"], 0.35596450113437395) and close(exall["validation_worst_domain_output_mean"], 0.3627680738718482))
    check("exception_validation_coverage_diagnostic", close(exall["validation_access_coverage_diagnostic"], 0.17703683035714285, 1e-9))
    z3 = np.load(RESEARCH / "CPS3_TEST_VECTORS.npz")

    container = read_sparse_container(RESEARCH / "cp1p0_log8_bounded.plecp13")
    z = np.load(RESEARCH / "CP_TRELLIS_TEST_VECTORS.npz")
    ids = z["cp1p0_log8_row_ids_u32"][:8]
    got = decode_sparse_rows(container, ids)
    want = z["cp1p0_log8_decoded_f32"][:8]
    check("sparse_vectors_decode_exact", np.array_equal(got, want))
    centers = np.load(RESEARCH / "cp_hyb_codebook.npz")["centers_f32"]
    py = decode_cp_payload(z["cp1p0_log8_payload_u8"][:8], expand_hyb_lut(centers), 1.0, "log8")
    check("python_reference_decode_exact", np.array_equal(py, want))
    effective = z3["transport_payload_u8"][:8].copy()
    effective[:, 16] = z3["scale_table_u8"][effective[:, 16].astype(np.int64)]
    py3 = decode_cp_payload(effective, expand_hyb_lut(centers), 1.0, "log8")
    check("cps3_python_reference_decode_exact", np.array_equal(py3, z3["decoded_f32"][:8]))
    from exception_memory_format import read_exception_container, decode_exception_rows
    exc_container = read_exception_container(RESEARCH / "cp1p0_s3_exact_exceptions.pleexc13")
    ez = np.load(RESEARCH / "EXCEPTION_TEST_VECTORS.npz")
    egot, ehit = decode_exception_rows(exc_container, ez["row_ids_u32"])
    check("exception_hit_vectors_decode_exact", np.all(ehit) and np.array_equal(egot, ez["decoded_f32"]))
    qgot, qhit = decode_exception_rows(exc_container, ez["query_row_ids_u32"])
    check("exception_mixed_hit_miss_vectors_decode_exact", np.array_equal(qhit.astype(np.uint8), ez["expected_hits_u8"]) and np.array_equal(qgot, ez["expected_decoded_f32"]) and int(np.sum(ez["expected_hits_u8"])) == 256 and int(len(ez["expected_hits_u8"]) - np.sum(ez["expected_hits_u8"])) == 128)

    downstream = readcsv("PLE_DOWNSTREAM.csv")
    cp_rows = [x for x in downstream if x["candidate"].startswith("cp")]
    check("cp_downstream_not_measured", all("NOT_MEASURED" in x["downstream_mean_domain_kld"] for x in cp_rows))
    pvq17_downstream = next(x for x in downstream if x["candidate"] == "pvq17_m17")
    check("agent4_pvq17_control_measurement_recorded", close(pvq17_downstream["downstream_mean_domain_kld"], 0.37608584328982536) and close(pvq17_downstream["downstream_worst_domain_kld"], 1.1911370084592159) and pvq17_downstream["agent4_status"] == "MEASURED_CONTROLLED_SURROGATE_PR50_CATASTROPHIC_FAIL")
    fta = json.loads((RESEARCH / "FULL_TABLE_ENCODING_AUDIT.json").read_text())
    check("full_table_input_hash", fta["input"]["sha256"] == "7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49" and fta["input"]["size_bytes"] == 40960917696)
    check("full_table_input_exactness", fta["input_correctness"]["teacher_first256_row_bf16_bit_mismatches"] == 0)
    check("optimized_encoder_projection", 20.0 < fta["optimized_native_encoder"]["streaming_encode_projected_full_table_hours"] < 25.0 and fta["optimized_native_encoder"]["exactness_payload_mismatches"] == 0)

    compact = next(x for x in downstream if x["candidate"] == "cp1p0_s3_mlp_exact_exceptions_allcal")
    check("compact_margin", int(compact["margin_to_10gb_with_phase13_coordinated_nonple"]) == 110621256)
    check("complete_projection", int(compact["complete_projection_with_phase13_coordinated_nonple_bytes"]) == 9889378744)
    check("compact_hybrid_unseen_rows_not_exactly_memorized", close(compact["calibration_unseen_row_rel_l2_mean"], 0.541048274188744))

    lookup = readcsv("LOOKUP_BENCHMARK.csv")
    cp1mlp = next(x for x in lookup if x["codec"] == "cp1p0_log8_mlp_denoiser")
    check("lookup_mlp_fast", float(cp1mlp["warm_p95_ns"]) < 5000)
    lookup3 = readcsv("CPS3_LOOKUP_BENCHMARK.csv")
    cps3mlp = next(x for x in lookup3 if x["codec"] == "cp1p0_s3_mlp_denoiser")
    check("lookup_cps3_mlp_fast", float(cps3mlp["warm_p95_ns"]) < 5000)
    large = readcsv("LARGE_STORAGE_LOOKUP_BENCHMARK.csv")
    check("large_lookup_rows", len(large) == 2 and all(float(x["cold_mean_ns"]) > 100000 for x in large))
    large3 = readcsv("LARGE_STORAGE_CPS3_LOOKUP_BENCHMARK.csv")
    check("large_cps3_lookup_rows", len(large3) == 2 and all(float(x["cold_mean_ns"]) > 100000 for x in large3))

    tasks = json.loads((RESEARCH / "GPU_TASKS.json").read_text())
    check("gpu_primary", tasks["primary_protocol"][0]["task_id"] == "ple_cps3mlp_exc_vs_pvq17_compact" and tasks["primary_protocol"][0]["candidates"][0] == "cp1p0_s3_mlp_exact_exceptions_allcal")
    check("gpu_encoding_blocker", "21-24 hours" in tasks["preparation_tasks"][0]["measured_cpu_pilot"] and "2135 rows/s" in tasks["preparation_tasks"][0]["measured_cpu_pilot"])
    check("docs_no_go", "NO-GO" in (RESEARCH / "DECISION.md").read_text(encoding="utf-8") and "downstream KLD/PPL" in (RESEARCH / "DECISION.md").read_text(encoding="utf-8"))

    print(json.dumps({"event": "phase13_validation_passed", "checks": len(checks)}, sort_keys=True))


if __name__ == "__main__":
    main()
