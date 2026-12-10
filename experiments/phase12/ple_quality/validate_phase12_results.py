#!/usr/bin/env python3
"""Independent artifact-consistency validator for committed Phase12 outputs."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from phase12_common import RESEARCH, P11_RESEARCH, sha256_file

REQUIRED = [
    "PLE_QUALITY_CURVE.csv",
    "PLE_PARETO.csv",
    "LOSSLESS_COMPRESSION_AUDIT.csv",
    "LOOKUP_BENCHMARK.csv",
    "PLE_CANDIDATE.json",
    "SCALAR2_CONTROL_TEST_VECTORS.npz",
    "SCALAR2_CONTROL_SPEC.json",
    "GPU_TASKS.json",
    "SOURCE_HASHES.json",
    "CODEC_SPEC.md",
    "HANDOFF.md",
    "DECISION.md",
    "REPRODUCE.md",
    "input_evidence/PR40_QUALITY_MATRIX.csv",
    "input_evidence/PR40_CANDIDATE_HASHES.json",
    "input_evidence/PR40_RELEASE_DECISION.md",
    "input_evidence/EXTERNAL_GGUF_INVENTORY.json",
]


def readcsv(name: str) -> list[dict]:
    return list(csv.DictReader((RESEARCH / name).open()))


def main() -> None:
    checks = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, bool(ok)))
        if not ok:
            raise AssertionError(f"{name}: {detail}")

    for name in REQUIRED:
        check(f"required:{name}", (RESEARCH / name).exists())

    quality = readcsv("PLE_QUALITY_CURVE.csv")
    q = {r["codec"]: r for r in quality}
    check("quality_rows", len(quality) == 12)
    check("quality_pvq17_bytes", int(float(q["pvq17_m17"]["total_bytes_exact_direct_projection"])) == 2721198080)
    check("quality_scalar1_kld", abs(float(q["scalar_lloyd1_rms"]["mean_kl_controlled"]) - 0.08165471780461518) < 1e-12 and abs(float(q["scalar_lloyd1_rms"]["mean_domain_kl_controlled"]) - 0.09927473073778703) < 1e-12)
    check("quality_pvq17_kld_unmeasured", q["pvq17_m17"]["mean_kl_controlled"] == "" and q["pvq17_m17"]["mean_domain_kl_controlled"] == "")
    check("quality_scalar2_ppl", abs(float(q["scalar_lloyd2_rms"]["heldout_ppl_wikitext"]) - 7.5805) < 1e-9)
    check("quality_iq4_error", abs(float(q["gguf_iq4_nl"]["validation_output_mean"]) - 0.04912456678409528) < 1e-9)
    check("quality_q8_error", float(q["gguf_q8_0"]["validation_output_mean"]) < 0.004)
    check("quality_lookup_merged", all(r["lookup_uncompressed_mmap_random_warm_ns"] for r in quality) and float(q["bf16_exact"]["decode_plus_uncompressed_mmap_ns_per_row_cpu_reference_estimate"]) > float(q["bf16_exact"]["decode_ns_per_row_cpu_reference"]))

    lossless = readcsv("LOSSLESS_COMPRESSION_AUDIT.csv")
    random_rows = [r for r in lossless if r.get("sample_population") == "phase6_stratified_random_rows_1024_per_head" and r["codec"] == "pvq17_m17" and r["block_size_rows"] == "256"]
    check("lossless_random_pvq17_no_savings", len(random_rows) == 1 and float(random_rows[0]["compression_ratio_vs_raw_payload"]) >= 1.0)
    bf16 = [r for r in lossless if r.get("sample_population") == "phase6_stratified_random_rows_1024_per_head" and r["codec"] == "bf16_exact" and r["block_size_rows"] == "256"]
    check("lossless_random_bf16_ratio", len(bf16) == 1 and 0.77 < float(bf16[0]["compression_ratio_vs_raw_payload"]) < 0.79)
    bounded = [r for r in lossless if r.get("sample_population") == "phase5_bounded_teacher_unique_rows_frequency_biased"]
    check("lossless_roundtrips", bounded and all(int(r["exact_roundtrip_mismatches"]) == 0 for r in lossless))
    check(
        "lossless_archive_byte_closure",
        all(
            int(r["bounded_archive_file_bytes"])
            == int(r["bounded_compressed_payload_bytes"]) + int(r["bounded_compressed_frame_padding_bytes"]) + int(r["bounded_index_metadata_bytes"])
            for r in bounded
        ),
    )

    pareto = readcsv("PLE_PARETO.csv")
    uniform = [r for r in pareto if r.get("selector") == "uniform_pvq17_reference"]
    adapt = [r for r in pareto if r.get("selector") == "causal_head_frequency_gain" and r.get("config") == "l13_m17_h33_d10"]
    check("pareto_uniform_reference", len(uniform) == 1 and abs(float(uniform[0]["validation_output_mean"]) - 0.37395291275294895) < 1e-9)
    check("pareto_adaptive_not_better", len(adapt) == 1 and float(adapt[0]["validation_output_mean"]) > float(uniform[0]["validation_output_mean"]))

    lookup = readcsv("LOOKUP_BENCHMARK.csv")
    check("lookup_rows", len(lookup) == 48)
    check("lookup_evidence_boundary", all("MEASURED bounded CPU" in r["evidence"] for r in lookup))
    compressed_lookup = [r for r in lookup if r["compressed_block_rows"] != "0"]
    check("lookup_compressed_accounting", len(compressed_lookup) == 36 and all(float(r["compressed_total_physical_model_bytes_bounded_scaling_estimate"]) > 0 and 0.5 < float(r["compressed_payload_ratio_bounded"]) < 1.2 for r in compressed_lookup))
    check("lookup_residency_columns", all(r["resident_ram_bytes_mmap_min"] == "0" and r["resident_vram_bytes_required"] == "0" for r in lookup))

    candidate = json.loads((RESEARCH / "PLE_CANDIDATE.json").read_text())
    check("candidate_decision", candidate["decision"] == "BEST_COMPACT_CANDIDATE_QUALITY_NO_GO__CONTROL_OVER_BUDGET")
    check("candidate_margin", candidate["best_compact_candidate"]["margin_to_10gb_bytes"] == 54170288)
    check("control_over_budget", candidate["control_candidate"]["over_10gb_bytes"] == 2664828240)

    source_hashes = json.loads((RESEARCH / "SOURCE_HASHES.json").read_text())["artifacts"]
    check("sparse_hash", sha256_file(P11_RESEARCH / "PLE_RC1_BOUNDED_SPARSE.bin") == source_hashes["phase11_bounded_sparse_bin"])
    check("vectors_hash", sha256_file(P11_RESEARCH / "PLE_RC1_TEST_VECTORS.npz") == source_hashes["phase11_test_vectors_npz"])
    check("scalar2_vectors_hash", sha256_file(RESEARCH / "SCALAR2_CONTROL_TEST_VECTORS.npz") == source_hashes["scalar2_control_test_vectors_npz"])
    check("pr40_evidence_hash", sha256_file(RESEARCH / "input_evidence" / "PR40_QUALITY_MATRIX.csv") == source_hashes["pr40_quality_matrix_csv"])

    inv = json.loads((RESEARCH / "input_evidence" / "EXTERNAL_GGUF_INVENTORY.json").read_text())
    files = inv["repos"]["ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"]["files"]
    sizes = {x["path"]: x["size_bytes"] for x in files}
    check("external_ngram_sizes", sizes["ngram/Qwen4-35B-A3B-ngram-BF16.gguf"] == 40960917696 and sizes["ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"] == 21760487616)

    tasks = json.loads((RESEARCH / "GPU_TASKS.json").read_text())
    ids = [x["id"] for x in tasks["priority_order"]]
    check("gpu_task_order", ids[:2] == ["P12_GPU1_HIGH_RATE_QUALITY_CURVE", "P12_GPU2_BEST_COMPACT_VS_CONTROL"])
    check("decision_no_go", "NO-GO" in (RESEARCH / "DECISION.md").read_text(encoding="utf-8") and "quality-first compact PLE" in (RESEARCH / "DECISION.md").read_text(encoding="utf-8"))

    print(json.dumps({"event": "phase12_validation_passed", "checks": len(checks)}, sort_keys=True))


if __name__ == "__main__":
    main()
