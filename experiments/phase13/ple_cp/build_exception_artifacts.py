#!/usr/bin/env python3
"""Build physical exact-BF16 exception-memory artifact and deterministic test vectors."""
from __future__ import annotations

import csv
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from phase13_common import OUT, ROOT, VALID_ROW_END, bf16_bits, json_dump, load_all, sha256_file, write_csv
from exception_memory_format import read_exception_container, write_exception_container, decode_exception_rows
from cp_trellis import compile_native_encoder
from phase11_common import savez_deterministic

BASE_COMPLETE_PROJECTION = 9883495008
BASE_MARGIN = 116504992


def main() -> None:
    rows, _seqs, _weights, _grams = load_all()
    mask = rows["cal_counts"] > 0
    selected_pos = np.flatnonzero(mask).astype(np.int64)
    row_ids = rows["ids"][selected_pos].astype(np.uint32)
    values = rows["values"][selected_pos]
    out_path = OUT / "cp1p0_s3_exact_exceptions.pleexc13"
    manifest = {
        "selection": "all canonical row ids observed in calibration split; no validation/test frequency or threshold fitting",
        "fallback_candidate": "cp1p0_s3_mlp_denoiser; fallback remains complete for every valid row",
        "runtime_semantics": "check exact exception membership first; if present use exact BF16 row and bypass CPMLP denoiser for that row, otherwise use CPS3+denoiser fallback",
        "source_hashes": {
            "teacher_activations_s256_all_npz": "4e5d3277d899517ee84628c425c62c747c1dd6d2a6b7ac689cbee8d4cc72a9d8",
            "cp1p0_s3_mlp_denoiser_weights_npz": sha256_file(OUT / "cp1p0_s3_mlp_denoiser_weights.npz"),
        },
    }
    canonical = Path(os.environ.get("QWEN4_NGRAM_GGUF", "/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf"))
    if not canonical.exists():
        raise RuntimeError("canonical ngram GGUF not found; download the pinned input before building exact exception artifacts")
    canonical_bits = np.empty((len(row_ids), 128), dtype=np.uint16)
    with canonical.open("rb") as f:
        for i, rid in enumerate(row_ids):
            f.seek(192 + int(rid) * 256)
            buf = f.read(256)
            if len(buf) != 256:
                raise RuntimeError(f"short canonical row read for row {int(rid)}")
            canonical_bits[i] = np.frombuffer(buf, dtype="<u2", count=128)
    value_bits = bf16_bits(values)
    canonical_mismatches = int(np.sum(np.any(canonical_bits != value_bits, axis=1)))
    if canonical_mismatches:
        raise RuntimeError(f"teacher-cache exception values differ from canonical GGUF rows: {canonical_mismatches}")

    info = write_exception_container(out_path, row_ids, values, manifest)
    container = read_exception_container(out_path)
    decoded, hit = decode_exception_rows(container, row_ids)
    mismatches = int(np.sum(np.any(decoded.view(np.uint32) != values.view(np.uint32), axis=1)))
    if not np.all(hit) or mismatches:
        raise RuntimeError(f"exception roundtrip failed hits={int(hit.sum())}/{len(row_ids)} mismatches={mismatches}")

    first = np.arange(min(64, len(row_ids)), dtype=np.int64)
    if len(row_ids) > 64:
        extra = np.linspace(64, len(row_ids) - 1, 192, dtype=np.int64)
        sample_pos = np.unique(np.concatenate([first, extra]))
    else:
        sample_pos = first
    sample_ids = row_ids[sample_pos]
    sample_decoded, sample_hit = decode_exception_rows(container, sample_ids)
    if not np.all(sample_hit):
        raise AssertionError("sample exception lookup miss")
    exception_id_set = {int(x) for x in row_ids}
    miss_ids_list = []
    rid = int(VALID_ROW_END) - 1
    while len(miss_ids_list) < 128:
        if rid not in exception_id_set:
            miss_ids_list.append(rid)
        rid -= 1
    miss_ids = np.array(miss_ids_list, dtype=np.uint32)
    query_ids = np.concatenate([sample_ids.astype(np.uint32), miss_ids])
    query_expected, query_hits = decode_exception_rows(container, query_ids)
    if not np.all(query_hits[:len(sample_ids)]) or np.any(query_hits[len(sample_ids):]):
        raise AssertionError("mixed hit/miss exception vectors are inconsistent")
    vec = OUT / "EXCEPTION_TEST_VECTORS.npz"
    savez_deterministic(
        vec,
        row_ids_u32=sample_ids.astype(np.uint32),
        decoded_f32=sample_decoded.astype(np.float32),
        bf16_bits_u16=container["payload_bits"][sample_pos].astype(np.uint16),
        selected_positions_u32=sample_pos.astype(np.uint32),
        miss_row_ids_u32=miss_ids,
        query_row_ids_u32=query_ids.astype(np.uint32),
        expected_hits_u8=query_hits.astype(np.uint8),
        expected_decoded_f32=query_expected.astype(np.float32),
    )

    size = int(info["size_bytes"])
    audit = {
        "artifact": out_path.name,
        "row_count": int(len(row_ids)),
        "size_bytes": size,
        "sha256": sha256_file(out_path),
        "test_vectors": {"path": vec.name, "size_bytes": vec.stat().st_size, "sha256": sha256_file(vec), "rows": int(len(sample_ids)), "hit_rows": int(len(sample_ids)), "miss_rows": int(len(miss_ids))},
        "roundtrip_mismatches": mismatches,
        "canonical_gguf_value_mismatches": canonical_mismatches,
        "complete_projection_with_phase13_coordinated_nonple_bytes": BASE_COMPLETE_PROJECTION + size,
        "margin_to_10gb_with_phase13_coordinated_nonple": BASE_MARGIN - size,
        "layout": info["layout"],
        "selection": manifest["selection"],
        "runtime_semantics": manifest["runtime_semantics"],
        "evidence": "MEASURED exact physical roundtrip for every stored exception row; downstream KLD/PPL NOT_MEASURED",
    }
    exe = compile_native_encoder(ROOT)
    with tempfile.TemporaryDirectory(dir=OUT) as td:
        td = Path(td)
        qpath = td / "all_row_ids.u32"
        nout = td / "all_rows.f32"
        nhits = td / "hits.u8"
        qpath.write_bytes(row_ids.astype("<u4").tobytes())
        subprocess.run([exe, "decodeexc", str(out_path), str(qpath), str(nout), str(nhits)], check=True)
        native_rows = np.fromfile(nout, dtype=np.float32).reshape(len(row_ids), 128)
        native_hits = np.fromfile(nhits, dtype=np.uint8)
        native_mismatches = int(np.sum(np.any(native_rows.view(np.uint32) != values.view(np.uint32), axis=1)))
        if native_mismatches or not np.all(native_hits):
            raise RuntimeError(f"native exception roundtrip failed hits={int(native_hits.sum())}/{len(row_ids)} mismatches={native_mismatches}")
    bench_raw = subprocess.run([exe, "benchexc", str(out_path), "2048"], check=True, capture_output=True, text=True).stdout
    bench = json.loads(bench_raw)
    bench_row = {
        "accesses": bench["accesses"],
        "codec": "exact_exception_binary_search_bf16_copy",
        "mean_ns": bench["mean_ns"],
        "p50_ns": bench["p50_ns"],
        "p95_ns": bench["p95_ns"],
        "hit_count": bench["hit_count"],
        "method": "MEASURED native in-memory binary-search lookup over bytes loaded from the physical PLEEXC13 artifact; alternating deterministic hit/miss queries",
        "sink": bench["sink"],
    }
    write_csv(OUT / "EXCEPTION_LOOKUP_BENCHMARK.csv", [bench_row])
    audit["native_roundtrip_mismatches"] = native_mismatches
    audit["lookup_benchmark"] = bench_row
    json_dump(OUT / "EXCEPTION_ARTIFACT_AUDIT.json", audit)

    with (OUT / "EXCEPTION_MEMORY_PARETO.csv").open() as f:
        pareto = list(csv.DictReader(f))
    hybrid_metrics = next(r for r in pareto if r["candidate"] == "cps3_functional_plus_exact_exceptions22614")
    pc_path = OUT / "PLE_CANDIDATE.json"
    pc = json.loads(pc_path.read_text())
    base = dict(pc.get("compact_fallback_no_exceptions", pc["compact_candidate"]))
    combined_total = int(base["direct_layout"]["total_bytes"]) + size
    combined_effective = float(base["payload_bytes_per_row_effective"]) + size / 160003086
    pc["compact_fallback_no_exceptions"] = base
    hybrid = dict(base)
    hybrid.update({
        "codec": "cp1p0_s3_mlp_exact_exceptions_allcal",
        "format": "PLE_CPS3_DIRECT fallback + PLEEXC13 sparse exact-BF16 exceptions",
        "payload_bytes_per_row_effective": combined_effective,
        "physical_bytes_including_decoder_metadata_and_exceptions": combined_total,
        "complete_projection_with_phase13_coordinated_nonple_bytes": BASE_COMPLETE_PROJECTION + size,
        "margin_to_10gb_with_phase13_coordinated_nonple": BASE_MARGIN - size,
        "fallback_component": "cp1p0_s3_mlp_denoiser",
        "base_direct_layout": base["direct_layout"],
        "exception_component": {
            "path": "research/phase13/ple_cp/cp1p0_s3_exact_exceptions.pleexc13",
            "row_count": int(len(row_ids)),
            "size_bytes": size,
            "sha256": audit["sha256"],
            "layout": info["layout"],
            "test_vectors": audit["test_vectors"],
            "selection": manifest["selection"],
            "canonical_gguf_value_mismatches": canonical_mismatches,
        },
        "decoder_training_method": "coordinate-trained calibration rows warm-start, then exact-operator functional fine-tune on calibration sequences only; validation/test not used for training",
        "coordinate_only_ablation_decoder": {
            "path": "research/phase13/ple_cp/cp1p0_s3_coordinate_mlp_denoiser.cpmlp13",
            "sha256": "3d3cc6f62ce4c51aa30dedd624d7b424014eb8c613f158be6a6dfc7240d2a61d",
            "size_bytes": 136720,
            "note": "ablation alternative only; not an additional release component",
        },
        "validation_metrics": {
            "output_mean": float(hybrid_metrics["validation_output_mean"]),
            "majority_unseen_output_mean": float(hybrid_metrics["validation_majority_unseen_output_mean"]),
            "worst_domain_output_mean": float(hybrid_metrics["validation_worst_domain_output_mean"]),
            "evidence": "MEASURED bounded exact-operator validation; downstream NOT_MEASURED",
        },
        "runtime_semantics": manifest["runtime_semantics"],
        "direct_layout_scope": "direct_layout and encoded_stream describe the complete CPS3 fallback only; PLEEXC13 exceptions are additive sidecar bytes",
    })
    pc["compact_candidate"] = hybrid
    pc["schema"] = "phase13.ple_candidate.v2"
    pc["decision"] = "CPS3+functional-warm MLP plus calibration-observed exact-BF16 exceptions is the preferred compact candidate by measured local quality/byte tradeoff; downstream KLD/PPL remains NOT_MEASURED. The fallback remains complete for every valid row; exceptions are additive exact rows, not deletion or rehashing."
    pc.setdefault("artifact_hashes", {})[out_path.name] = {"size_bytes": size, "sha256": audit["sha256"]}
    pc["artifact_hashes"][vec.name] = {"size_bytes": vec.stat().st_size, "sha256": audit["test_vectors"]["sha256"]}
    json_dump(pc_path, pc)
    print({"event": "exception_artifacts", "rows": len(row_ids), "size": size, "margin": audit["margin_to_10gb_with_phase13_coordinated_nonple"], "mismatches": mismatches, "lookup_p50_ns": bench["p50_ns"]})


if __name__ == "__main__":
    main()
