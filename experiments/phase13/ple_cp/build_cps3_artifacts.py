#!/usr/bin/env python3
"""Build compact CP1+3-bit-scale artifacts, vectors, direct-builder proof and benchmarks."""
from __future__ import annotations

import csv
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from phase13_common import OUT, ROOT, WIDTH, bf16_round, json_dump, load_all, sha256_file, write_csv
from cp_format import CPS3_STREAM_MAGIC, write_encoded_stream
from cp_trellis import compile_native_encoder, convert_bf16_cp_payload_to_log8, decode_cp_rows_native, load_hyb_lut
from cps3_format import CPS3_GROUP_ROWS, CPS3_GROUP_BYTES, build_cps3_direct_container, cps3_direct_layout, encode_group, unpack_scale_indices3
from mlp_decoder_format import write_mlp_raw
from phase11_common import savez_deterministic
from build_cp_artifacts import torch_mlp_apply

PHASE13_COORDINATED_NONPLE_BYTES = 7263259232


def pack_contiguous(records: np.ndarray) -> bytes:
    n = len(records)
    pad = (-n) % CPS3_GROUP_ROWS
    if pad:
        z = np.zeros((pad, 17), dtype=np.uint8)
        records = np.concatenate([records, z], axis=0)
    out = bytearray()
    for st in range(0, len(records), CPS3_GROUP_ROWS):
        block = records[st:st + CPS3_GROUP_ROWS]
        out.extend(encode_group(block[:, :16], block[:, 16]))
    return bytes(out)


def run_native_decodes3(records: np.ndarray, scale_table: np.ndarray, lut: np.ndarray) -> np.ndarray:
    exe = compile_native_encoder(ROOT)
    with tempfile.TemporaryDirectory(dir=OUT) as td:
        td = Path(td)
        lp = td / "lut.f32"
        pp = td / "payload.cps3"
        sp = td / "scales.u8"
        op = td / "out.f32"
        lp.write_bytes(np.ascontiguousarray(lut, dtype=np.float32).tobytes())
        pp.write_bytes(pack_contiguous(records))
        sp.write_bytes(np.ascontiguousarray(scale_table, dtype=np.uint8).tobytes())
        subprocess.run([str(exe), "decodes3", str(lp), str(pp), str(op), str(len(records)), str(sp)], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return np.fromfile(op, dtype=np.float32).reshape(len(records), WIDTH).copy()


def bench_s3(records: np.ndarray, scale_table: np.ndarray, lut: np.ndarray, weights: Path | None, accesses: int = 2048) -> dict:
    exe = compile_native_encoder(ROOT)
    with tempfile.TemporaryDirectory(dir=OUT) as td:
        td = Path(td)
        lp = td / "lut.f32"
        pp = td / "payload.cps3"
        sp = td / "scales.u8"
        lp.write_bytes(np.ascontiguousarray(lut, dtype=np.float32).tobytes())
        pp.write_bytes(pack_contiguous(records))
        sp.write_bytes(np.ascontiguousarray(scale_table, dtype=np.uint8).tobytes())
        if weights is None:
            cmd = [str(exe), "benchs3", str(lp), str(pp), str(len(records)), str(sp), str(accesses)]
        else:
            cmd = [str(exe), "benchs3mlp", str(lp), str(pp), str(len(records)), str(sp), str(weights), str(accesses)]
        return json.loads(subprocess.check_output(cmd, text=True))


def read_csv_rows(name):
    with (OUT / name).open() as f:
        return list(csv.DictReader(f))


def main() -> None:
    rows, _seqs, _weights, _grams = load_all()
    centers, lut = load_hyb_lut()
    z = np.load(OUT / "cp1p0_s3_scale_indices.npz")
    scale_table = z["centers_u8"].astype(np.uint8)
    indices = z["indices_u8"].astype(np.uint8)
    payload_log8 = convert_bf16_cp_payload_to_log8(np.load(OUT / "cp1p0_bf16_payload.npy"), 1.0)
    transport = np.zeros((len(indices), 17), dtype=np.uint8)
    transport[:, :16] = payload_log8[:, :16]
    transport[:, 16] = indices

    npz = OUT / "cp1p0_s3_mlp_denoiser_weights.npz"
    raw = OUT / "cp1p0_s3_mlp_denoiser.cpmlp13"
    raw_info = write_mlp_raw(npz, raw)
    coord_npz = OUT / "cp1p0_s3_coordinate_mlp_denoiser_weights.npz"
    if not coord_npz.exists():
        raise RuntimeError("missing coordinate-only decoder backup; run functional_decoder_screen.py before building handoff artifacts")
    write_mlp_raw(coord_npz, OUT / "cp1p0_s3_coordinate_mlp_denoiser.cpmlp13")
    scale_bin = OUT / "cp1p0_s3_scale_table.bin"
    scale_bin.write_bytes(scale_table.tobytes())

    stream = OUT / "cp1p0_s3_bounded.cpenc13"
    write_encoded_stream(stream, rows["ids"], transport, CPS3_STREAM_MAGIC)

    # Construct the effective log8-q payload for semantic decode: last byte is the
    # integer q scale selected by the stored 3-bit index.
    effective = transport.copy()
    effective[:, 16] = scale_table[indices.astype(np.int64)]
    expected = decode_cp_rows_native(effective, lut, 1.0, "log8", ROOT)
    native = run_native_decodes3(transport, scale_table, lut)
    native_mismatch = int(np.sum(np.any(native != expected, axis=1)))

    # Exercise sparse production-sized direct builder and verify random-order placement.
    source_hashes = {
        "teacher_activations_s256_all_npz": "4e5d3277d899517ee84628c425c62c747c1dd6d2a6b7ac689cbee8d4cc72a9d8",
        "cp1p0_bf16_payload_npy": sha256_file(OUT / "cp1p0_bf16_payload.npy"),
        "cp1p0_s3_scale_indices_npz": sha256_file(OUT / "cp1p0_s3_scale_indices.npz"),
    }
    direct_mismatches = 0
    with tempfile.TemporaryDirectory(dir=OUT) as td:
        tmp = Path(td) / "direct_cps3.bin"
        dm = build_cps3_direct_container(stream, tmp, centers, scale_table, source_hashes, require_complete=False, decoder_weights_path=raw)
        payload_base = 4096 + int(dm["layout"]["metadata_len"])
        from cp_format import head_for_row
        with tmp.open("rb") as f:
            for i in range(min(64, len(rows["ids"]))):
                rid = int(rows["ids"][i])
                h, local = head_for_row(rid)
                group = local // CPS3_GROUP_ROWS
                pos = payload_base + int(dm["layout"]["payload_offsets"][h]) + group * CPS3_GROUP_BYTES
                f.seek(pos)
                group_bytes = f.read(CPS3_GROUP_BYTES)
                code = group_bytes[(local % CPS3_GROUP_ROWS) * 16:(local % CPS3_GROUP_ROWS + 1) * 16]
                idx = int(unpack_scale_indices3(group_bytes[128:131])[local % CPS3_GROUP_ROWS])
                if code != transport[i, :16].tobytes() or idx != int(indices[i]):
                    direct_mismatches += 1
        direct_size = tmp.stat().st_size
        tmp.unlink()

    rng = np.random.default_rng(20261211)
    extra = np.sort(rng.choice(np.arange(64, len(rows["ids"])), size=192, replace=False))
    sel_pos = np.concatenate([np.arange(64), extra])
    heads_sel = rows["heads"][sel_pos].astype(np.uint8)
    base_vec = expected[sel_pos]
    mlp_torch = torch_mlp_apply(base_vec, heads_sel, npz)
    vec_path = OUT / "CPS3_TEST_VECTORS.npz"
    savez_deterministic(
        vec_path,
        row_ids_u32=rows["ids"][sel_pos].astype(np.uint32),
        heads_u8=heads_sel,
        transport_payload_u8=transport[sel_pos],
        scale_table_u8=scale_table,
        decoded_f32=base_vec.astype(np.float32),
        decoded_bf16_rne_f32=bf16_round(base_vec).astype(np.float32),
        mlp_decoded_f32=mlp_torch.astype(np.float32),
        mlp_decoded_bf16_rne_f32=bf16_round(mlp_torch).astype(np.float32),
        original_f32=rows["values"][sel_pos].astype(np.float32),
    )

    lookup_rows = []
    for suffix, weights in (("base", None), ("mlp_denoiser", raw)):
        b = bench_s3(transport, scale_table, lut, weights)
        lookup_rows.append({
            "codec": "cp1p0_s3_" + suffix,
            "payload_bytes_per_row_effective": cps3_direct_layout(raw.stat().st_size)["payload_bytes_per_row_effective"],
            **b,
            "method": "MEASURED native AVX2 mmap grouped CPS3 decode; contiguous diagnostic rows, exact production group layout; cold pass after posix_fadvise DONTNEED but bounded artifact too small for production storage conclusions; MLP head routing is synthetic modulo-16 in this benchmark",
        })
    write_csv(OUT / "CPS3_LOOKUP_BENCHMARK.csv", lookup_rows)

    artifact_hashes = {}
    for p in (stream, raw, npz, scale_bin, vec_path):
        artifact_hashes[p.name] = {"size_bytes": p.stat().st_size, "sha256": sha256_file(p)}

    layout = cps3_direct_layout(raw.stat().st_size)
    complete = PHASE13_COORDINATED_NONPLE_BYTES + int(layout["total_bytes"])
    audit = {
        "candidate": "cp1p0_s3_mlp_denoiser",
        "transport_row_bytes": 17,
        "production_group_rows": CPS3_GROUP_ROWS,
        "production_group_bytes": CPS3_GROUP_BYTES,
        "scale_bits_per_row": 3,
        "scale_table_u8_log8_q": [int(x) for x in scale_table],
        "direct_layout": layout,
        "direct_builder_size": direct_size,
        "direct_builder_rows": dm["row_count"],
        "direct_builder_mismatches_first64": direct_mismatches,
        "native_decodes3_mismatches_all_rows": native_mismatch,
        "complete_projection_with_phase13_coordinated_nonple_bytes": complete,
        "margin_to_10gb_with_phase13_coordinated_nonple": 10000000000 - complete,
        "artifact_hashes": artifact_hashes,
        "mlp_raw_export": raw_info,
        "decoder_training_method": "coordinate-trained calibration rows warm-start, then exact-operator functional fine-tune on calibration sequences only",
        "evidence": "MEASURED bounded implementation and native/C++ correctness; semantic full table encoding not completed; downstream KLD/PPL NOT_MEASURED",
    }
    json_dump(OUT / "CPS3_ARTIFACT_AUDIT.json", audit)

    # Update the existing compact candidate manifest in-place. High-rate CP2 reference remains unchanged.
    pc_path = OUT / "PLE_CANDIDATE.json"
    pc = json.loads(pc_path.read_text())
    pc["decision"] = "CP1+3bit-scale+functional-warm MLP is the preferred compact candidate by measured local quality/byte tradeoff; its downstream KLD/PPL remains NOT_MEASURED. Agent4 PR50 measured the equal-byte PVQ17 control as catastrophic in a controlled surrogate, so local gain alone cannot imply release quality."
    pc["compact_candidate"] = {
        "codec": "cp1p0_s3_mlp_denoiser",
        "format": "PLE_CPS3_DIRECT / CPENC13 transport bounded rows",
        "payload_bytes_per_row_effective": layout["payload_bytes_per_row_effective"],
        "group_rows": CPS3_GROUP_ROWS,
        "group_bytes": CPS3_GROUP_BYTES,
        "scale_bits_per_row": 3,
        "scale_table_u8_log8_q": [int(x) for x in scale_table],
        "direct_layout": layout,
        "encoded_stream": artifact_hashes[stream.name],
        "scale_table": artifact_hashes[scale_bin.name],
        "decoder_weights": artifact_hashes[raw.name],
        "test_vectors": artifact_hashes[vec_path.name],
        "native_decodes3_mismatches_all_rows": native_mismatch,
        "direct_builder_payload_mismatches_first64": direct_mismatches,
    }
    pc["full_table_input"] = {
        "url": "https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/ngram/Qwen4-35B-A3B-ngram-BF16.gguf",
        "size_bytes": 40960917696,
        "sha256": "7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49",
        "row_data_offset_bytes": 192,
        "row_bytes": 256,
        "streaming_encoder_input_offset_argument": 192,
    }
    pc["test_vectors_cps3"] = artifact_hashes[vec_path.name]
    pc.setdefault("artifact_hashes", {}).update(artifact_hashes)
    json_dump(pc_path, pc)

    # Rewrite downstream ledger rows with the new compact candidate; retain reference/control lines.
    functional_rows = read_csv_rows("FUNCTIONAL_DECODER_SCREEN.csv")
    warm = next(r for r in functional_rows if r["candidate"] == "cp1p0_s3_coordinate_warm_functional_mlp_denoiser")
    downstream_rows = [
        {
            "candidate": "cp1p0_s3_mlp_denoiser",
            "role": "compact_candidate",
            "payload_bytes_per_row": f"{layout['payload_bytes_per_row_effective']:.9f}",
            "direct_format_total_bytes_including_decoder_metadata": layout["total_bytes"],
            "complete_projection_with_phase13_coordinated_nonple_bytes": complete,
            "margin_to_10gb_with_phase13_coordinated_nonple": 10000000000 - complete,
            "validation_output_mean": float(warm["validation_output_mean"]),
            "validation_majority_unseen_output_mean": float(warm["validation_majority_unseen_output_mean"]),
            "validation_worst_domain_output_mean": float(warm["validation_worst_domain_output_mean"]),
            "calibration_unseen_row_rel_l2_mean": float(warm["calibration_unseen_row_rel_l2_mean"]),
            "equal_byte_control": "pvq17_m17",
            "downstream_mean_domain_kld": "NOT_MEASURED",
            "downstream_worst_domain_kld": "NOT_MEASURED",
            "downstream_ppl_ratio": "NOT_MEASURED",
            "generation_quality": "NOT_MEASURED",
            "agent4_status": "READY_FOR_CONTROLLED_GPU_EVALUATION",
            "evidence": "local exact-operator MEASURED; downstream NOT_MEASURED; complete projection uses coordinated Phase13 non-PLE ledger from Agent1 theoretical recipe (core excl MTP + PR49 experts + vision + DFlash2 + metadata); it is still a projection, not an integrated artifact",
        },
        {
            "candidate": "cp1p0_log8_mlp_denoiser",
            "role": "compact_fallback_higher_bytes",
            "payload_bytes_per_row": 17,
            "direct_format_total_bytes_including_decoder_metadata": 2720227328,
            "complete_projection_with_phase13_coordinated_nonple_bytes": 9983486560,
            "margin_to_10gb_with_phase13_coordinated_nonple": 16513440,
            "validation_output_mean": 0.3502860120497644,
            "validation_majority_unseen_output_mean": 0.3580144910682073,
            "validation_worst_domain_output_mean": 0.3688280861824751,
            "calibration_unseen_row_rel_l2_mean": 0.5307575842796595,
            "equal_byte_control": "pvq17_m17",
            "downstream_mean_domain_kld": "NOT_MEASURED",
            "downstream_worst_domain_kld": "NOT_MEASURED",
            "downstream_ppl_ratio": "NOT_MEASURED",
            "generation_quality": "NOT_MEASURED",
            "agent4_status": "SECONDARY_ONLY_IF_S3_FORMAT_REJECTED",
            "evidence": "local exact-operator MEASURED; downstream NOT_MEASURED",
        },
        {
            "candidate": "cp2p0_log8_mlp_denoiser",
            "role": "high_rate_reference",
            "payload_bytes_per_row": 33,
            "direct_format_total_bytes_including_decoder_metadata": 5280284672,
            "complete_projection_with_phase13_coordinated_nonple_bytes": 12543543904,
            "margin_to_10gb_with_phase13_coordinated_nonple": -2543543904,
            "validation_output_mean": 0.17285460179430498,
            "validation_majority_unseen_output_mean": 0.1764530512419614,
            "validation_worst_domain_output_mean": 0.1821488734567538,
            "calibration_unseen_row_rel_l2_mean": 0.26656661022221984,
            "equal_byte_control": "pvq33_h33",
            "downstream_mean_domain_kld": "NOT_MEASURED",
            "downstream_worst_domain_kld": "NOT_MEASURED",
            "downstream_ppl_ratio": "NOT_MEASURED",
            "generation_quality": "NOT_MEASURED",
            "agent4_status": "READY_FOR_CONTROLLED_GPU_EVALUATION",
            "evidence": "local exact-operator MEASURED; downstream NOT_MEASURED",
        },
        {
            "candidate": "pvq17_m17",
            "role": "equal_byte_control",
            "payload_bytes_per_row": 17,
            "direct_format_total_bytes_including_decoder_metadata": "see Phase12 exact layout",
            "complete_projection_with_phase13_coordinated_nonple_bytes": "see Phase12",
            "margin_to_10gb_with_phase13_coordinated_nonple": "see Phase12",
            "validation_output_mean": 0.373953,
            "validation_majority_unseen_output_mean": 0.398287,
            "validation_worst_domain_output_mean": 0.408345,
            "calibration_unseen_row_rel_l2_mean": "",
            "equal_byte_control": "self",
            "downstream_mean_domain_kld": "NOT_MEASURED_IN_PHASE13",
            "downstream_worst_domain_kld": "NOT_MEASURED_IN_PHASE13",
            "downstream_ppl_ratio": "NOT_MEASURED_IN_PHASE13",
            "generation_quality": "NOT_MEASURED_IN_PHASE13",
            "agent4_status": "CONTROL_REQUIRED_FOR_PAIRED_COMPARISON",
            "evidence": "local exact-operator control; downstream NOT_MEASURED",
        },
        {
            "candidate": "pvq33_h33",
            "role": "equal_byte_control",
            "payload_bytes_per_row": 33,
            "direct_format_total_bytes_including_decoder_metadata": "see Phase12 exact layout",
            "complete_projection_with_phase13_coordinated_nonple_bytes": "see Phase12",
            "margin_to_10gb_with_phase13_coordinated_nonple": "see Phase12",
            "validation_output_mean": 0.203177,
            "validation_majority_unseen_output_mean": 0.218247,
            "validation_worst_domain_output_mean": 0.225592,
            "calibration_unseen_row_rel_l2_mean": "",
            "equal_byte_control": "self",
            "downstream_mean_domain_kld": "NOT_MEASURED_IN_PHASE13",
            "downstream_worst_domain_kld": "NOT_MEASURED_IN_PHASE13",
            "downstream_ppl_ratio": "NOT_MEASURED_IN_PHASE13",
            "generation_quality": "NOT_MEASURED_IN_PHASE13",
            "agent4_status": "CONTROL_REQUIRED_FOR_PAIRED_COMPARISON",
            "evidence": "local exact-operator control; downstream NOT_MEASURED",
        },
    ]
    write_csv(OUT / "PLE_DOWNSTREAM.csv", downstream_rows)

    print(json.dumps({"event": "cps3_artifacts", "total": layout["total_bytes"], "margin": 10000000000 - complete, "mismatch": native_mismatch + direct_mismatches}, sort_keys=True))


if __name__ == "__main__":
    main()
