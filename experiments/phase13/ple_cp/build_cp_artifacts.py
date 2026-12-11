#!/usr/bin/env python3
"""Build bounded physical CP artifacts, exact vectors, candidate manifest and lookup benchmark."""
from __future__ import annotations

import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from phase13_common import OUT, P11_RESEARCH, ROOT, WIDTH, bf16_round, generic_direct_layout, json_dump, load_all, sha256_file, write_csv
from cp_format import build_direct_container, cp_direct_layout, decode_sparse_rows, head_for_row, read_sparse_container, write_encoded_stream, write_sparse_container
from cp_trellis import convert_bf16_cp_payload_to_log8, decode_cp_rows_native, decode_cp_rows_mlp_native, load_hyb_lut, scale_bytes, cp_code_bytes, step_bits_for_bpp
from cp_trellis import compile_native_encoder
from phase11_common import savez_deterministic
from mlp_decoder_format import write_mlp_raw


def bench_payload(payload: np.ndarray, lut: np.ndarray, bpp: float, scale_format: str, accesses: int = 2048) -> dict:
    exe = compile_native_encoder(ROOT)
    with tempfile.TemporaryDirectory(dir=OUT) as td:
        td = Path(td)
        lp = td / "lut.f32"
        pp = td / "payload.bin"
        lp.write_bytes(np.ascontiguousarray(lut, dtype=np.float32).tobytes())
        pp.write_bytes(np.ascontiguousarray(payload, dtype=np.uint8).tobytes())
        out = subprocess.check_output([str(exe), "bench", str(lp), str(pp), str(len(payload)), str(step_bits_for_bpp(bpp)), scale_format, str(accesses)], text=True)
        return json.loads(out)


def bench_payload_mlp(payload: np.ndarray, lut: np.ndarray, bpp: float, scale_format: str, weights_path: Path, accesses: int = 2048) -> dict:
    exe = compile_native_encoder(ROOT)
    with tempfile.TemporaryDirectory(dir=OUT) as td:
        td = Path(td)
        lp = td / "lut.f32"
        pp = td / "payload.bin"
        lp.write_bytes(np.ascontiguousarray(lut, dtype=np.float32).tobytes())
        pp.write_bytes(np.ascontiguousarray(payload, dtype=np.uint8).tobytes())
        out = subprocess.check_output([str(exe), "benchmlp", str(lp), str(pp), str(len(payload)), str(step_bits_for_bpp(bpp)), scale_format, str(weights_path), str(accesses)], text=True)
        return json.loads(out)


def torch_mlp_apply(x: np.ndarray, heads: np.ndarray, npz_path: Path) -> np.ndarray:
    import torch
    z = np.load(npz_path)
    w1 = torch.from_numpy(z["net__0__weight"].astype(np.float32))
    b1 = torch.from_numpy(z["net__0__bias"].astype(np.float32))
    w2 = torch.from_numpy(z["net__2__weight"].astype(np.float32))
    b2 = torch.from_numpy(z["net__2__bias"].astype(np.float32))
    emb = torch.from_numpy(z["head__weight"].astype(np.float32))
    xx = torch.from_numpy(x.astype(np.float32))
    hh = torch.from_numpy(heads.astype(np.int64))
    inp = torch.cat([xx, emb[hh]], dim=1)
    hidden = torch.nn.functional.gelu(inp @ w1.T + b1)
    return (xx + hidden @ w2.T + b2).numpy().astype(np.float32)


def build_variant(rows: dict, centers: np.ndarray, lut: np.ndarray, bpp: float, scale_format: str, mlp_raw: dict) -> dict:
    base = np.load(OUT / f"cp{str(bpp).replace('.', 'p')}_bf16_payload.npy")
    payload = convert_bf16_cp_payload_to_log8(base, bpp) if scale_format == "log8" else base
    name = f"cp{str(bpp).replace('.', 'p')}_{scale_format}"
    container = OUT / f"{name}_bounded.plecp13"
    source_hashes = {
        "teacher_activations_s256_all_npz": "4e5d3277d899517ee84628c425c62c747c1dd6d2a6b7ac689cbee8d4cc72a9d8",
        "payload_npy_sha256": sha256_file(OUT / f"cp{str(bpp).replace('.', 'p')}_bf16_payload.npy"),
    }
    manifest = write_sparse_container(container, rows["ids"], payload, bpp, scale_format, centers, source_hashes)
    read = read_sparse_container(container)
    sel = np.array(rows["ids"][:64], dtype=np.uint32)
    dec_sparse = decode_sparse_rows(read, sel)
    dec_native = decode_cp_rows_native(payload[:64], lut, bpp, scale_format, ROOT)
    mismatch = int(np.sum(np.any(dec_sparse != dec_native, axis=1)))
    stream = OUT / f"{name}_bounded.cpenc13"
    write_encoded_stream(stream, rows["ids"], payload)
    # Exercise the streaming direct builder on the bounded stream. The logical file is
    # production-sized even for this diagnostic, so it is created sparsely and deleted immediately.
    with tempfile.TemporaryDirectory(dir=OUT) as td:
        tmp = Path(td) / "direct.bin"
        dm = build_direct_container(stream, tmp, bpp, scale_format, centers, source_hashes, require_complete=False, decoder_weights_path=mlp_raw[bpp]["raw"])
        direct_size = tmp.stat().st_size
        layout = dm["layout"]
        row_bytes = int(layout["payload_bytes_per_row"])
        payload_base = int(dm.get("payload_offset", 0)) or (4096 + int(layout["metadata_len"]))
        direct_mismatches = 0
        with tmp.open("rb") as f:
            for i in range(min(64, len(rows["ids"]))):
                rid = int(rows["ids"][i])
                h, local = head_for_row(rid)
                pos = payload_base + int(layout["payload_offsets"][h]) + local * row_bytes
                f.seek(pos)
                got = f.read(row_bytes)
                if got != payload[i].tobytes():
                    direct_mismatches += 1
        tmp.unlink()
    return {
        "name": name,
        "bits_per_value": bpp,
        "scale_format": scale_format,
        "payload": payload,
        "container": container,
        "stream": stream,
        "manifest": manifest,
        "decode_mismatches_first64": mismatch,
        "direct_builder_size": direct_size,
        "direct_builder_rows": dm["row_count"],
        "direct_builder_payload_mismatches_first64": direct_mismatches,
    }


def main() -> None:
    rows, _seqs, _weights, _grams = load_all()
    centers, lut = load_hyb_lut()
    mlp_raw = {}
    for bpp in (1.0, 1.5, 2.0):
        prefix = f"cp{str(bpp).replace('.', 'p')}"
        npz = OUT / f"{prefix}_mlp_denoiser_weights.npz"
        raw = OUT / f"{prefix}_mlp_denoiser.cpmlp13"
        mlp_raw[bpp] = {"npz": npz, "raw": raw, "info": write_mlp_raw(npz, raw)}
    variants = []
    for bpp in (1.0, 2.0):
        variants.append(build_variant(rows, centers, lut, bpp, "log8", mlp_raw))

    # Exact vectors: first64 canonical rows plus a deterministic non-contiguous sample.
    rng = np.random.default_rng(20261211)
    extra = np.sort(rng.choice(np.arange(64, len(rows["ids"])), size=192, replace=False))
    sel_pos = np.concatenate([np.arange(64), extra])
    vector_rows = {}
    for v in variants:
        payload = v["payload"]
        dec = decode_cp_rows_native(payload[sel_pos], lut, v["bits_per_value"], "log8", ROOT)
        heads_sel = rows["heads"][sel_pos].astype(np.uint8)
        mlp_dec_native = decode_cp_rows_mlp_native(payload[sel_pos], lut, v["bits_per_value"], "log8", ROOT, mlp_raw[v["bits_per_value"]]["raw"], heads_sel)
        mlp_dec_torch = torch_mlp_apply(dec, heads_sel, mlp_raw[v["bits_per_value"]]["npz"])
        v["mlp_native_torch_max_absdiff"] = float(np.max(np.abs(mlp_dec_native.astype(np.float64) - mlp_dec_torch.astype(np.float64))))
        prefix = v["name"]
        vector_rows[f"{prefix}_row_ids_u32"] = rows["ids"][sel_pos].astype(np.uint32)
        vector_rows[f"{prefix}_heads_u8"] = heads_sel
        vector_rows[f"{prefix}_payload_u8"] = payload[sel_pos].astype(np.uint8)
        vector_rows[f"{prefix}_decoded_f32"] = dec.astype(np.float32)
        vector_rows[f"{prefix}_mlp_decoded_f32"] = mlp_dec_native.astype(np.float32)
        vector_rows[f"{prefix}_decoded_bf16_rne_f32"] = bf16_round(dec).astype(np.float32)
        vector_rows[f"{prefix}_mlp_decoded_bf16_rne_f32"] = bf16_round(mlp_dec_native).astype(np.float32)
        vector_rows[f"{prefix}_original_f32"] = rows["values"][sel_pos].astype(np.float32)
    vec_path = OUT / "CP_TRELLIS_TEST_VECTORS.npz"
    savez_deterministic(vec_path, **vector_rows)

    lookup_rows = []
    for v in variants:
        b = bench_payload(v["payload"], lut, v["bits_per_value"], "log8")
        lookup_rows.append({
            "codec": v["name"],
            "payload_bytes_per_row": int(v["manifest"]["payload_bytes_per_row"]),
            **b,
            "method": "MEASURED native AVX2/OpenMP-capable C++ mmap random row decode; bounded payload resident after first pass; cold pass after posix_fadvise DONTNEED but bounded artifact too small for production storage conclusions",
        })
        bm = bench_payload_mlp(v["payload"], lut, v["bits_per_value"], "log8", mlp_raw[v["bits_per_value"]]["raw"])
        lookup_rows.append({
            "codec": v["name"] + "_mlp_denoiser",
            "payload_bytes_per_row": int(v["manifest"]["payload_bytes_per_row"]),
            **bm,
            "method": "MEASURED native AVX2 mmap decode plus CPMLP13 denoiser; head is synthetic row_index%16 because bounded payload ordering is sparse; compute cost is representative but exact row-head routing is validated separately in test vectors",
        })
    write_csv(OUT / "LOOKUP_BENCHMARK.csv", lookup_rows)

    candidate = variants[0]
    reference = variants[1]
    layout_candidate = cp_direct_layout(1.0, "log8", mlp_raw[1.0]["raw"].stat().st_size)
    layout_reference = cp_direct_layout(2.0, "log8", mlp_raw[2.0]["raw"].stat().st_size)
    artifact_hashes = {}
    for v in variants:
        for key in ("container", "stream"):
            artifact_hashes[v[key].name] = {"size_bytes": v[key].stat().st_size, "sha256": sha256_file(v[key])}
    for bpp, item in mlp_raw.items():
        artifact_hashes[item["raw"].name] = {"size_bytes": item["raw"].stat().st_size, "sha256": sha256_file(item["raw"])}
        artifact_hashes[item["npz"].name] = {"size_bytes": item["npz"].stat().st_size, "sha256": sha256_file(item["npz"])}
    artifact_hashes[vec_path.name] = {"size_bytes": vec_path.stat().st_size, "sha256": sha256_file(vec_path)}

    ple_candidate = {
        "schema": "phase13.ple_candidate.v1",
        "decision": "CP trellis is a positive quality/size frontier improvement at 2 bits, but compact 1-bit candidate is not quality-approved and downstream KLD/PPL is NOT_MEASURED",
        "compact_candidate": {
            "codec": candidate["name"],
            "format": "PLE_CP13_SPARSE_BOUNDED / PLE_CP13_DIRECT",
            "payload_bytes_per_row": candidate["manifest"]["payload_bytes_per_row"],
            "direct_layout": layout_candidate,
            "bounded_artifact": artifact_hashes[candidate["container"].name],
            "encoded_stream": artifact_hashes[candidate["stream"].name],
            "decoder_weights": artifact_hashes["cp1p0_mlp_denoiser.cpmlp13"],
            "decode_mismatches_first64": candidate["decode_mismatches_first64"],
            "mlp_native_torch_max_absdiff_test_rows": candidate.get("mlp_native_torch_max_absdiff"),
        },
        "high_rate_reference": {
            "codec": reference["name"],
            "payload_bytes_per_row": reference["manifest"]["payload_bytes_per_row"],
            "direct_layout": layout_reference,
            "bounded_artifact": artifact_hashes[reference["container"].name],
            "encoded_stream": artifact_hashes[reference["stream"].name],
            "decoder_weights": artifact_hashes["cp2p0_mlp_denoiser.cpmlp13"],
            "mlp_native_torch_max_absdiff_test_rows": reference.get("mlp_native_torch_max_absdiff"),
        },
        "shared_program": {
            "centers_shape": [512, 2],
            "centers_dtype": "float32",
            "centers_bytes": 4096,
            "expanded_lut": "deterministically generated at runtime; not serialized",
            "trellis": candidate["manifest"]["trellis"],
        },
        "test_vectors": artifact_hashes[vec_path.name],
        "streaming_builder": "experiments/phase13/ple_cp/streaming_cp_encoder.py + cp_format.build_direct_container",
        "lookup_semantics": "canonical row_id direct indexing in production; sparse bounded artifact uses sorted row_id directory only because full table is absent on this VM",
        "collision_semantics": candidate["manifest"]["collision_handling"],
        "downstream_status": "candidate NOT_MEASURED; requires Agent4 controlled KLD/PPL/generation. Agent4 PR50 already measured equal-byte PVQ17 control as catastrophic (mean/worst domain KLD 0.376086/1.191137) in a controlled surrogate.",
        "artifact_hashes": artifact_hashes,
    }
    json_dump(OUT / "PLE_CANDIDATE.json", ple_candidate)
    json_dump(OUT / "CP_ARTIFACT_AUDIT.json", {
        "variants": [{k: (str(vv) if isinstance(vv, Path) else vv) for k, vv in v.items() if k != "payload"} for v in variants],
        "artifact_hashes": artifact_hashes,
    })
    print(json.dumps({"event": "phase13_cp_artifacts", "candidate": candidate["name"], "sha": artifact_hashes[candidate["container"].name]["sha256"]}, sort_keys=True))


if __name__ == "__main__":
    main()
