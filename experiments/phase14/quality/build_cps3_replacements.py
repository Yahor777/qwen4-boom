#!/usr/bin/env python3
"""Build strict external-replacement rows for the PR52 CPS3+exception PLE candidate."""
from __future__ import annotations

import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
for rel in [
    "experiments/phase13/ple_cp",
    "experiments/phase12/ple_quality",
    "experiments/phase11/working_model_rc1",
    "experiments/phase10/value_metric_ple",
    "experiments/phase9/context_gated_ple",
    "experiments/phase8/ple_deployment",
    "experiments/phase6/ple_sensitive_coding",
    "experiments/phase5/ple_compensation",
    "experiments/phase13/quality",
    "experiments",
]:
    sys.path.insert(0, str(ROOT / rel))

from cp_format import CPS3_STREAM_MAGIC, ENCODED_STREAM_HEADER, head_for_row  # noqa: E402
from cp_trellis import convert_bf16_cp_payload_to_log8, decode_cp_rows_native, encode_cp_rows_native, load_hyb_lut  # noqa: E402
from exception_memory_format import decode_exception_rows, read_exception_container  # noqa: E402
from mlp_decoder_format import read_mlp_raw  # noqa: E402
from phase13_common import WIDTH, bf16_from_bits  # noqa: E402
import build_ple_replacements as base  # noqa: E402

DATA = Path("/home/ubuntu/data/phase13_quality")
RESEARCH13 = ROOT / "research/phase13/ple_cp"
OUT = ROOT / "results/phase14/quality"
SCALE_TABLE = np.array([29, 32, 33, 34, 35, 36, 39, 44], dtype=np.uint8)


def sha256_file(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_replacement_ids(path: Path) -> np.ndarray:
    with path.open("rb") as f:
        magic, version, width, count = struct.unpack("<8sIIQ", f.read(24))
        if magic != b"PLEXR1\0\0" or version != 1 or width != WIDTH:
            raise ValueError("invalid PLEXR1 header")
        ids = []
        for _ in range(count):
            ids.append(struct.unpack("<I", f.read(4))[0])
            f.seek(WIDTH * 4, 1)
    return np.array(ids, dtype=np.uint32)


def read_encoded_stream(path: Path) -> tuple[np.ndarray, np.ndarray]:
    raw = path.read_bytes()
    magic, version, row_bytes, count, _reserved = ENCODED_STREAM_HEADER.unpack_from(raw, 0)
    if magic != CPS3_STREAM_MAGIC or version != 1 or row_bytes != 17:
        raise ValueError("unexpected CPS3 stream header")
    ids = np.zeros(count, dtype=np.uint32)
    payload = np.zeros((count, row_bytes), dtype=np.uint8)
    pos = ENCODED_STREAM_HEADER.size
    stride = 4 + row_bytes
    for i in range(count):
        ids[i] = struct.unpack_from("<I", raw, pos)[0]
        payload[i] = np.frombuffer(raw[pos + 4:pos + 4 + row_bytes], dtype=np.uint8)
        pos += stride
    return ids, payload


def apply_cpmlp_torch(base_rows: np.ndarray, heads: np.ndarray) -> np.ndarray:
    import torch
    w = read_mlp_raw(RESEARCH13 / "cp1p0_s3_mlp_denoiser.cpmlp13")
    x = torch.from_numpy(np.asarray(base_rows, dtype=np.float32))
    h = torch.from_numpy(np.asarray(heads, dtype=np.int64))
    emb = torch.from_numpy(w["head__weight"])[h]
    z = torch.cat([x, emb], dim=1)
    z = z @ torch.from_numpy(w["net__0__weight"]).T + torch.from_numpy(w["net__0__bias"])
    z = torch.nn.functional.gelu(z)
    z = z @ torch.from_numpy(w["net__2__weight"]).T + torch.from_numpy(w["net__2__bias"])
    return (x + z).numpy().astype(np.float32)


def decode_cps3_mlp_reference(payload: np.ndarray, heads: np.ndarray) -> np.ndarray:
    _centers, lut = load_hyb_lut()
    base = decode_cp_rows_native(payload, lut, 1.0, "log8", ROOT)
    return apply_cpmlp_torch(base, heads)


def validate_reference_vectors() -> dict:
    z = np.load(RESEARCH13 / "CPS3_TEST_VECTORS.npz")
    transport = z["transport_payload_u8"].astype(np.uint8)
    scale_table = z["scale_table_u8"].astype(np.uint8)
    payload = transport.copy()
    payload[:, -1] = scale_table[payload[:, -1]]
    _centers, lut = load_hyb_lut()
    dec = decode_cps3_mlp_reference(payload, z["heads_u8"].astype(np.uint8))
    max_abs = float(np.max(np.abs(dec - z["mlp_decoded_f32"].astype(np.float32))))
    exact = bool(np.array_equal(dec, z["mlp_decoded_f32"].astype(np.float32)))
    bf16_mismatch_values = int(np.sum(base.bf16_round_np(dec).view(np.uint32) != z["mlp_decoded_bf16_rne_f32"].view(np.uint32)))
    base_payload = transport.copy()
    base_payload[:, -1] = scale_table[base_payload[:, -1]]
    _c2, lut2 = load_hyb_lut()
    base_dec = decode_cp_rows_native(base_payload, lut2, 1.0, "log8", ROOT)
    base_exact = bool(np.array_equal(base_dec, z["decoded_f32"].astype(np.float32)))
    exc = read_exception_container(RESEARCH13 / "cp1p0_s3_exact_exceptions.pleexc13")
    ez = np.load(RESEARCH13 / "EXCEPTION_TEST_VECTORS.npz")
    rows, hit = decode_exception_rows(exc, ez["query_row_ids_u32"])
    exc_exact = bool(np.array_equal(rows, ez["expected_decoded_f32"].astype(np.float32))) and bool(np.array_equal(hit.astype(np.uint8), ez["expected_hits_u8"]))
    if not base_exact or max_abs > 1.5e-7 or bf16_mismatch_values > 2 or not exc_exact:
        raise RuntimeError(f"CPS3/exception reference mismatch: base_exact={base_exact} mlp_exact={exact} max_abs={max_abs} bf16_mismatch_values={bf16_mismatch_values} exception_exact={exc_exact}")
    if not np.array_equal(scale_table, SCALE_TABLE):
        raise RuntimeError("CPS3 scale table mismatch")
    # Validate raw decoder container readability as a release component even though
    # native decode above owns numerical conformance.
    read_mlp_raw(RESEARCH13 / "cp1p0_s3_mlp_denoiser.cpmlp13")
    return {"cps3_base_vectors_exact": base_exact, "cps3_mlp_vectors_bitexact": exact, "cps3_mlp_vectors_max_abs": max_abs, "cps3_mlp_bf16_mismatch_values": bf16_mismatch_values, "exception_vectors_exact": exc_exact, "mlp_numeric_boundary": "base trellis decode bit-exact; tiny torch matmul ordering differences are bounded by test-vector comparison before BF16 rounding"}


def encode_selected_rows(row_ids: np.ndarray, batch_rows: int = 1024) -> tuple[np.ndarray, float]:
    mm = np.memmap(base.PLE_GGUF, dtype="<u2", mode="r", offset=192, shape=(160003584, WIDTH))
    _centers, lut = load_hyb_lut()
    chunks = []
    t0 = time.perf_counter()
    for st in range(0, len(row_ids), batch_rows):
        ids = row_ids[st:st + batch_rows].astype(np.int64)
        rows = bf16_from_bits(np.asarray(mm[ids], dtype=np.uint16)).astype(np.float32)
        payload_bf16, _ = encode_cp_rows_native(rows, lut, 1.0, "bf16", ROOT, threads=8)
        payload = convert_bf16_cp_payload_to_log8(payload_bf16, 1.0)
        q = payload[:, -1].astype(np.int64)
        table = SCALE_TABLE.astype(np.int64)
        payload[:, -1] = np.argmin(np.abs(q[:, None] - table[None, :]), axis=1).astype(np.uint8)
        chunks.append(payload)
    return np.concatenate(chunks, axis=0), time.perf_counter() - t0


def decode_hybrid(row_ids: np.ndarray, transport: np.ndarray) -> tuple[np.ndarray, dict]:
    payload = transport.copy()
    payload[:, -1] = SCALE_TABLE[payload[:, -1]]
    heads = np.array([head_for_row(int(x))[0] for x in row_ids], dtype=np.uint8)
    _centers, lut = load_hyb_lut()
    fallback = decode_cps3_mlp_reference(payload, heads)
    exc = read_exception_container(RESEARCH13 / "cp1p0_s3_exact_exceptions.pleexc13")
    exact_rows, hit = decode_exception_rows(exc, row_ids)
    out = fallback
    out[hit] = exact_rows[hit]
    out = base.bf16_round_np(out).astype(np.float32)
    return out, {"exception_hits": int(hit.sum()), "fallback_rows": int((~hit).sum()), "exception_hit_rate": float(hit.mean())}


def main() -> None:
    t0 = time.perf_counter()
    ref = validate_reference_vectors()
    manifest_path = DATA / "PLE_REPLACEMENT_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text())
    exact_path = Path(manifest["codecs"]["bf16_exact"]["file"])
    row_ids = read_replacement_ids(exact_path)
    transport, encode_s = encode_selected_rows(row_ids)
    stream_path = RESEARCH13 / "cp1p0_s3_bounded.cpenc13"
    if stream_path.exists():
        stream_ids, stream_payload = read_encoded_stream(stream_path)
        pos = np.searchsorted(stream_ids, row_ids)
        valid = (pos < len(stream_ids))
        overlap = valid & (stream_ids[np.clip(pos, 0, len(stream_ids) - 1)] == row_ids)
        overlap_payload_exact = None
        if np.any(overlap):
            overlap_payload_exact = bool(np.array_equal(transport[overlap], stream_payload[pos[overlap]]))
    else:
        overlap = np.zeros(len(row_ids), dtype=bool)
        overlap_payload_exact = None
    rows, hybrid = decode_hybrid(row_ids, transport)
    exact_rows = base.load_rows(row_ids)
    rel = np.linalg.norm(rows - exact_rows, axis=1) / np.maximum(np.linalg.norm(exact_rows, axis=1), 1e-12)
    out_path = DATA / "replacements" / "cps3_hybrid_exc.plexr1"
    base.write_replacement(out_path, row_ids, rows)
    sha = sha256_file(out_path)
    entry = {
        "file": str(out_path),
        "sha256": sha,
        "bytes": out_path.stat().st_size,
        "rows": int(len(row_ids)),
        "build_wall_s": time.perf_counter() - t0,
        "encode_wall_s": encode_s,
        "replacement_mean_relative_l2": float(rel.mean()),
        "replacement_p90_relative_l2": float(np.quantile(rel, 0.9)),
        "exact_input_control": False,
        "candidate": "cp1p0_s3_mlp_exact_exceptions_allcal",
        "effective_bytes_per_row_full_projection": 16.412009,
        "projected_full_component_bytes": 2626119512,
        "fallback": "CPS3+CPMLP13",
        "exception_rows_total": 22614,
        **hybrid,
        "stream_overlap_rows": int(overlap.sum()),
        "stream_overlap_payload_exact": overlap_payload_exact,
        "reference_validation": ref,
        "evidence_boundary": "diagnostic external replacement rows for controlled runtime; full semantic encoded table absent",
    }
    manifest["codecs"]["cps3_hybrid_exc"] = entry
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "CPS3_REPLACEMENT_BUILD.json").write_text(json.dumps({"row_ids_sha256": base.sha256_file(exact_path), **entry}, indent=2) + "\n")
    print(json.dumps({"event": "phase14_cps3_replacement_built", "rows": len(row_ids), "mean_rel_l2": entry["replacement_mean_relative_l2"], "exception_hits": hybrid["exception_hits"], "overlap_exact": overlap_payload_exact, "wall_s": entry["build_wall_s"]}, indent=2))


if __name__ == "__main__":
    main()
