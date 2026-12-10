#!/usr/bin/env python3
"""Real blockwise lossless-compression audit for already quantized bounded PLE rows."""
from __future__ import annotations

import json
import math
import struct
import time
import zlib
from pathlib import Path

import numpy as np
import zstandard as zstd

from phase12_common import OUT, RESEARCH, json_dump, load_all, write_csv
from ple_codecs import codec_specs, encode_rows, unpack_bits
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments" / "phase11" / "working_model_rc1"))
from ple_rc1_format import unpack_row_payload  # noqa: E402

MAGIC = b"PLLZ12\0\0"
VERSION = 1
HEADER = struct.Struct("<8sIIIIIB3xQQQQ")
# magic, version, row_count, payload_len, block_size, codec_id, transform, dir_off, payload_off, file_size, manifest_len
AUDIT_CODECS = [
    "pvq9_x9",
    "pvq13_l13",
    "pvq17_m17",
    "scalar_lloyd1_rms",
    "pvq33_h33",
    "scalar_lloyd2_rms",
    "scalar_lloyd3_rms",
    "scalar_lloyd4_rms",
    "gguf_q4_0",
    "gguf_iq4_nl",
    "gguf_q8_0",
    "bf16_exact",
]
CODEC_IDS = {name: i + 1 for i, name in enumerate(AUDIT_CODECS)}
TRANSFORMS = {"raw": 0, "xor_delta_in_block": 1}


def align64(x: int) -> int:
    return (x + 63) & ~63


def entropy_bits_per_byte(data: bytes) -> float:
    if not data:
        return 0.0
    counts = np.bincount(np.frombuffer(data, dtype=np.uint8), minlength=256).astype(np.float64)
    p = counts[counts > 0] / len(data)
    return float(-np.sum(p * np.log2(p)))


def transform_blocks(raw: bytes, rows: int, payload_len: int, heads: np.ndarray, transform: str) -> bytes:
    if transform == "raw":
        return raw
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(rows, payload_len).copy()
    out = arr.copy()
    for i in range(1, rows):
        if heads[i] == heads[i - 1]:
            out[i] = arr[i] ^ arr[i - 1]
    return out.tobytes()


def inverse_transform_blocks(data: bytes, rows: int, payload_len: int, heads: np.ndarray, transform: str) -> bytes:
    if transform == "raw":
        return data
    arr = np.frombuffer(data, dtype=np.uint8).reshape(rows, payload_len).copy()
    out = arr.copy()
    for i in range(1, rows):
        if heads[i] == heads[i - 1]:
            out[i] = arr[i] ^ out[i - 1]
    return out.tobytes()


def block_transform(raw_block: bytes, rows_in_block: int, payload_len: int, heads_block: np.ndarray, transform: str, inverse: bool = False) -> bytes:
    arr = np.frombuffer(raw_block, dtype=np.uint8).reshape(rows_in_block, payload_len).copy()
    if transform == "raw":
        return arr.tobytes()
    out = arr.copy()
    for i in range(1, rows_in_block):
        if heads_block[i] == heads_block[i - 1]:
            if inverse:
                out[i] = arr[i] ^ out[i - 1]
            else:
                out[i] = arr[i] ^ arr[i - 1]
    return out.tobytes()


def histogram_stats(symbols: np.ndarray) -> dict:
    vals, counts = np.unique(np.asarray(symbols).reshape(-1), return_counts=True)
    p = counts.astype(np.float64) / counts.sum()
    return {
        "codeword_unique_count": int(len(vals)),
        "codeword_entropy_bits_per_symbol": float(-np.sum(p * np.log2(p))),
        "most_common_codeword_fraction": float(np.max(p)),
    }


def codeword_stats(codec: str, payload: np.ndarray) -> dict:
    rows, payload_len = payload.shape
    if codec.startswith("scalar_lloyd"):
        bits = int(codec[len("scalar_lloyd")])
        bitarr = np.unpackbits(payload[:, 2:], axis=1, bitorder="little")
        pos = np.arange(128, dtype=np.int64) * bits
        symbols = np.zeros((rows, 128), dtype=np.uint8)
        for bit in range(bits):
            symbols |= (bitarr[:, pos + bit].astype(np.uint8) << bit)
        symbols = symbols.reshape(-1)
    elif codec.startswith("pvq"):
        cfg_id = {"pvq17_m17": 1, "pvq33_h33": 2, "pvq13_l13": 3, "pvq9_x9": 4}[codec]
        symbols = np.concatenate([unpack_row_payload(bytes(payload[i]), cfg_id)[0] for i in range(rows)])
    elif codec == "gguf_q8_0":
        parts = []
        for b in range(4):
            parts.append(payload[:, b * 34 + 2:(b + 1) * 34].reshape(-1))
        symbols = np.concatenate(parts)
    elif codec in {"gguf_q4_0", "gguf_iq4_nl"}:
        packed_parts = []
        for b in range(4):
            packed_parts.append(payload[:, b * 18 + 2:(b + 1) * 18].reshape(-1))
        packed = np.concatenate(packed_parts)
        symbols = np.concatenate([packed & 0x0F, packed >> 4])
    else:
        symbols = payload.reshape(-1)
    return histogram_stats(symbols)


def write_block_archive(path: Path, codec: str, payload: np.ndarray, row_ids: np.ndarray, heads: np.ndarray, block_size: int, transform: str, level: int = 19) -> dict:
    rows, payload_len = payload.shape
    cctx = zstd.ZstdCompressor(level=level)
    compressed = []
    raw_block_bytes = []
    for start in range(0, rows, block_size):
        end = min(rows, start + block_size)
        raw = payload[start:end].tobytes()
        trans = block_transform(raw, end - start, payload_len, heads[start:end], transform, inverse=False)
        raw_block_bytes.append(len(raw))
        compressed.append(cctx.compress(trans))
    manifest = {
        "format": "PLE_PHASE12_BLOCK_ZSTD_AUDIT",
        "version": VERSION,
        "codec": codec,
        "row_count": rows,
        "payload_len": payload_len,
        "block_size": block_size,
        "transform": transform,
        "zstd_level": level,
        "row_order": "sorted row_id within bounded unique-row table",
        "endianness": "little",
        "index_entry": "<QQ compressed_offset compressed_length",
    }
    mbytes = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("ascii")
    off = align64(HEADER.size + len(mbytes))
    row_id_off = off
    off = align64(off + rows * 4)
    head_off = off
    off = align64(off + rows)
    dir_off = off
    nblocks = len(compressed)
    off = align64(off + nblocks * 16)
    payload_off = off
    entries = []
    blob = bytearray()
    for comp in compressed:
        payload_pos = payload_off + len(blob)
        entries.append((payload_pos, len(comp)))
        blob.extend(comp)
        blob.extend(b"\0" * (align64(len(blob)) - len(blob)))
    file_size = payload_off + len(blob)
    header = HEADER.pack(MAGIC, VERSION, rows, payload_len, block_size, CODEC_IDS[codec], TRANSFORMS[transform], dir_off, payload_off, file_size, len(mbytes))
    with path.open("wb") as f:
        f.write(header)
        f.write(mbytes)
        f.write(b"\0" * (row_id_off - f.tell()))
        f.write(row_ids.astype("<u4").tobytes())
        f.write(b"\0" * (head_off - f.tell()))
        f.write(heads.astype(np.uint8).tobytes())
        f.write(b"\0" * (dir_off - f.tell()))
        for entry in entries:
            f.write(struct.pack("<QQ", *entry))
        f.write(b"\0" * (payload_off - f.tell()))
        f.write(blob)
    compressed_bytes = sum(len(x) for x in compressed)
    frame_padding_bytes = (file_size - payload_off) - compressed_bytes
    return {
        "path": path,
        "file_size": file_size,
        "raw_payload_bytes": rows * payload_len,
        "compressed_payload_bytes": compressed_bytes,
        "compressed_frame_padding_bytes": frame_padding_bytes,
        "index_metadata_bytes": payload_off,
        "blocks": nblocks,
        "compression_ratio_vs_raw_payload": compressed_bytes / (rows * payload_len),
    }


def read_block_archive_header(path: Path) -> dict:
    blob = path.read_bytes()
    magic, version, rows, payload_len, block_size, codec_id, transform_id, dir_off, payload_off, file_size, manifest_len = HEADER.unpack_from(blob, 0)
    if magic != MAGIC or version != VERSION or file_size != len(blob):
        raise ValueError("bad block archive")
    manifest = json.loads(blob[HEADER.size:HEADER.size + manifest_len].decode("ascii"))
    entries = [struct.unpack_from("<QQ", blob, dir_off + i * 16) for i in range((rows + block_size - 1) // block_size)]
    return {"blob": blob, "rows": rows, "payload_len": payload_len, "block_size": block_size, "codec_id": codec_id, "transform_id": transform_id, "payload_off": payload_off, "entries": entries, "manifest": manifest}


def open_block_archive(path: Path) -> dict:
    x = read_block_archive_header(path)
    manifest_bytes = json.dumps(x["manifest"], sort_keys=True, separators=(",", ":")).encode("ascii")
    row_id_off = align64(HEADER.size + len(manifest_bytes))
    head_off = align64(row_id_off + x["rows"] * 4)
    x["heads"] = np.frombuffer(x["blob"][head_off:head_off + x["rows"]], dtype=np.uint8)
    x["decompressor"] = zstd.ZstdDecompressor()
    return x


def decode_archive_block(x: dict, block: int) -> np.ndarray:
    start = block * x["block_size"]
    rows_in_block = min(x["rows"] - start, x["block_size"])
    off, ln = x["entries"][block]
    comp = x["blob"][off:off + ln]
    rawt = x["decompressor"].decompress(comp, max_output_size=rows_in_block * x["payload_len"])
    raw = block_transform(rawt, rows_in_block, x["payload_len"], x["heads"][start:start + rows_in_block], x["manifest"]["transform"], inverse=True)
    return np.frombuffer(raw, dtype=np.uint8).reshape(rows_in_block, x["payload_len"])


def independent_decode_row_open(x: dict, row_index: int) -> np.ndarray:
    block = row_index // x["block_size"]
    start = block * x["block_size"]
    return decode_archive_block(x, block)[row_index - start].copy()


def independent_decode_row(path: Path, row_index: int) -> np.ndarray:
    return independent_decode_row_open(open_block_archive(path), row_index)


def main() -> None:
    rows_data, _seqs, _weights, _grams = load_all()
    specs = codec_specs()
    positions = np.arange(len(rows_data["ids"]), dtype=np.int64)
    payloads = {}
    for name in AUDIT_CODECS:
        payloads[name] = encode_rows(name, rows_data["values"], rows_data["heads"], positions)
    rows = []
    files = {}
    outdir = OUT / "lossless_archives"
    outdir.mkdir(parents=True, exist_ok=True)
    for codec in AUDIT_CODECS:
        payload = payloads[codec]
        flat = payload.tobytes()
        unique_payload = np.unique(payload, axis=0)
        exact_dupes = len(payload) - len(unique_payload)
        entropy = entropy_bits_per_byte(flat)
        cstats = codeword_stats(codec, payload)
        index_bits = max(1, int(math.ceil(math.log2(max(len(unique_payload), 2)))))
        dictionary_bytes = len(unique_payload) * payload.shape[1] + int(math.ceil(len(payload) * index_bits / 8))
        dictionary_ratio = dictionary_bytes / (len(payload) * payload.shape[1])
        byte_eq = []
        for h in range(16):
            sel = np.where(rows_data["heads"] == h)[0]
            if len(sel) > 1:
                byte_eq.append(np.mean(payload[sel[1:]] == payload[sel[:-1]]))
        adjacent_equal = float(np.mean(byte_eq))
        for block_size, transform in [(16, "raw"), (64, "raw"), (256, "raw"), (64, "xor_delta_in_block")]:
            path = outdir / f"{codec}.b{block_size}.{transform}.pllz"
            t0 = time.perf_counter()
            info = write_block_archive(path, codec, payload, rows_data["ids"].astype(np.uint32), rows_data["heads"].astype(np.uint8), block_size, transform)
            pack_s = time.perf_counter() - t0
            rng = np.random.default_rng(20261210)
            sample = np.sort(rng.choice(len(payload), size=64, replace=False))
            mismatches = 0
            decode_times = []
            archive = open_block_archive(path)
            independent_decode_row_open(archive, int(sample[0]))
            for idx in sample:
                ts = time.perf_counter_ns()
                got = independent_decode_row_open(archive, int(idx))
                decode_times.append(time.perf_counter_ns() - ts)
                mismatches += int(not np.array_equal(got, payload[idx]))
            for block in range(len(archive["entries"])):
                start = block * archive["block_size"]
                got_block = decode_archive_block(archive, block)
                expected = payload[start:start + len(got_block)]
                mismatches += int(np.sum(np.any(got_block != expected, axis=1)))
            full_raw = 160_003_086 * payload.shape[1]
            projected_compressed = int(round(full_raw * info["compression_ratio_vs_raw_payload"]))
            rows.append({
                "codec": codec,
                "payload_bytes_per_row": payload.shape[1],
                "block_size_rows": block_size,
                "transform": transform,
                "exact_duplicate_rows": int(exact_dupes),
                "duplicate_row_fraction": exact_dupes / len(payload),
                "payload_byte_entropy_bits_per_byte": entropy,
                **cstats,
                "exact_row_dictionary_bytes_including_indices": dictionary_bytes,
                "exact_row_dictionary_ratio_vs_raw_payload": dictionary_ratio,
                "adjacent_same_head_byte_equality": adjacent_equal,
                "bounded_raw_payload_bytes": info["raw_payload_bytes"],
                "bounded_compressed_payload_bytes": info["compressed_payload_bytes"],
                "bounded_archive_file_bytes": info["file_size"],
                "bounded_index_metadata_bytes": info["index_metadata_bytes"],
                "bounded_compressed_frame_padding_bytes": info["compressed_frame_padding_bytes"],
                "compression_ratio_vs_raw_payload": info["compression_ratio_vs_raw_payload"],
                "projected_fulltable_compressed_payload_bytes": projected_compressed,
                "projected_fulltable_effective_bytes_per_row": projected_compressed / 160_003_086,
                "random_access_block_rows": block_size,
                "random_row_decode_ns_median_cpu_python": float(np.percentile(decode_times, 50)),
                "random_row_decode_ns_p90_cpu_python": float(np.percentile(decode_times, 90)),
                "exact_roundtrip_mismatches": mismatches,
                "pack_wall_time_s": pack_s,
                "evidence": "MEASURED real bounded block-zstd archive with exact roundtrip; full-table compressed size is ANALYTICAL ratio projection, not an existing full file",
            })
            files[f"{codec}.b{block_size}.{transform}"] = {"path": str(path), **{k: info[k] for k in ["file_size", "raw_payload_bytes", "compressed_payload_bytes", "compressed_frame_padding_bytes", "index_metadata_bytes", "compression_ratio_vs_raw_payload"]}}
            print(json.dumps({"event": "phase12_lossless", "codec": codec, "block": block_size, "transform": transform, "ratio": info["compression_ratio_vs_raw_payload"], "mismatch": mismatches}))
    write_csv(OUT / "LOSSLESS_COMPRESSION_AUDIT.csv", rows)
    json_dump(OUT / "LOSSLESS_ARCHIVE_FILES.json", files)
    print(json.dumps({"event": "phase12_lossless_done", "rows": len(rows)}, sort_keys=True))


if __name__ == "__main__":
    main()
