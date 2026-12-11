#!/usr/bin/env python3
"""PLE-CP13 deterministic sparse/direct container and random-access decoder reference."""
from __future__ import annotations

import json
import mmap
import os
import struct
import tempfile
from pathlib import Path

import numpy as np

from phase13_common import HEADS, TOTAL_ROWS, VALID_ROW_END, WIDTH, cp_payload_bytes
from cp_trellis import decode_cp_payload, expand_hyb_lut, scale_bytes, step_bits_for_bpp
from ngram_trace_analysis import PLE_HEAD_OFFSETS, PLE_HEAD_VOCAB_SIZES

MAGIC = b"PLECP13\0"
VERSION = 1
HEADER_BYTES = 4096
SECTION_ALIGNMENT = 4096
HEADER_STRUCT = struct.Struct("<8sIIQQQQQQ")
DIRECTORY_ENTRY = struct.Struct("<IQBxxx")
ENCODED_STREAM_MAGIC = b"CPENC13\0"
CPS3_STREAM_MAGIC = b"CPS3E13\0"
ENCODED_STREAM_HEADER = struct.Struct("<8sIIII")


def align_section(x: int) -> int:
    return (x + SECTION_ALIGNMENT - 1) & ~(SECTION_ALIGNMENT - 1)


def manifest_json(manifest: dict) -> bytes:
    return json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def head_for_row(row_id: int) -> tuple[int, int]:
    offsets = np.array(PLE_HEAD_OFFSETS, dtype=np.int64)
    h = int(np.searchsorted(offsets, int(row_id), side="right") - 1)
    if h < 0 or h >= HEADS:
        raise ValueError("row id outside PLE range")
    local = int(row_id) - int(offsets[h])
    if local < 0 or local >= int(PLE_HEAD_VOCAB_SIZES[h]):
        raise ValueError("row id outside head range")
    return h, local


def cp_direct_layout(bits_per_value: float, scale_format: str, decoder_weight_bytes: int = 0) -> dict:
    payload = cp_payload_bytes(bits_per_value, scale_bytes(scale_format))
    # Stored shared program: 512 x float32 x 2 centers plus optional raw CPMLP13 weights.
    metadata_len = align_section(4096 + int(decoder_weight_bytes))
    payload_offsets = []
    poff = 0
    for h in range(HEADS):
        poff = align_section(poff)
        payload_offsets.append(poff)
        poff += int(PLE_HEAD_VOCAB_SIZES[h]) * payload
    payload_len = align_section(poff)
    return {
        "payload_bytes_per_row": payload,
        "metadata_len": metadata_len,
        "metadata_offsets": [0],
        "payload_offsets": payload_offsets,
        "payload_len": payload_len,
        "total_bytes": HEADER_BYTES + metadata_len + payload_len,
    }


def base_manifest(bits_per_value: float, scale_format: str, centers: np.ndarray, coverage: str, row_count: int, source_hashes: dict) -> dict:
    import hashlib

    return {
        "format": "PLE_CP13_SPARSE_BOUNDED" if coverage.startswith("sparse") else "PLE_CP13_DIRECT",
        "version": VERSION,
        "row_width": WIDTH,
        "heads": HEADS,
        "coverage": coverage,
        "row_count": row_count,
        "valid_row_end": VALID_ROW_END,
        "total_rows_including_trailing_unaddressed": TOTAL_ROWS,
        "trailing_unaddressed_rows": TOTAL_ROWS - VALID_ROW_END,
        "head_offsets": [int(x) for x in PLE_HEAD_OFFSETS],
        "head_vocab_sizes": [int(x) for x in PLE_HEAD_VOCAB_SIZES],
        "bits_per_value_code": bits_per_value,
        "step_bits_per_two_values": step_bits_for_bpp(bits_per_value),
        "scale_format": scale_format,
        "payload_bytes_per_row": cp_payload_bytes(bits_per_value, scale_bytes(scale_format)),
        "trellis": {"L": 16, "V": 2, "states": 65536, "codebook_entries": 512, "tail_biting": "two-pass QTIP approximation", "bit_order": "MSB-first transition stream; tail overlap recovered by wraparound"},
        "shared_program_sha256_f32_centers": hashlib.sha256(np.ascontiguousarray(centers, dtype=np.float32).tobytes()).hexdigest(),
        "collision_handling": "row_id is canonical direct PLE row identity; duplicate sparse row_ids are rejected; original n-gram hash collisions retain original PLE semantics",
        "source_hashes": source_hashes,
    }


def write_sparse_container(path: Path, row_ids: np.ndarray, payload: np.ndarray, bits_per_value: float, scale_format: str, centers: np.ndarray, source_hashes: dict) -> dict:
    row_ids = np.asarray(row_ids, dtype=np.uint32)
    payload = np.asarray(payload, dtype=np.uint8)
    row_bytes = cp_payload_bytes(bits_per_value, scale_bytes(scale_format))
    if len(row_ids) != len(payload) or payload.shape[1] != row_bytes:
        raise ValueError("row/payload shape mismatch")
    order = np.argsort(row_ids, kind="stable")
    if len(row_ids) and np.any(row_ids[order][1:] == row_ids[order][:-1]):
        raise ValueError("duplicate row id in sparse container")
    row_ids = row_ids[order]
    payload = payload[order]
    for rid in row_ids:
        head_for_row(int(rid))

    centers_blob = np.ascontiguousarray(centers, dtype=np.float32).astype("<f4").tobytes()
    metadata_len = align_section(len(centers_blob))
    directory_len = align_section(len(row_ids) * DIRECTORY_ENTRY.size)
    payload_offsets = np.arange(len(row_ids), dtype=np.uint64) * row_bytes
    payload_blob = payload.tobytes()
    payload_len = align_section(len(payload_blob))
    metadata_offset = HEADER_BYTES
    directory_offset = metadata_offset + metadata_len
    payload_offset = directory_offset + directory_len
    file_size = payload_offset + payload_len
    manifest = base_manifest(bits_per_value, scale_format, centers, "sparse_bounded_rows_only", len(row_ids), source_hashes)
    manifest.update({"metadata_offset": metadata_offset, "metadata_len": metadata_len, "directory_offset": directory_offset, "directory_len": directory_len, "payload_offset": payload_offset, "payload_len": payload_len})
    mb = manifest_json(manifest)
    if len(mb) > HEADER_BYTES - 128:
        raise ValueError("manifest does not fit fixed header")

    directory = bytearray(directory_len)
    for i, rid in enumerate(row_ids):
        DIRECTORY_ENTRY.pack_into(directory, i * DIRECTORY_ENTRY.size, int(rid), int(payload_offsets[i]), row_bytes)
    header = bytearray(HEADER_BYTES)
    HEADER_STRUCT.pack_into(header, 0, MAGIC, VERSION, HEADER_BYTES, VALID_ROW_END, metadata_offset, directory_offset, payload_offset, file_size, len(mb))
    header[128:128 + len(mb)] = mb
    buf = bytearray(file_size)
    buf[:HEADER_BYTES] = header
    buf[metadata_offset:metadata_offset + len(centers_blob)] = centers_blob
    buf[directory_offset:directory_offset + directory_len] = directory
    buf[payload_offset:payload_offset + len(payload_blob)] = payload_blob
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))
    manifest.update({"file_size": file_size})
    return manifest


def read_sparse_container(path: Path) -> dict:
    f = path.open("rb")
    raw = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    magic, version, header_bytes, valid_end, metadata_offset, directory_offset, payload_offset, file_size, manifest_len = HEADER_STRUCT.unpack_from(raw, 0)
    if magic != MAGIC or version != VERSION or header_bytes != HEADER_BYTES or file_size != len(raw):
        f.close()
        raise ValueError("invalid PLECP13 container header")
    manifest = json.loads(bytes(raw[128:128 + manifest_len]).decode("ascii"))
    count = int(manifest["row_count"])
    ids = np.zeros(count, dtype=np.uint32)
    offsets = np.zeros(count, dtype=np.uint64)
    lens = np.zeros(count, dtype=np.uint8)
    for i in range(count):
        ids[i], offsets[i], lens[i] = DIRECTORY_ENTRY.unpack_from(raw, directory_offset + i * DIRECTORY_ENTRY.size)
    centers = np.frombuffer(raw[metadata_offset:metadata_offset + 4096], dtype="<f4").reshape(512, 2).copy()
    return {"file": f, "raw": raw, "manifest": manifest, "row_ids": ids, "payload_offsets": offsets, "payload_lens": lens, "payload_offset": payload_offset, "centers": centers}


def decode_sparse_rows(container: dict, row_ids: np.ndarray) -> np.ndarray:
    pos = np.searchsorted(container["row_ids"], np.asarray(row_ids, dtype=np.uint32))
    if np.any(pos >= len(container["row_ids"])) or np.any(container["row_ids"][np.clip(pos, 0, len(container["row_ids"]) - 1)] != row_ids):
        raise KeyError("requested row absent from sparse container")
    manifest = container["manifest"]
    bpp = float(manifest["bits_per_value_code"])
    sf = manifest["scale_format"]
    row_bytes = int(manifest["payload_bytes_per_row"])
    lut = expand_hyb_lut(container["centers"])
    out = np.zeros((len(pos), WIDTH), dtype=np.float32)
    for j, p in enumerate(pos):
        off = int(container["payload_offsets"][p])
        start = container["payload_offset"] + off
        payload = np.frombuffer(container["raw"][start:start + row_bytes], dtype=np.uint8)
        out[j] = decode_cp_payload(payload, lut, bpp, sf)[0]
    return out


def write_encoded_stream(path: Path, row_ids: np.ndarray, payload: np.ndarray, magic: bytes = ENCODED_STREAM_MAGIC) -> None:
    row_ids = np.asarray(row_ids, dtype=np.uint32)
    payload = np.asarray(payload, dtype=np.uint8)
    if len(row_ids) != len(payload):
        raise ValueError("row/payload mismatch")
    path.parent.mkdir(parents=True, exist_ok=True)
    row_bytes = payload.shape[1]
    with path.open("wb") as f:
        if len(magic) != 8:
            raise ValueError("encoded stream magic must be exactly8 bytes")
        f.write(ENCODED_STREAM_HEADER.pack(magic, VERSION, row_bytes, len(row_ids), 0))
        for rid, row in zip(row_ids, payload):
            f.write(struct.pack("<I", int(rid)))
            f.write(row.tobytes())


def build_direct_container(input_path: Path, output_path: Path, bits_per_value: float, scale_format: str, centers: np.ndarray, source_hashes: dict, require_complete: bool = True, decoder_weights_path: Path | None = None) -> dict:
    """Streaming direct builder; input is row_id+fixed-payload records in any order.

    The destination is replaced only after the complete stream has been validated
    and written, so a rejected rebuild never erases a previous good artifact.
    """
    if input_path.resolve() == output_path.resolve():
        raise ValueError("input/output paths must differ")
    decoder_weight_bytes = decoder_weights_path.stat().st_size if decoder_weights_path is not None else 0
    layout = cp_direct_layout(bits_per_value, scale_format, decoder_weight_bytes)
    row_bytes = int(layout["payload_bytes_per_row"])
    file_size = int(layout["total_bytes"])
    metadata_offset = HEADER_BYTES
    payload_offset = metadata_offset + int(layout["metadata_len"])
    valid_end = VALID_ROW_END
    seen = bytearray((valid_end + 7) // 8)
    written = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{output_path.name}.", suffix=".tmp", dir=output_path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with input_path.open("rb") as inp, tmp_path.open("wb") as out:
            hdr = inp.read(ENCODED_STREAM_HEADER.size)
            if len(hdr) != ENCODED_STREAM_HEADER.size:
                raise ValueError("truncated encoded stream")
            magic, version, stream_row_bytes, count, _reserved = ENCODED_STREAM_HEADER.unpack(hdr)
            if magic != ENCODED_STREAM_MAGIC or version != VERSION or stream_row_bytes != row_bytes:
                raise ValueError("invalid encoded stream header")
            out.truncate(file_size)
            for _ in range(count):
                rid_raw = inp.read(4)
                payload = inp.read(row_bytes)
                if len(rid_raw) != 4 or len(payload) != row_bytes:
                    raise ValueError("truncated encoded row")
                rid = struct.unpack("<I", rid_raw)[0]
                h, local = head_for_row(int(rid))
                bit = int(rid) // 8
                mask = 1 << (int(rid) % 8)
                if seen[bit] & mask:
                    raise ValueError(f"duplicate row_id {rid}")
                seen[bit] |= mask
                pos = payload_offset + int(layout["payload_offsets"][h]) + local * row_bytes
                out.seek(pos)
                out.write(payload)
                written += 1
            if inp.read(1):
                raise ValueError("trailing bytes in encoded stream")
        if require_complete and written != valid_end:
            raise ValueError(f"incomplete direct production input: {written}/{valid_end}")
        manifest = base_manifest(bits_per_value, scale_format, centers, "complete_direct_rows" if require_complete else "partial_direct_rows_diagnostic", written, source_hashes)
        manifest.update({"layout": layout, "file_size": file_size})
        mb = manifest_json(manifest)
        if len(mb) > HEADER_BYTES - 128:
            raise ValueError("direct manifest too large")
        with tmp_path.open("r+b") as out:
            out.seek(metadata_offset)
            out.write(np.ascontiguousarray(centers, dtype=np.float32).astype("<f4").tobytes())
            if decoder_weights_path is not None:
                out.seek(metadata_offset + 4096)
                out.write(decoder_weights_path.read_bytes())
            header = bytearray(HEADER_BYTES)
            HEADER_STRUCT.pack_into(header, 0, MAGIC, VERSION, HEADER_BYTES, VALID_ROW_END, metadata_offset, 0, payload_offset, file_size, len(mb))
            header[128:128 + len(mb)] = mb
            out.seek(0)
            out.write(header)
        os.replace(tmp_path, output_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return manifest
