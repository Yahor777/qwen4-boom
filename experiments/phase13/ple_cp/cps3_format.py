#!/usr/bin/env python3
"""Grouped 3-bit-scale CP1 format (CPS3) layout and deterministic Python reference.

Layout unit is an eight-row group within one head:
- 8 x 16 bytes CP1 trellis codes = 128 bytes;
- 24 bits of scale indices = 3 bytes, MSB-first;
- total131 bytes per group.
"""
from __future__ import annotations

import mmap
import os
import struct
import tempfile
from pathlib import Path

import numpy as np

from phase13_common import HEADS, WIDTH
from cp_format import CPS3_STREAM_MAGIC, ENCODED_STREAM_HEADER, HEADER_BYTES, VERSION, HEADER_STRUCT, align_section, head_for_row, manifest_json
from cp_trellis import decode_cp_payload, expand_hyb_lut
from ngram_trace_analysis import PLE_HEAD_VOCAB_SIZES

CPS3_MAGIC = b"PLECPS3\0"
CPS3_GROUP_ROWS = 8
CPS3_CODE_BYTES = 16
CPS3_GROUP_BYTES = 131
CPS3_SCALE_BITS = 3
CPS3_SCALE_LEVELS = 1 << CPS3_SCALE_BITS
ENCODED_ROW_BYTES = 17  # 16-byte CP1 code + one byte grouped-scale index for transport


def cps3_direct_layout(decoder_weight_bytes: int = 0) -> dict:
    metadata_len = align_section(4096 + CPS3_SCALE_LEVELS + int(decoder_weight_bytes))
    payload_offsets = []
    poff = 0
    groups_per_head = []
    for h in range(HEADS):
        poff = align_section(poff)
        payload_offsets.append(poff)
        groups = (int(PLE_HEAD_VOCAB_SIZES[h]) + CPS3_GROUP_ROWS - 1) // CPS3_GROUP_ROWS
        groups_per_head.append(groups)
        poff += groups * CPS3_GROUP_BYTES
    payload_len = align_section(poff)
    return {
        "format": "PLE_CPS3_DIRECT",
        "payload_bytes_per_row_effective": payload_len / sum(int(x) for x in PLE_HEAD_VOCAB_SIZES),
        "code_bytes_per_row": CPS3_CODE_BYTES,
        "scale_bits_per_row": CPS3_SCALE_BITS,
        "group_rows": CPS3_GROUP_ROWS,
        "group_bytes": CPS3_GROUP_BYTES,
        "groups_per_head": groups_per_head,
        "metadata_len": metadata_len,
        "payload_offsets": payload_offsets,
        "payload_len": payload_len,
        "total_bytes": HEADER_BYTES + metadata_len + payload_len,
    }


def pack_scale_indices3(indices: np.ndarray) -> bytes:
    indices = np.asarray(indices, dtype=np.uint8).reshape(-1)
    if len(indices) != CPS3_GROUP_ROWS or np.any(indices >= CPS3_SCALE_LEVELS):
        raise ValueError("expected exactly eight 3-bit indices")
    bits = []
    for x in indices:
        bits.extend([(int(x) >> b) & 1 for b in (2, 1, 0)])
    out = bytearray(3)
    for i, bit in enumerate(bits):
        if bit:
            out[i // 8] |= 1 << (7 - (i % 8))
    return bytes(out)


def unpack_scale_indices3(data: bytes) -> np.ndarray:
    if len(data) != 3:
        raise ValueError("expected three scale bytes")
    bits = []
    for i in range(24):
        bits.append((data[i // 8] >> (7 - (i % 8))) & 1)
    out = []
    for j in range(8):
        out.append((bits[3 * j] << 2) | (bits[3 * j + 1] << 1) | bits[3 * j + 2])
    return np.array(out, dtype=np.uint8)


def row_location(head: int, local_row: int) -> tuple[int, int, int]:
    group = int(local_row) // CPS3_GROUP_ROWS
    within = int(local_row) % CPS3_GROUP_ROWS
    return group, within, group * CPS3_GROUP_BYTES


def encode_group(codes: np.ndarray, scale_indices: np.ndarray) -> bytes:
    codes = np.asarray(codes, dtype=np.uint8)
    scale_indices = np.asarray(scale_indices, dtype=np.uint8)
    if codes.shape != (CPS3_GROUP_ROWS, CPS3_CODE_BYTES):
        raise ValueError("codes shape must be [8,16]")
    out = bytearray(CPS3_GROUP_BYTES)
    out[:128] = codes.tobytes()
    out[128:131] = pack_scale_indices3(scale_indices)
    return bytes(out)


def decode_group_row(group: bytes, within: int, scale_table: np.ndarray, lut: np.ndarray) -> np.ndarray:
    if len(group) != CPS3_GROUP_BYTES or not (0 <= within < 8):
        raise ValueError("invalid group/within")
    scale_table = np.asarray(scale_table, dtype=np.uint8)
    idx = int(unpack_scale_indices3(group[128:131])[within])
    q = int(scale_table[idx])
    payload = np.zeros(17, dtype=np.uint8)
    payload[:16] = np.frombuffer(group[within * 16:(within + 1) * 16], dtype=np.uint8)
    payload[16] = q
    return decode_cp_payload(payload[None, :], lut, 1.0, "log8")[0]


def decode_rows_from_cps3_payload(payload: np.ndarray, row_ids: np.ndarray, scale_table: np.ndarray, centers: np.ndarray, layout: dict | None = None) -> np.ndarray:
    """Decode rows from an in-memory direct payload section array.

    `payload` is the concatenated per-head payload area beginning at payload offset zero,
    not the whole file. This is a reference helper for tests and bounded diagnostics.
    """
    layout = layout or cps3_direct_layout()
    lut = expand_hyb_lut(centers)
    out = np.zeros((len(row_ids), WIDTH), dtype=np.float32)
    for i, rid in enumerate(row_ids):
        h, local = head_for_row(int(rid))
        group, within, goff = row_location(h, local)
        base = int(layout["payload_offsets"][h]) + goff
        group_bytes = bytes(np.asarray(payload[base:base + CPS3_GROUP_BYTES], dtype=np.uint8).tobytes())
        out[i] = decode_group_row(group_bytes, within, scale_table, lut)
    return out



def read_cps3_row_record(payload_bytes: bytes | bytearray | memoryview, head: int, local_row: int, layout: dict) -> tuple[bytes, int]:
    group, within, goff = row_location(head, local_row)
    base = int(layout["payload_offsets"][head]) + goff
    group_bytes = bytes(payload_bytes[base:base + CPS3_GROUP_BYTES])
    code = group_bytes[within * 16:(within + 1) * 16]
    idx = int(unpack_scale_indices3(group_bytes[128:131])[within])
    return code, idx

def write_cps3_row(payload_mmap, head: int, local_row: int, code16: bytes, scale_index: int, layout: dict) -> None:
    group, within, goff = row_location(head, local_row)
    base = int(layout["payload_offsets"][head]) + goff
    if len(code16) != CPS3_CODE_BYTES or not (0 <= scale_index < CPS3_SCALE_LEVELS):
        raise ValueError("invalid CPS3 row record")
    payload_mmap[base + within * 16:base + within * 16 + 16] = code16
    sb = bytearray(payload_mmap[base + 128:base + 131])
    indices = unpack_scale_indices3(bytes(sb))
    indices[within] = int(scale_index)
    payload_mmap[base + 128:base + 131] = pack_scale_indices3(indices)


def build_cps3_direct_container(input_path: Path, output_path: Path, centers: np.ndarray, scale_table: np.ndarray, source_hashes: dict, require_complete: bool = True, decoder_weights_path: Path | None = None) -> dict:
    """Streaming random-order CPS3 direct builder.

    Input is a CPS3E13 stream whose per-row payload is 17 bytes: first16 CP1 trellis
    code bytes, last byte the 3-bit scale index stored as uint8. The destination is
    replaced atomically only after successful validation and construction, so a
    rejected rebuild never erases a previous good artifact.
    """
    from phase13_common import TOTAL_ROWS, VALID_ROW_END

    if input_path.resolve() == output_path.resolve():
        raise ValueError("input/output paths must differ")
    centers = np.ascontiguousarray(centers, dtype=np.float32)
    scale_table = np.ascontiguousarray(scale_table, dtype=np.uint8).reshape(-1)
    if centers.shape != (512, 2) or len(scale_table) != CPS3_SCALE_LEVELS:
        raise ValueError("bad centers or scale table")
    decoder_weight_bytes = decoder_weights_path.stat().st_size if decoder_weights_path is not None else 0
    layout = cps3_direct_layout(decoder_weight_bytes)
    file_size = int(layout["total_bytes"])
    metadata_offset = HEADER_BYTES
    payload_offset = HEADER_BYTES + int(layout["metadata_len"])
    valid_end = VALID_ROW_END
    seen = bytearray((valid_end + 7) // 8)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    fd, tmp_name = tempfile.mkstemp(prefix=f".{output_path.name}.", suffix=".tmp", dir=output_path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with input_path.open("rb") as inp, tmp_path.open("w+b") as out:
            hdr = inp.read(ENCODED_STREAM_HEADER.size)
            if len(hdr) != ENCODED_STREAM_HEADER.size:
                raise ValueError("truncated encoded stream")
            magic, version, row_bytes, count, _reserved = ENCODED_STREAM_HEADER.unpack(hdr)
            if magic != CPS3_STREAM_MAGIC or version != VERSION or row_bytes != ENCODED_ROW_BYTES:
                raise ValueError("invalid CPS3 encoded stream header")
            out.truncate(file_size)
            mm = mmap.mmap(out.fileno(), 0)
            payload_view = None
            try:
                payload_view = memoryview(mm)[payload_offset:]
                for _ in range(count):
                    rid_raw = inp.read(4)
                    rec = inp.read(row_bytes)
                    if len(rid_raw) != 4 or len(rec) != row_bytes:
                        raise ValueError("truncated encoded row")
                    rid = struct.unpack("<I", rid_raw)[0]
                    h, local = head_for_row(int(rid))
                    bit = int(rid) // 8
                    mask = 1 << (int(rid) % 8)
                    if seen[bit] & mask:
                        raise ValueError(f"duplicate row_id {rid}")
                    seen[bit] |= mask
                    write_cps3_row(payload_view, h, local, rec[:16], int(rec[16]), layout)
                    written += 1
                if inp.read(1):
                    raise ValueError("trailing bytes in encoded stream")
            finally:
                if payload_view is not None:
                    payload_view.release()
                mm.close()
        if require_complete and written != valid_end:
            raise ValueError(f"incomplete direct production input: {written}/{valid_end}")

        import hashlib
        manifest = {
            "format": "PLE_CPS3_DIRECT",
            "version": VERSION,
            "row_width": WIDTH,
            "heads": HEADS,
            "coverage": "complete_direct_rows" if require_complete else "partial_direct_rows_diagnostic",
            "row_count": written,
            "valid_row_end": valid_end,
            "total_rows_including_trailing_unaddressed": TOTAL_ROWS,
            "trailing_unaddressed_rows": TOTAL_ROWS - valid_end,
            "head_vocab_sizes": [int(x) for x in PLE_HEAD_VOCAB_SIZES],
            "group_rows": CPS3_GROUP_ROWS,
            "group_bytes": CPS3_GROUP_BYTES,
            "scale_bits_per_row": CPS3_SCALE_BITS,
            "scale_table_u8_log8_q": [int(x) for x in scale_table],
            "shared_program_sha256_f32_centers": hashlib.sha256(centers.tobytes()).hexdigest(),
            "collision_handling": "canonical row_id direct indexing; original hash collisions share row vectors exactly",
            "source_hashes": source_hashes,
            "layout": layout,
            "file_size": file_size,
        }
        mb = manifest_json(manifest)
        if len(mb) > HEADER_BYTES - 128:
            raise ValueError("direct CPS3 manifest too large")
        with tmp_path.open("r+b") as out:
            out.seek(metadata_offset)
            out.write(centers.astype("<f4").tobytes())
            out.write(scale_table.tobytes())
            if decoder_weights_path is not None:
                out.seek(metadata_offset + 4096 + CPS3_SCALE_LEVELS)
                out.write(decoder_weights_path.read_bytes())
            header = bytearray(HEADER_BYTES)
            HEADER_STRUCT.pack_into(header, 0, CPS3_MAGIC, VERSION, HEADER_BYTES, valid_end, metadata_offset, 0, payload_offset, file_size, len(mb))
            header[128:128 + len(mb)] = mb
            out.seek(0)
            out.write(header)
        os.replace(tmp_path, output_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return manifest
