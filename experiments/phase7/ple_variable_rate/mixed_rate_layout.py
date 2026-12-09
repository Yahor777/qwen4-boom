"""Compact mixed Scalar1/Scalar2 random-access row layout and exact payload coding."""
from __future__ import annotations

import numpy as np

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments" / "phase5" / "ple_compensation"))
sys.path.insert(0, str(ROOT / "experiments" / "phase6" / "ple_sensitive_coding"))

from phase5_common import SCALAR_LLOYD_CENTERS, bf16_round_np
from phase6_common import TOTAL_ROWS, bf16_bits_to_float, float_to_bf16_bits

SCALAR1_PAYLOAD = 18
SCALAR2_PAYLOAD = 34
ADDED_SCALAR2_BYTES = 16
HEADER_BYTES = 64
RANK_BLOCK_ROWS = 512
COUNTER_BYTES = 4


def index_overhead_bytes(nrows: int = TOTAL_ROWS) -> int:
    blocks = (nrows + RANK_BLOCK_ROWS - 1) // RANK_BLOCK_ROWS
    return ((nrows + 7) // 8) + (blocks + 1) * COUNTER_BYTES


def total_bytes(n_scalar2: int, nrows: int = TOTAL_ROWS) -> int:
    return HEADER_BYTES + index_overhead_bytes(nrows) + nrows * SCALAR1_PAYLOAD + n_scalar2 * ADDED_SCALAR2_BYTES


def pack_bits(values: np.ndarray, bits: int) -> bytes:
    """MSB-first fixed-order packing of 128 scalar indices."""
    out = bytearray((len(values) * bits + 7) // 8)
    bitpos = 0
    for v in values.tolist():
        if v >= (1 << bits):
            raise ValueError("index out of range")
        for bit in range(bits - 1, -1, -1):
            if (int(v) >> bit) & 1:
                out[bitpos // 8] |= 1 << (7 - bitpos % 8)
            bitpos += 1
    return bytes(out)


def unpack_bits(payload: bytes, bits: int, count: int = 128) -> np.ndarray:
    out = np.zeros(count, dtype=np.uint8)
    bitpos = 0
    for j in range(count):
        val = 0
        for _ in range(bits):
            bit = (payload[bitpos // 8] >> (7 - bitpos % 8)) & 1
            val = (val << 1) | bit
            bitpos += 1
        out[j] = val
    return out


def scalar_encode(row: np.ndarray, bits: int) -> tuple[bytes, np.ndarray, np.float32]:
    if bits not in (1, 2):
        raise ValueError("only Scalar1/Scalar2")
    x = np.asarray(row, dtype=np.float32)
    scale = np.sqrt(np.mean(x * x)) + np.float32(1e-20)
    scale = bf16_round_np(np.array([scale], dtype=np.float32))[0]
    centers = SCALAR_LLOYD_CENTERS[bits]
    boundaries = (centers[:-1] + centers[1:]) / 2
    idx = np.searchsorted(boundaries, x / scale, side="right").astype(np.uint8)
    scale_u16 = int(float_to_bf16_bits(np.array([scale], dtype=np.float32))[0])
    payload = scale_u16.to_bytes(2, "little") + pack_bits(idx, bits)
    expected = SCALAR1_PAYLOAD if bits == 1 else SCALAR2_PAYLOAD
    if len(payload) != expected:
        raise AssertionError("payload length mismatch")
    return payload, idx, np.float32(scale)


def scalar_decode(payload: bytes, bits: int) -> np.ndarray:
    expected = SCALAR1_PAYLOAD if bits == 1 else SCALAR2_PAYLOAD
    if len(payload) != expected:
        raise ValueError("wrong payload length")
    scale = float(bf16_bits_to_float(np.frombuffer(payload[:2], dtype="<u2"))[0])
    idx = unpack_bits(payload[2:], bits)
    centers = SCALAR_LLOYD_CENTERS[bits]
    return bf16_round_np(centers[idx].astype(np.float32) * np.float32(scale)).astype(np.float32)


def popcount_u8(x: np.ndarray) -> np.ndarray:
    return np.unpackbits(x, axis=None) if x.ndim == 0 else np.unpackbits(x)


def build_index(is2: np.ndarray) -> tuple[bytes, np.ndarray]:
    """Build LSB-first row bitmap and uint32 prefix ranks with final total counter."""
    is2 = np.asarray(is2, dtype=bool)
    nrows = len(is2)
    bitmap = np.packbits(is2.astype(np.uint8), bitorder="little").tobytes()
    blocks = (nrows + RANK_BLOCK_ROWS - 1) // RANK_BLOCK_ROWS
    counters = np.zeros(blocks + 1, dtype="<u4")
    for b in range(blocks):
        counters[b + 1] = counters[b] + int(is2[b * RANK_BLOCK_ROWS:(b + 1) * RANK_BLOCK_ROWS].sum())
    return bitmap, counters


def rank_before_row(row: int, bitmap: bytes, counters: np.ndarray) -> int:
    if row < 0:
        raise ValueError("negative row")
    block, within = divmod(row, RANK_BLOCK_ROWS)
    base = int(counters[block])
    start = block * RANK_BLOCK_ROWS
    byte_start = start // 8
    byte_end = (row + 7) // 8
    bits = np.unpackbits(np.frombuffer(bitmap[byte_start:byte_end], dtype=np.uint8), bitorder="little")
    # Count only bits in [start,row); trailing bits in the final byte are excluded.
    return base + int(bits[:row - start].sum())


def row_offset(row: int, bitmap: bytes, counters: np.ndarray) -> int:
    return HEADER_BYTES + len(bitmap) + counters.nbytes + row * SCALAR1_PAYLOAD + rank_before_row(row, bitmap, counters) * ADDED_SCALAR2_BYTES


def serialize_rows(rows: list[np.ndarray], is2: np.ndarray) -> bytes:
    if len(rows) != len(is2):
        raise ValueError("row/index length mismatch")
    bitmap, counters = build_index(is2)
    header = b"Q4BPMR1\0" + len(rows).to_bytes(8, "little") + bytes(HEADER_BYTES - 16)
    payloads = []
    for row, bit2 in zip(rows, is2):
        payload, _idx, _scale = scalar_encode(row, 2 if bit2 else 1)
        payloads.append(payload)
    return header + bitmap + counters.tobytes() + b"".join(payloads)


def deserialize_row(blob: bytes, row: int, nrows: int) -> np.ndarray:
    if row < 0 or row >= nrows:
        raise IndexError("row out of range")
    if len(blob) < HEADER_BYTES or blob[:8] != b"Q4BPMR1\0":
        raise ValueError("bad mixed-rate blob header")
    bitmap_len = (nrows + 7) // 8
    blocks = (nrows + RANK_BLOCK_ROWS - 1) // RANK_BLOCK_ROWS
    counters = np.frombuffer(blob[HEADER_BYTES + bitmap_len:HEADER_BYTES + bitmap_len + (blocks + 1) * 4], dtype="<u4")
    bitmap = blob[HEADER_BYTES:HEADER_BYTES + bitmap_len]
    off = row_offset(row, bitmap, counters)
    bit = (bitmap[row // 8] >> (row % 8)) & 1
    bits = 2 if bit else 1
    size = SCALAR2_PAYLOAD if bit else SCALAR1_PAYLOAD
    return scalar_decode(blob[off:off + size], bits)
