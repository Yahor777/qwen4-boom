#!/usr/bin/env python3
"""Phase 11 — physical packed expert codec for RC1 MoE candidate.

Real encoder/decoder with exact byte accounting. Format per expert:

  header:  magic(4) version(1) bits(1) nrows_gate/up implicit, scales fp16
  payload: row-wise symmetric scalar quantized weights, packed little-endian
           bit order, plus fp16 per-output-row scales.

Layout (per expert, shapes fixed for Qwen4 experts: gate/up (512,2048), down (2048,512)):
  bytes 0..3    magic b"MQE1"
  byte  4       version = 1
  byte  5       bits (2 or 4)
  bytes 6..7    flags (reserved, 0)
  then for each matrix in fixed order [gate, up, down]:
    scales: nrows * 2 bytes fp16 (little-endian)
    payload: ceil(nrows*ncols*bits/8) packed bytes

decode is deterministic and exact-inverse of encode for the quantized values.
"""

from __future__ import annotations

import numpy as np

MAGIC = b"MQE1"
VERSION = 1

GATE_SHAPE = (512, 2048)
UP_SHAPE = (512, 2048)
DOWN_SHAPE = (2048, 512)
SHAPES = {"gate": GATE_SHAPE, "up": UP_SHAPE, "down": DOWN_SHAPE}


def quantize_rowwise(W: np.ndarray, bits: int) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-output-row quantization. Returns int q values and fp16 scales."""
    qmax = (2 ** (bits - 1)) - 1
    amax = np.abs(W).max(axis=1, keepdims=True).astype(np.float32)
    amax = np.maximum(amax, 1e-12)
    scale = (amax / qmax).astype(np.float32)
    scale = scale.astype(np.float16).astype(np.float32)  # fp16 is the stored precision; quantize against it
    q = np.round(W / scale).clip(-qmax, qmax).astype(np.int8)
    return q, scale.squeeze(1).astype(np.float16)


def dequantize_rowwise(q: np.ndarray, scales: np.ndarray) -> np.ndarray:
    return q.astype(np.float32) * scales.astype(np.float32)[:, None]


def pack_ints(q: np.ndarray, bits: int) -> bytes:
    """Pack small signed ints (offset to unsigned) LSB-first into bytes."""
    qmax = (2 ** (bits - 1)) - 1
    u = (q.astype(np.int16) + qmax).astype(np.uint8).reshape(-1)
    n = len(u)
    out = np.zeros((n * bits + 7) // 8, dtype=np.uint8)
    bitpos = np.arange(n) * bits
    byteidx = bitpos // 8
    shift = bitpos % 8
    vals = u.astype(np.uint16) << shift.astype(np.uint16)
    np.add.at(out, byteidx, (vals & 0xFF).astype(np.uint8))
    spill = byteidx + 1 < len(out)
    np.add.at(out, byteidx[spill] + 1, (vals[spill] >> 8).astype(np.uint8))
    return out.tobytes()


def unpack_ints(data: bytes, n: int, bits: int) -> np.ndarray:
    qmax = (2 ** (bits - 1)) - 1
    arr = np.frombuffer(data, dtype=np.uint8)
    bitpos = np.arange(n) * bits
    byteidx = bitpos // 8
    shift = bitpos % 8
    mask = (1 << bits) - 1
    vals = arr[byteidx].astype(np.uint16)
    has_next = byteidx + 1 < len(arr)
    nxt = np.zeros(n, dtype=np.uint16)
    nxt[has_next] = arr[byteidx[has_next] + 1].astype(np.uint16)
    full = vals | (nxt << 8)
    u = ((full >> shift.astype(np.uint16)) & mask).astype(np.int16)
    return (u - qmax).astype(np.int8)


def encode_expert(gate: np.ndarray, up: np.ndarray, down: np.ndarray, bits: int) -> bytes:
    assert gate.shape == GATE_SHAPE and up.shape == UP_SHAPE and down.shape == DOWN_SHAPE
    out = bytearray()
    out += MAGIC
    out += bytes([VERSION, bits, 0, 0])
    for name, W in [("gate", gate), ("up", up), ("down", down)]:
        q, scales = quantize_rowwise(W.astype(np.float32), bits)
        out += scales.astype("<f2").tobytes()
        out += pack_ints(q, bits)
    return bytes(out)


def decode_expert(buf: bytes) -> tuple[dict[str, np.ndarray], dict]:
    assert buf[:4] == MAGIC, "bad magic"
    version, bits = buf[4], buf[5]
    assert version == VERSION
    off = 8
    mats: dict[str, np.ndarray] = {}
    meta = {"bits": bits, "matrices": {}}
    for name, shape in [("gate", GATE_SHAPE), ("up", UP_SHAPE), ("down", DOWN_SHAPE)]:
        nrows, ncols = shape
        nbytes_scales = nrows * 2
        scales = np.frombuffer(buf[off:off + nbytes_scales], dtype="<f2").astype(np.float32)
        off += nbytes_scales
        n = nrows * ncols
        npayload = (n * bits + 7) // 8
        q = unpack_ints(buf[off:off + npayload], n, bits).reshape(shape)
        off += npayload
        mats[name] = dequantize_rowwise(q, scales)
        meta["matrices"][name] = {"scale_bytes": nbytes_scales, "payload_bytes": npayload}
    meta["total_bytes"] = off
    return mats, meta


def expert_total_bytes(bits: int) -> int:
    total = 8
    for shape in SHAPES.values():
        nrows, ncols = shape
        total += nrows * 2 + (nrows * ncols * bits + 7) // 8
    return total


def candidate_model_bytes(k_experts: int, bits: int, layers: int = 40) -> dict:
    per_expert = expert_total_bytes(bits)
    experts_bytes = per_expert * k_experts * layers
    router_bytes = k_experts * 2048 * 2 * layers  # student router keeps only kept-expert rows, bf16
    index_bytes = layers * k_experts * 2  # expert id remap table uint16 per layer
    return {
        "per_expert_bytes": per_expert,
        "experts_total": experts_bytes,
        "router_total_bf16": router_bytes,
        "index_total": index_bytes,
        "total_with_router": experts_bytes + router_bytes + index_bytes,
        "bpw_effective_experts": per_expert * 8 / (3 * 2048 * 512),
    }
