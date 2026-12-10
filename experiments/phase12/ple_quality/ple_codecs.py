#!/usr/bin/env python3
"""Exact bounded CPU reference codecs for Phase12.

The GGUF-compatible Q4_0/Q8_0/IQ4_NL implementations mirror llama.cpp reference
quantization/dequantization semantics on 32-component blocks. Custom scalar/PVQ
codecs use the exact frozen codebooks/assignments already produced in earlier
phases. No validation data is used for fitting here.
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from phase12_common import HEADS, P10_OUT, P11_RESEARCH, ROOT, WIDTH, bf16_bits, bf16_round

sys.path.insert(0, str(ROOT / "experiments" / "phase11" / "working_model_rc1"))
from ple_rc1_format import pack_row_payload, unpack_row_payload  # noqa: E402

IQ4_VALUES = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)
IQ4_MID = (IQ4_VALUES[:-1] + IQ4_VALUES[1:]) * 0.5


def round_away(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def fp16_bits(x: np.ndarray | float) -> np.ndarray:
    return np.asarray(x, dtype=np.float32).astype(np.float16).view(np.uint16)


def fp16_from_bits(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.uint16).view(np.float16).astype(np.float32)


def pack_bits(idx: np.ndarray, bits: int) -> np.ndarray:
    idx = np.asarray(idx, dtype=np.uint8).reshape(-1)
    out = np.zeros((len(idx) * bits + 7) // 8, dtype=np.uint8)
    for pos, val in enumerate(idx):
        bitpos = pos * bits
        for bit in range(bits):
            if (int(val) >> bit) & 1:
                out[(bitpos + bit) // 8] |= 1 << ((bitpos + bit) % 8)
    return out


def unpack_bits(raw: np.ndarray, count: int, bits: int) -> np.ndarray:
    raw = np.asarray(raw, dtype=np.uint8).reshape(-1)
    out = np.zeros(count, dtype=np.uint8)
    for pos in range(count):
        bitpos = pos * bits
        val = 0
        for bit in range(bits):
            val |= ((int(raw[(bitpos + bit) // 8]) >> ((bitpos + bit) % 8)) & 1) << bit
        out[pos] = val
    return out


@lru_cache(maxsize=1)
def load_phase2_scalar_centers() -> dict[int, np.ndarray]:
    x = json.loads((ROOT / "results" / "phase2" / "ngram_quantization_screen.json").read_text())
    out = {}
    for bits in [1, 2, 3, 4]:
        hits = [r for r in x["results"] if r["method"] == f"scalar_lloyd_{bits}bit_rms"]
        if len(hits) != 1 or "codebook" not in hits[0]:
            raise KeyError(f"missing scalar_lloyd_{bits}bit_rms")
        out[bits] = np.asarray(hits[0]["codebook"], dtype=np.float32)
    return out


def encode_scalar_lloyd(rows: np.ndarray, centers: np.ndarray, bits: int) -> np.ndarray:
    rows = np.asarray(rows, dtype=np.float32)
    scales = bf16_round(np.sqrt(np.mean(rows * rows, axis=1) + 1e-20).astype(np.float32))
    scale_bits = bf16_bits(scales)
    norm = rows / scales.reshape(-1, 1)
    boundaries = (centers[:-1] + centers[1:]) * 0.5
    idx = np.searchsorted(boundaries, norm, side="right").astype(np.uint8)
    payload_len = 2 + WIDTH * bits // 8
    out = np.zeros((len(rows), payload_len), dtype=np.uint8)
    out[:, :2] = scale_bits.astype("<u2").view(np.uint8).reshape(-1, 2)
    for i in range(len(rows)):
        out[i, 2:] = pack_bits(idx[i], bits)
    return out


def decode_scalar_lloyd(payload: np.ndarray, centers: np.ndarray, bits: int) -> np.ndarray:
    payload = np.asarray(payload, dtype=np.uint8)
    scale_bits = payload[:, :2].copy().view(np.uint16).reshape(-1)
    scales = (scale_bits.astype(np.uint32) << 16).view(np.float32)
    out = np.zeros((len(payload), WIDTH), dtype=np.float32)
    for i in range(len(payload)):
        idx = unpack_bits(payload[i, 2:], WIDTH, bits)
        out[i] = bf16_round(centers[idx].astype(np.float32) * scales[i])
    return out


def encode_q8_0(rows: np.ndarray) -> np.ndarray:
    rows = np.asarray(rows, dtype=np.float32)
    out = np.zeros((len(rows), 4 * 34), dtype=np.uint8)
    for ri, row in enumerate(rows):
        pos = 0
        for b in range(4):
            xb = row[b * 32:(b + 1) * 32]
            amax = float(np.max(np.abs(xb)))
            d = amax / 127.0
            idd = 1.0 / d if d else 0.0
            dbits = int(fp16_bits(np.array([d], dtype=np.float32))[0])
            q = round_away(xb * idd).clip(-127, 127).astype(np.int8)
            out[ri, pos:pos + 2] = np.array([dbits], dtype="<u2").view(np.uint8)
            out[ri, pos + 2:pos + 34] = q.view(np.uint8)
            pos += 34
    return out


def decode_q8_0(payload: np.ndarray) -> np.ndarray:
    payload = np.asarray(payload, dtype=np.uint8)
    out = np.zeros((len(payload), WIDTH), dtype=np.float32)
    for ri in range(len(payload)):
        pos = 0
        for b in range(4):
            d = float(fp16_from_bits(payload[ri, pos:pos + 2].copy().view(np.uint16))[0])
            q = payload[ri, pos + 2:pos + 34].view(np.int8).astype(np.float32)
            out[ri, b * 32:(b + 1) * 32] = q * d
            pos += 34
    return out


def encode_q4_0(rows: np.ndarray) -> np.ndarray:
    rows = np.asarray(rows, dtype=np.float32)
    out = np.zeros((len(rows), 4 * 18), dtype=np.uint8)
    for ri, row in enumerate(rows):
        pos = 0
        for b in range(4):
            xb = row[b * 32:(b + 1) * 32]
            amax = float(np.max(np.abs(xb)))
            maxv = float(xb[np.argmax(np.abs(xb))]) if amax else 0.0
            d = maxv / -8.0
            idd = 1.0 / d if d else 0.0
            dbits = int(fp16_bits(np.array([d], dtype=np.float32))[0])
            x0 = xb[:16] * idd
            x1 = xb[16:] * idd
            xi0 = np.minimum(15, np.floor(x0 + 8.5)).clip(0, 15).astype(np.uint8)
            xi1 = np.minimum(15, np.floor(x1 + 8.5)).clip(0, 15).astype(np.uint8)
            packed = xi0 | (xi1 << 4)
            out[ri, pos:pos + 2] = np.array([dbits], dtype="<u2").view(np.uint8)
            out[ri, pos + 2:pos + 18] = packed
            pos += 18
    return out


def decode_q4_0(payload: np.ndarray) -> np.ndarray:
    payload = np.asarray(payload, dtype=np.uint8)
    out = np.zeros((len(payload), WIDTH), dtype=np.float32)
    for ri in range(len(payload)):
        pos = 0
        for b in range(4):
            d = float(fp16_from_bits(payload[ri, pos:pos + 2].copy().view(np.uint16))[0])
            packed = payload[ri, pos + 2:pos + 18]
            x0 = (packed & 0x0F).astype(np.int16) - 8
            x1 = (packed >> 4).astype(np.int16) - 8
            out[ri, b * 32:b * 32 + 16] = x0.astype(np.float32) * d
            out[ri, b * 32 + 16:(b + 1) * 32] = x1.astype(np.float32) * d
            pos += 18
    return out


def best_index_iq4nl_scalar(x: float) -> int:
    l = 15
    for m in IQ4_MID:
        l -= int(x < float(m))
    return l


def best_index_iq4nl_array(x: np.ndarray) -> np.ndarray:
    return (15 - np.sum(np.asarray(x)[..., None] < IQ4_MID, axis=-1)).astype(np.uint8)


def quantize_iq4nl_block(xb: np.ndarray, ntry: int = 7) -> tuple[int, np.ndarray]:
    """Numerical reference for llama.cpp quantize_iq4_nl block semantics on one 32-wide block.

    It follows the same scale-search and nonlinear lattice algorithm, but Python float64
    arithmetic is not bit-certified against the C float32 implementation.
    """
    xb = np.asarray(xb, dtype=np.float32)
    if float(np.max(np.abs(xb))) < 1e-15:
        return 0, np.zeros(16, dtype=np.uint8)
    jmax = int(np.argmax(np.abs(xb)))
    maxv = float(xb[jmax])
    values = IQ4_VALUES.astype(np.float32)
    d0 = -maxv / float(values[0]) if ntry > 0 else maxv / float(values[0])
    nt = 2 * ntry + 2 if ntry >= 0 else 1
    idt = np.zeros(nt, dtype=np.float64)
    idt[0] = 1.0 / d0 if d0 else 0.0
    for t in range(1, nt):
        idt[t] = (t - 1 - ntry + float(values[0])) / maxv if maxv else 0.0
    z = xb.astype(np.float64)[None, :] * idt[:, None]
    qidx_lanes = best_index_iq4nl_array(z)
    q = values[qidx_lanes].astype(np.float64)
    weight = (xb.astype(np.float64) ** 2)[None, :]
    sqx = np.sum(weight * q * xb.astype(np.float64)[None, :], axis=1)
    sq2 = np.sum(weight * q * q, axis=1)
    d = sqx[0] / sq2[0] if sq2[0] > 0 else 0.0
    best = d * sqx[0]
    for t in range(1, nt):
        if sq2[t] > 0 and sqx[t] * sqx[t] > best * sq2[t]:
            d = sqx[t] / sq2[t]
            best = d * sqx[t]
    if ntry > 0:
        idd = 1.0 / d if d else 0.0
        qidx = best_index_iq4nl_array(xb.astype(np.float64) * idd)
    else:
        qidx = qidx_lanes[0]
    packed = qidx[:16] | (qidx[16:] << 4)
    return int(fp16_bits(np.array([d], dtype=np.float32))[0]), packed.astype(np.uint8)


def encode_iq4_nl(rows: np.ndarray) -> np.ndarray:
    rows = np.asarray(rows, dtype=np.float32)
    out = np.zeros((len(rows), 4 * 18), dtype=np.uint8)
    for ri, row in enumerate(rows):
        pos = 0
        for b in range(4):
            dbits, packed = quantize_iq4nl_block(row[b * 32:(b + 1) * 32], ntry=7)
            out[ri, pos:pos + 2] = np.array([dbits], dtype="<u2").view(np.uint8)
            out[ri, pos + 2:pos + 18] = packed
            pos += 18
    return out


def decode_iq4_nl(payload: np.ndarray) -> np.ndarray:
    payload = np.asarray(payload, dtype=np.uint8)
    out = np.zeros((len(payload), WIDTH), dtype=np.float32)
    for ri in range(len(payload)):
        pos = 0
        for b in range(4):
            d = float(fp16_from_bits(payload[ri, pos:pos + 2].copy().view(np.uint16))[0])
            packed = payload[ri, pos + 2:pos + 18]
            q0 = IQ4_VALUES[packed & 0x0F]
            q1 = IQ4_VALUES[packed >> 4]
            out[ri, b * 32:b * 32 + 16] = q0 * d
            out[ri, b * 32 + 16:(b + 1) * 32] = q1 * d
            pos += 18
    return out


def encode_bf16(rows: np.ndarray) -> np.ndarray:
    return bf16_bits(rows).astype("<u2").view(np.uint8).reshape(len(rows), WIDTH * 2)


def decode_bf16(payload: np.ndarray) -> np.ndarray:
    bits = np.asarray(payload, dtype=np.uint8).copy().view(np.uint16).reshape(len(payload), WIDTH)
    return (bits.astype(np.uint32) << 16).view(np.float32)


@lru_cache(maxsize=1)
def pvq_codec_state() -> tuple[np.ndarray, dict]:
    base = np.load(P10_OUT / "METRIC_VECTOR_CODEC_STATE.npz")
    extra = np.load(ROOT / "results" / "phase11" / "working_model_rc1" / "EXTRA_PVQ_CODEC_STATE.npz")
    ids = base["row_id"].astype(np.int64)
    if not np.array_equal(ids, extra["row_id"].astype(np.int64) if "row_id" in extra.files else ids):
        raise AssertionError("PVQ row-id order mismatch")
    return ids, {"base": base, "extra": extra}


def encode_pvq(rows: np.ndarray, heads: np.ndarray, config: str, positions: np.ndarray | None = None) -> np.ndarray:
    ids, state = pvq_codec_state()
    if positions is None:
        positions = np.arange(len(rows), dtype=np.int64)
    positions = np.asarray(positions, dtype=np.int64)
    if len(positions) != len(rows) or np.any(positions < 0) or np.any(positions >= len(ids)):
        raise ValueError("PVQ positions must identify rows in the bounded unique-row table")
    source = state["base"] if config in ["pvq_b8_k256_exact_fullgram", "pvq_b8_k64_exact_fullgram"] else state["extra"]
    assignment = source[f"{config}_assignment"][positions]
    scale_index = source[f"{config}_scale_index"][positions]
    cfg_id = {
        "pvq_b8_k256_exact_fullgram": 1,
        "pvq_b4_k256_exact_fullgram": 2,
        "pvq_b8_k64_exact_fullgram": 3,
        "pvq_b8_k16_exact_fullgram": 4,
        "pvq_b4_k16_exact_fullgram": 5,
    }[config]
    payloads = [pack_row_payload(assignment[i], int(scale_index[i]), cfg_id) for i in range(len(rows))]
    return np.stack([np.frombuffer(p, dtype=np.uint8) for p in payloads])


def decode_pvq(payload: np.ndarray, heads: np.ndarray, config: str) -> np.ndarray:
    ids, state = pvq_codec_state()
    source = state["base"] if config in ["pvq_b8_k256_exact_fullgram", "pvq_b8_k64_exact_fullgram"] else state["extra"]
    shape = source[f"{config}_shape_codebooks"]
    scale = source[f"{config}_scale_codebooks"]
    cfg_id = {
        "pvq_b8_k256_exact_fullgram": 1,
        "pvq_b4_k256_exact_fullgram": 2,
        "pvq_b8_k64_exact_fullgram": 3,
        "pvq_b8_k16_exact_fullgram": 4,
        "pvq_b4_k16_exact_fullgram": 5,
    }[config]
    cfg = {1: (8, 256, 8), 2: (4, 256, 8), 3: (8, 64, 6), 4: (8, 16, 4), 5: (4, 16, 4)}[cfg_id]
    block, _k, index_bits = cfg
    out = np.zeros((len(payload), WIDTH), dtype=np.float32)
    for i in range(len(payload)):
        assignment, scale_idx = unpack_row_payload(bytes(payload[i]), cfg_id)
        h = int(heads[i])
        nb = WIDTH // block
        sh = np.zeros(WIDTH, dtype=np.float32)
        for b in range(nb):
            sl = slice(b * block, (b + 1) * block)
            sh[sl] = shape[h, b, assignment[b]]
        out[i] = bf16_round(np.float32(scale[h, int(scale_idx)]) * sh)
    return out


def codec_specs() -> dict:
    centers = load_phase2_scalar_centers()
    specs = {
        "bf16_exact": {"payload": 256, "metadata_per_head": 0, "family": "exact BF16"},
        "gguf_q8_0": {"payload": 136, "metadata_per_head": 0, "family": "GGUF Q8_0 block32 fp16 scale"},
        "gguf_q4_0": {"payload": 72, "metadata_per_head": 0, "family": "GGUF Q4_0 block32 fp16 scale"},
        "gguf_iq4_nl": {"payload": 72, "metadata_per_head": 0, "family": "GGUF-compatible IQ4_NL nonlinear block32 fp16 scale; Python numerical reference, not bit-certified against llama.cpp"},
        "pvq17_m17": {"payload": 17, "metadata_per_head": 512 + 16 * 256 * 8 * 2, "family": "Phase11 PVQ b8 k256"},
        "pvq13_l13": {"payload": 13, "metadata_per_head": 512 + 16 * 64 * 8 * 2, "family": "Phase11 PVQ b8 k64"},
        "pvq33_h33": {"payload": 33, "metadata_per_head": 512 + 32 * 256 * 4 * 2, "family": "Phase11 PVQ b4 k256"},
        "pvq9_x9": {"payload": 9, "metadata_per_head": 512 + 16 * 16 * 8 * 2, "family": "Phase11 PVQ b8 k16"},
    }
    for bits, centers_arr in centers.items():
        specs[f"scalar_lloyd{bits}_rms"] = {
            "payload": 2 + WIDTH * bits // 8,
            "metadata_per_head": len(centers_arr) * 4,
            "family": f"Phase2 frozen scalar Lloyd {bits}-bit RMS",
        }
    return specs


def encode_rows(name: str, rows: np.ndarray, heads: np.ndarray, positions: np.ndarray | None = None) -> np.ndarray:
    if name == "bf16_exact":
        return encode_bf16(rows)
    if name == "gguf_q8_0":
        return encode_q8_0(rows)
    if name == "gguf_q4_0":
        return encode_q4_0(rows)
    if name == "gguf_iq4_nl":
        return encode_iq4_nl(rows)
    if name.startswith("scalar_lloyd"):
        bits = int(name[len("scalar_lloyd")])
        return encode_scalar_lloyd(rows, load_phase2_scalar_centers()[bits], bits)
    pvq_name = {
        "pvq17_m17": "pvq_b8_k256_exact_fullgram",
        "pvq13_l13": "pvq_b8_k64_exact_fullgram",
        "pvq33_h33": "pvq_b4_k256_exact_fullgram",
        "pvq9_x9": "pvq_b8_k16_exact_fullgram",
    }.get(name)
    if pvq_name:
        return encode_pvq(rows, heads, pvq_name, positions)
    raise KeyError(name)


def decode_rows(name: str, payload: np.ndarray, heads: np.ndarray) -> np.ndarray:
    if name == "bf16_exact":
        return decode_bf16(payload)
    if name == "gguf_q8_0":
        return decode_q8_0(payload)
    if name == "gguf_q4_0":
        return decode_q4_0(payload)
    if name == "gguf_iq4_nl":
        return decode_iq4_nl(payload)
    if name.startswith("scalar_lloyd"):
        bits = int(name[len("scalar_lloyd")])
        return decode_scalar_lloyd(payload, load_phase2_scalar_centers()[bits], bits)
    pvq_name = {
        "pvq17_m17": "pvq_b8_k256_exact_fullgram",
        "pvq13_l13": "pvq_b8_k64_exact_fullgram",
        "pvq33_h33": "pvq_b4_k256_exact_fullgram",
        "pvq9_x9": "pvq_b8_k16_exact_fullgram",
    }.get(name)
    if pvq_name:
        return decode_pvq(payload, heads, pvq_name)
    raise KeyError(name)
