#!/usr/bin/env python3
"""Deterministic CPU reference implementation of a Gaussian HYB bitshift trellis CP codec.

This follows the QTIP/CP construction: L=16 bitshift state, two values per trellis
step, a 512-entry 2-D Gaussian HYB lookup table, approximate tail-biting by two
Viterbi passes, independent row bitstreams and norm-restoring row scales. It is a
research-compatible reproduction, not a bit-claim against the paper's unreleased
exact k-means initialization.
"""
from __future__ import annotations

import math
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from phase13_common import CP_CODEBOOK_ENTRIES, CP_L, CP_STATE_COUNT, CP_V, OUT, RESEARCH, WIDTH, bf16_bits, bf16_from_bits, cp_code_bytes, cp_payload_bytes, step_bits_for_bpp


def build_gaussian_hyb_codebook(path: Path, entries: int = CP_CODEBOOK_ENTRIES, sample_count: int = 1 << 20, seed: int = 20261211) -> np.ndarray:
    """Build a deterministic 2-D Gaussian k-means table and store float32 centers."""
    if path.exists():
        return np.load(path)["centers_f32"]
    from scipy.cluster.vq import kmeans

    rng = np.random.default_rng(seed)
    data = rng.standard_normal((sample_count, 2), dtype=np.float64)
    init = rng.standard_normal((entries, 2), dtype=np.float64)
    centers, _dist = kmeans(data, init, iter=100, thresh=1e-7)
    centers = centers / np.std(centers, axis=0, keepdims=True)
    centers = centers.astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, centers_f32=centers, seed=np.array([seed], dtype=np.uint32), sample_count=np.array([sample_count], dtype=np.uint32))
    return centers


def expand_hyb_lut(centers: np.ndarray, L: int = CP_L) -> np.ndarray:
    """Expand the QTIP HYB hash to float32 [2**L,2] values."""
    centers = np.asarray(centers, dtype=np.float32)
    qbits = int(round(math.log2(len(centers))))
    if len(centers) != (1 << qbits):
        raise ValueError("codebook entries must be a power of two")
    x = np.arange(1 << L, dtype=np.uint32)
    h = (x + 1).astype(np.uint64) * x.astype(np.uint64)
    h = (h & 0xFFFFFFFF).astype(np.uint32)
    sflp = 1.0 - (((h >> 15) & 1).astype(np.float32) * 2.0)
    idx = ((h >> (16 - qbits - 1)) & ((1 << qbits) - 1)).astype(np.int64)
    lut = centers[idx].copy()
    lut[:, 0] *= sflp
    return lut.astype(np.float32)


def load_hyb_lut(path: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    path = path or OUT / "cp_hyb_codebook.npz"
    if not path.exists() and path == OUT / "cp_hyb_codebook.npz":
        # Clean archive checkouts do not contain mutable results/ outputs; the
        # deterministic generated table itself is a committed research artifact.
        path = RESEARCH / "cp_hyb_codebook.npz"
    z = np.load(path)
    centers = z["centers_f32"].astype(np.float32)
    return centers, expand_hyb_lut(centers)


def normalized_rows(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rows = np.asarray(rows, dtype=np.float32)
    norms = np.linalg.norm(rows.astype(np.float64), axis=1).astype(np.float32)
    z = np.zeros_like(rows, dtype=np.float32)
    nz = norms > 0
    z[nz] = rows[nz] * (math.sqrt(WIDTH) / norms[nz])[:, None]
    return z, norms


def _step_error(lut: np.ndarray, pair: np.ndarray) -> np.ndarray:
    d = lut - np.asarray(pair, dtype=np.float32)
    return np.sum(d * d, axis=1).astype(np.float32)


def viterbi_bitshift(seq: np.ndarray, lut: np.ndarray, step_bits: int, overlap: int | None = None, L: int = CP_L, V: int = CP_V) -> np.ndarray:
    """Exact constrained Viterbi path for one sequence, using the bitshift transition algebra."""
    seq = np.asarray(seq, dtype=np.float32).reshape(-1)
    if len(seq) % V:
        raise ValueError("sequence length must be divisible by V")
    nstates = 1 << L
    outdegree = 1 << step_bits
    basecount = 1 << (L - step_bits)
    steps = len(seq) // V
    parent_high = np.zeros((steps, basecount), dtype=np.uint8 if step_bits <= 8 else np.uint16)

    err = _step_error(lut, seq[:V])
    if overlap is None:
        cost = err.astype(np.float32).copy()
    else:
        cost = np.full(nstates, np.inf, dtype=np.float32)
        first = (int(overlap) << step_bits) + np.arange(outdegree, dtype=np.int64)
        cost[first] = err[first]

    for t in range(1, steps):
        err = _step_error(lut, seq[t * V:(t + 1) * V])
        grouped = cost.reshape(outdegree, basecount)
        besth = np.argmin(grouped, axis=0).astype(parent_high.dtype)
        bestcost = grouped[besth, np.arange(basecount)]
        parent_high[t] = besth
        bases = np.arange(nstates, dtype=np.int64) >> step_bits
        cost = (err + bestcost[bases]).astype(np.float32)

    if overlap is None:
        final_state = int(np.argmin(cost))
    else:
        highs = np.arange(outdegree, dtype=np.int64) << (L - step_bits)
        allowed = highs + int(overlap)
        final_state = int(allowed[np.argmin(cost[allowed])])

    states = np.zeros(steps, dtype=np.uint16)
    states[-1] = final_state
    for t in range(steps - 1, 0, -1):
        base = int(states[t]) >> step_bits
        h = int(parent_high[t, base])
        states[t - 1] = base + h * basecount
    return states


def decode_states(states: np.ndarray, lut: np.ndarray) -> np.ndarray:
    return lut[np.asarray(states, dtype=np.int64)].reshape(-1).astype(np.float32)


def encode_states_python(row: np.ndarray, lut: np.ndarray, step_bits: int) -> tuple[np.ndarray, np.ndarray, float]:
    z, norms = normalized_rows(np.asarray(row, dtype=np.float32)[None, :])
    z = z[0]
    norm = float(norms[0])
    pairs = z.reshape(-1, CP_V)
    rolled = np.roll(pairs, len(pairs) // 2, axis=0).reshape(-1)
    first = viterbi_bitshift(rolled, lut, step_bits)
    overlap = int(first[len(first) // 2] >> step_bits)
    states = viterbi_bitshift(z, lut, step_bits, overlap=overlap)
    f = decode_states(states, lut)
    fnorm = float(np.linalg.norm(f.astype(np.float64)))
    alpha = norm / fnorm if fnorm > 0 else 0.0
    return states, f, alpha


def _write_bits_msb(out: np.ndarray, bitpos: int, value: int, nbits: int) -> int:
    for bit in range(nbits - 1, -1, -1):
        if bitpos >= len(out) * 8:
            return bitpos
        if (value >> bit) & 1:
            out[bitpos // 8] |= 1 << (7 - (bitpos % 8))
        bitpos += 1
    return bitpos


def pack_states(states: np.ndarray, step_bits: int, L: int = CP_L) -> np.ndarray:
    states = np.asarray(states, dtype=np.uint16)
    steps = len(states)
    total_bits = steps * step_bits
    out = np.zeros((total_bits + 7) // 8, dtype=np.uint8)
    bitpos = 0
    bitpos = _write_bits_msb(out, bitpos, int(states[0]), L)
    for i in range(1, steps):
        bitpos = _write_bits_msb(out, bitpos, int(states[i]) & ((1 << step_bits) - 1), step_bits)
    if bitpos < total_bits:
        raise AssertionError("packed bitstream underfilled")
    return out


def unpack_states(payload: np.ndarray, steps: int, step_bits: int, L: int = CP_L) -> np.ndarray:
    payload = np.asarray(payload, dtype=np.uint8).reshape(-1)
    total_bits = steps * step_bits
    bits = np.unpackbits(payload, count=total_bits, bitorder="big").astype(np.uint8)
    bits = np.concatenate([bits, bits[:L - step_bits]])
    states = np.zeros(steps, dtype=np.uint16)
    value = 0
    for x in bits[:L]:
        value = (value << 1) | int(x)
    states[0] = value
    mask = (1 << L) - 1
    pos = L
    for i in range(1, steps):
        trans = 0
        for x in bits[pos:pos + step_bits]:
            trans = (trans << 1) | int(x)
        states[i] = ((int(states[i - 1]) << step_bits) & mask) + trans
        pos += step_bits
    return states


def pack_scale_bf16(alpha: float) -> np.ndarray:
    return bf16_bits(np.asarray([alpha], dtype=np.float32)).astype("<u2").view(np.uint8)


def unpack_scale_bf16(raw: np.ndarray) -> float:
    bits = np.asarray(raw, dtype=np.uint8).copy().view(np.uint16)[0]
    return float(bf16_from_bits(np.asarray([bits], dtype=np.uint16))[0])


def pack_scale_log8(alpha: float) -> np.ndarray:
    if alpha <= 0 or not np.isfinite(alpha):
        q = 0
    else:
        q = int(round(math.log2(alpha) * 16.0)) + 64
        q = max(1, min(255, q))
    return np.array([q], dtype=np.uint8)


def unpack_scale_log8(raw: np.ndarray) -> float:
    q = int(np.asarray(raw, dtype=np.uint8)[0])
    if q == 0:
        return 0.0
    return float(2.0 ** ((q - 64) / 16.0))


def pack_scale(alpha: float, scale_format: str) -> np.ndarray:
    if scale_format == "bf16":
        return pack_scale_bf16(alpha)
    if scale_format == "log8":
        return pack_scale_log8(alpha)
    raise ValueError(scale_format)


def unpack_scale(raw: np.ndarray, scale_format: str) -> float:
    if scale_format == "bf16":
        return unpack_scale_bf16(raw)
    if scale_format == "log8":
        return unpack_scale_log8(raw)
    raise ValueError(scale_format)


def scale_bytes(scale_format: str) -> int:
    return {"bf16": 2, "log8": 1}[scale_format]


def decode_cp_payload(payload: np.ndarray, lut: np.ndarray, bits_per_value: float, scale_format: str) -> np.ndarray:
    payload = np.asarray(payload, dtype=np.uint8)
    step_bits = step_bits_for_bpp(bits_per_value)
    code_len = cp_code_bytes(bits_per_value)
    sb = scale_bytes(scale_format)
    if payload.ndim == 1:
        payload = payload[None, :]
    out = np.zeros((len(payload), WIDTH), dtype=np.float32)
    for i, row in enumerate(payload):
        states = unpack_states(row[:code_len], WIDTH // CP_V, step_bits)
        f = decode_states(states, lut)
        alpha = unpack_scale(row[code_len:code_len + sb], scale_format)
        out[i] = f * alpha
    return out


def encode_cp_rows_python(rows: np.ndarray, lut: np.ndarray, bits_per_value: float, scale_format: str) -> np.ndarray:
    step_bits = step_bits_for_bpp(bits_per_value)
    sb = scale_bytes(scale_format)
    code_len = cp_code_bytes(bits_per_value)
    out = np.zeros((len(rows), code_len + sb), dtype=np.uint8)
    for i, row in enumerate(rows):
        states, _f, alpha = encode_states_python(row, lut, step_bits)
        out[i, :code_len] = pack_states(states, step_bits)
        out[i, code_len:] = pack_scale(alpha, scale_format)
    return out


def compile_native_encoder(root: Path) -> Path:
    src = Path(__file__).with_name("cp_trellis_native.cpp")
    exe = OUT / "cp_trellis_native"
    if exe.exists() and exe.stat().st_mtime >= src.stat().st_mtime:
        return exe
    OUT.mkdir(parents=True, exist_ok=True)
    cmd = ["g++", "-O3", "-fopenmp", "-march=native", "-std=c++17", str(src), "-o", str(exe)]
    subprocess.run(cmd, check=True)
    return exe


def encode_cp_rows_native(rows: np.ndarray, lut: np.ndarray, bits_per_value: float, scale_format: str, root: Path, threads: int = 0) -> tuple[np.ndarray, float]:
    """Encode through the optimized C++ binary using temporary raw float32 files."""
    exe = compile_native_encoder(root)
    rows32 = np.ascontiguousarray(rows, dtype=np.float32)
    lut32 = np.ascontiguousarray(lut, dtype=np.float32)
    with tempfile.TemporaryDirectory(dir=OUT) as td:
        td = Path(td)
        rows_path = td / "rows.f32"
        lut_path = td / "lut.f32"
        out_path = td / "payload.bin"
        rows_path.write_bytes(rows32.tobytes())
        lut_path.write_bytes(lut32.tobytes())
        step_bits = step_bits_for_bpp(bits_per_value)
        cmd = [str(exe), "encode", str(lut_path), str(rows_path), str(out_path), str(len(rows32)), str(step_bits), scale_format, str(threads)]
        t0 = time.perf_counter()
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        elapsed = time.perf_counter() - t0
        payload = np.frombuffer(out_path.read_bytes(), dtype=np.uint8).copy()
    row_bytes = cp_code_bytes(bits_per_value) + scale_bytes(scale_format)
    return payload.reshape(len(rows32), row_bytes), elapsed


def decode_cp_rows_native(payload: np.ndarray, lut: np.ndarray, bits_per_value: float, scale_format: str, root: Path) -> np.ndarray:
    """Decode packed rows through the optimized C++ random-access reference decoder."""
    exe = compile_native_encoder(root)
    payload = np.ascontiguousarray(payload, dtype=np.uint8)
    lut32 = np.ascontiguousarray(lut, dtype=np.float32)
    row_bytes = cp_code_bytes(bits_per_value) + scale_bytes(scale_format)
    rows = payload.reshape(payload.size // row_bytes, row_bytes)
    with tempfile.TemporaryDirectory(dir=OUT) as td:
        td = Path(td)
        lut_path = td / "lut.f32"
        payload_path = td / "payload.bin"
        out_path = td / "rows.f32"
        lut_path.write_bytes(lut32.tobytes())
        payload_path.write_bytes(rows.tobytes())
        step_bits = step_bits_for_bpp(bits_per_value)
        cmd = [str(exe), "decode", str(lut_path), str(payload_path), str(out_path), str(len(rows)), str(step_bits), scale_format]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return np.frombuffer(out_path.read_bytes(), dtype=np.float32).reshape(len(rows), WIDTH).copy()


def decode_cp_rows_mlp_native(payload: np.ndarray, lut: np.ndarray, bits_per_value: float, scale_format: str, root: Path, weights_path: Path, heads: np.ndarray) -> np.ndarray:
    """Decode rows through the native CP decoder plus raw CPMLP13 denoiser."""
    exe = compile_native_encoder(root)
    payload = np.ascontiguousarray(payload, dtype=np.uint8)
    row_bytes = cp_payload_bytes(bits_per_value, scale_bytes(scale_format))
    if payload.ndim != 2 or payload.shape[1] != row_bytes:
        raise ValueError("unexpected payload shape")
    heads = np.ascontiguousarray(heads, dtype=np.uint8)
    if len(heads) != len(payload) or np.any(heads >= 16):
        raise ValueError("invalid heads array")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        lp = td / "lut.f32"
        pp = td / "payload.bin"
        hp = td / "heads.u8"
        op = td / "out.f32"
        lp.write_bytes(np.ascontiguousarray(lut, dtype=np.float32).tobytes())
        pp.write_bytes(payload.tobytes())
        hp.write_bytes(heads.tobytes())
        cmd = [str(exe), "decodemlp", str(lp), str(pp), str(op), str(len(payload)), str(step_bits_for_bpp(bits_per_value)), scale_format, str(weights_path), str(hp)]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return np.frombuffer(op.read_bytes(), dtype=np.float32).reshape(len(payload), WIDTH).copy()


def convert_bf16_cp_payload_to_log8(payload_bf16: np.ndarray, bits_per_value: float) -> np.ndarray:
    """Reuse identical trellis codes and requantize the decoded bf16 scale as log8.

    This avoids a duplicate Viterbi pass. The input alpha differs from the exact
    unquantized alpha by at most normal bf16 rounding; the log8 quantization bin is
    much coarser, but the conversion is documented as bf16-alpha-derived.
    """
    code_len = cp_code_bytes(bits_per_value)
    payload_bf16 = np.asarray(payload_bf16, dtype=np.uint8)
    out = np.zeros((len(payload_bf16), code_len + 1), dtype=np.uint8)
    out[:, :code_len] = payload_bf16[:, :code_len]
    for i, row in enumerate(payload_bf16):
        alpha = unpack_scale_bf16(row[code_len:code_len + 2])
        out[i, code_len] = pack_scale_log8(alpha)[0]
    return out


def unpack_states_batch(payload: np.ndarray, bits_per_value: float) -> np.ndarray:
    """Vectorized extraction of uint16 trellis states [rows,64] from packed codes."""
    step_bits = step_bits_for_bpp(bits_per_value)
    code_len = cp_code_bytes(bits_per_value)
    payload = np.asarray(payload, dtype=np.uint8)
    if payload.ndim == 1:
        payload = payload[None, :]
    codes = payload[:, :code_len]
    bits = np.unpackbits(codes, axis=1, bitorder="big")[:, :(WIDTH // CP_V) * step_bits]
    bits = np.concatenate([bits, bits[:, :CP_L]], axis=1)
    states = np.zeros((len(payload), WIDTH // CP_V), dtype=np.uint16)
    powers16 = (1 << np.arange(CP_L - 1, -1, -1, dtype=np.uint16))
    states[:, 0] = bits[:, :CP_L].astype(np.uint16) @ powers16
    mask = (1 << CP_L) - 1
    pos = CP_L
    for t in range(1, WIDTH // CP_V):
        powers = (1 << np.arange(step_bits - 1, -1, -1, dtype=np.uint16))
        trans = bits[:, pos:pos + step_bits].astype(np.uint16) @ powers
        states[:, t] = ((states[:, t - 1].astype(np.uint32) << step_bits) & mask).astype(np.uint16) + trans.astype(np.uint16)
        pos += step_bits
    return states


def unpack_scales_batch(payload: np.ndarray, bits_per_value: float, scale_format: str) -> np.ndarray:
    code_len = cp_code_bytes(bits_per_value)
    payload = np.asarray(payload, dtype=np.uint8)
    if scale_format == "bf16":
        return np.array([unpack_scale_bf16(row[code_len:code_len + 2]) for row in payload], dtype=np.float32)
    if scale_format == "log8":
        return np.array([unpack_scale_log8(row[code_len:code_len + 1]) for row in payload], dtype=np.float32)
    raise ValueError(scale_format)
