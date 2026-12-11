#!/usr/bin/env python3
"""Batched PyTorch CP trellis encoder for optional GPU preparation jobs.

The Viterbi recurrence is exact constrained dynamic programming, not a beam or
neural approximation. CPU execution is mainly a correctness reference; CUDA is
intended for Agent4-controlled preparation because rows are independent and the
state recurrence is densely parallel across a batch.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from cp_trellis import pack_scale, pack_states, normalized_rows
from phase13_common import CP_L, CP_V, WIDTH, bf16_bits, cp_code_bytes, step_bits_for_bpp


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch backend requested but torch is not installed") from exc
    return torch


def viterbi_bitshift_batched(seqs: np.ndarray, lut: np.ndarray, step_bits: int, overlap: np.ndarray | None = None, device: str = "cpu", L: int = CP_L, V: int = CP_V) -> np.ndarray:
    """Exact bitshift-trellis Viterbi for a batch of equal-length sequences.

    `overlap` is per-row and constrains both the initial high state bits and the
    final low state bits in the second tail-biting pass, matching the scalar
    reference implementation.
    """
    torch = _torch()
    seqs = np.asarray(seqs, dtype=np.float32)
    if seqs.ndim != 2 or seqs.shape[1] % V:
        raise ValueError("seqs must have shape [batch, steps*V]")
    dev = torch.device(device)
    lut_t = torch.as_tensor(np.asarray(lut, dtype=np.float32), device=dev)
    seq_t = torch.as_tensor(seqs, device=dev)
    batch = seq_t.shape[0]
    nstates = 1 << L
    outdegree = 1 << step_bits
    basecount = 1 << (L - step_bits)
    steps = seq_t.shape[1] // V
    state_idx = torch.arange(nstates, device=dev, dtype=torch.int64)
    bases = state_idx >> step_bits
    parent = torch.empty((steps, batch, basecount), device=dev, dtype=torch.uint8)
    lut0 = lut_t[:, 0].unsqueeze(0)
    lut1 = lut_t[:, 1].unsqueeze(0)

    def err_at(t: int):
        x0 = seq_t[:, 2 * t].unsqueeze(1)
        x1 = seq_t[:, 2 * t + 1].unsqueeze(1)
        a = lut0 - x0
        b = lut1 - x1
        return a * a + b * b

    err = err_at(0)
    if overlap is None:
        cost = err.clone()
    else:
        overlap_t = torch.as_tensor(np.asarray(overlap, dtype=np.int64), device=dev).reshape(-1)
        if overlap_t.numel() != batch:
            raise ValueError("overlap must contain one value per row")
        mask = ((state_idx.unsqueeze(0) >> step_bits) == overlap_t.unsqueeze(1))
        cost = torch.where(mask, err, torch.full_like(err, float("inf")))

    for t in range(1, steps):
        grouped = cost.view(batch, outdegree, basecount)
        bestcost, besth = torch.min(grouped, dim=1)
        parent[t] = besth.to(torch.uint8)
        cost = err_at(t) + bestcost[:, bases]

    if overlap is None:
        final = torch.argmin(cost, dim=1)
    else:
        highs = (torch.arange(outdegree, device=dev, dtype=torch.int64) << (L - step_bits)).unsqueeze(0)
        allowed = highs + overlap_t.unsqueeze(1)
        sel = torch.argmin(cost.gather(1, allowed), dim=1, keepdim=True)
        final = allowed.gather(1, sel).squeeze(1)

    path = torch.empty((batch, steps), device=dev, dtype=torch.int64)
    path[:, -1] = final
    rows = torch.arange(batch, device=dev)
    for t in range(steps - 1, 0, -1):
        base = path[:, t] >> step_bits
        h = parent[t, rows, base].to(torch.int64)
        path[:, t - 1] = base + h * basecount
    return path.cpu().numpy().astype(np.uint16)


def encode_states_batched(rows: np.ndarray, lut: np.ndarray, step_bits: int, device: str = "cpu") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode rows and return states plus the normalized rows/norms used."""
    z, norms = normalized_rows(rows)
    pairs = z.reshape(len(z), -1, CP_V)
    rolled = np.roll(pairs, pairs.shape[1] // 2, axis=1).reshape(len(z), -1)
    first = viterbi_bitshift_batched(rolled, lut, step_bits, device=device)
    overlap = (first[:, first.shape[1] // 2] >> step_bits).astype(np.int64)
    states = viterbi_bitshift_batched(z.reshape(len(z), -1), lut, step_bits, overlap=overlap, device=device)
    return states, z, norms


def pack_states_batched(states: np.ndarray, step_bits: int, L: int = CP_L) -> np.ndarray:
    states = np.asarray(states, dtype=np.uint16)
    if states.ndim != 2:
        raise ValueError("states must have shape [rows,steps]")
    steps = states.shape[1]
    total_bits = steps * step_bits
    bits = np.zeros((len(states), total_bits), dtype=np.uint8)
    first = states[:, 0].astype(np.uint32)
    for j in range(L):
        if j < total_bits:
            bits[:, j] = ((first >> (L - 1 - j)) & 1).astype(np.uint8)
    pos = L
    mask = (1 << step_bits) - 1
    for i in range(1, steps):
        trans = states[:, i].astype(np.uint32) & mask
        for j in range(step_bits - 1, -1, -1):
            if pos < total_bits:
                bits[:, pos] = ((trans >> j) & 1).astype(np.uint8)
            pos += 1
    return np.packbits(bits, axis=1)


def pack_scale_batched(alpha: np.ndarray, scale_format: str) -> np.ndarray:
    alpha = np.asarray(alpha, dtype=np.float32).reshape(-1)
    if scale_format == "bf16":
        return bf16_bits(alpha).astype("<u2").view(np.uint8).reshape(len(alpha), 2)
    if scale_format == "log8":
        q = np.rint(np.log2(alpha) * 16.0).astype(np.int64) + 64
        q = np.where((alpha <= 0) | ~np.isfinite(alpha), 0, np.clip(q, 1, 255))
        return q.astype(np.uint8)[:, None]
    raise ValueError(scale_format)


def encode_cp_rows_torch(rows: np.ndarray, lut: np.ndarray, bits_per_value: float, scale_format: str, device: str = "cuda", batch_rows: int = 32) -> tuple[np.ndarray, float]:
    """Encode rows in CUDA-sized batches and return the same payload layout as the native encoder."""
    rows = np.asarray(rows, dtype=np.float32)
    if batch_rows <= 0:
        raise ValueError("batch_rows must be positive")
    step_bits = step_bits_for_bpp(bits_per_value)
    code_len = cp_code_bytes(bits_per_value)
    scale_len = 1 if scale_format == "log8" else 2
    out = np.zeros((len(rows), code_len + scale_len), dtype=np.uint8)
    t0 = time.perf_counter()
    for start in range(0, len(rows), batch_rows):
        end = min(len(rows), start + batch_rows)
        states, _z, norms = encode_states_batched(rows[start:end], lut, step_bits, device=device)
        out[start:end, :code_len] = pack_states_batched(states, step_bits)
        f = np.asarray(lut, dtype=np.float32)[states.astype(np.int64)].reshape(end - start, WIDTH)
        fss = np.sum(f.astype(np.float64) * f.astype(np.float64), axis=1)
        fnorm = np.sqrt(fss).astype(np.float32)
        alpha = np.where(fnorm > 0, norms.astype(np.float32) / fnorm, 0.0).astype(np.float32)
        out[start:end, code_len:] = pack_scale_batched(alpha, scale_format)
    return out, time.perf_counter() - t0
