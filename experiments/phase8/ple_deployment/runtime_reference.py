"""Canonical CPU reference for deployable mixed-rate Scalar1/Scalar2 PLE coding.

This module is intentionally small enough to audit against a runtime hook.  It does
not fetch or materialize the full PLE table: callers supply rows encountered by the
runtime plus row ids.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "experiments" / "phase6" / "ple_sensitive_coding"))

from ngram_trace_analysis import PLE_HEAD_OFFSETS, PLE_HEAD_VOCAB_SIZES  # noqa: E402
from phase6_common import bf16_round_np, float_to_bf16_bits  # noqa: E402

WIDTH = 128
HEADS = 16
TOTAL_ROWS = 160_003_584
VALID_ROW_END = PLE_HEAD_OFFSETS[-1] + PLE_HEAD_VOCAB_SIZES[-1]
SCALAR_CENTERS = {
    1: np.array([-0.8020263314247131, 0.7969827055931091], dtype=np.float32),
    2: np.array([-1.5098345279693604, -0.4535883367061615, 0.4509848952293396, 1.4992868900299072], dtype=np.float32),
}

FREQUENCY_WEIGHTS = np.array([
    1.0,
    1.6931471805599454,
    2.0986122886681096,
    2.3862943611198908,
    2.6094379124341005,
    2.791759469228055,
    2.9459101490553135,
    3.0794415416798357,
    3.1972245773362196,
    3.3025850929940459,
    3.3978952727983707,
    3.4849066497880004,
    3.5649493574615367,
], dtype=np.float64)


def splitmix64_raw(x: np.ndarray) -> np.ndarray:
    z = x.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def splitmix64_uniform(x: np.ndarray) -> np.ndarray:
    return splitmix64_raw(x).astype(np.float64) / float(1 << 64)


def head_for_rows(row_ids: np.ndarray) -> np.ndarray:
    offsets = np.array(PLE_HEAD_OFFSETS, dtype=np.int64)
    heads = np.searchsorted(offsets, row_ids, side="right") - 1
    valid = (row_ids >= 0) & (row_ids < VALID_ROW_END)
    starts = offsets[np.clip(heads, 0, HEADS - 1)]
    sizes = np.array(PLE_HEAD_VOCAB_SIZES, dtype=np.int64)[np.clip(heads, 0, HEADS - 1)]
    valid &= (row_ids >= starts) & (row_ids < starts + sizes)
    if not np.all(valid):
        raise ValueError("row id outside addressed PLE head ranges")
    return heads.astype(np.int8)


def pairwise_sum_lastdim(values: np.ndarray) -> np.ndarray:
    """Deterministic adjacent-pair binary-tree sum along the last dimension.

    Widths used here are powers of two.  Every level performs independent
    float64 additions of adjacent pairs, so compliant C++ can reproduce the
    result exactly when floating-point contraction/reassociation is disabled.
    """
    a = values.astype(np.float64, copy=False)
    while a.shape[-1] > 1:
        n = a.shape[-1]
        if n % 2:
            raise ValueError("pairwise_sum_lastdim requires power-of-two width")
        a = a.reshape(*a.shape[:-1], n // 2, 2).sum(axis=-1)
    return a.reshape(*a.shape[:-1])


def scalar_scale(rows: np.ndarray) -> np.ndarray:
    """Canonical BF16-rounded RMS scale.

    Sum-of-squares is accumulated in float64, matching the PR27 C++ hook.  On the
    16,384-row stratified sample this produces bit-identical BF16 scales to the
    older NumPy float32-mean CPU screen.
    """
    x = rows.astype(np.float64)
    # Match the PR27 C++ loop exactly: each product is rounded to float64,
    # then accumulated left-to-right in row order before division by 128.
    ss = np.zeros(len(x), dtype=np.float64)
    for j in range(WIDTH):
        ss += x[:, j] * x[:, j]
    scale = np.sqrt(ss / np.float64(WIDTH)).reshape(-1, 1).astype(np.float32) + np.float32(1e-20)
    return bf16_round_np(scale)


def scalar_quantize_rows(rows: np.ndarray, bits: int) -> np.ndarray:
    x = rows.astype(np.float32)
    scale = scalar_scale(x)
    centers = SCALAR_CENTERS[bits]
    boundaries = (centers[:-1] + centers[1:]) / 2
    idx = np.searchsorted(boundaries, x / scale, side="right")
    return bf16_round_np(centers[idx].astype(np.float32) * scale)


def sensitivity_proxy_rows(rows: np.ndarray, heads: np.ndarray, gram_blocks: np.ndarray) -> np.ndarray:
    """Canonical Gram-weighted Scalar1 sensitivity proxy, returned as float32."""
    x = rows.astype(np.float32)
    q1 = scalar_quantize_rows(x, 1)
    e = (q1 - x).astype(np.float32).astype(np.float64)
    norm2 = pairwise_sum_lastdim(x.astype(np.float64) ** 2) + 1e-30
    out = np.zeros(len(x), dtype=np.float64)
    for h in range(HEADS):
        mask = heads == h
        if np.any(mask):
            gh = gram_blocks[h].astype(np.float64)
            ee = e[mask]
            gram_times_e = np.empty_like(ee)
            for i in range(WIDTH):
                # a_i = sum_j e_j G[j,i], with a fixed adjacent-pair binary tree.
                gram_times_e[:, i] = pairwise_sum_lastdim(ee * gh[:, i][None, :])
            out[mask] = pairwise_sum_lastdim(gram_times_e * ee) / norm2[mask]
    return out.astype(np.float32)


def counts_for_rows(row_ids: np.ndarray, count_ids: np.ndarray, counts: np.ndarray) -> np.ndarray:
    pos = np.searchsorted(count_ids, row_ids)
    pos_clip = np.clip(pos, 0, len(count_ids) - 1)
    found = (pos < len(count_ids)) & (count_ids[pos_clip] == row_ids)
    out = np.zeros(len(row_ids), dtype=np.uint32)
    out[found] = counts[pos_clip[found]].astype(np.uint32)
    return out


def combined_score(rows: np.ndarray, row_ids: np.ndarray, count_ids: np.ndarray, counts: np.ndarray, gram_blocks: np.ndarray) -> np.ndarray:
    heads = head_for_rows(row_ids)
    sens = sensitivity_proxy_rows(rows, heads, gram_blocks)
    c = counts_for_rows(row_ids, count_ids, counts)
    if len(c) and int(c.max()) >= len(FREQUENCY_WEIGHTS):
        raise ValueError("calibration count outside frozen weight table")
    return FREQUENCY_WEIGHTS[c.astype(np.int64)] * sens.astype(np.float64)


def assign_mixed_bits(
    rows: np.ndarray,
    row_ids: np.ndarray,
    selector: str,
    fraction: float,
    threshold: float,
    count_ids: np.ndarray,
    counts: np.ndarray,
    gram_blocks: np.ndarray,
) -> np.ndarray:
    if selector == "random":
        return (splitmix64_uniform(row_ids) < fraction).astype(np.uint8) + 1
    if selector == "combined_frequency_sensitivity":
        score = combined_score(rows, row_ids, count_ids, counts, gram_blocks)
        return (score >= float(threshold)).astype(np.uint8) + 1
    raise ValueError(selector)


def quantize_mixed_rows(rows: np.ndarray, bits: np.ndarray) -> np.ndarray:
    out = np.empty_like(rows, dtype=np.float32)
    for bits_value in (1, 2):
        mask = bits == bits_value
        if np.any(mask):
            out[mask] = scalar_quantize_rows(rows[mask], bits_value)
    return out


def bf16_u16(rows: np.ndarray) -> np.ndarray:
    return float_to_bf16_bits(rows.astype(np.float32))


def bf16_from_u16(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32).copy()
