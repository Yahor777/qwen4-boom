"""Shared helpers for Phase 6 projection-sensitive PLE transform coding."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
PHASE5 = ROOT / "experiments" / "phase5" / "ple_compensation"
sys.path.insert(0, str(PHASE5))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))

from ngram_trace_analysis import PLE_HEAD_OFFSETS, PLE_HEAD_VOCAB_SIZES  # noqa: E402

WIDTH = 128
HEADS = 16
EMBED = 2048
HIDDEN = 2048
TOTAL_ROWS = 160_003_584
BUDGET_BYTES = 2_900_000_000
BASE_HEADER_BYTES = 64
RANDOM_ROWS_PER_HEAD = 1024
RANDOM_ROWS = HEADS * RANDOM_ROWS_PER_HEAD
RESULTS = ROOT / "results" / "phase6" / "ple_sensitive_coding"
RESEARCH = ROOT / "research" / "phase6" / "ple_sensitive_coding"
RANDOM_PATH = ROOT / "data" / "phase6_random_rows.npz"


def bf16_bits_to_float(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32).copy()


def float_to_bf16_bits(x: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(x, dtype=np.float32)
    bits = arr.view(np.uint32)
    rounding_bias = ((bits >> 16) & 1) + 0x7FFF
    return ((bits + rounding_bias) >> 16).astype(np.uint16)


def bf16_round_np(x: np.ndarray) -> np.ndarray:
    return bf16_bits_to_float(float_to_bf16_bits(x))


def load_random_rows() -> tuple[np.ndarray, np.ndarray]:
    z = np.load(RANDOM_PATH)
    return z["ids"].astype(np.int64), bf16_bits_to_float(z["u16"])


def head_rows(rows: np.ndarray) -> list[np.ndarray]:
    # Deterministic construction in the fetch script is contiguous: rows_per_head for each head.
    assert len(rows) == RANDOM_ROWS
    return [rows[h * RANDOM_ROWS_PER_HEAD:(h + 1) * RANDOM_ROWS_PER_HEAD] for h in range(HEADS)]


def head_of_rows(ids: np.ndarray) -> np.ndarray:
    offsets = np.array(PLE_HEAD_OFFSETS, dtype=np.int64)
    return np.searchsorted(offsets, ids, side="right") - 1


def orthonormal_qr(mat: np.ndarray) -> np.ndarray:
    q, r = np.linalg.qr(mat)
    # deterministic sign convention
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1
    return q * signs[None, :]


def torch_bf16(x: torch.Tensor) -> torch.Tensor:
    return x.detach().to(torch.bfloat16).float()
