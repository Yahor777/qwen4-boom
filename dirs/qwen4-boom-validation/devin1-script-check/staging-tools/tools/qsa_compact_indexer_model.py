#!/usr/bin/env python3
"""Exact layout model for the compact QSA indexer hypothesis.

This is not a runtime integration. It proves byte accounting and exact index/data
mapping for a layout that stores one raw indexer key per token plus one pooled key
per complete kpool block, instead of reserving raw+pooled width for every token.
"""
from __future__ import annotations

import numpy as np

QSA_ATTENTION_LAYERS = 10
INDEXER_HEAD_DIM = 128
INDEXER_BYTES_PER_ELEMENT = 2
INDEXER_ROW_BYTES = INDEXER_HEAD_DIM * INDEXER_BYTES_PER_ELEMENT


def legacy_indexer_bytes(tokens: int, *, layers: int = QSA_ATTENTION_LAYERS) -> int:
    """Mission-hypothesis legacy allocation: key|pooled, 2 rows of 128 f16 per token per layer."""
    return 2 * INDEXER_ROW_BYTES * tokens * layers


def compact_indexer_bytes(tokens: int, *, kpool: int = 4, layers: int = QSA_ATTENTION_LAYERS) -> int:
    """Compact allocation: T raw rows plus ceil(T/kpool) pooled rows per layer."""
    return INDEXER_ROW_BYTES * (tokens + (tokens + kpool - 1) // kpool) * layers


def pooled_count(tokens: int, kpool: int = 4) -> int:
    return (tokens + kpool - 1) // kpool


def compact_offsets(tokens: int, kpool: int = 4) -> dict:
    """Element/row mapping for a compact per-layer layout.

    raw rows occupy [0,T). pooled row p occupies ceil(T/kpool) row p in the second
    region. The incomplete tail has no pooled row until the block is complete in
    the runtime ordering model; allocation nevertheless reserves ceil(T/kpool)
    rows so later appends do not move storage.
    """
    pools = pooled_count(tokens, kpool)
    return {
        "raw_row_bytes": INDEXER_ROW_BYTES,
        "raw_rows": tokens,
        "pooled_rows": pools,
        "raw_offset_bytes": 0,
        "pooled_offset_bytes": tokens * INDEXER_ROW_BYTES,
        "total_bytes_per_layer": (tokens + pools) * INDEXER_ROW_BYTES,
    }


def reference_pools(raw_keys: np.ndarray, kpool: int = 4) -> np.ndarray:
    """Mean-pool complete blocks exactly in float32, matching the control model."""
    if raw_keys.ndim != 2:
        raise ValueError("raw_keys must be [tokens, dim]")
    complete = raw_keys.shape[0] // kpool
    if complete == 0:
        return np.empty((0, raw_keys.shape[1]), dtype=np.float32)
    blocks = raw_keys[:complete * kpool].reshape(complete, kpool, raw_keys.shape[1])
    return blocks.mean(axis=1, dtype=np.float32)


def build_compact_reference(raw_keys: np.ndarray, kpool: int = 4) -> tuple[np.ndarray, np.ndarray]:
    return raw_keys.copy(), reference_pools(raw_keys, kpool)


def rollback_tokens(raw_keys: np.ndarray, pooled: np.ndarray, new_tokens: int, kpool: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Rollback/truncate a sequence and recompute the pooled suffix exactly."""
    if new_tokens < 0 or new_tokens > len(raw_keys):
        raise ValueError("invalid rollback length")
    raw_new = raw_keys[:new_tokens].copy()
    pooled_new = reference_pools(raw_new, kpool)
    # Control invariant: valid complete-prefix pooled rows must be bit-identical.
    prefix = min(pooled.shape[0], pooled_new.shape[0])
    if prefix and not np.array_equal(pooled[:prefix], pooled_new[:prefix]):
        raise AssertionError("rollback changed a complete-prefix pooled row")
    return raw_new, pooled_new


def shift_positions(raw_keys: np.ndarray, positions: np.ndarray, shift: int, kpool: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Position shifts do not change order-mode pool membership or pooled values."""
    if len(positions) != len(raw_keys):
        raise ValueError("positions length mismatch")
    _ = positions + shift
    return raw_keys.copy(), reference_pools(raw_keys, kpool)
