#!/usr/bin/env python3
"""Executable compact-QSA raw+pooled slot layout prototype.

Unlike qsa_compact_indexer_model.py (an analytical/control model), this module owns
fixed raw and pooled byte arenas with distinct slot addressing. It is still a
Python prototype, not a llama.cpp CUDA/Vulkan cache integration.
"""
from __future__ import annotations

import numpy as np

try:
    from .qsa_compact_indexer_model import INDEXER_ROW_BYTES, compact_indexer_bytes, legacy_indexer_bytes, pooled_count
except ImportError:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from qsa_compact_indexer_model import INDEXER_ROW_BYTES, compact_indexer_bytes, legacy_indexer_bytes, pooled_count


class QSACompactError(RuntimeError):
    pass


class CompactQSAIndexSlots:
    """Per-layer compact indexer storage: T raw slots + ceil(T/kpool) pooled slots."""

    def __init__(self, *, tokens: int, layers: int = 10, kpool: int = 4):
        if tokens < 0 or layers <= 0 or kpool <= 0:
            raise QSACompactError("invalid tokens/layers/kpool")
        self.tokens = tokens
        self.layers = layers
        self.kpool = kpool
        self.raw = [bytearray(tokens * INDEXER_ROW_BYTES) for _ in range(layers)]
        self.pooled = [bytearray(pooled_count(tokens, kpool) * INDEXER_ROW_BYTES) for _ in range(layers)]
        self.appended = [0] * layers
        self.complete_pools = [0] * layers
        self.write_count = 0

    @property
    def allocated_bytes(self) -> int:
        return sum(len(x) for x in self.raw) + sum(len(x) for x in self.pooled)

    def expected_bytes(self) -> int:
        return compact_indexer_bytes(self.tokens, kpool=self.kpool, layers=self.layers)

    def legacy_bytes(self) -> int:
        return legacy_indexer_bytes(self.tokens, layers=self.layers)

    def raw_offset(self, layer: int, token: int) -> int:
        self._check_layer_token(layer, token)
        return token * INDEXER_ROW_BYTES

    def pooled_offset(self, layer: int, pool: int) -> int:
        self._check_layer(layer)
        if pool < 0 or pool >= pooled_count(self.tokens, self.kpool):
            raise QSACompactError("pooled slot outside allocation")
        return pool * INDEXER_ROW_BYTES

    def append_key_f16(self, layer: int, key: np.ndarray) -> int:
        """Append one raw f16 key [128]. Returns the token slot index.

        Complete blocks are pooled in float32 and rounded back to float16. The
        incomplete tail has raw slots but no valid pooled row, matching the
        rollback/shift control model.
        """
        self._check_layer(layer)
        token = self.appended[layer]
        if token >= self.tokens:
            raise QSACompactError("raw slot arena exhausted")
        arr = np.asarray(key, dtype=np.float16).reshape(-1)
        if arr.size != 128:
            raise QSACompactError("key width must be 128 f16 elements")
        raw_bytes = arr.astype("<f2").tobytes()
        if len(raw_bytes) != INDEXER_ROW_BYTES:
            raise QSACompactError("raw packed row size mismatch")
        off = self.raw_offset(layer, token)
        self.raw[layer][off:off + INDEXER_ROW_BYTES] = raw_bytes
        self.write_count += 1
        self.appended[layer] += 1
        if self.appended[layer] % self.kpool == 0:
            pool = self.appended[layer] // self.kpool - 1
            start = pool * self.kpool
            block = np.stack([self.read_key_f16(layer, i) for i in range(start, start + self.kpool)])
            pooled = block.astype(np.float32).mean(axis=0, dtype=np.float32).astype(np.float16)
            poff = self.pooled_offset(layer, pool)
            self.pooled[layer][poff:poff + INDEXER_ROW_BYTES] = pooled.astype("<f2").tobytes()
            self.complete_pools[layer] = pool + 1
        return token

    def read_key_f16(self, layer: int, token: int) -> np.ndarray:
        self._check_layer(layer)
        if token >= self.appended[layer]:
            raise QSACompactError("raw token slot is outside the logical cache prefix")
        off = self.raw_offset(layer, token)
        return np.frombuffer(bytes(self.raw[layer][off:off + INDEXER_ROW_BYTES]), dtype="<f2").copy()

    def read_pool_f16(self, layer: int, pool: int) -> np.ndarray:
        if pool >= self.complete_pools[layer]:
            raise QSACompactError("pooled slot is incomplete/invalid")
        off = self.pooled_offset(layer, pool)
        return np.frombuffer(bytes(self.pooled[layer][off:off + INDEXER_ROW_BYTES]), dtype="<f2").copy()

    def rollback(self, layer: int, new_tokens: int) -> None:
        """Rollback layer to a prefix without moving storage or changing earlier bytes."""
        self._check_layer(layer)
        if new_tokens < 0 or new_tokens > self.appended[layer]:
            raise QSACompactError("invalid rollback length")
        old_complete = self.complete_pools[layer]
        prefix_pools = new_tokens // self.kpool
        if prefix_pools < old_complete:
            start = prefix_pools * INDEXER_ROW_BYTES
            end = old_complete * INDEXER_ROW_BYTES
            self.pooled[layer][start:end] = b"\0" * (end - start)
        self.appended[layer] = new_tokens
        self.complete_pools[layer] = prefix_pools

    def shift_positions(self, positions: np.ndarray, shift: int) -> np.ndarray:
        """Position shift changes positions only; slot membership/data are unchanged."""
        return np.asarray(positions) + shift

    def snapshot_bytes(self, layer: int) -> tuple[bytes, bytes]:
        self._check_layer(layer)
        return bytes(self.raw[layer]), bytes(self.pooled[layer])

    def _check_layer(self, layer: int) -> None:
        if layer < 0 or layer >= self.layers:
            raise QSACompactError("layer outside allocation")

    def _check_layer_token(self, layer: int, token: int) -> None:
        self._check_layer(layer)
        if token < 0 or token >= self.tokens:
            raise QSACompactError("raw token slot outside allocation")

    def stats_dict(self) -> dict:
        return {
            "tokens": self.tokens,
            "layers": self.layers,
            "kpool": self.kpool,
            "row_bytes": INDEXER_ROW_BYTES,
            "allocated_bytes": self.allocated_bytes,
            "expected_compact_bytes": self.expected_bytes(),
            "legacy_bytes": self.legacy_bytes(),
            "write_count": self.write_count,
            "appended": list(self.appended),
            "complete_pools": list(self.complete_pools),
        }
