#!/usr/bin/env python3
"""Memory-object prototype for compact QSA pooled-row placement.

Unlike qsa_compact_slots.py, which models one contiguous sequence per layer, this
models the llama.cpp integration problem: raw rows stay indexed by cache cell,
while pooled rows live in a separate compact arena indexed by a stable pool id.
It is a CPU layout control, not a ggml/kernel implementation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import zlib

import numpy as np

try:
    from .qsa_compact_indexer_model import INDEXER_ROW_BYTES
except ImportError:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from qsa_compact_indexer_model import INDEXER_ROW_BYTES


class QSAMemoryObjectError(RuntimeError):
    pass


class QSAMemoryCorruptionError(QSAMemoryObjectError):
    pass


@dataclass
class PoolSlot:
    row: int
    first_rank: int
    member_cells: tuple[int, ...]
    crc: list[int] = field(default_factory=list)


@dataclass
class SequenceState:
    cells: list[tuple[int, int]] = field(default_factory=list)  # (position, cell), sorted
    pools: dict[int, PoolSlot] = field(default_factory=dict)    # first rank -> slot


class CompactQSAMemoryObject:
    """Unified-cache compact QSA memory object.

    raw[cell] is one 256-byte f16 indexer row for every cache cell. pooled[row]
    is a compact arena with capacity cells//kpool+n_seq_max rows. The extra
    n_seq_max rows bound incomplete-block fragmentation across independent sequences
    in a shared unified cell cache; non-unified caches have an exact raw/4 bound.
    """

    def __init__(self, *, capacity_cells: int, n_seq_max: int, layers: int = 10, kpool: int = 4, integrity: bool = True):
        if capacity_cells <= 0 or n_seq_max <= 0 or layers <= 0 or kpool <= 0:
            raise QSAMemoryObjectError("invalid memory-object dimensions")
        self.capacity_cells = capacity_cells
        self.n_seq_max = n_seq_max
        self.layers = layers
        self.kpool = kpool
        self.integrity = integrity
        self.pool_capacity = capacity_cells // kpool + n_seq_max
        self.raw = [bytearray(capacity_cells * INDEXER_ROW_BYTES) for _ in range(layers)]
        self.pooled = [bytearray(self.pool_capacity * INDEXER_ROW_BYTES) for _ in range(layers)]
        self.raw_crc = [[0] * capacity_cells for _ in range(layers)] if integrity else []
        self.free_rows = list(range(self.pool_capacity))
        self.seqs = [SequenceState() for _ in range(n_seq_max)]
        self.used_cells = set()

    @property
    def raw_bytes(self) -> int:
        return sum(len(x) for x in self.raw)

    @property
    def pooled_bytes(self) -> int:
        return sum(len(x) for x in self.pooled)

    @property
    def allocated_data_bytes(self) -> int:
        return self.raw_bytes + self.pooled_bytes

    @property
    def legacy_indexer_bytes(self) -> int:
        return 2 * self.capacity_cells * INDEXER_ROW_BYTES * self.layers

    def append(self, seq: int, pos: int, cell: int, keys: np.ndarray) -> None:
        self._check_seq(seq)
        self._check_cell(cell)
        if cell in self.used_cells:
            raise QSAMemoryObjectError("cache cell is already occupied")
        arr = np.asarray(keys, dtype=np.float16)
        if arr.shape != (self.layers, 128):
            raise QSAMemoryObjectError("keys must have shape [layers,128] f16")
        st = self.seqs[seq]
        if any(c == cell or p == pos for p, c in st.cells):
            raise QSAMemoryObjectError("duplicate position or cell in sequence")
        for layer in range(self.layers):
            raw = arr[layer].astype("<f2").tobytes()
            off = cell * INDEXER_ROW_BYTES
            self.raw[layer][off:off + INDEXER_ROW_BYTES] = raw
            if self.integrity:
                self.raw_crc[layer][cell] = zlib.crc32(raw)
        self.used_cells.add(cell)
        st.cells.append((pos, cell))
        st.cells.sort()
        self._rebuild_pools(seq)

    def rollback(self, seq: int, n_tokens: int) -> None:
        self._check_seq(seq)
        st = self.seqs[seq]
        if n_tokens < 0 or n_tokens > len(st.cells):
            raise QSAMemoryObjectError("invalid rollback length")
        removed = st.cells[n_tokens:]
        st.cells = st.cells[:n_tokens]
        for _, cell in removed:
            self.used_cells.remove(cell)
            if self.integrity:
                for layer in range(self.layers):
                    self.raw_crc[layer][cell] = 0
        self._rebuild_pools(seq)

    def shift_positions(self, seq: int, shift: int) -> None:
        self._check_seq(seq)
        before = self.pool_mapping(seq)
        pooled_before = [bytes(x) for x in self.pooled]
        st = self.seqs[seq]
        st.cells = [(p + shift, c) for p, c in st.cells]
        # Order-mode pooling is invariant under a common position shift.
        assert self.pool_mapping(seq) == before
        assert [bytes(x) for x in self.pooled] == pooled_before

    def pool_mapping(self, seq: int) -> dict[int, int]:
        self._check_seq(seq)
        return {first: slot.row for first, slot in self.seqs[seq].pools.items()}

    def read_raw_f16(self, layer: int, cell: int) -> np.ndarray:
        self._check_layer_cell(layer, cell)
        if cell not in self.used_cells:
            raise QSAMemoryObjectError("raw cache cell is not occupied")
        off = cell * INDEXER_ROW_BYTES
        return np.frombuffer(bytes(self.raw[layer][off:off + INDEXER_ROW_BYTES]), dtype="<f2").copy()

    def read_pool_f16(self, seq: int, first_rank: int, layer: int = 0) -> np.ndarray:
        self._check_seq_layer(seq, layer)
        slot = self.seqs[seq].pools.get(first_rank)
        if slot is None:
            raise QSAMemoryObjectError("pool is absent or incomplete")
        off = slot.row * INDEXER_ROW_BYTES
        row = bytes(self.pooled[layer][off:off + INDEXER_ROW_BYTES])
        if self.integrity and zlib.crc32(row) != slot.crc[layer]:
            raise QSAMemoryCorruptionError(f"pooled row corruption at sequence {seq}, first rank {first_rank}, row {slot.row}")
        return np.frombuffer(row, dtype="<f2").copy()

    def verify_integrity(self) -> bool:
        if not self.integrity:
            raise QSAMemoryObjectError("integrity metadata is disabled")
        for layer in range(self.layers):
            for cell in self.used_cells:
                off = cell * INDEXER_ROW_BYTES
                row = bytes(self.raw[layer][off:off + INDEXER_ROW_BYTES])
                if zlib.crc32(row) != self.raw_crc[layer][cell]:
                    raise QSAMemoryCorruptionError(f"raw row corruption at layer {layer}, cell {cell}")
        for seq in range(self.n_seq_max):
            for first in self.seqs[seq].pools:
                for layer in range(self.layers):
                    row = self.read_pool_f16(seq, first, layer)
                    if row.shape != (128,):
                        raise QSAMemoryCorruptionError("invalid pooled row shape")
        return True

    def stats_dict(self) -> dict:
        used_pool_rows = sum(len(st.pools) for st in self.seqs)
        return {
            "capacity_cells": self.capacity_cells,
            "n_seq_max": self.n_seq_max,
            "layers": self.layers,
            "kpool": self.kpool,
            "pool_capacity_rows_per_layer": self.pool_capacity,
            "used_pool_rows_per_layer": used_pool_rows,
            "raw_bytes": self.raw_bytes,
            "pooled_bytes": self.pooled_bytes,
            "allocated_data_bytes": self.allocated_data_bytes,
            "legacy_indexer_bytes": self.legacy_indexer_bytes,
            "saving_vs_legacy_bytes": self.legacy_indexer_bytes - self.allocated_data_bytes,
            "used_cells": len(self.used_cells),
        }

    def _rebuild_pools(self, seq: int) -> None:
        st = self.seqs[seq]
        complete = len(st.cells) // self.kpool
        wanted = {first * self.kpool: tuple(c for _, c in st.cells[first * self.kpool:(first + 1) * self.kpool]) for first in range(complete)}
        removed_rows = []
        for first, slot in list(st.pools.items()):
            if first not in wanted or wanted[first] != slot.member_cells:
                removed_rows.append(slot.row)
                self.free_rows.append(slot.row)
                del st.pools[first]
        self.free_rows.sort()
        for row in removed_rows:
            off = row * INDEXER_ROW_BYTES
            for layer in range(self.layers):
                self.pooled[layer][off:off + INDEXER_ROW_BYTES] = b"\0" * INDEXER_ROW_BYTES
        for first, members in wanted.items():
            slot = st.pools.get(first)
            if slot is None:
                if not self.free_rows:
                    raise QSAMemoryObjectError("compact pooled-row arena exhausted")
                slot = PoolSlot(row=self.free_rows.pop(0), first_rank=first, member_cells=members)
                st.pools[first] = slot
            crcs = []
            for layer in range(self.layers):
                block = np.stack([self.read_raw_f16(layer, cell) for cell in members])
                pooled = block.astype(np.float32).mean(axis=0, dtype=np.float32).astype(np.float16).astype("<f2").tobytes()
                off = slot.row * INDEXER_ROW_BYTES
                self.pooled[layer][off:off + INDEXER_ROW_BYTES] = pooled
                crcs.append(zlib.crc32(pooled) if self.integrity else 0)
            slot.crc = crcs

    def _check_seq(self, seq: int) -> None:
        if seq < 0 or seq >= self.n_seq_max:
            raise QSAMemoryObjectError("sequence outside allocation")

    def _check_layer(self, layer: int) -> None:
        if layer < 0 or layer >= self.layers:
            raise QSAMemoryObjectError("layer outside allocation")

    def _check_cell(self, cell: int) -> None:
        if cell < 0 or cell >= self.capacity_cells:
            raise QSAMemoryObjectError("cache cell outside allocation")

    def _check_seq_layer(self, seq: int, layer: int) -> None:
        self._check_seq(seq)
        self._check_layer(layer)

    def _check_layer_cell(self, layer: int, cell: int) -> None:
        self._check_layer(layer)
        self._check_cell(cell)

    def _check_seq_layer_cell(self, seq: int, layer: int, cell: int) -> None:
        self._check_seq_layer(seq, layer)
        self._check_cell(cell)
