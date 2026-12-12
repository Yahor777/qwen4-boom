import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]

def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

qmo = load_mod("qsa_compact_memory_object", ROOT / "runtime/boom_final/tools/qsa_compact_memory_object.py")


def keys_for(seed, layers):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(layers, 128)).astype(np.float16)


def test_qsa_memory_object_noncontiguous_cells_exact_pooling_and_ledger():
    mem = qmo.CompactQSAMemoryObject(capacity_cells=16, n_seq_max=2, layers=2, kpool=4)
    assert mem.pool_capacity == 16 // 4 + 2
    assert mem.allocated_data_bytes == (16 + mem.pool_capacity) * 256 * 2
    assert mem.legacy_indexer_bytes == 2 * 16 * 256 * 2

    cells0 = [7, 2, 11, 5]
    keys0 = [keys_for(100 + i, 2) for i in range(4)]
    for pos, (cell, key) in enumerate(zip(cells0, keys0)):
        mem.append(0, pos, cell, key)
    assert mem.pool_mapping(0) == {0: 0}
    for layer in range(2):
        expected = np.stack([k[layer] for k in keys0]).astype(np.float32).mean(axis=0, dtype=np.float32).astype(np.float16)
        np.testing.assert_array_equal(mem.read_pool_f16(0, 0, layer), expected)
        for cell, key in zip(cells0, keys0):
            np.testing.assert_array_equal(mem.read_raw_f16(layer, cell), key[layer])
    assert mem.verify_integrity() is True

    cells1 = [3, 4, 8, 12]
    keys1 = [keys_for(200 + i, 2) for i in range(4)]
    for pos, (cell, key) in enumerate(zip(cells1, keys1)):
        mem.append(1, pos, cell, key)
    assert mem.pool_mapping(1) == {0: 1}
    for layer in range(2):
        expected = np.stack([k[layer] for k in keys1]).astype(np.float32).mean(axis=0, dtype=np.float32).astype(np.float16)
        np.testing.assert_array_equal(mem.read_pool_f16(1, 0, layer), expected)
    assert mem.verify_integrity() is True


def test_qsa_memory_object_rollback_shift_reuse_and_failure_injection():
    mem = qmo.CompactQSAMemoryObject(capacity_cells=16, n_seq_max=1, layers=1, kpool=4)
    keys = [keys_for(i, 1) for i in range(6)]
    cells = [1, 6, 2, 9, 3, 4]
    for pos, (cell, key) in enumerate(zip(cells, keys)):
        mem.append(0, pos, cell, key)
    assert mem.pool_mapping(0) == {0: 0}
    row0 = mem.seqs[0].pools[0].row
    raw_prefix = [mem.read_raw_f16(0, c).copy() for c in cells[:4]]
    pooled_before = mem.read_pool_f16(0, 0, 0).copy()

    mem.rollback(0, 4)
    assert mem.pool_mapping(0) == {0: row0}
    np.testing.assert_array_equal(mem.read_pool_f16(0, 0, 0), pooled_before)
    for cell, expected in zip(cells[:4], raw_prefix):
        np.testing.assert_array_equal(mem.read_raw_f16(0, cell), expected)

    mapping_before = mem.pool_mapping(0)
    mem.shift_positions(0, 17)
    assert mem.pool_mapping(0) == mapping_before
    np.testing.assert_array_equal(mem.read_pool_f16(0, 0, 0), pooled_before)

    mem.rollback(0, 3)
    assert mem.pool_mapping(0) == {}
    with pytest.raises(qmo.QSAMemoryObjectError, match="absent or incomplete"):
        mem.read_pool_f16(0, 0, 0)

    # Re-append the removed fourth token. Its original raw cell is free again and the freed pool row is reused.
    mem.append(0, 20, cells[3], keys[3])
    assert mem.pool_mapping(0) == {0: row0}
    np.testing.assert_array_equal(mem.read_pool_f16(0, 0, 0), pooled_before)
    assert mem.verify_integrity() is True

    mem.raw[0][cells[0] * 256] ^= 1
    with pytest.raises(qmo.QSAMemoryCorruptionError, match="raw row corruption"):
        mem.verify_integrity()

    mem = qmo.CompactQSAMemoryObject(capacity_cells=16, n_seq_max=1, layers=1, kpool=4)
    for pos in range(4):
        mem.append(0, pos, pos, keys_for(300 + pos, 1))
    mem.pooled[0][0] ^= 1
    with pytest.raises(qmo.QSAMemoryCorruptionError, match="pooled row corruption"):
        mem.read_pool_f16(0, 0, 0)

    with pytest.raises(qmo.QSAMemoryObjectError, match="outside allocation"):
        mem.append(0, 99, 16, keys_for(999, 1))
    with pytest.raises(qmo.QSAMemoryObjectError, match="already occupied"):
        mem.append(0, 100, 0, keys_for(998, 1))
