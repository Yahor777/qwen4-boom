from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "phase6" / "ple_sensitive_coding"))

from codec_lib import allocate_bits_exact, metadata_bytes, pack_indices, pack_row_payload, quantize_rows, unpack_indices, unpack_row_payload
from phase6_common import WIDTH, bf16_bits_to_float, float_to_bf16_bits


def test_bitpack_roundtrip_mixed_allocation() -> None:
    rng = np.random.default_rng(0)
    allocation = np.array([0, 1, 2, 3] * 32, dtype=np.uint8)
    indices = np.array([rng.integers(0, 1 << b) if b else 0 for b in allocation], dtype=np.uint8)
    packed = pack_indices(indices, allocation)
    assert len(packed) == 24  # (0+1+2+3)*32 bits = 192 bits
    assert np.array_equal(unpack_indices(packed, allocation), indices)


def test_exact_allocation_totals_128_bits() -> None:
    rng = np.random.default_rng(1)
    base = rng.random((WIDTH, 1)) + 0.01
    scale = np.array([1.0, 0.6, 0.3, 0.05])
    cost = base * scale[None, :]
    alloc = allocate_bits_exact(cost, WIDTH)
    assert int(alloc.sum()) == WIDTH
    assert set(alloc.tolist()).issubset({0, 1, 2, 3})


def test_row_decode_is_independent_of_batch_neighbours() -> None:
    rng = np.random.default_rng(2)
    rows = rng.standard_normal((5, WIDTH)).astype(np.float32)
    matrix = np.eye(WIDTH, dtype=np.float32)
    centers = np.zeros((WIDTH, 3, 8), dtype=np.float32)
    centers[:, 0, :2] = np.array([-0.8, 0.8], dtype=np.float32)
    codec = {"heads": [{
        "mean": np.zeros(WIDTH, dtype=np.float32),
        "coef_mean": np.zeros(WIDTH, dtype=np.float32),
        "matrix": matrix,
        "centers": centers,
        "ncenters": np.full((WIDTH, 3), 2, dtype=np.uint8),
        "allocation": np.ones(WIDTH, dtype=np.uint8),
        "importance": np.ones(WIDTH, dtype=np.float32),
        "weighted_cost": np.zeros((WIDTH, 4)),
    }]}
    batch, _, _ = quantize_rows(rows, 0, codec)
    single, _, _ = quantize_rows(rows[2:3], 0, codec)
    assert np.array_equal(batch[2:3], single)


def test_transform_metadata_tiny_relative_to_budget() -> None:
    codec = {"heads": [{"allocation": np.ones(WIDTH, dtype=np.uint8)} for _ in range(16)]}
    meta = metadata_bytes(codec)
    assert meta < 700_000
    assert 160_003_584 * 18 + meta < 2_900_000_000


def test_bf16_rounding_is_round_to_nearest_even() -> None:
    x = np.array([0.1, 1.0 + 2**-9, 1.0 + 3 * 2**-9, 65504.0], dtype=np.float32)
    got = bf16_bits_to_float(float_to_bf16_bits(x))
    expected = np.array([0.10009765625, 1.0, 1.0078125, 65536.0], dtype=np.float32)
    assert np.array_equal(got, expected)


def test_fixed_row_payload_roundtrip_is_18_bytes() -> None:
    rng = np.random.default_rng(3)
    allocation = np.ones(WIDTH, dtype=np.uint8)
    indices = rng.integers(0, 2, size=WIDTH, dtype=np.uint8)
    payload = pack_row_payload(0.1, indices, allocation)
    assert len(payload) == 18
    scale, decoded = unpack_row_payload(payload, allocation)
    assert scale == np.float32(0.10009765625)
    assert np.array_equal(decoded, indices)
