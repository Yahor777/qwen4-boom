import numpy as np

from experiments.phase2c_sensitivity_codec import (
    ROW_WIDTH,
    deserialize_rows,
    pack_indices_rows,
    serialize_rows,
    unpack_indices_rows,
    weighted_scale,
)


def test_pack_indices_roundtrip_1bit():
    rng = np.random.default_rng(1)
    idx = rng.integers(0, 2, size=(5, ROW_WIDTH), dtype=np.uint8)
    blob = pack_indices_rows(idx, 1)
    assert len(blob) == 5 * 16
    assert np.array_equal(unpack_indices_rows(blob, 5, 1), idx)


def test_pack_indices_roundtrip_2bit():
    rng = np.random.default_rng(2)
    idx = rng.integers(0, 4, size=(5, ROW_WIDTH), dtype=np.uint8)
    blob = pack_indices_rows(idx, 2)
    assert len(blob) == 5 * 32
    assert np.array_equal(unpack_indices_rows(blob, 5, 2), idx)


def test_serialize_rows_roundtrip():
    rng = np.random.default_rng(3)
    idx = rng.integers(0, 4, size=(3, ROW_WIDTH), dtype=np.uint8)
    scales = np.array([0.1, 1.0, 10.0], dtype=np.float32)
    blob = serialize_rows(idx, scales, 2)
    idx2, scales2 = deserialize_rows(blob, 3, 2, None)
    assert np.array_equal(idx, idx2)
    u32 = (scales.astype(np.float32).view(np.uint32) + 0x8000) >> 16
    want = (u32.astype(np.uint32) << 16).view(np.float32)
    assert np.array_equal(want, scales2.astype(np.float32))


def test_weighted_scale_identity_is_least_squares():
    rng = np.random.default_rng(4)
    e = rng.normal(size=(7, ROW_WIDTH)).astype(np.float32)
    q = rng.normal(size=(7, ROW_WIDTH)).astype(np.float32)
    h = np.ones(ROW_WIDTH, dtype=np.float32)
    got = weighted_scale(e, q, hdiag=h)
    want = np.sum(q * e, axis=1) / np.sum(q * q, axis=1)
    # bf16 serialization is part of the codec contract
    want_u32 = (want.astype(np.float32).view(np.uint32) + 0x8000) >> 16
    want = (want_u32.astype(np.uint32) << 16).view(np.float32)
    assert np.allclose(got, want, rtol=0, atol=1e-7)


def test_weighted_scale_zero_denominator():
    e = np.ones((1, ROW_WIDTH), dtype=np.float32)
    q = np.zeros((1, ROW_WIDTH), dtype=np.float32)
    h = np.ones(ROW_WIDTH, dtype=np.float32)
    assert weighted_scale(e, q, hdiag=h)[0] == 0.0
