#!/usr/bin/env python3
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "phase12" / "ple_quality"))

from ple_codecs import decode_rows, encode_rows, pack_bits, unpack_bits  # noqa: E402


def rows_fixture():
    rng = np.random.default_rng(123)
    return (rng.normal(size=(5, 128)) * 0.02).astype(np.float32), np.array([0, 1, 2, 8, 15], dtype=np.int8)


def test_bit_packing_roundtrip():
    rng = np.random.default_rng(1)
    for bits in [1, 2, 3, 4]:
        x = rng.integers(0, 1 << bits, size=128, dtype=np.uint8)
        assert np.array_equal(unpack_bits(pack_bits(x, bits), 128, bits), x)


def test_q8_0_roundtrip_small_error_and_deterministic():
    x, heads = rows_fixture()
    p = encode_rows("gguf_q8_0", x, heads)
    assert p.shape == (5, 136)
    q1 = decode_rows("gguf_q8_0", p, heads)
    q2 = decode_rows("gguf_q8_0", p.copy(), heads)
    assert np.array_equal(q1, q2)
    rel = np.linalg.norm(q1 - x, axis=1) / np.linalg.norm(x, axis=1)
    assert rel.mean() < 0.01


def test_q4_0_payload_and_decode_deterministic():
    x, heads = rows_fixture()
    p = encode_rows("gguf_q4_0", x, heads)
    assert p.shape == (5, 72)
    q1 = decode_rows("gguf_q4_0", p, heads)
    q2 = decode_rows("gguf_q4_0", p.copy(), heads)
    assert np.array_equal(q1, q2)


def test_iq4_nl_payload_and_decode_deterministic():
    x, heads = rows_fixture()
    p = encode_rows("gguf_iq4_nl", x, heads)
    assert p.shape == (5, 72)
    q1 = decode_rows("gguf_iq4_nl", p, heads)
    q2 = decode_rows("gguf_iq4_nl", p.copy(), heads)
    assert np.array_equal(q1, q2)


def test_scalar_lloyd_payloads():
    x, heads = rows_fixture()
    for bits, size in [(1, 18), (2, 34), (3, 50), (4, 66)]:
        name = f"scalar_lloyd{bits}_rms"
        p = encode_rows(name, x, heads)
        assert p.shape == (5, size)
        q = decode_rows(name, p, heads)
        assert q.shape == x.shape


def test_committed_candidate_schema():
    import json
    p = ROOT / "research" / "phase12" / "ple_quality" / "PLE_CANDIDATE.json"
    if not p.exists():
        return
    x = json.loads(p.read_text())
    assert x["best_compact_candidate"]["codec"] == "uniform_pvq17_m17"
    assert x["control_candidate"]["codec"] == "scalar_lloyd2_rms"


def test_scalar2_control_vectors_decode_bit_exact():
    p = ROOT / "research" / "phase12" / "ple_quality" / "SCALAR2_CONTROL_TEST_VECTORS.npz"
    if not p.exists():
        return
    from phase12_common import bf16_bits
    z = np.load(p)
    dec = decode_rows("scalar_lloyd2_rms", z["scalar2_payload"], z["head"].astype(np.int8))
    assert np.array_equal(bf16_bits(dec), z["decoded_bf16_bits"])


def test_block_archive_exact_random_access_roundtrip(tmp_path):
    from lossless_compression_audit import decode_archive_block, independent_decode_row_open, open_block_archive, write_block_archive

    rng = np.random.default_rng(4)
    payload = rng.integers(0, 256, size=(11, 17), dtype=np.uint8)
    row_ids = np.arange(11, dtype=np.uint32)
    heads = (np.arange(11, dtype=np.uint8) % 2).astype(np.uint8)
    path = tmp_path / "mini.pllz"
    write_block_archive(path, "scalar_lloyd1_rms", payload, row_ids, heads, 4, "raw")
    archive = open_block_archive(path)
    for row in range(len(payload)):
        assert np.array_equal(independent_decode_row_open(archive, row), payload[row])
    for block in range(len(archive["entries"])):
        start = block * archive["block_size"]
        got = decode_archive_block(archive, block)
        assert np.array_equal(got, payload[start:start + len(got)])
