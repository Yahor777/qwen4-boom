#!/usr/bin/env python3

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "runtime" / "rc1" / "compact_codecs"))

import mqe1_codec  # noqa: E402
import ple_rc1_format as ple  # noqa: E402
from ple_constants import TOTAL_ROWS, VALID_ROW_END, bf16_bits, bf16_from_bits, ple_rows_for_tokens  # noqa: E402
from ple_direct_builder import direct_layout, write_encoded_stream  # noqa: E402


def test_bf16_roundtrip_bits():
    x = np.array([[0.0, 1.0, -2.5, 3.1415926, 1e-8]], dtype=np.float32)
    bits = bf16_bits(x)
    y = bf16_from_bits(bits)
    assert bits.dtype == np.uint16
    assert y.dtype == np.float32
    assert np.allclose(y[:4], x[:4], rtol=1e-2, atol=1e-8)


def test_ple_row_lookup_bounds_and_eos_cut():
    rows, mixed = ple_rows_for_tokens([10, 20, 30, 248044, 40])
    assert rows.shape == (5, 16)
    assert rows.min() >= 0
    assert rows.max() < VALID_ROW_END
    assert VALID_ROW_END == 160003086
    assert TOTAL_ROWS - VALID_ROW_END == 498
    assert mixed.shape == (5, 2)


def test_pvq_payload_bit_roundtrip():
    rng = np.random.default_rng(13)
    assignment = rng.integers(0, 256, size=16, dtype=np.uint8)
    payload = ple.pack_row_payload(assignment, 17, 1)
    assert len(payload) == 17
    a2, scale = ple.unpack_row_payload(payload, 1)
    assert np.array_equal(a2, assignment)
    assert scale == 17


def test_sparse_container_decode_random_access(tmp_path):
    # Four valid rows in head 0.  Synthetic codebooks exercise container semantics only;
    # they are not model weights or quality evidence.
    row_ids = np.array([0, 2, 5, 9], dtype=np.uint32)
    cfg = 3  # 13-byte rows, compact test payload
    head_config_ids = [cfg] * 16
    assignments = [np.arange(16, dtype=np.uint8) + i for i in range(4)]
    payloads = [ple.pack_row_payload(a % 64, i, cfg) for i, a in enumerate(assignments)]
    shape_bits = []
    scale_bits = []
    rng = np.random.default_rng(7)
    for _h in range(16):
        scale_bits.append(bf16_bits(np.full(256, 0.5, dtype=np.float32)))
        shape_bits.append(bf16_bits(rng.normal(scale=0.1, size=(16, 64, 8)).astype(np.float32)))
    path = tmp_path / "sparse.plerc1"
    manifest = ple.write_sparse_container(path, row_ids, payloads, head_config_ids, shape_bits, scale_bits, {"synthetic": "test"})
    assert path.stat().st_size == manifest["file_size"]
    c = ple.read_sparse_container(path)
    rows = ple.decode_ple_rows(c, row_ids)
    assert rows.shape == (4, 128)
    assert np.isfinite(rows).all()
    payload0 = ple.lookup_payload(c, 0)
    assert payload0 == payloads[0]


def test_direct_layout_exact_byte_accounting():
    layout = direct_layout([1] * 16)
    assert layout["payload_len"] >= 160003086 * 17
    assert layout["payload_len"] - 160003086 * 17 < 16 * 4096 + 4096
    assert len(layout["metadata_offsets"]) == 16
    assert len(layout["payload_offsets"]) == 16


def test_encoded_stream_roundtrip_header(tmp_path):
    rows = np.array([3, 4], dtype=np.uint32)
    payloads = [b"x" * 13, b"y" * 13]
    path = tmp_path / "rows.plenc1"
    write_encoded_stream(path, rows, payloads)
    raw = path.read_bytes()
    assert raw[:8] == b"PLENC1\0\0"
    assert len(raw) == 24 + 2 * (4 + 13)


def test_mqe1_codec_exact_quantized_roundtrip():
    rng = np.random.default_rng(11)
    gate = rng.normal(size=(512, 2048)).astype(np.float32)
    up = rng.normal(size=(512, 2048)).astype(np.float32)
    down = rng.normal(size=(2048, 512)).astype(np.float32)
    buf = mqe1_codec.encode_expert(gate, up, down, 4)
    assert len(buf) == mqe1_codec.expert_total_bytes(4)
    dec, meta = mqe1_codec.decode_expert(buf)
    assert meta["total_bytes"] == len(buf)
    assert dec["gate"].shape == gate.shape
    assert dec["up"].shape == up.shape
    assert dec["down"].shape == down.shape
    assert all(np.isfinite(dec[k]).all() for k in dec)
    rel = np.sqrt(np.sum((dec["gate"] - gate) ** 2)) / np.sqrt(np.sum(gate**2))
    assert rel < 0.2


def test_mqe1_two_bit_byte_accounting():
    assert mqe1_codec.expert_total_bytes(2) == 792584
    assert mqe1_codec.expert_total_bytes(4) == 1579016
