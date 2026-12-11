from __future__ import annotations

import struct
import subprocess
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "experiments/phase6/entropy_expert_coding"))

from phase6_core import fwht_rows, huffman_blocks_accounting, quantize_affine_grouped  # noqa: E402


def decode_qh6(path: Path) -> np.ndarray:
    data = path.read_bytes()
    assert data[:7] == b"QHUFBL6"
    pos = 8
    count, block, nblocks, padding, payload_size = struct.unpack_from("<5Q", data, pos)
    pos += 40
    used, = struct.unpack_from("<I", data, pos)
    pos += 4
    lengths = {}
    for _ in range(used):
        sym, = struct.unpack_from("<H", data, pos)
        lengths[sym] = data[pos + 2]
        pos += 3
    pos += nblocks * 8
    payload = data[pos:pos + payload_size]
    ordered = sorted((ln, sym) for sym, ln in lengths.items())
    codes = {}
    code = 0
    prev = 0
    for ln, sym in ordered:
        code <<= ln - prev
        codes[(code, ln)] = sym
        code += 1
        prev = ln
    out = []
    bitpos = 0
    total_bits = len(payload) * 8 - padding
    while len(out) < count:
        cur = 0
        for ln in range(1, 57):
            bit = (payload[bitpos // 8] >> (7 - bitpos % 8)) & 1
            bitpos += 1
            cur = (cur << 1) | bit
            if (cur, ln) in codes:
                out.append(codes[(cur, ln)])
                break
        else:
            raise AssertionError("invalid Huffman bitstream")
    return np.asarray(out, dtype=np.uint16)


def test_huffman_block_codec_exact_roundtrip(tmp_path):
    rng = np.random.default_rng(123)
    vals = rng.integers(0, 4, size=10000, dtype=np.uint16)
    inp = tmp_path / "in.u16"
    vals.astype("<u2").tofile(inp)
    acc = huffman_blocks_accounting([vals], len(vals), tag="testhuff")
    assert acc["entropy_stream_bytes"] > acc["entropy_payload_bytes"] > 0
    # Directly exercise the shipped encoder once so the exact container, not only
    # the Python accounting path, is covered.
    codec = ROOT / "experiments/phase6/entropy_expert_coding/huffman_block_codec"
    out = tmp_path / "out.qh6"
    subprocess.check_call([str(codec), "encode", str(inp), str(out), str(len(vals))], stdout=subprocess.DEVNULL)
    assert np.array_equal(decode_qh6(out), vals)


def test_affine_grouped_quantization_exact_reconstruction():
    rng = np.random.default_rng(7)
    mat = rng.normal(size=(4, 512)).astype(np.float32)
    widths = np.full(mat.size // 256, 2, dtype=np.uint8)
    q, dq, mn, sc = quantize_affine_grouped(mat, widths)
    recon = (mn[:, None] + q.reshape(-1, 256).astype(np.float32) * sc[:, None]).reshape(mat.shape)
    assert np.array_equal(recon, dq)
    assert q.min() >= 0 and q.max() <= 3


def test_fwht_is_orthonormal_involution():
    x = torch.randn(5, 512)
    y = fwht_rows(x)
    assert torch.allclose(y.norm(dim=1), x.norm(dim=1), atol=2e-5)
    assert torch.allclose(fwht_rows(y), x, atol=2e-5)

def test_widthmap_two_bit_roundtrip():
    from phase6_core import pack_widths2, unpack_widths2
    vals = np.array([1, 2, 3, 1, 1, 3, 2], dtype=np.uint8)
    assert np.array_equal(unpack_widths2(pack_widths2(vals), len(vals)), vals)


def test_group_residual_positions_and_sign():
    from phase6_core import apply_group_residual
    mat = np.arange(512, dtype=np.float32).reshape(1, 512) / 100.0
    mats = [mat]
    base = [np.zeros_like(mat)]
    sens = [np.ones_like(mat)]
    out, acc = apply_group_residual(mats, base, sens, 1.0, group=256)
    assert acc["selected_groups"] == 2
    # q8 is lossy, but correction must be applied at the original positions with the right sign.
    assert np.mean(np.abs(out[0] - mat)) < np.mean(np.abs(base[0] - mat))
    assert float(np.corrcoef(out[0].reshape(-1), mat.reshape(-1))[0, 1]) > 0.99


def test_combined_vq_accounting_includes_entropy_metadata():
    from run_phase6_screen import combine_vq_accounts
    acc = {
        "payload_bytes": 100, "entropy_stream_bytes": 110, "entropy_metadata_bytes": 10,
        "offset_bytes": 0, "extra_bytes": 5, "codebook_bytes": 5, "entropy_codec": "test",
    }
    combined = combine_vq_accounts([dict(acc), dict(acc)])
    assert combined["entropy_metadata_bytes"] == 20
    assert combined["total_bytes"] == 2 * (110 + 5) + 4096


def test_column_scaled_vq_shapes_and_scale_accounting():
    from phase6_core import vq_quantize_mats
    rng = np.random.default_rng(11)
    mats = [rng.normal(size=(2, 8)).astype(np.float32) for _ in range(2)]
    sens = [np.ones_like(m) for m in mats]
    dqs, acc, centers = vq_quantize_mats(mats, sens, dim=4, k=4, sample_per_mat=4, seed=3)
    assert len(dqs) == 2 and dqs[0].shape == mats[0].shape
    assert centers.shape == (4, 4)
    assert acc["input_scale_bytes"] == 16
    assert acc["total_bytes"] >= acc["entropy_stream_bytes"] + acc["codebook_bytes"] + 16


def test_huffman_blocks_align_to_every_matrix():
    a = np.arange(6, dtype=np.uint16)
    b = np.arange(4, dtype=np.uint16)
    acc = huffman_blocks_accounting([a, b], 6, tag="testalign")
    # gcd(6, 6, 4)=2, so both matrix boundaries are representable in the offset table.
    assert acc["entropy_blocks"] == 5
