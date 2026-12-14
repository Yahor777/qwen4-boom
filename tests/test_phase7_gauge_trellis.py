from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/phase7/gauge_trellis"))

from run_phase7_screen import apply_scale, bf16_np, row_group_quant  # noqa: E402
from make_phase7_deliverables import verified_upstream  # noqa: E402


def swiglu(x, g, u, d):
    return torch.nn.functional.silu(x @ g.T) * (x @ u.T) @ d.T


def test_diagonal_gauge_is_exact_within_fp32_tolerance():
    rng = np.random.default_rng(3)
    x = torch.tensor(rng.normal(size=(8, 32)), dtype=torch.float32)
    g = torch.tensor(rng.normal(size=(6, 32)), dtype=torch.float32)
    u = torch.tensor(rng.normal(size=(6, 32)), dtype=torch.float32)
    d = torch.tensor(rng.normal(size=(32, 6)), dtype=torch.float32)
    s = np.exp(rng.normal(scale=0.7, size=6)).astype(np.float32)
    g2, u2, d2 = apply_scale(g.numpy(), u.numpy(), d.numpy(), s)
    ref = swiglu(x, g, u, d)
    got = swiglu(x, torch.tensor(g2), torch.tensor(u2), torch.tensor(d2))
    err = ((got - ref).norm() / ref.norm()).item()
    assert err < 2e-6


def test_permutation_is_exact_within_fp32_tolerance():
    rng = np.random.default_rng(4)
    x = torch.tensor(rng.normal(size=(8, 32)), dtype=torch.float32)
    g = torch.tensor(rng.normal(size=(6, 32)), dtype=torch.float32)
    u = torch.tensor(rng.normal(size=(6, 32)), dtype=torch.float32)
    d = torch.tensor(rng.normal(size=(32, 6)), dtype=torch.float32)
    perm = rng.permutation(6)
    g2, u2, d2 = apply_scale(g.numpy(), u.numpy(), d.numpy(), np.ones(6, dtype=np.float32), perm)
    ref = swiglu(x, g, u, d)
    got = swiglu(x, torch.tensor(g2), torch.tensor(u2), torch.tensor(d2))
    err = ((got - ref).norm() / ref.norm()).item()
    assert err < 2e-6


def test_scalar_group_quantization_shapes_and_accounting():
    rng = np.random.default_rng(5)
    w = rng.normal(size=(4, 512)).astype(np.float32)
    dq, bytes_total, bits_total = row_group_quant(w, 1)
    assert dq.shape == w.shape
    assert bits_total == 4 * 512 + 4 * 2 * 32
    assert bytes_total == (bits_total + 7) // 8
    mask = np.array([True, False, True, False])
    dq2, _, bits2 = row_group_quant(w, 1, mask)
    assert dq2.shape == w.shape
    assert bits2 == 2 * 512 * 2 + 2 * 512 + 4 * 2 * 32 + 4


def test_bf16_rounding_dtype_roundtrip():
    x = np.array([1.0, 1.001, -0.333333, 1024.0], dtype=np.float32)
    y = bf16_np(x)
    assert y.dtype == np.float32
    assert y[0] == 1.0 and y[3] == 1024.0


def test_scalar_group_quantization_uses_priced_bf16_minima():
    w = np.array([[0.1, 0.2] + [0.15] * 254], dtype=np.float32)
    dq, _, _ = row_group_quant(w, 1)
    expected_lo = bf16_np(np.array([0.1], dtype=np.float32))[0]
    assert dq[0, 0] == expected_lo
    assert dq.min() == expected_lo


def test_trellis_provenance_requires_recorded_checkout_path():
    rows = [{"method": "trellis1_upstream_ldlq_joint"}]
    try:
        verified_upstream(rows, {})
    except RuntimeError as e:
        assert "lookatmyquant_path" in str(e)
    else:
        raise AssertionError("missing provenance path was accepted")
