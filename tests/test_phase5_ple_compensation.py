from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "phase5" / "ple_compensation"))

from phase5_common import causal_depthwise_conv, causal_depthwise_conv_batch, ple_forward, scalar_rms_quantize_rows
from run_compensation_screen import method_bytes


def test_scalar_physical_bytes() -> None:
    assert method_bytes("none", 1)["base_ple_bytes"] == 160_003_584 * 18 + 64
    assert method_bytes("none", 2)["base_ple_bytes"] == 160_003_584 * 34 + 64
    assert method_bytes("embed_lowrank16_out", 1)["compensation_bytes"] == 65_536 * 2 + 64
    assert method_bytes("embed_lowrank16_out", 1)["foldable_min_compensation_bytes"] == 64
    assert method_bytes("lora4_affine", 1)["compensation_bytes"] == 86_016 * 2 + 64
    assert method_bytes("lora4_affine", 1)["foldable_min_compensation_bytes"] == (8192 + 2048 + 8192) * 2 + 64


def test_causal_depthwise_conv_dilation_manual() -> None:
    torch.manual_seed(0)
    x = torch.randn(7, 5)
    weight = torch.randn(5, 1, 4)
    got = causal_depthwise_conv(x, weight, dilation=3, activation=False)
    padded = torch.cat([torch.zeros(9, 5), x], dim=0)
    for t in range(7):
        manual = torch.zeros(5)
        for tap in range(4):
            src = t + 9 - (3 - tap) * 3
            manual += weight[:, 0, tap] * padded[src]
        assert torch.allclose(got[t], manual, atol=1e-5)


def test_ple_forward_batch_equals_single_sequence() -> None:
    torch.manual_seed(1)
    w = {
        "key_proj": torch.randn(8192, 2048) * 0.01,
        "value_proj": torch.randn(2048, 2048) * 0.01,
        "norm_key": torch.zeros(8192),
        "norm_query": torch.zeros(8192),
        "norm_conv": torch.zeros(8192),
        "conv1d": torch.randn(8192, 1, 4) * 0.01,
    }
    emb = torch.randn(2, 8, 2048)
    hidden = torch.randn(2, 8, 8192)
    kb, vb, ob = ple_forward(emb, hidden, w)
    for i in range(2):
        k, v, o = ple_forward(emb[i], hidden[i], w)
        assert torch.allclose(kb[i], k, atol=2e-5)
        assert torch.allclose(vb[i], v, atol=2e-5)
        assert torch.allclose(ob[i], o, atol=2e-5)


def test_scalar_quantizer_shape_and_determinism() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(17, 128)).astype(np.float32)
    a = scalar_rms_quantize_rows(x, 1)
    b = scalar_rms_quantize_rows(x, 1)
    assert a.shape == x.shape
    assert np.array_equal(a, b)
    assert np.isfinite(a).all()


def test_gated_residual_returns_raw_hyper_input() -> None:
    from phase5_common import gated_residual

    torch.manual_seed(2)
    x = torch.randn(3, 8192)
    w = {
        "hc_norm": torch.zeros(8192),
        "down": torch.randn(128, 8192) * 0.01,
        "up": torch.randn(8192, 128) * 0.01,
        "block": torch.randn(4, 8192) * 0.01,
    }
    _, residual, _ = gated_residual(x, w)
    assert residual is x


def test_scaling_controls_use_deployment_precision_and_manifest_output(tmp_path):
    from run_minimal_scaling_controls import bf16_scalar, resolve_activation_path

    assert bf16_scalar(1.000293254852295) == 1.0
    assert bf16_scalar(0.9722408239957155) == 0.97265625
    rel = "data/custom_teacher.npz"
    resolved = resolve_activation_path({"output": rel}, None)
    assert str(resolved).endswith(rel)
    explicit = str(tmp_path / "explicit.npz")
    assert str(resolve_activation_path({"output": rel}, explicit)) == explicit
