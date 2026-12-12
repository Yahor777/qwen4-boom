import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/phase11/expert_redistribution"))

import moe_codec  # noqa: E402
import run_phase11_ewu as p11  # noqa: E402


def test_codec_pack_roundtrip_bits2_bits4():
    rng = np.random.default_rng(0)
    for bits in (2, 4):
        qmax = (2 ** (bits - 1)) - 1
        q = rng.integers(-qmax, qmax + 1, size=777).astype(np.int8)
        back = moe_codec.unpack_ints(moe_codec.pack_ints(q, bits), 777, bits)
        assert np.array_equal(q, back)


def test_codec_expert_roundtrip_exact_bytes():
    rng = np.random.default_rng(1)
    g = (rng.standard_normal((512, 2048)) * 0.02).astype(np.float32)
    u = (rng.standard_normal((512, 2048)) * 0.02).astype(np.float32)
    d = (rng.standard_normal((2048, 512)) * 0.02).astype(np.float32)
    for bits in (2, 4):
        buf = moe_codec.encode_expert(g, u, d, bits)
        mats, meta = moe_codec.decode_expert(buf)
        assert len(buf) == meta["total_bytes"] == moe_codec.expert_total_bytes(bits)
        # decoded values must be exactly the quantized grid values
        q, scales = moe_codec.quantize_rowwise(g, bits)
        assert np.allclose(mats["gate"], q.astype(np.float32) * scales.astype(np.float32)[:, None], atol=1e-5)


def test_ridge_delta_regularization_monotone():
    torch.manual_seed(0)
    H = torch.randn(50, 16)
    D0 = torch.randn(8, 16)
    R = H @ D0.T + 0.01 * torch.randn(50, 8)
    d_small = p11.ridge_solve(H, R, 1e-6, D0=torch.zeros_like(D0))
    d_big = p11.ridge_solve(H, R, 1e6, D0=D0)
    # tiny lambda fits data well; huge lambda stays at D0
    assert torch.mean((H @ d_small.T - R) ** 2) < torch.mean((H @ D0.T - R) ** 2) + 1e-3
    assert torch.allclose(d_big, D0, atol=1e-2)


def test_cd_fit_down_reduces_fit_error():
    p11.HID = 64
    torch.manual_seed(0)
    n, k = 200, 3
    gates = {e: torch.randn(512, 64) * 0.1 for e in range(k)}
    ups = {e: torch.randn(512, 64) * 0.1 for e in range(k)}
    downs = {e: torch.randn(64, 512) * 0.1 for e in range(k)}
    x = torch.randn(n, 64)
    # synthetic routing: each row to all 3 experts
    slots = {}
    for e in range(k):
        slots[e] = {"pos": torch.arange(n), "p": torch.full((n,), 1.0 / k), "col": torch.full((n,), e, dtype=torch.long)}
    ref = torch.zeros(n, 64)
    for e in range(k):
        h = p11.expert_h(x[slots[e]["pos"]], gates[e], ups[e])
        ref.index_add_(0, slots[e]["pos"], (h @ downs[e].T) * slots[e]["p"].unsqueeze(1))
    # corrupt downs, then recover
    downs_bad = {e: d + 0.5 * torch.randn_like(d) for e, d in downs.items()}
    d_out, hist = p11.cd_fit_down(x, ref, slots, gates, ups, downs_bad, lam=1e-4, sweeps=3, augment_bias=False)
    assert hist[-1] < hist[0] * 0.5


def test_student_routing_refill_shapes():
    torch.manual_seed(0)
    logits = torch.randn(10, 256)
    kept = sorted(np.random.default_rng(0).choice(256, 64, replace=False).tolist())
    rl, w = p11.student_routing_refill(logits, kept, 8)
    assert len(rl) == 10 and all(len(r) == 8 for r in rl)
    assert all(e in kept for r in rl for e in r)
    assert torch.allclose(w.sum(dim=1), torch.ones(10), atol=1e-5)


def test_filter_slots_remapping():
    slots = {5: {"pos": torch.tensor([0, 2, 7]), "p": torch.tensor([0.1, 0.2, 0.3]), "col": torch.tensor([0, 1, 2])}}
    out, pos_sorted = p11.filter_slots(slots, {2, 7})
    assert pos_sorted == [2, 7]
    assert out[5]["pos"].tolist() == [0, 1]
    assert torch.allclose(out[5]["p"], torch.tensor([0.2, 0.3]))
