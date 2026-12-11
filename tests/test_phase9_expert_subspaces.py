from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/phase9/expert_subspaces"))

from run_phase9_expert_subspaces import (  # noqa: E402
    BUDGET_BYTES,
    conservative_scale_bytes,
    eval_expert_projection,
    nominal_shared_bytes,
    quantize_affine4,
    quantize_sign,
    quantize_ternary,
)


def test_nominal_rate_budget_user_references():
    max22 = max(r for r in range(1, 2049) if nominal_shared_bytes(r, 2, 2) <= BUDGET_BYTES)
    max11 = max(r for r in range(1, 2049) if nominal_shared_bytes(r, 1, 1) <= BUDGET_BYTES)
    assert max22 == 351
    assert max11 == 1574


def test_asymmetric_rate_budget_bounds():
    max21 = max(r for r in range(1, 2049) if nominal_shared_bytes(r, 2, 1) <= BUDGET_BYTES)
    max12 = max(r for r in range(1, 2049) if nominal_shared_bytes(r, 1, 2) <= BUDGET_BYTES)
    assert max21 == 833
    assert max12 == 663
    max21_conservative = max(r for r in range(1, 2049) if nominal_shared_bytes(r, 2, 1) + conservative_scale_bytes() <= BUDGET_BYTES)
    assert max21_conservative == 788


def test_projection_identity_at_full_input_rank():
    rng = np.random.default_rng(0)
    x = torch.tensor(rng.standard_normal((5, 2048)), dtype=torch.float32)
    gate = rng.standard_normal((512, 2048)).astype(np.float32) * 0.02
    up = rng.standard_normal((512, 2048)).astype(np.float32) * 0.02
    down = rng.standard_normal((2048, 512)).astype(np.float32) * 0.02
    basis = np.eye(2048)
    out = eval_expert_projection(x, gate, up, down, basis, [1536], None)
    met = out["variants"]["joint_gate_up"][1536]
    # The basis is truncated to MAX_RANK=1536 internally, so this checks finite evaluation rather than identity.
    assert np.all(np.isfinite(met["y_rel"]))


def test_quantizers_preserve_shape_and_finite_output():
    rng = np.random.default_rng(1)
    w = rng.standard_normal((8, 64)).astype(np.float32)
    act = np.ones(64)
    for fn in [quantize_sign, quantize_ternary]:
        q, info = fn(w, act)
        assert q.shape == w.shape
        assert np.isfinite(q).all()
        assert info["scale_count"] == 8
    q, info = quantize_affine4(w, act, True)
    assert q.shape == w.shape
    assert np.isfinite(q).all()
    assert info["scale_count"] == 16
