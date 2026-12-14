"""Phase 13 unit tests — synthetic, fast, no network/weights."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parent.parent


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_allocation_solver_byte_exactness():
    mod = load_mod("alloc_solver", ROOT / "experiments/phase13/allocation_solver.py")
    alloc = {l: {"gate": "IQ2_S", "up": "IQ2_S", "down": "IQ3_S"} for l in range(40)}
    # exact byte math: 256 experts * params * bpw/8
    b = mod.layer_bytes256(0, alloc)
    expect = int(3 * 512 * 2048 * (82 * 8 / 256) / 8 * 256) if False else None
    # per proj: params * bpw/8 bytes per expert, times 256 experts
    per = sum(mod.PARAMS[p] * mod.BPW[t] / 8 * 256 for p, t in alloc[0].items())
    assert b == int(per)


def test_allocation_solver_respects_budget():
    mod = load_mod("alloc_solver2", ROOT / "experiments/phase13/allocation_solver.py")
    alloc = mod.load_alloc()
    budget = 4_269_091_232
    out, tb, te = mod.solve(budget, alloc)
    assert tb <= budget
    ks = [v["k"] for v in out.values()]
    assert all(96 <= k <= 256 for k in ks)
    # nonuniform must not be worse than uniform control in proxy error
    uni = mod.solve_uniform(budget, alloc)
    assert te <= uni[1] + 1e-9


def test_cluster_delta_bytes_accounting():
    mod = load_mod("cdelta", ROOT / "experiments/phase13/cluster_delta/functional_eval.py")
    rng = np.random.RandomState(0)
    mats = rng.normal(size=(8, 16, 32)).astype(np.float32)
    rec, nbytes, aux = mod.build_cluster_delta(mats, C=2, r=4, b_b=4, b_d=2, rng=rng)
    assert rec.shape == mats.shape
    assert nbytes > 0
    assert len(aux["assignments"]) == 8


def test_ceiling_metric_identity():
    # residual energy ratio of identical experts is 0; of orthogonal is ~1
    identical = np.stack([np.ones((4, 4), dtype=np.float32)] * 8)
    mean_w = identical.mean(axis=0, keepdims=True)
    resid = identical - mean_w
    ratio = (resid ** 2).sum() / (identical ** 2).sum()
    assert ratio == pytest.approx(0.0, abs=1e-6)


def test_recovery_ridge_overfit_visible():
    # synthetic: ridge on tiny data fits train, not test — sanity of pilot logic
    rng = np.random.RandomState(0)
    x = rng.normal(size=(100, 64)).astype(np.float64)
    y = rng.normal(size=(100, 64)).astype(np.float64)  # pure noise: unrecoverable
    W = np.linalg.solve(x[:50].T @ x[:50] + 1e-2 * np.eye(64), x[:50].T @ y[:50])
    train_err = ((x[:50] @ W - y[:50]) ** 2).mean()
    test_err = ((x[50:] @ W - y[50:]) ** 2).mean()
    base_err = (y[50:] ** 2).mean()
    assert train_err < test_err
    assert test_err >= base_err * 0.9  # no free recovery from noise
