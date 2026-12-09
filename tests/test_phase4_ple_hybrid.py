import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "phase4" / "ple_hybrid"))

from hybrid_ple_screen import (  # noqa: E402
    coefficients_lsr,
    hybrid_bytes_per_row,
    scalar_affine_row4,
    topk_nearest,
)


def test_hybrid_target_layout_below_scalar1_budget():
    bpr, meta = hybrid_bytes_per_row(0.01, 65536, 3, True)
    assert bpr < 18.0
    assert meta["index_width_bytes"] == 2
    assert meta["sparse_bytes_per_nonexact_row"] == 12.0
    assert meta["exact_rows"] == 1_600_036
    assert meta["nonexact_rows"] == 160_003_584 - 1_600_036
    assert meta["bitmap_bytes"] == 20_000_448
    assert meta["total_bytes"] / 160_003_584 == bpr


def test_hybrid_layout_accounts_coefficient_and_index_bytes():
    with_coeff, meta_coeff = hybrid_bytes_per_row(0.01, 65536, 3, True)
    without_coeff, meta_no = hybrid_bytes_per_row(0.01, 65536, 3, False)
    assert with_coeff > without_coeff
    assert meta_coeff["sparse_bytes_per_nonexact_row"] - meta_no["sparse_bytes_per_nonexact_row"] == 6.0


def test_topk_nearest_matches_bruteforce():
    rng = np.random.default_rng(123)
    x = rng.normal(size=(8, 16)).astype(np.float32)
    refs = rng.normal(size=(97, 16)).astype(np.float32)
    idx = topk_nearest(x, refs, 3)
    brute = np.argsort(((x[:, None, :] - refs[None, :, :]) ** 2).sum(axis=2), axis=1)[:, :3]
    assert np.array_equal(idx, brute)


def test_least_squares_recovers_sparse_combination():
    rng = np.random.default_rng(456)
    refs = rng.normal(size=(12, 32)).astype(np.float32)
    true_coeff = np.array([0.7, -0.2], dtype=np.float32)
    x = (refs[3] * true_coeff[0] + refs[8] * true_coeff[1]).reshape(1, -1)
    idx = np.array([[3, 8]], dtype=np.int32)
    coeff = coefficients_lsr(x, refs, idx)
    assert coeff.shape == (1, 2)
    assert np.allclose(coeff[0], true_coeff, atol=2e-2)


def test_scalar_affine_row4_shape_and_error_bound():
    rng = np.random.default_rng(789)
    rows = rng.normal(size=(5, 128)).astype(np.float32)
    recon = scalar_affine_row4(rows)
    assert recon.shape == rows.shape
    assert np.isfinite(recon).all()
    assert np.linalg.norm(recon - rows, axis=1).mean() < np.linalg.norm(rows, axis=1).mean()
