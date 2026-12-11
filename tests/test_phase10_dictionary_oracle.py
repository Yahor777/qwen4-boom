import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "phase10_runner", ROOT / "experiments/phase10/functional_expert_dictionary/run_phase10_dictionary_oracle.py"
)
mod = importlib.util.module_from_spec(spec)
sys.modules.setdefault("phase10_runner", mod)
spec.loader.exec_module(mod)


def test_nnls_recovers_nonnegative_coefficients():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((256, 10))
    true = np.zeros(10)
    true[[1, 4, 7]] = [0.5, 1.0, 2.0]
    y = A @ true
    coef = mod.fit_nnls(A, y)
    assert np.allclose(coef, true, atol=1e-4)
    assert np.all(coef >= -1e-12)


def test_omp8_respects_atom_budget_and_recovers_sparse():
    rng = np.random.default_rng(1)
    A = rng.standard_normal((256, 30))
    true = np.zeros(30)
    true[[2, 9, 11]] = [1.0, 0.7, 0.3]
    y = A @ true
    coef = mod.fit_omp8(A, y, 8)
    assert np.sum(coef > 0) <= 8
    err = np.linalg.norm(y - A @ coef) / np.linalg.norm(y)
    assert err < 0.05


def test_simplex_coefficients_sum_to_one_and_nonnegative():
    rng = np.random.default_rng(2)
    A = rng.standard_normal((128, 12))
    y = rng.standard_normal(128)
    coef = mod.fit_simplex(A, y)
    assert np.all(coef >= -1e-9)
    assert abs(coef.sum() - 1.0) < 0.05 or coef.sum() == 0


def test_cooperative_selection_finds_true_atoms():
    rng = np.random.default_rng(3)
    n_rows, dim, n_exp = 16, 64, 12
    atoms = rng.standard_normal((n_exp, n_rows, dim)).astype(np.float32)
    ref = (0.8 * atoms[3] + 0.6 * atoms[7]).astype(np.float64)
    order = mod.sel_cooperative(atoms, ref, 4)
    assert order[0] in (3, 7)
    assert set(order[:2]) == {3, 7}


def test_expert_bytes_monotonic_and_scale_accounting():
    b2 = mod.expert_bytes(2.0)
    b4 = mod.expert_bytes(4.0)
    assert b4 > b2
    assert b2 == int(np.ceil(mod.EXPERT_PARAMS * 2.0 / 8)) + (2 * 512 + 2048) * 4


def test_stratified_probe_rows_deterministic_and_within_bounds():
    rows = list(range(200))
    dom = ["english" if i < 100 else "math" for i in range(200)]
    a = mod.stratified_probe_rows(rows, dom, 40, 5)
    b = mod.stratified_probe_rows(rows, dom, 40, 5)
    assert list(a) == list(b)
    assert len(a) <= 40 and len(set(a)) == len(a)
    assert any(r >= 100 for r in a)
