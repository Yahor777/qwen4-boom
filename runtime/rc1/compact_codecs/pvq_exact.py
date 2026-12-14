"""Metric-aware exact PVQ encoding kernels reused for Phase13 diagnostics.

Copied semantically from Agent3 PR42/Phase10 implementation; kept separate here so the
integration branch does not merge or rewrite the Agent3 branch.
"""

from __future__ import annotations

import numpy as np

try:
    from .ple_constants import bf16_round_np
except ImportError:  # direct script execution
    from ple_constants import bf16_round_np

TOL = 1e-12


def rms_scale(x: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(np.asarray(x, dtype=np.float64) ** 2, axis=1) + 1e-30)


def mahalanobis_assign(xb: np.ndarray, centers: np.ndarray, gb: np.ndarray) -> np.ndarray:
    c = centers.astype(np.float64)
    vals = xb @ gb @ c.T - 0.5 * np.sum((c @ gb) * c, axis=1)[None, :]
    return np.argmax(vals, axis=1)


def initial_assign(y: np.ndarray, codebooks: np.ndarray, g: np.ndarray, block: int) -> tuple[np.ndarray, np.ndarray]:
    nb = y.shape[1] // block
    q = np.zeros_like(y)
    assignment = np.zeros((len(y), nb), dtype=np.int32)
    for b in range(nb):
        sl = slice(b * block, (b + 1) * block)
        gb = g[sl, sl]
        a = mahalanobis_assign(y[:, sl], codebooks[b].astype(np.float64), gb)
        assignment[:, b] = a
        q[:, sl] = codebooks[b][a]
    return q, assignment


def exact_block_cd(y: np.ndarray, codebooks: np.ndarray, assignment: np.ndarray, g: np.ndarray, block: int, sweeps: int = 2) -> tuple[np.ndarray, np.ndarray, dict]:
    nb = y.shape[1] // block
    q = np.zeros_like(y)
    for b in range(nb):
        sl = slice(b * block, (b + 1) * block)
        q[:, sl] = codebooks[b][assignment[:, b]]
    cg_cache = []
    quad_cache = []
    for b in range(nb):
        sl = slice(b * block, (b + 1) * block)
        gb = g[sl, sl]
        c = codebooks[b].astype(np.float64)
        cgc = c @ gb @ c.T
        cg_cache.append(cgc)
        quad_cache.append(np.diag(cgc).copy())
    changes_by_sweep = []
    for _sweep in range(sweeps):
        r = q - y
        u = r @ g.T
        changes = 0
        for b in range(nb):
            sl = slice(b * block, (b + 1) * block)
            gb = g[sl, sl]
            c = codebooks[b].astype(np.float64)
            cur = q[:, sl]
            ub = u[:, sl]
            cgc = cg_cache[b]
            cur_idx = assignment[:, b]
            interaction = cgc[:, cur_idx].T
            score = ub @ c.T - interaction + 0.5 * quad_cache[b][None, :]
            best = np.argmin(score, axis=1)
            chosen = c[best]
            dd = chosen - cur
            delta = 2.0 * np.sum(dd * ub, axis=1) + np.sum((dd @ gb) * dd, axis=1)
            m = (best != cur_idx) & (delta < -TOL)
            if np.any(m):
                q[m, sl] = chosen[m]
                r[m, sl] += dd[m]
                u[m] += dd[m] @ g[sl, :]
                assignment[m, b] = best[m]
                changes += int(np.sum(m))
        changes_by_sweep.append(changes)
        if changes == 0:
            break
    return q, assignment, {"changes_by_sweep": changes_by_sweep}


def exact_scale_index(x: np.ndarray, shape: np.ndarray, g: np.ndarray, cb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exhaustive scale search under the deployed BF16 rounding semantics."""
    x64 = x.astype(np.float64)
    shape32 = shape.astype(np.float32)
    vals = np.empty((len(x64), len(cb)), dtype=np.float64)
    for j, sc in enumerate(cb.astype(np.float32)):
        q = bf16_round_np(sc * shape32).astype(np.float64)
        r = q - x64
        vals[:, j] = np.sum((r @ g) * r, axis=1)
    idx = np.argmin(vals, axis=1)
    return idx.astype(np.uint8), cb[idx].astype(np.float64)
