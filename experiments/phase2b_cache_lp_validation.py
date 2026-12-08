#!/usr/bin/env python3
"""Small synthetic validation of the fractional cache LP relaxation."""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix, csr_matrix


def intervals(stream, sizes):
    pos = {}
    for i, x in enumerate(stream):
        pos.setdefault(x, []).append(i)
    out = []
    for x, ps in pos.items():
        for a, b in zip(ps, ps[1:]):
            out.append((a, b, sizes[x], x))
    return out


def solve(stream, sizes, cap):
    iv = intervals(stream, sizes)
    nt = len(stream)
    nv = len(iv)
    a = lil_matrix((nt, nv))
    for j, (s, e, sz, _) in enumerate(iv):
        for t in range(s, e):
            a[t, j] = sz
    a = csr_matrix(a)
    c = -np.array([x[2] for x in iv], dtype=float)
    lp = linprog(c, A_ub=a, b_ub=np.full(ntime if False else nt, float(cap)), bounds=[(0, 1)] * nv, method="highs")
    best = 0
    best_mask = None
    for mask in range(1 << nv):
        z = np.array([(mask >> j) & 1 for j in range(nv)], dtype=float)
        if np.all(a @ z <= cap + 1e-9):
            val = float(-c @ z)
            if val > best:
                best = val
                best_mask = z
    return {"lp": float(-lp.fun), "integer_offline_optimum": float(best), "intervals": nv, "lp_integral_gap": float(-lp.fun - best), "lp_success": bool(lp.success)}


def main():
    # Hand-built small variable-size trace with nontrivial reuse and contention.
    sizes = {"a": 3, "b": 2, "c": 1, "d": 4, "e": 2}
    stream = list("abcadbecaebdac")
    res = solve(stream, sizes, 4)
    res["stream"] = "".join(stream)
    res["sizes"] = sizes
    res["capacity_units"] = 4
    res["interpretation"] = "LP must upper-bound the exhaustive integral offline interval solution; gap >= 0 is expected because fractional caching is a relaxation"
    out = Path("results/phase2b/cache_lp_small_validation.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
