#!/usr/bin/env python3
"""Bounded exact-marginal binary assignment diagnostic on real PLE rows and Gram blocks."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "experiments" / "phase5" / "ple_compensation"))
sys.path.insert(0, str(ROOT / "experiments" / "phase6" / "ple_sensitive_coding"))

from phase5_common import WIDTH
from phase6_common import HEADS, RESULTS as P6_RESULTS, bf16_bits_to_float, bf16_round_np, head_rows, load_random_rows

OUT = ROOT / "results" / "phase7" / "ple_variable_rate"
ROWS_PER_HEAD = 256


def weighted_objective(x: np.ndarray, q: np.ndarray, a: np.ndarray, h: np.ndarray) -> np.ndarray:
    e = x - a[:, None] * q
    return np.sum((e @ h) * e, axis=1)


def optimize_assignment(x32: np.ndarray, h32: np.ndarray, sweeps: int) -> dict:
    x = x32.astype(np.float64)
    h = h32.astype(np.float64)
    q0 = np.where(x >= 0.0, 1.0, -1.0)
    # Weighted least-squares scale for the initial binary assignment, then exact deployment BF16 rounding.
    qhx = np.sum((q0 @ h) * x, axis=1)
    qhq = np.sum((q0 @ h) * q0, axis=1)
    a64 = np.maximum(qhx / np.maximum(qhq, 1e-30), 1e-12)
    a = bf16_round_np(a64.astype(np.float32)).astype(np.float64)
    q = q0.copy()
    e = x - a[:, None] * q
    e0 = e.copy()
    obj0 = np.sum((e0 @ h) * e0, axis=1)
    l20 = np.sum(e0 * e0, axis=1)
    checkpoints = {}
    for sweep in range(1, sweeps + 1):
        for j in range(WIDTH):
            # e changes by 2*a*q_j in coordinate j when q_j flips.
            he = e @ h[:, j]
            delta = 2.0 * a * q[:, j]
            delta_l = 2.0 * delta * he + delta * delta * h[j, j]
            accept = delta_l < 0.0
            if np.any(accept):
                q[accept, j] *= -1.0
                e[accept, j] += delta[accept]
        obj = np.sum((e @ h) * e, axis=1)
        l2 = np.sum(e * e, axis=1)
        checkpoints[str(sweep)] = {
            "weighted_objective_mean": float(obj.mean()),
            "weighted_objective_rel_improvement": float(1.0 - obj.mean() / obj0.mean()),
            "unweighted_l2_mean": float(l2.mean()),
            "unweighted_l2_rel_improvement": float(1.0 - l2.mean() / l20.mean()),
            "flip_count_mean": float(np.mean(q != q0)),
            "bf16_scale_mean": float(a.mean()),
        }
    return {
        "baseline": {
            "weighted_objective_mean": float(obj0.mean()),
            "unweighted_l2_mean": float(l20.mean()),
            "scale_rule": "weighted least-squares scale for sign(x), rounded to BF16; scale frozen during flips",
        },
        "checkpoints": checkpoints,
    }


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    zg = np.load(P6_RESULTS / "GRAM_BLOCKS.npz") if (P6_RESULTS / "GRAM_BLOCKS.npz").exists() else np.load(OUT / "GRAM_BLOCKS.npz")
    blocks = zg["within_head_blocks"].astype(np.float32)
    _ids, rows = load_random_rows()
    per_head = head_rows(rows)
    result = {"evidence": "MEASURED(bounded diagnostic on real original PLE rows and exact per-head projection Gram blocks)", "rows_per_head": ROWS_PER_HEAD, "heads": {}, "sweeps_requested": [1, 5]}
    for h in range(HEADS):
        x = per_head[h][:ROWS_PER_HEAD].astype(np.float32)
        r = optimize_assignment(x, blocks[h], 5)
        result["heads"][str(h)] = r
    agg = {"baseline_weighted": 0.0, "baseline_l2": 0.0, "1": {"weighted": 0.0, "l2": 0.0}, "5": {"weighted": 0.0, "l2": 0.0}}
    n = 0
    for r in result["heads"].values():
        n += ROWS_PER_HEAD
        agg["baseline_weighted"] += r["baseline"]["weighted_objective_mean"] * ROWS_PER_HEAD
        agg["baseline_l2"] += r["baseline"]["unweighted_l2_mean"] * ROWS_PER_HEAD
        for k in ("1", "5"):
            agg[k]["weighted"] += r["checkpoints"][k]["weighted_objective_mean"] * ROWS_PER_HEAD
            agg[k]["l2"] += r["checkpoints"][k]["unweighted_l2_mean"] * ROWS_PER_HEAD
    for key in ("baseline_weighted", "baseline_l2"):
        agg[key] /= n
    for k in ("1", "5"):
        agg[k]["weighted"] /= n
        agg[k]["l2"] /= n
    pooled = {
        "sweep1_weighted_rel_improvement": 1.0 - agg["1"]["weighted"] / agg["baseline_weighted"],
        "sweep5_weighted_rel_improvement": 1.0 - agg["5"]["weighted"] / agg["baseline_weighted"],
        "sweep1_unweighted_l2_rel_improvement": 1.0 - agg["1"]["l2"] / agg["baseline_l2"],
        "sweep5_unweighted_l2_rel_improvement": 1.0 - agg["5"]["l2"] / agg["baseline_l2"],
        "materiality_threshold_predeclared": 0.05,
    }
    # Closure is keyed to positive unweighted row-L2 gain: the weighted objective is trivially
    # guaranteed to decrease when it is the exact flip objective, so a weighted-only decrease is
    # not evidence of a deployable reconstruction improvement.
    pooled["weighted_objective_tradeoff_significant"] = bool(pooled["sweep5_weighted_rel_improvement"] >= 0.05)
    pooled["close_as_insignificant"] = bool(pooled["sweep5_unweighted_l2_rel_improvement"] < 0.05)
    result["pooled"] = pooled
    result["wall_time_s"] = time.time() - t0
    (OUT / "BINARY_ASSIGNMENT_DIAGNOSTIC.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"event": "binary_assignment_diagnostic_complete", **pooled, "wall_time_s": result["wall_time_s"]}))


if __name__ == "__main__":
    main()
