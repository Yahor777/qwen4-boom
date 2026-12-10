#!/usr/bin/env python3
"""Experiment 1: direct value-metric binary sign/scale coding for physical PLE rows."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "experiments" / "phase9" / "context_gated_ple"))
sys.path.insert(0, str(ROOT / "experiments" / "phase5" / "ple_compensation"))
sys.path.insert(0, str(ROOT / "experiments" / "phase8" / "ple_deployment"))

from analyze_representation import kmeans_1d  # noqa: E402
from phase5_common import SCALAR_LLOYD_CENTERS, bf16_round_np  # noqa: E402
from phase9_common import HEADS, OUT as P9_OUT, WIDTH, splitmix64  # noqa: E402
from runtime_reference import scalar_scale  # noqa: E402
from phase10_common import (  # noqa: E402
    BASE_BYTES_PER_ROW,
    OUT,
    collect_teacher_rows,
    gram_blocks,
    json_dump,
    objective_rows,
    pack_signs,
    rel_rows,
    value_metrics,
    write_csv,
)

TOL = 1e-11
LAMBDAS = (0.01, 0.03, 0.1)


def signs_of(x: np.ndarray) -> np.ndarray:
    s = np.sign(x).astype(np.float64)
    s[s == 0] = 1.0
    return s


def objective(x: np.ndarray, s: np.ndarray, a: np.ndarray, g: np.ndarray) -> np.ndarray:
    return objective_rows(x, a[:, None] * s, g)


def optimal_scale(x: np.ndarray, s: np.ndarray, g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gx = x @ g.T
    num = np.sum(s * gx, axis=1)
    sg = s @ g.T
    den = np.sum(sg * s, axis=1)
    s = s.copy()
    neg = num < 0
    if np.any(neg):
        s[neg] *= -1.0
        num[neg] *= -1.0
    safe = den > 1e-24
    a = np.zeros(len(x), dtype=np.float64)
    a[safe] = num[safe] / den[safe]
    if np.any(~safe):
        a[~safe] = np.sum(s[~safe] * x[~safe], axis=1) / WIDTH
    return a.astype(np.float64), s


def cd_fixed_scale(x: np.ndarray, g: np.ndarray, a: np.ndarray, s: np.ndarray, tol: float = TOL) -> tuple[np.ndarray, int]:
    """One exact Gauss-Seidel sign sweep for q=a*s under fixed positive scale."""
    s = s.copy()
    r = a[:, None] * s - x
    u = r @ g.T
    flips = 0
    for i in range(WIDTH):
        d = -2.0 * a * s[:, i]
        delta = 2.0 * d * u[:, i] + d * d * g[i, i]
        m = delta < -tol
        if np.any(m):
            idx = np.nonzero(m)[0]
            dd = d[idx]
            r[idx, i] += dd
            u[idx] += dd[:, None] * g[:, i]
            s[idx, i] *= -1.0
            flips += len(idx)
    return s, flips


def optimize_continuous(x: np.ndarray, g: np.ndarray, inits: list[np.ndarray], rounds: int = 4) -> dict:
    best_s = np.empty_like(inits[0], dtype=np.float64)
    best_a = np.zeros(len(x), dtype=np.float64)
    best_obj = np.full(len(x), np.inf)
    winner = np.zeros(len(x), dtype=np.int8)
    total_flips = np.zeros(len(inits), dtype=np.int64)
    for init_i, init in enumerate(inits):
        a, s = optimal_scale(x, init, g)
        last = np.inf
        for _round in range(rounds):
            s, flips = cd_fixed_scale(x, g, a, s)
            total_flips[init_i] += flips
            a, s = optimal_scale(x, s, g)
            cur = objective(x, s, a, g)
            m = cur < best_obj
            best_obj[m] = cur[m]
            best_s[m] = s[m]
            best_a[m] = a[m]
            winner[m] = init_i
            mean_obj = float(np.mean(cur))
            if abs(last - mean_obj) <= 1e-10 * max(1.0, abs(mean_obj)) and flips == 0:
                break
            last = mean_obj
    return {"signs": best_s, "scale": best_a, "objective": best_obj, "winner": winner, "flips_by_init": total_flips}


def exact_scale_index(x: np.ndarray, s: np.ndarray, g: np.ndarray, cb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cb = cb.astype(np.float64)
    gx = x @ g.T
    xgx = np.sum(x * gx, axis=1)
    num = np.sum(s * gx, axis=1)
    sg = s @ g.T
    den = np.sum(sg * s, axis=1)
    vals = xgx[:, None] - 2.0 * num[:, None] * cb[None, :] + den[:, None] * cb[None, :] ** 2
    idx = np.argmin(vals, axis=1)
    return idx.astype(np.uint8), cb[idx]


def optimize_discrete(x: np.ndarray, g: np.ndarray, cb: np.ndarray, inits: list[np.ndarray], rounds: int = 4) -> dict:
    best_s = np.empty_like(inits[0], dtype=np.float64)
    best_idx = np.zeros(len(x), dtype=np.uint8)
    best_a = np.zeros(len(x), dtype=np.float64)
    best_obj = np.full(len(x), np.inf)
    winner = np.zeros(len(x), dtype=np.int8)
    total_flips = np.zeros(len(inits), dtype=np.int64)
    for init_i, init in enumerate(inits):
        idx, a = exact_scale_index(x, init, g, cb)
        s = init.copy()
        last = np.inf
        for _round in range(rounds):
            s, flips = cd_fixed_scale(x, g, a, s)
            total_flips[init_i] += flips
            idx, a = exact_scale_index(x, s, g, cb)
            cur = objective(x, s, a, g)
            m = cur < best_obj
            best_obj[m] = cur[m]
            best_s[m] = s[m]
            best_idx[m] = idx[m]
            best_a[m] = a[m]
            winner[m] = init_i
            mean_obj = float(np.mean(cur))
            if abs(last - mean_obj) <= 1e-10 * max(1.0, abs(mean_obj)) and flips == 0:
                break
            last = mean_obj
    return {"signs": best_s, "scale": best_a, "scale_index": best_idx, "objective": best_obj, "winner": winner, "flips_by_init": total_flips}


def deterministic_inits(x: np.ndarray, ids: np.ndarray, g: np.ndarray) -> tuple[list[np.ndarray], list[str]]:
    s0 = signs_of(x)
    gx_sign = signs_of(x @ g.T)
    coords = np.arange(WIDTH, dtype=np.uint64)[None, :]
    seed = (ids.astype(np.uint64)[:, None] * np.uint64(0x9E3779B97F4A7C15) + coords + np.uint64(0xD1B54A32D192ED03))
    rnd = np.where(splitmix64(seed) < 0.5, -1.0, 1.0)
    return [s0, gx_sign, rnd], ["original_sign", "metric_projection_sign", "splitmix_random"]


def verify_coordinate_update(x: np.ndarray, g: np.ndarray, rng_seed: int = 20261210) -> dict:
    rng = np.random.default_rng(rng_seed)
    n = min(32, len(x))
    idx = rng.choice(len(x), size=n, replace=False)
    max_abs = 0.0
    max_rel = 0.0
    for ri in idx:
        s = signs_of(x[ri:ri + 1])
        a, s = optimal_scale(x[ri:ri + 1], s, g)
        r = a[:, None] * s - x[ri:ri + 1]
        u = r @ g.T
        i = int(rng.integers(0, WIDTH))
        d = float(-2.0 * a[0] * s[0, i])
        pred = float(2.0 * d * u[0, i] + d * d * g[i, i])
        q0 = a[:, None] * s
        s2 = s.copy(); s2[0, i] *= -1.0
        q1 = a[:, None] * s2
        actual = float(objective_rows(x[ri:ri + 1], q1, g)[0] - objective_rows(x[ri:ri + 1], q0, g)[0])
        err = abs(actual - pred)
        max_abs = max(max_abs, err)
        max_rel = max(max_rel, err / max(1e-30, abs(actual)))
    return {"rows_checked": int(n), "max_abs_error": float(max_abs), "max_rel_error": float(max_rel)}


def canonical_scalar1(x: np.ndarray) -> np.ndarray:
    sc = scalar_scale(x)
    centers = SCALAR_LLOYD_CENTERS[1]
    boundary = (centers[0] + centers[1]) / 2.0
    idx = (x.astype(np.float32) / sc >= boundary).astype(np.int64)
    return bf16_round_np(centers[idx].astype(np.float32) * sc.astype(np.float32))


def nearest_log_scale(scales: np.ndarray, cb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lc = np.log2(cb.astype(np.float64))
    vals = np.log2(np.maximum(scales.astype(np.float64), 1e-300))
    idx = np.argmin((vals[:, None] - lc[None, :]) ** 2, axis=1)
    return idx.astype(np.uint8), cb[idx].astype(np.float64)


def fit_log_codebook(scales: np.ndarray) -> np.ndarray:
    centers = kmeans_1d(np.log2(np.maximum(scales.astype(np.float64), 1e-300)), 256)
    return bf16_round_np((2.0 ** centers).astype(np.float32)).astype(np.float32)


def aggregate_row_metrics(rows: dict, grams: dict, variant_rows: list[dict], name: str, q: np.ndarray, evidence: str, bytes_per_row: float, scale_bytes: int, extra: dict | None = None) -> None:
    ids = rows["ids"]
    xall = rows["values"].astype(np.float64)
    cal = rows["cal_counts"] > 0
    val = rows["val_counts"] > 0
    unseen = val & (~cal)
    seen = val & cal
    for h in range(HEADS):
        hm = rows["heads"] == h
        if not np.any(hm):
            continue
        sl = slice(h * WIDTH, (h + 1) * WIDTH)
        vb = grams["value_proj"][:, sl]
        for split, mask in [
            ("all_unique", hm),
            ("validation_seen_in_calibration", hm & seen),
            ("validation_unseen_in_calibration", hm & unseen),
        ]:
            if not np.any(mask):
                continue
            x = xall[mask]; qq = q[mask].astype(np.float64)
            vm = value_metrics(x, qq, vb)
            obj = objective_rows(x, qq, grams["value"][h])
            denom = objective_rows(x, np.zeros_like(x), grams["value"][h]) + 1e-30
            rec = {
                "variant": name,
                "head": h,
                "split": split,
                "rows": int(np.sum(mask)),
                "bytes_per_row": bytes_per_row,
                "scale_bytes_per_row": scale_bytes,
                "row_rel_l2_mean": float(np.mean(rel_rows(x, qq))),
                "row_rel_l2_p90": float(np.percentile(rel_rows(x, qq), 90)),
                "value_rel_l2_mean": float(np.mean(vm["value_rel_l2"])),
                "value_rel_l2_p90": float(np.percentile(vm["value_rel_l2"], 90)),
                "value_rel_l2_p99": float(np.percentile(vm["value_rel_l2"], 99)),
                "value_cosine_mean": float(np.mean(vm["value_cosine"])),
                "value_objective_rel_mean": float(np.mean(obj / denom)),
                "value_objective_rel_p90": float(np.percentile(obj / denom, 90)),
                "evidence": evidence,
            }
            if extra:
                rec.update(extra)
            variant_rows.append(rec)


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = collect_teacher_rows()
    grams = gram_blocks()
    ids = rows["ids"]
    xall = rows["values"].astype(np.float64)
    n = len(ids)

    canonical = np.empty_like(xall, dtype=np.float32)
    euclid_signs = np.empty_like(xall)
    euclid_scale = np.zeros(n)
    metric_fixed_scale = np.zeros(n)
    metric_cont_signs = np.empty_like(xall)
    metric_cont_scale = np.zeros(n)
    metric_cont_obj = np.zeros(n)
    winners = np.zeros(n, dtype=np.int8)
    flips_total = np.zeros(3, dtype=np.int64)
    diag_scale = np.zeros(n)
    brute = []

    for h in range(HEADS):
        mask = rows["heads"] == h
        x = xall[mask]
        g = grams["value"][h]
        canonical[mask] = canonical_scalar1(x)
        s0 = signs_of(x)
        euclid_signs[mask] = s0
        euclid_scale[mask] = np.sum(s0 * x, axis=1) / WIDTH
        metric_fixed_scale[mask], _ = optimal_scale(x, s0, g)
        gd = np.diag(np.diag(g)).copy()
        diag_scale[mask], _ = optimal_scale(x, s0, gd)
        inits, _names = deterministic_inits(x, ids[mask], g)
        opt = optimize_continuous(x, g, inits)
        metric_cont_signs[mask] = opt["signs"]
        metric_cont_scale[mask] = opt["scale"]
        metric_cont_obj[mask] = opt["objective"]
        winners[mask] = opt["winner"]
        flips_total += opt["flips_by_init"]
        brute.append({"head": h, **verify_coordinate_update(x[: min(len(x), 512)], g)})

    # Calibration-only scale codebooks.  Phase9's existing codebook is also evaluated as a control.
    cal_mask = rows["cal_counts"] > 0
    metric_cb = np.zeros((HEADS, 256), dtype=np.float32)
    euclid_cb = np.zeros((HEADS, 256), dtype=np.float32)
    for h in range(HEADS):
        hm = (rows["heads"] == h) & cal_mask
        metric_cb[h] = fit_log_codebook(metric_cont_scale[hm])
        euclid_cb[h] = fit_log_codebook(euclid_scale[hm])
    phase9_cb = np.load(P9_OUT / "SCALE_CODEBOOKS.npz")["codebook"].astype(np.float32)

    # Deployable discrete variants: exact metric scale selection, alternating with sign coordinate descent.
    disc_metric = {"signs": np.empty_like(xall), "scale": np.zeros(n), "scale_index": np.zeros(n, dtype=np.uint8), "objective": np.zeros(n)}
    disc_phase9 = {"signs": np.empty_like(xall), "scale": np.zeros(n), "scale_index": np.zeros(n, dtype=np.uint8), "objective": np.zeros(n)}
    for h in range(HEADS):
        mask = rows["heads"] == h
        x = xall[mask]
        g = grams["value"][h]
        inits, _ = deterministic_inits(x, ids[mask], g)
        for target, cb in ((disc_metric, metric_cb[h]), (disc_phase9, phase9_cb[h])):
            opt = optimize_discrete(x, g, cb, inits)
            for k in target:
                if k in opt:
                    target[k][mask] = opt[k]

    # Euclidean equal-byte control with its own calibration-only scale codebook.
    euclid_idx = np.zeros(n, dtype=np.uint8)
    euclid_cb_scale = np.zeros(n)
    for h in range(HEADS):
        mask = rows["heads"] == h
        idx, sc = exact_scale_index(xall[mask], euclid_signs[mask], np.eye(WIDTH), euclid_cb[h])
        euclid_idx[mask] = idx
        euclid_cb_scale[mask] = sc

    # Joint value+small-key candidates are optimized continuously here; lambda selection is
    # performed on calibration-only functional evaluation in the downstream script.
    joint = {}
    for lam in LAMBDAS:
        cur = {"signs": np.empty_like(xall), "scale": np.zeros(n), "objective": np.zeros(n)}
        for h in range(HEADS):
            mask = rows["heads"] == h
            x = xall[mask]
            g = grams["joint_scaled"][lam][h]
            inits, _ = deterministic_inits(x, ids[mask], g)
            opt = optimize_continuous(x, g, inits, rounds=3)
            cur["signs"][mask] = opt["signs"]
            cur["scale"][mask] = opt["scale"]
            cur["objective"][mask] = opt["objective"]
        joint[str(lam)] = cur

    np.savez_compressed(
        OUT / "BINARY_CODES.npz",
        row_id=ids,
        head=rows["heads"],
        calibration_count=rows["cal_counts"],
        validation_count=rows["val_counts"],
        metric_continuous_signs_packed=pack_signs(metric_cont_signs),
        metric_continuous_scale=metric_cont_scale.astype(np.float32),
        metric_discrete_signs_packed=pack_signs(disc_metric["signs"]),
        metric_discrete_scale_index=disc_metric["scale_index"],
        metric_discrete_scale=disc_metric["scale"].astype(np.float32),
        phase9cb_discrete_signs_packed=pack_signs(disc_phase9["signs"]),
        phase9cb_discrete_scale_index=disc_phase9["scale_index"],
        euclidean_signs_packed=pack_signs(euclid_signs),
        euclidean_scale=euclid_scale.astype(np.float32),
        euclidean_scale_index=euclid_idx,
        metric_scale_codebooks=np.stack(metric_cb),
        euclidean_scale_codebooks=np.stack(euclid_cb),
        **{f"joint_lambda_{str(lam).replace('.', 'p')}_signs_packed": pack_signs(joint[str(lam)]["signs"]) for lam in LAMBDAS},
        **{f"joint_lambda_{str(lam).replace('.', 'p')}_scale": joint[str(lam)]["scale"].astype(np.float32) for lam in LAMBDAS},
    )
    np.savez_compressed(OUT / "METRIC_SCALE_CODEBOOKS.npz", metric=np.stack(metric_cb), euclidean=np.stack(euclid_cb), phase9_existing=phase9_cb)

    # Aggregated unique-row metrics. Continuous-scale variants are diagnostic oracles;
    # one-byte-scale-index variants are deployable-format candidates.
    out_rows = []
    q_can = canonical.astype(np.float64)
    aggregate_row_metrics(rows, grams, out_rows, "A_canonical_scalar1_bf16_scale", q_can, "MEASURED diagnostic canonical reference; 18B original layout, not symmetric sign-only family", 18.0, 2)
    canonical_compact = np.empty_like(xall)
    for h in range(HEADS):
        mask = rows["heads"] == h
        sc = scalar_scale(xall[mask]).reshape(-1)
        _idx, cbsc = nearest_log_scale(sc, phase9_cb[h])
        centers = SCALAR_LLOYD_CENTERS[1]
        boundary = (centers[0] + centers[1]) / 2.0
        bits = (xall[mask] / sc[:, None] >= boundary).astype(np.int64)
        canonical_compact[mask] = bf16_round_np(centers[bits].astype(np.float32) * cbsc[:, None].astype(np.float32))
    aggregate_row_metrics(rows, grams, out_rows, "A2_canonical_scalar1_phase9_scale_index", canonical_compact, "MEASURED equal-byte canonical compact control", 17.0, 1)

    q_b = euclid_scale[:, None] * euclid_signs
    aggregate_row_metrics(rows, grams, out_rows, "B_euclidean_sign_continuous_scale", q_b, "MEASURED diagnostic continuous-scale oracle; not serialized", 17.0, 1)
    q_bcb = euclid_cb_scale[:, None] * euclid_signs
    aggregate_row_metrics(rows, grams, out_rows, "B2_euclidean_sign_scale_index", q_bcb, "MEASURED deployable-format equal-byte optimized scalar control", 17.0, 1)
    q_c = metric_fixed_scale[:, None] * signs_of(xall)
    aggregate_row_metrics(rows, grams, out_rows, "C_value_metric_scale_original_signs", q_c, "MEASURED diagnostic continuous-scale oracle; original signs", 17.0, 1)
    q_d = metric_cont_scale[:, None] * metric_cont_signs
    aggregate_row_metrics(rows, grams, out_rows, "D_value_metric_cd_signs_continuous_scale", q_d, "MEASURED diagnostic continuous-scale oracle; coordinate descent not global-optimal", 17.0, 1)
    q_diag = diag_scale[:, None] * signs_of(xall)
    aggregate_row_metrics(rows, grams, out_rows, "D0_diagonal_gram_control_original_signs", q_diag, "MEASURED diagnostic diagonal-Gram control", 17.0, 1)
    q_e = disc_metric["scale"][:, None] * disc_metric["signs"]
    aggregate_row_metrics(rows, grams, out_rows, "E_value_metric_cd_signs_metric_scale_index", q_e, "MEASURED deployable-format candidate; exact 16 sign bytes +1 scale-index byte", 17.0, 1, extra={"init_winner_mode": int(np.bincount(winners, minlength=3).argmax())})
    q_e9 = disc_phase9["scale"][:, None] * disc_phase9["signs"]
    aggregate_row_metrics(rows, grams, out_rows, "E2_value_metric_cd_signs_phase9_scale_index", q_e9, "MEASURED deployable-format control using pre-existing Phase9 scale codebook", 17.0, 1)
    for lam in LAMBDAS:
        cur = joint[str(lam)]
        qj = cur["scale"][:, None] * cur["signs"]
        aggregate_row_metrics(rows, grams, out_rows, f"F_joint_value_key_lambda{lam}_continuous", qj, "MEASURED diagnostic joint-metric oracle; lambda tuned/selected only on calibration in downstream evaluation", 17.0, 1)

    write_csv(OUT / "BINARY_METRIC_OPTIMIZATION.csv", out_rows)

    scale_rows = []
    for h in range(HEADS):
        hm = rows["heads"] == h
        for cbname, cb in (("metric_fit_log256", metric_cb[h]), ("euclidean_fit_log256", euclid_cb[h]), ("phase9_existing_log256", phase9_cb[h])):
            source = metric_cont_scale if cbname.startswith("metric") else euclid_scale
            idx, qsc = nearest_log_scale(source[hm], cb)
            rel = np.abs(qsc - source[hm]) / (source[hm] + 1e-30)
            scale_rows.append({
                "head": h,
                "codebook": cbname,
                "source_scale": "metric_continuous" if cbname.startswith("metric") else "euclidean_continuous",
                "entries": 256,
                "bytes_per_head": 512,
                "mean_scale_rel_error": float(np.mean(rel)),
                "p90_scale_rel_error": float(np.percentile(rel, 90)),
                "max_scale_rel_error": float(np.max(rel)),
                "calibration_rows_used_for_fit": int(np.sum(hm & cal_mask)) if not cbname.startswith("phase9") else 0,
                "evidence": "MEASURED bounded unique rows; metric/euclidean codebooks fitted only on rows observed in calibration",
            })
    write_csv(OUT / "SCALE_CODEBOOK_OPTIMA.csv", scale_rows)

    json_dump(OUT / "BINARY_OPTIMIZATION_AUDIT.json", {
        "unique_rows": n,
        "duplicate_value_mismatches": rows["duplicate_value_mismatches"],
        "coordinate_update_bruteforce": brute,
        "flips_by_initialization": [int(x) for x in flips_total],
        "winner_histogram": [int(x) for x in np.bincount(winners, minlength=3)],
        "wall_time_s": time.time() - t0,
        "sign_packing": "coefficient i is bit i%8 of byte i//8, bit=1 means +1; row order sorted row_id",
        "finite_precision": "objective and coordinate updates float64; decoded row payload is BF16 scale/sign representation where stated",
        "optimality_warning": "coordinate descent is local and not a global optimum proof",
    })
    print({"event": "phase10_binary_metric_optimization", "rows": len(out_rows), "wall_time_s": time.time() - t0})


if __name__ == "__main__":
    main()
