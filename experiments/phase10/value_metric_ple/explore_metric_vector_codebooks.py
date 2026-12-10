#!/usr/bin/env python3
"""Experiment 2: small product vector codebooks assigned in the direct value metric."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "experiments" / "phase9" / "context_gated_ple"))
sys.path.insert(0, str(ROOT / "experiments" / "phase5" / "ple_compensation"))

from analyze_representation import kmeans_1d  # noqa: E402
from phase5_common import bf16_round_np  # noqa: E402
from phase9_common import HEADS, WIDTH  # noqa: E402
from phase10_common import OUT, collect_teacher_rows, gram_blocks, json_dump, objective_rows, rel_rows, value_metrics, write_csv  # noqa: E402

TOL = 1e-11
CONFIGS = [
    {"name": "pvq_b8_k256_exact_fullgram", "block": 8, "k": 256, "exact": True},
    {"name": "pvq_b4_k16_exact_fullgram", "block": 4, "k": 16, "exact": True},
    {"name": "pvq_b8_k64_exact_fullgram", "block": 8, "k": 64, "exact": True},
    {"name": "pvq_b8_k256_blockdiag_control", "block": 8, "k": 256, "exact": False},
]


def fit_log_codebook(scales: np.ndarray) -> np.ndarray:
    centers = kmeans_1d(np.log2(np.maximum(scales.astype(np.float64), 1e-300)), 256)
    return bf16_round_np((2.0 ** centers).astype(np.float32)).astype(np.float32)


def rms_scale(x: np.ndarray) -> np.ndarray:
    return np.sqrt(np.sum(x * x, axis=1) / WIDTH) + 1e-20


def mahalanobis_assign(xb: np.ndarray, centers: np.ndarray, gb: np.ndarray) -> np.ndarray:
    xg = xb @ gb
    cg = centers @ gb
    d = np.sum(xg * xb, axis=1)[:, None] - 2.0 * xg @ centers.T + np.sum(cg * centers, axis=1)[None, :]
    return np.argmin(d, axis=1)


def kmeans_mahalanobis(x: np.ndarray, centers0: np.ndarray, gb: np.ndarray, iters: int = 20) -> np.ndarray:
    centers = centers0.astype(np.float64).copy()
    for _ in range(iters):
        a = mahalanobis_assign(x, centers, gb)
        new = centers.copy()
        for k in range(len(centers)):
            m = a == k
            if np.any(m):
                new[k] = x[m].mean(axis=0)
            else:
                # deterministic reseed from the worst represented training point
                dcur = np.sum(((x - centers[a]) @ gb) * (x - centers[a]), axis=1)
                new[k] = x[int(np.argmax(dcur))]
        if np.max(np.abs(new - centers)) < 1e-9:
            break
        centers = new
    return centers


def train_product_codebooks(x: np.ndarray, block: int, k: int, g: np.ndarray) -> np.ndarray:
    nb = WIDTH // block
    rng_order = np.argsort(np.sum(x * x, axis=1))
    out = []
    for b in range(nb):
        sl = slice(b * block, (b + 1) * block)
        xb = x[:, sl]
        # deterministic spread over norm-sorted rows; bounded training data are small
        idx = rng_order[np.linspace(0, len(x) - 1, k).astype(np.int64)]
        c0 = xb[idx]
        gb = g[sl, sl]
        out.append(kmeans_mahalanobis(xb, c0, gb))
    return bf16_round_np(np.stack(out).astype(np.float32)).astype(np.float32)


def initial_assign(y: np.ndarray, codebooks: np.ndarray, g: np.ndarray, block: int) -> tuple[np.ndarray, np.ndarray]:
    nb = WIDTH // block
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
    nb = WIDTH // block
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
            # candidate score c^T u - c^T G cur + 0.5 c^T G c; constants independent of candidate omitted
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


def continuous_scale_for_shape(x: np.ndarray, shape: np.ndarray, g: np.ndarray) -> np.ndarray:
    num = np.sum((shape @ g) * x, axis=1)
    den = np.sum((shape @ g) * shape, axis=1)
    return num / np.maximum(den, 1e-24)


def exact_scale_index(x: np.ndarray, shape: np.ndarray, g: np.ndarray, cb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact exhaustive scale-index search under the deployed BF16 decode.

    PVQ shape entries are arbitrary BF16 values, so scale*shape is rounded again at decode time.
    Ranking scales by the unrounded product can select the wrong index; evaluate the actual decoded
    row for every one of the 256 scale entries instead.
    """
    x64 = x.astype(np.float64)
    shape32 = shape.astype(np.float32)
    vals = np.empty((len(x64), len(cb)), dtype=np.float64)
    for j, sc in enumerate(cb.astype(np.float32)):
        q = bf16_round_np(sc * shape32).astype(np.float64)
        r = q - x64
        vals[:, j] = np.sum((r @ g) * r, axis=1)
    idx = np.argmin(vals, axis=1)
    return idx.astype(np.uint8), cb[idx].astype(np.float64)


def evaluate_config(rows: dict, grams: dict, cfg: dict) -> tuple[list[dict], dict]:
    xall = rows["values"].astype(np.float64)
    cal = rows["cal_counts"] > 0
    val = rows["val_counts"] > 0
    unseen = val & (~cal)
    block = cfg["block"]; k = cfg["k"]; nb = WIDTH // block
    shape_bits = nb * int(np.log2(k))
    payload = shape_bits // 8 + 1
    metadata = HEADS * nb * k * block * 2 + HEADS * 256 * 2 + 64
    qout = np.zeros_like(xall)
    scale_idx_all = np.zeros(len(xall), dtype=np.uint8)
    assign_size = 0
    scale_cbs = []
    shape_cbs = []
    assignment_all = np.zeros((len(xall), nb), dtype=np.uint8)
    diagnostics = {"heads": []}

    for h in range(HEADS):
        hm = rows["heads"] == h
        x = xall[hm]
        xhcal = xall[hm & cal]
        g = grams["value"][h]
        base_scale = rms_scale(xhcal)
        ycal = xhcal / base_scale[:, None]
        cb = train_product_codebooks(ycal, block, k, g)
        # First pass on calibration rows estimates the distribution of metric-optimal scales.
        y0, a0 = initial_assign(ycal, cb.astype(np.float64), g, block)
        if cfg["exact"]:
            y0, a0, cdinfo = exact_block_cd(ycal, cb.astype(np.float64), a0, g, block)
        else:
            cdinfo = {"changes_by_sweep": []}
        shape_cal = y0
        cont_cal = continuous_scale_for_shape(xhcal, shape_cal, g)
        sc_cb = fit_log_codebook(cont_cal)
        scale_cbs.append(sc_cb)
        shape_cbs.append(cb)
        # Encode every row (calibration and validation) from its own original value; no validation statistics.
        sc0 = rms_scale(x)
        y = x / sc0[:, None]
        shape, assignment = initial_assign(y, cb.astype(np.float64), g, block)
        if cfg["exact"]:
            shape, assignment, cdinfo_all = exact_block_cd(y, cb.astype(np.float64), assignment, g, block)
        else:
            cdinfo_all = {"changes_by_sweep": []}
        idx, sc = exact_scale_index(x, shape, g, sc_cb)
        q = bf16_round_np((sc[:, None] * shape).astype(np.float32)).astype(np.float64)
        qout[hm] = q
        scale_idx_all[hm] = idx
        assignment_all[hm] = assignment.astype(np.uint8)
        assign_size += int(np.sum(assignment >= 0))
        diagnostics["heads"].append({"head": h, "cd_cal": cdinfo, "cd_all": cdinfo_all})

    rows_out = []
    for split, mask in (("all_unique", np.ones(len(xall), dtype=bool)), ("validation_unseen_in_calibration", unseen), ("validation_seen_in_calibration", val & cal)):
        if not np.any(mask):
            continue
        for h in range(HEADS):
            hm = mask & (rows["heads"] == h)
            if not np.any(hm):
                continue
            vb = grams["value_proj"][:, h * WIDTH:(h + 1) * WIDTH]
            x = xall[hm]; q = qout[hm]
            vm = value_metrics(x, q, vb)
            obj = objective_rows(x, q, grams["value"][h])
            den = objective_rows(x, np.zeros_like(x), grams["value"][h]) + 1e-30
            rows_out.append({
                "variant": cfg["name"],
                "head": h,
                "split": split,
                "rows": int(np.sum(hm)),
                "block_width": block,
                "entries_per_block": k,
                "shape_bits_per_row": shape_bits,
                "payload_bytes_per_row": payload,
                "shared_metadata_bytes": metadata,
                "total_ple_decimal_gb_nominal": (160_003_584 * payload + metadata) / 1e9,
                "row_rel_l2_mean": float(np.mean(rel_rows(x, q))),
                "value_rel_l2_mean": float(np.mean(vm["value_rel_l2"])),
                "value_rel_l2_p90": float(np.percentile(vm["value_rel_l2"], 90)),
                "value_cosine_mean": float(np.mean(vm["value_cosine"])),
                "value_objective_rel_mean": float(np.mean(obj / den)),
                "evidence": "MEASURED bounded unique rows; codebooks fitted only on calibration rows, assignment uses each row's own original value; full-Gram block coordinate descent is local not global-optimal",
            })
    artifacts = {"q": qout, "scale_index": scale_idx_all, "scale_codebooks": scale_cbs, "shape_codebooks": shape_cbs, "assignment": assignment_all, "diagnostics": diagnostics, "metadata": metadata}
    return rows_out, artifacts


def main() -> None:
    t0 = time.time()
    rows = collect_teacher_rows()
    grams = gram_blocks()
    all_rows = []
    artifacts = {}
    for cfg in CONFIGS:
        st = time.time()
        r, art = evaluate_config(rows, grams, cfg)
        all_rows.extend(r)
        artifacts[cfg["name"]] = art
        print({"event": "phase10_vector_config", "name": cfg["name"], "wall_time_s": time.time() - st}, flush=True)
    write_csv(OUT / "METRIC_VECTOR_CODEBOOKS.csv", all_rows)
    # Compact reproducibility artifact: BF16-rounded shared codebooks, scale indices and block assignments.
    np.savez_compressed(
        OUT / "METRIC_VECTOR_CODEC_STATE.npz",
        row_id=rows["ids"],
        head=rows["heads"],
        **{f"{name}_scale_index": art["scale_index"] for name, art in artifacts.items()},
        **{f"{name}_scale_codebooks": np.stack(art["scale_codebooks"]).astype(np.float32) for name, art in artifacts.items()},
        **{f"{name}_shape_codebooks": np.stack(art["shape_codebooks"]).astype(np.float32) for name, art in artifacts.items()},
        **{f"{name}_assignment": art["assignment"] for name, art in artifacts.items()},
    )
    json_dump(OUT / "METRIC_VECTOR_AUDIT.json", {
        "wall_time_s": time.time() - t0,
        "configs": CONFIGS,
        "metadata_bytes": {name: art["metadata"] for name, art in artifacts.items()},
        "diagnostics": {name: art["diagnostics"] for name, art in artifacts.items()},
        "limitations": [
            "training data are bounded calibration unique rows, not the full 160M-row table",
            "blockwise kmeans uses block-diagonal Mahalanobis assignment; exact full-Gram refinement is local coordinate descent",
            "vector codebooks are diagnostics until downstream KLD validation",
        ],
    })
    print({"event": "phase10_metric_vector_codebooks", "rows": len(all_rows), "wall_time_s": time.time() - t0})


if __name__ == "__main__":
    main()
