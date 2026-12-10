#!/usr/bin/env python3
"""Bounded calibration-only functional adapter screen for compressed PLE output.

This is a surrogate local PLE-output correction screen, not downstream-logit quality evidence.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "experiments" / "phase9" / "context_gated_ple"))
from phase11_common import HEADS, OUT, P10_OUT, WIDTH, json_dump, load_all, savez_deterministic, summarize, write_csv  # noqa: E402
from phase9_common import decomposed_ple_forward, rel_l2  # noqa: E402
from phase5_common import bf16_round_np  # noqa: E402
from build_adaptive_candidates import compose, decode_state_config  # noqa: E402

MASK64 = (1 << 64) - 1
EOS = 248044
RIDGE_GRID = (1e-4, 1e-2, 1.0, 100.0)


def splitmix64(x: np.ndarray) -> np.ndarray:
    z = (x.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)) & np.uint64(MASK64)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9) & np.uint64(MASK64)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB) & np.uint64(MASK64)
    return z ^ (z >> np.uint64(31))


def projection_features(x: np.ndarray, out_dim: int, seed: int) -> np.ndarray:
    x = x.astype(np.float32)
    n, d = x.shape
    out = np.zeros((n, out_dim), dtype=np.float32)
    ar = np.arange(d, dtype=np.uint64)
    for f in range(out_dim):
        bits = splitmix64(np.uint64(seed) + np.uint64((int(f) + 1) * 0x9E3779B97F4A7C15 & MASK64) + ar)
        signs = np.where((bits & np.uint64(1)) != 0, 1.0, -1.0).astype(np.float32) / np.sqrt(np.float32(d))
        out[:, f] = x @ signs
    return out


def ple_context(tokens: np.ndarray) -> np.ndarray:
    ctx = np.zeros((len(tokens), 3), dtype=np.int64)
    for i, tok in enumerate(tokens):
        vals = [int(tok), EOS, EOS]
        cut = False
        for s in (1, 2):
            pred = int(tokens[i - s]) if i - s >= 0 else -1
            cut = cut or pred < 0 or pred == EOS
            vals[s] = EOS if cut else pred
        ctx[i] = vals
    return ctx


def token_features(tokens: np.ndarray, per_position: int = 4) -> np.ndarray:
    ctx = ple_context(tokens)
    out = np.zeros((len(tokens), 3 * per_position), dtype=np.float32)
    for pos in range(3):
        base = ctx[:, pos].astype(np.uint64) + np.uint64(0x1000003 + 977 * pos)
        for j in range(per_position):
            bits = splitmix64(base + np.uint64(1315423911 * (j + 1)))
            out[:, pos * per_position + j] = np.where((bits & np.uint64(1)) != 0, 1.0, -1.0)
    return out


def feature_matrix(hidden: np.ndarray, qemb: np.ndarray, tokens: np.ndarray, kind: str) -> tuple[np.ndarray, dict]:
    parts = []
    spec = {"kind": kind}
    if kind == "e16_h8_xcur_nl":
        # New nonlinear/context-interaction hypothesis: current-token features gate compressed-row
        # error directions, while tanh embedding projections capture Voronoi-cell nonlinearities.
        hp = projection_features(hidden, 8, 2026121101)
        ep = projection_features(qemb, 16, 2026121102)
        tf = token_features(tokens, 4)
        cur = tf[:, :4]
        inter = (ep[:, :, None] * cur[:, None, :]).reshape(len(tokens), -1)
        parts.extend([hp, ep, tf, np.tanh(ep), inter])
        spec.update({"hidden_dim": 8, "embedding_dim": 16, "token_dims_per_position": 4, "current_token_interactions": 64, "nonlinear_embedding_dim": 16})
    if kind != "e16_h8_xcur_nl" and "h8" in kind:
        parts.append(projection_features(hidden, 8, 2026121101)); spec["hidden_dim"] = 8
    if kind != "e16_h8_xcur_nl" and "h16" in kind:
        parts.append(projection_features(hidden, 16, 2026121101)); spec["hidden_dim"] = 16
    if kind != "e16_h8_xcur_nl" and "e8" in kind:
        parts.append(projection_features(qemb, 8, 2026121102)); spec["embedding_dim"] = 8
    if kind != "e16_h8_xcur_nl" and "e16" in kind:
        parts.append(projection_features(qemb, 16, 2026121102)); spec["embedding_dim"] = 16
    if kind != "e16_h8_xcur_nl" and "t" in kind:
        parts.append(token_features(tokens, 4)); spec["token_dims_per_position"] = 4
    parts.append(np.ones((len(tokens), 1), dtype=np.float32))
    return np.concatenate(parts, axis=1).astype(np.float32), spec


def fit_ridge(z: np.ndarray, y: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = z.mean(axis=0).astype(np.float32)
    std = (z.std(axis=0) + 1e-6).astype(np.float32)
    # The final feature is the intercept.  Do not normalize it away: centering a constant
    # column would make it exactly zero and incorrectly remove the mean residual correction.
    mean[-1] = 0.0
    std[-1] = 1.0
    # Quantize normalization parameters before fitting, matching deployment semantics.
    mean = bf16_round_np(mean)
    std = bf16_round_np(std)
    zn = ((z - mean) / std).astype(np.float64)
    a = zn.T @ zn + float(lam) * np.eye(zn.shape[1])
    b = zn.T @ y.astype(np.float64)
    w = np.linalg.solve(a, b).astype(np.float32)
    w = bf16_round_np(w)
    return w, mean, std


def predict(z: np.ndarray, w: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    zn = ((z - mean) / std).astype(np.float32)
    return (zn @ w).astype(np.float32)


def ridge_cv(groups: list[int], zs: list[np.ndarray], ys: list[np.ndarray], lam: float) -> float:
    errs = []
    for held in range(len(groups)):
        train = [i for i in range(len(groups)) if i != held]
        ztr = np.concatenate([zs[i] for i in train]); ytr = np.concatenate([ys[i] for i in train])
        w, mean, std = fit_ridge(ztr, ytr, lam)
        pred = predict(zs[held], w, mean, std)
        errs.append(float(np.mean((pred - ys[held]) ** 2)))
    return float(np.mean(errs))


def main() -> None:
    t0 = time.time()
    torch.set_grad_enabled(False)
    rows, seqs, w, _grams = load_all()
    # Use the current best equal-2.72GB candidate and the smaller adaptive candidate as correction bases.
    import json
    ranking = json.loads((OUT / "HEAD_CAUSAL_SUMMARY.json").read_text())["calibration_head_importance_ranking"]
    from build_adaptive_candidates import build_assignments
    assignments = build_assignments(ranking)
    qcfgs = {}
    for cfg in ("pvq_b8_k256_exact_fullgram", "pvq_b8_k64_exact_fullgram", "pvq_b8_k16_exact_fullgram"):
        path = OUT / "EXTRA_PVQ_CODEC_STATE.npz" if cfg == "pvq_b8_k16_exact_fullgram" else P10_OUT / "METRIC_VECTOR_CODEC_STATE.npz"
        qcfgs[cfg] = decode_state_config(path, rows, cfg)
    pos = rows["pos"]
    cal_union = set(np.concatenate([s["rows"].reshape(-1) for s in seqs if s["split"] == "calibration"]).tolist())

    result_rows = []
    best_artifacts = {}
    for candidate in ("uniform_pvq17", "causal_small13_p8"):
        qrows = compose(rows, qcfgs, assignments[candidate])
        data = {}
        for s in seqs:
            idx = np.array([pos[int(r)] for r in s["rows"].reshape(-1)], dtype=np.int64)
            qemb_np = qrows[idx].reshape(256, HEADS * WIDTH).astype(np.float32)
            qemb = torch.from_numpy(qemb_np)
            hidden = torch.from_numpy(s["hidden"])
            exact = decomposed_ple_forward(torch.from_numpy(s["embedding"]), hidden, w)
            comp = decomposed_ple_forward(qemb, hidden, w)
            target = (exact["out"] - comp["out"]).numpy().astype(np.float32)
            base_rel = rel_l2(comp["out"], exact["out"]).numpy()
            data[s["index"]] = {"seq": s, "qemb": qemb_np, "target": target, "exact_out": exact["out"].numpy(), "comp_out": comp["out"].numpy(), "base_rel": base_rel}

        for kind in ("h8_e8_t", "h16_e16_t", "h16", "e16", "e16_h8_xcur_nl"):
            zs = {}; ys = {}; groups = []
            for s in seqs:
                if s["split"] != "calibration":
                    continue
                z, spec = feature_matrix(s["hidden"], data[s["index"]]["qemb"], s["tokens"], kind)
                zs[len(groups)] = z; ys[len(groups)] = data[s["index"]]["target"]; groups.append(s["index"])
            zlist = [zs[i] for i in range(len(groups))]; ylist = [ys[i] for i in range(len(groups))]
            cv = {lam: ridge_cv(groups, zlist, ylist, lam) for lam in RIDGE_GRID}
            best_lam = min(cv, key=cv.get)
            ztr = np.concatenate(zlist); ytr = np.concatenate(ylist)
            wa, mean, std = fit_ridge(ztr, ytr, best_lam)
            d = wa.shape[0]
            param_bytes = d * 8192 * 2 + d * 2 * 2 + 64
            proj_macs = (spec.get("hidden_dim", 0) * 8192 + spec.get("embedding_dim", 0) * 2048)
            adapter_macs = proj_macs + d * 8192
            for split in ("calibration", "validation"):
                for domain in sorted({s["domain"] for s in seqs}) + ["all"]:
                    subset = [s for s in seqs if s["split"] == split and (domain == "all" or s["domain"] == domain)]
                    if not subset:
                        continue
                    for stratum in ("all", "majority_unseen"):
                        base_vals = []; corr_vals = []
                        for s in subset:
                            z, _spec = feature_matrix(s["hidden"], data[s["index"]]["qemb"], s["tokens"], kind)
                            delta = predict(z, wa, mean, std)
                            corrected = data[s["index"]]["comp_out"] + delta
                            rel = np.linalg.norm(corrected - data[s["index"]]["exact_out"], axis=1) / (np.linalg.norm(data[s["index"]]["exact_out"], axis=1) + 1e-12)
                            seen_frac = np.mean([[int(r) in cal_union for r in rr] for rr in s["rows"]], axis=1)
                            mask = np.ones(256, dtype=bool) if stratum == "all" else seen_frac < 0.5
                            base_vals.extend(data[s["index"]]["base_rel"][mask].tolist())
                            corr_vals.extend(rel[mask].tolist())
                        if not corr_vals:
                            continue
                        result_rows.append({
                            "candidate": candidate,
                            "adapter": kind,
                            "ridge_lambda": best_lam,
                            "calibration_cv_mse": cv[best_lam],
                            "split": split,
                            "domain": domain,
                            "stratum": stratum,
                            "positions": len(corr_vals),
                            "base_output_mean": float(np.mean(base_vals)),
                            "corrected_output_mean": float(np.mean(corr_vals)),
                            "corrected_output_p90": float(np.percentile(corr_vals, 90)),
                            "corrected_output_p99": float(np.percentile(corr_vals, 99)),
                            "corrected_output_max": float(np.max(corr_vals)),
                            "relative_reduction": float(1.0 - np.mean(corr_vals) / (np.mean(base_vals) + 1e-30)),
                            "adapter_param_bytes": param_bytes,
                            "adapter_macs_per_token_approx": adapter_macs,
                            "evidence": "MEASURED surrogate local PLE-output correction; adapter/selection fitted only on calibration with leave-one-domain-out CV; no downstream logits/KLD claim",
                        })
            key = (candidate, kind)
            best_artifacts[key] = {"weights": wa, "mean": mean, "std": std, "lambda": best_lam, "spec": spec, "param_bytes": param_bytes}

    write_csv(OUT / "ADAPTER_RESULTS.csv", result_rows)
    # Export the adapter with the best calibration CV among candidates/kinds, independent of validation.
    best_key = min(best_artifacts, key=lambda k: min(r["calibration_cv_mse"] for r in result_rows if r["candidate"] == k[0] and r["adapter"] == k[1]))
    best = best_artifacts[best_key]
    savez_deterministic(
        OUT / "FUNCTIONAL_ADAPTER_BF16.npz",
        candidate=np.array([best_key[0]]),
        adapter=np.array([best_key[1]]),
        weights_bf16_bits=(best["weights"].view(np.uint32) >> 16).astype(np.uint16),
        feature_mean_bf16_bits=(best["mean"].view(np.uint32) >> 16).astype(np.uint16),
        feature_std_bf16_bits=(best["std"].view(np.uint32) >> 16).astype(np.uint16),
        ridge_lambda=np.array([best["lambda"]], dtype=np.float64),
        param_bytes=np.array([best["param_bytes"]], dtype=np.uint64),
    )
    json_dump(OUT / "ADAPTER_AUDIT.json", {
        "selected_by": "minimum calibration leave-one-domain-out CV MSE only; validation not used for model selection",
        "selected_candidate": best_key[0],
        "selected_adapter": best_key[1],
        "ridge_grid": RIDGE_GRID,
        "wall_time_s": time.time() - t0,
    })
    print({"event": "phase11_adapter_screen", "rows": len(result_rows), "selected": best_key, "wall_time_s": time.time() - t0})


if __name__ == "__main__":
    main()
