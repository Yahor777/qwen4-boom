#!/usr/bin/env python3
"""Analyze bounded real routed-expert input activations and routing traces."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qwen4boom.hf_stream import HfStreamingCheckpoint, tensor_bytes_to_float32  # noqa: E402

SEED = 20261207


def load_activation_file(path: Path) -> np.ndarray:
    csv_path = path.with_suffix(".csv")
    with csv_path.open() as f:
        n_samples = max(0, sum(1 for _ in f) - 1)
    raw = np.memmap(path, dtype=np.float32, mode="r")
    if n_samples == 0 or raw.size % n_samples != 0:
        raise ValueError(f"bad sample count/size for {path}")
    return raw.reshape(n_samples, raw.size // n_samples)


def covariance_spectrum(x: np.ndarray) -> dict[str, float | int]:
    xc = x - x.mean(axis=0, keepdims=True)
    cov = (xc.T @ xc) / max(1, x.shape[0] - 1)
    eig = np.linalg.eigvalsh(cov)[::-1]
    total = float(eig.sum()) + 1e-30
    csum = np.cumsum(eig) / total
    eff = float(total * total / (np.sum(eig * eig) + 1e-30))
    return {
        "samples": int(x.shape[0]),
        "dimension": int(x.shape[1]),
        "covariance_effective_rank_upper_bounded_by_samples": eff,
        "rank_for_50pct_covariance_energy": int(np.searchsorted(csum, 0.50) + 1),
        "rank_for_80pct_covariance_energy": int(np.searchsorted(csum, 0.80) + 1),
        "rank_for_90pct_covariance_energy": int(np.searchsorted(csum, 0.90) + 1),
        "rank_for_95pct_covariance_energy": int(np.searchsorted(csum, 0.95) + 1),
        "top_eigenvalue_fraction": float(eig[0] / total),
        "mean": float(x.mean()),
        "rms": float(np.sqrt(np.mean(x * x))),
        "abs_p50": float(np.percentile(np.abs(x), 50)),
        "abs_p90": float(np.percentile(np.abs(x), 90)),
        "zero_exact_fraction": float(np.mean(x == 0.0)),
        "near_zero_1e-4_fraction": float(np.mean(np.abs(x) < 1e-4)),
    }


def load_ids(base: Path) -> np.ndarray:
    lines = base.with_suffix(".csv").read_text().splitlines()
    ne0, ne1, nb0, nb1 = [int(x) for x in lines[1].split(",")]
    raw = np.fromfile(base.with_suffix(".bin"), dtype=np.uint8)
    out = np.empty((ne1, ne0), dtype=np.int32)
    for row in range(ne1):
        for idx in range(ne0):
            off = row * nb1 + idx * nb0
            out[row, idx] = np.frombuffer(raw[off:off + 4], dtype=np.int32)[0]
    return out


def routing_stats(ids: np.ndarray) -> dict[str, object]:
    n_experts = 256
    counts = np.bincount(ids.reshape(-1), minlength=n_experts).astype(np.float64)
    p = counts / counts.sum()
    nonzero = p[p > 0]
    ent = -np.sum(nonzero * np.log(nonzero)) / np.log(n_experts)
    order = np.argsort(counts)[::-1]
    coverage = {str(k): float(counts[order[:k]].sum() / counts.sum()) for k in [8, 16, 32, 64, 128]}
    # Pairwise co-routing lift for the bounded sample.  This detects whether routing is clustered,
    # but is not by itself evidence that experts are functionally redundant.
    pair_counts = np.zeros((n_experts, n_experts), dtype=np.int32)
    for row in ids:
        uniq = sorted(set(int(x) for x in row))
        for i, a in enumerate(uniq):
            for b in uniq[i + 1:]:
                pair_counts[a, b] += 1
                pair_counts[b, a] += 1
    n = ids.shape[0]
    marg = counts / max(1, n)
    lifts = []
    for a in range(n_experts):
        for b in range(a + 1, n_experts):
            denom = marg[a] * marg[b]
            if denom > 0:
                lifts.append((float((pair_counts[a, b] / n) / denom), int(pair_counts[a, b]), a, b))
    lifts.sort(reverse=True)
    return {
        "rows": int(ids.shape[0]),
        "slots_per_row": int(ids.shape[1]),
        "counts": counts.astype(int).tolist(),
        "normalized_entropy": float(ent),
        "unused_experts": int(np.sum(counts == 0)),
        "top_expert_coverage": coverage,
        "max_pair_lifts": [
            {"lift": x[0], "cooccurrences": x[1], "expert_a": x[2], "expert_b": x[3]} for x in lifts[:16]
        ],
    }


def activation_aware_svd(ckpt: HfStreamingCheckpoint, layer: int, expert: int, x: np.ndarray, ranks: list[int]) -> list[dict[str, float | int]]:
    name = f"model.language_model.layers.{layer}.mlp.experts.down_proj.weight"
    # The inventory uses the name without .weight in the weight map key on some revisions.
    tensors = ckpt.tensors()
    if name not in tensors:
        name = f"model.language_model.layers.{layer}.mlp.experts.down_proj"
    info = tensors[name]
    if info.shape[0] != 256:
        raise ValueError(f"unexpected expert tensor shape {info.shape}")
    data = ckpt.cached_first_dim(name, expert, 1, namespace="phase2_expert_slices")
    w = tensor_bytes_to_float32(data, info.dtype).reshape((1,) + info.shape[1:])[0].astype(np.float32)
    if w.shape[1] != x.shape[1]:
        raise ValueError(f"activation dimension {x.shape[1]} does not match weight input dimension {w.shape[1]}")
    # Fit the input covariance on one calibration half and evaluate on the other.
    # This avoids the most obvious in-sample covariance overfitting, while remaining
    # entirely inside calibration data.
    n_half = x.shape[0] // 2
    x_fit = x[:n_half]
    x_eval = x[n_half:2 * n_half]
    xc = x_fit - x_fit.mean(axis=0, keepdims=True)
    cov = (xc.T @ xc) / max(1, x_fit.shape[0] - 1)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals = np.maximum(vals[order], 1e-12)
    vecs = vecs[:, order]
    whiten = vecs * np.sqrt(vals)
    unwhiten = vecs / np.sqrt(vals)
    b = w @ whiten
    ub, sb, vtb = np.linalg.svd(b, full_matrices=False)
    uw, sw, vtw = np.linalg.svd(w, full_matrices=False)
    xe = x_eval - x_eval.mean(axis=0, keepdims=True)
    cov_eval = (xe.T @ xe) / max(1, xe.shape[0] - 1)
    vals_eval, vecs_eval = np.linalg.eigh(cov_eval)
    order_eval = np.argsort(vals_eval)[::-1]
    vals_eval = np.maximum(vals_eval[order_eval], 1e-12)
    vecs_eval = vecs_eval[:, order_eval]
    whiten_eval = vecs_eval * np.sqrt(vals_eval)
    denom = float(np.sum((w @ whiten_eval) ** 2)) + 1e-30
    out = []
    for rank in ranks:
        bhat = (ub[:, :rank] * sb[:rank]) @ vtb[:rank]
        what = bhat @ unwhiten.T
        err = float(np.sum(((w - what) @ whiten_eval) ** 2) / denom)
        uhat = (uw[:, :rank] * sw[:rank]) @ vtw[:rank]
        uerr = float(np.sum(((w - uhat) @ whiten_eval) ** 2) / denom)
        out.append({
            "rank": int(rank),
            "activation_weighted_relative_error": err,
            "activation_weighted_relative_error_unweighted_svd": uerr,
            "approximate_factor_size_ratio_bf16": float(rank * (w.shape[0] + w.shape[1]) / (w.shape[0] * w.shape[1])),
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-dir", default="/home/ubuntu/data/qwen4_activation_dump")
    ap.add_argument("--out", default=str(ROOT / "results" / "phase2" / "expert_activation_analysis.json"))
    ap.add_argument("--svd-layer", type=int, default=0)
    ap.add_argument("--svd-expert", type=int, default=0)
    args = ap.parse_args()
    dump = Path(args.dump_dir)
    result: dict[str, object] = {
        "method": "bounded calibration activation analysis from llama.cpp GGUF inference; not a full covariance measurement",
        "seed": SEED,
        "layers": {},
        "caveats": [
            "activations are from the IQ3_XXS core plus BF16 PLE runtime, not the BF16 reference checkpoint",
            "at most 512 routed input samples per tensor were retained",
            "sample covariance spectra are upper-bounded in rank by sample count",
        ],
    }
    layers: dict[int, dict[str, object]] = {}
    for path in sorted(dump.glob("blk_*_weight.bin")):
        m = re.match(r"blk_(\d+)_(ffn_(?:down|gate|up)_exps)_weight\.bin", path.name)
        if not m:
            continue
        layer = int(m.group(1))
        kind = m.group(2)
        x = load_activation_file(path)
        entry = covariance_spectrum(np.asarray(x))
        layers.setdefault(layer, {})[kind] = entry
    for path in sorted(dump.glob("blk_*_weight_ids.bin")):
        m = re.match(r"blk_(\d+)_(ffn_(?:down|gate|up)_exps)_weight_ids\.bin", path.name)
        if not m:
            continue
        layer = int(m.group(1))
        kind = m.group(2)
        ids = load_ids(path)
        layers.setdefault(layer, {}).setdefault(kind, {})["routing"] = routing_stats(ids)
    result["layers"] = {str(k): v for k, v in sorted(layers.items())}

    # Compare gate/up input vectors: they should be algebraically identical for the same token.
    layer0 = dump / "blk_0_ffn_gate_exps_weight.bin"
    if layer0.exists() and (dump / "blk_0_ffn_up_exps_weight.bin").exists():
        xg = np.asarray(load_activation_file(layer0))
        xu = np.asarray(load_activation_file(dump / "blk_0_ffn_up_exps_weight.bin"))
        n = min(len(xg), len(xu))
        diff = xg[:n] - xu[:n]
        result["gate_up_input_comparison_layer0"] = {
            "max_abs_difference": float(np.max(np.abs(diff))),
            "relative_l2_difference": float(np.linalg.norm(diff) / (np.linalg.norm(xg[:n]) + 1e-20)),
        }

    down_path = dump / f"blk_{args.svd_layer}_ffn_down_exps_weight.bin"
    if down_path.exists():
        xdown = np.asarray(load_activation_file(down_path))
        ckpt = HfStreamingCheckpoint("Qwen/Qwen4-35B-A3B", revision="e45bb9529f2e6c3f4c2c91984926a3e1619f296d", cache_dir=ROOT / "data" / "hf_cache")
        cases = []
        for layer in sorted({args.svd_layer, 10, 39}):
            p = dump / f"blk_{layer}_ffn_down_exps_weight.bin"
            if not p.exists():
                continue
            xcase = np.asarray(load_activation_file(p))
            for expert in sorted({args.svd_expert, 1, 2}):
                cases.append({
                    "layer": layer,
                    "expert": expert,
                    "ranks": activation_aware_svd(ckpt, layer, expert, xcase, [8, 16, 32, 64, 128]),
                })
        result["activation_aware_down_proj_svd"] = {
            "evaluation": "covariance fitted and evaluated on disjoint calibration halves",
            "cases": cases,
        }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out), "layers": len(layers), "svd": result.get("activation_aware_down_proj_svd", {})}, indent=2)[:4000])


if __name__ == "__main__":
    main()
