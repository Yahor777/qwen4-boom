#!/usr/bin/env python3
"""Bounded cross-expert redundancy, factorization, and co-compute experiments."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.decomposition import randomized_svd
from sklearn.cluster import KMeans

from qwen4boom.compression import zstd_compress, byte_entropy_bits_per_byte
from qwen4boom.hf_stream import HfStreamingCheckpoint, tensor_bytes_to_float32, float32_to_bf16_bytes

SEED = 20261207


def load_experts(ckpt: HfStreamingCheckpoint, tensor: str, expert_ids: list[int]) -> np.ndarray:
    info = ckpt.tensors()[tensor]
    mats = []
    for expert in expert_ids:
        raw = ckpt.cached_first_dim(tensor, expert, 1, namespace="expert_samples")
        arr = tensor_bytes_to_float32(raw, info.dtype).reshape(info.shape[1:])
        mats.append(arr)
    return np.stack(mats)


def rel_fro(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(a))


def bf16_roundtrip(x: np.ndarray) -> np.ndarray:
    return tensor_bytes_to_float32(float32_to_bf16_bytes(x), "BF16").reshape(x.shape)


def compressed_bf16_size(x: np.ndarray) -> dict[str, float]:
    raw = float32_to_bf16_bytes(x)
    comp = zstd_compress(raw, 9)
    return {
        "raw_bf16_bytes": len(raw),
        "zstd9_bytes": len(comp),
        "zstd9_ratio": len(comp) / len(raw),
        "entropy_bits_per_byte": byte_entropy_bits_per_byte(raw),
    }


def eval_basis_storage(
    experts: np.ndarray,
    basis: np.ndarray,
    coeffs: np.ndarray,
    kind: str,
    ranks: list[int],
) -> list[dict[str, Any]]:
    """Evaluate shared-basis approximations.

    kind='input': basis is [r,n], coeffs [E,m,r], reconstruction coeff @ basis.
    kind='output': basis is [m,r], coeffs [E,r,n], reconstruction basis @ coeff.
    """
    out = []
    original_bytes = int(np.prod(experts.shape)) * 2
    original_norm_sq = float(np.sum(experts.astype(np.float64) ** 2))
    for rank in ranks:
        started = time.perf_counter()
        if kind == "input":
            b = basis[:rank].astype(np.float32)
            c = coeffs[:, :, :rank].astype(np.float32)
            recon = np.einsum("emr,rn->emn", c, b, optimize=True)
        else:
            b = basis[:, :rank].astype(np.float32)
            c = coeffs[:, :rank, :].astype(np.float32)
            recon = np.einsum("mr,ern->emn", b, c, optimize=True)
        residual = experts - recon
        approx_error = rel_fro(experts, recon)
        recon_bf16 = bf16_roundtrip(recon)
        bf16_recon_error = rel_fro(experts, recon_bf16)
        residual_stats = compressed_bf16_size(residual)
        factor_raw_bytes = int((b.size + c.size) * 2)
        approximate_bytes_no_residual = factor_raw_bytes + 1024  # shape/metadata allowance
        approximate_bytes_residual_zstd = factor_raw_bytes + residual_stats["zstd9_bytes"] + 1024
        energy_captured = 1.0 - float(np.sum(residual.astype(np.float64) ** 2)) / original_norm_sq
        out.append({
            "kind": kind,
            "rank": rank,
            "relative_frobenius_error": approx_error,
            "relative_frobenius_error_after_bf16_factor_roundtrip": bf16_recon_error,
            "energy_captured": energy_captured,
            "original_bf16_bytes": original_bytes,
            "factor_bf16_bytes_including_1k_metadata": approximate_bytes_no_residual,
            "approximate_size_ratio_without_residual": approximate_bytes_no_residual / original_bytes,
            "residual_bf16": residual_stats,
            "approximate_encoded_bytes_with_bf16_residual_zstd": approximate_bytes_residual_zstd,
            "approximate_size_ratio_with_residual_zstd": approximate_bytes_residual_zstd / original_bytes,
            "quality_category": "APPROXIMATE; residual bytes are quantized residual bytes, not exact original tensor recovery",
            "evaluation_seconds": time.perf_counter() - started,
        })
    return out


def shared_input_basis(experts: np.ndarray, max_rank: int, seed: int) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    # Concatenate expert output rows.  Right singular vectors form a shared input subspace.
    e, m, n = experts.shape
    stacked = experts.reshape(e * m, n)
    started = time.perf_counter()
    _, _, vt = randomized_svd(stacked, n_components=max_rank, random_state=seed)
    coeffs = np.einsum("emn,rn->emr", experts, vt, optimize=True)
    return vt, coeffs, {"seconds": time.perf_counter() - started, "stacked_shape": list(stacked.shape)}


def shared_output_basis(experts: np.ndarray, max_rank: int, seed: int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    # Concatenate input columns.  Left singular vectors form a shared output subspace.
    e, m, n = experts.shape
    stacked = np.ascontiguousarray(np.concatenate(list(experts), axis=1))
    started = time.perf_counter()
    u, _, _ = randomized_svd(stacked, n_components=max_rank, random_state=seed)
    coeffs = np.einsum("rm,emn->ern", u.T, experts, optimize=True)
    return u, coeffs, {"seconds": time.perf_counter() - started, "stacked_shape": list(stacked.shape)}


def independent_svd(experts: np.ndarray, ranks: list[int], max_rank: int, seed: int) -> list[dict[str, Any]]:
    e, m, n = experts.shape
    us, ss, vts = [], [], []
    started = time.perf_counter()
    for mat in experts:
        u, s, vt = randomized_svd(mat, n_components=max_rank, random_state=seed)
        us.append(u); ss.append(s); vts.append(vt)
    decomp_seconds = time.perf_counter() - started
    out = []
    original_bytes = e * m * n * 2
    for rank in ranks:
        errors = []
        factor_bytes = 0
        for i in range(e):
            u = us[i][:, :rank] * ss[i][:rank]
            vt = vts[i][:rank]
            recon = u @ vt
            errors.append(rel_fro(experts[i], recon))
            factor_bytes += (u.size + vt.size) * 2
        out.append({
            "rank": rank,
            "mean_relative_frobenius_error": float(np.mean(errors)),
            "max_relative_frobenius_error": float(np.max(errors)),
            "factor_bf16_bytes_including_1k_metadata": factor_bytes + 1024,
            "approximate_size_ratio_without_residual": (factor_bytes + 1024) / original_bytes,
            "randomized_svd_seconds_all_experts": decomp_seconds,
            "quality_category": "APPROXIMATE",
        })
    return out


def cross_expert_stats(experts: np.ndarray) -> dict[str, Any]:
    e, m, n = experts.shape
    flat = experts.reshape(e, -1)
    normalized = flat / np.linalg.norm(flat, axis=1, keepdims=True)
    sim = normalized @ normalized.T
    offdiag = sim[~np.eye(e, dtype=bool)]
    mean = experts.mean(axis=0, dtype=np.float32)
    residuals = experts - mean
    residual_bytes = float32_to_bf16_bytes(residuals)
    comp = zstd_compress(residual_bytes, 9)
    raw = float32_to_bf16_bytes(experts)
    raw_comp = zstd_compress(raw, 9)
    sample = flat
    kmeans_inertia = None
    if e >= 4:
        km = KMeans(n_clusters=2, n_init=4, random_state=SEED).fit(sample)
        kmeans_inertia = float(km.inertia_)
    return {
        "pairwise_cosine_mean_offdiag": float(offdiag.mean()),
        "pairwise_cosine_abs_mean_offdiag": float(np.abs(offdiag).mean()),
        "pairwise_cosine_max_offdiag": float(offdiag.max()),
        "mean_expert_residual_zstd9_bytes": len(comp),
        "mean_expert_residual_zstd9_ratio_vs_raw_residual_bytes": len(comp) / len(residual_bytes),
        "raw_experts_zstd9_bytes": len(raw_comp),
        "raw_experts_zstd9_ratio": len(raw_comp) / len(raw),
        "mean_prediction_relative_frobenius_error": float(np.linalg.norm(residuals) / np.linalg.norm(experts)),
        "two_cluster_kmeans_inertia_flattened": kmeans_inertia,
        "interpretation_caveat": "cosine statistics are tensor-level only; small positive values do not establish exploitable structure",
    }


def sparse_residual_stats(residual: np.ndarray, quantiles: list[float]) -> list[dict[str, Any]]:
    flat_abs = np.abs(residual).ravel()
    out = []
    for q in quantiles:
        threshold = float(np.quantile(flat_abs, q))
        mask = np.abs(residual) >= threshold
        kept = residual[mask].astype(np.float32)
        # COO-ish: BF16 values + uint32 indices + dense shape metadata allowance.
        sparse_bytes = kept.size * 2 + kept.size * 4 + 1024
        approx = np.zeros_like(residual)
        approx[mask] = residual[mask]
        out.append({
            "zero_quantile": q,
            "threshold": threshold,
            "density": float(mask.mean()),
            "sparse_representation_bytes_estimate": sparse_bytes,
            "residual_relative_frobenius_error_after_sparsification": float(np.linalg.norm(residual - approx) / (np.linalg.norm(residual) + 1e-30)),
            "size_ratio_vs_original_bf16_residual": sparse_bytes / (residual.size * 2),
        })
    return out


def validate_cocompute(experts: np.ndarray, basis: np.ndarray, coeffs: np.ndarray, rank: int, seed: int) -> dict[str, Any]:
    """Validate D_i = B C_i + R_i and its weighted execution identity on output projections."""
    rng = np.random.default_rng(seed)
    e, m, n = experts.shape
    b = basis[:, :rank].astype(np.float32)
    c = coeffs[:, :rank, :].astype(np.float32)
    lowrank = np.einsum("mr,ern->emn", b, c, optimize=True)
    residual = experts - lowrank
    h = rng.normal(size=(e, n)).astype(np.float32)
    p = rng.random(e).astype(np.float32)
    p /= p.sum()
    direct = np.einsum("e,emn,en->m", p, experts, h, optimize=True)
    shared = b @ np.einsum("e,ern,en->r", p, c, h, optimize=True) + np.einsum("e,emn,en->m", p, residual, h, optimize=True)
    diff = direct - shared
    started = time.perf_counter()
    for _ in range(20):
        np.einsum("e,emn,en->m", p, experts, h, optimize=True)
    direct_s = (time.perf_counter() - started) / 20
    started = time.perf_counter()
    for _ in range(20):
        b @ np.einsum("e,ern,en->r", p, c, h, optimize=True) + np.einsum("e,emn,en->m", p, residual, h, optimize=True)
    fact_s = (time.perf_counter() - started) / 20
    flops_direct = 2 * e * m * n
    flops_factored_with_residual = 2 * e * rank * n + 2 * m * rank + 2 * e * m * n
    return {
        "rank": rank,
        "max_abs_difference": float(np.max(np.abs(diff))),
      "relative_l2_difference": float(np.linalg.norm(diff) / np.linalg.norm(direct)),
        "direct_einsum_seconds_per_eval_cpu": direct_s,
        "factorized_plus_residual_einsum_seconds_per_eval_cpu": fact_s,
        "dense_direct_flops_approx": flops_direct,
        "factorized_plus_dense_residual_flops_approx": flops_factored_with_residual,
        "flop_ratio_with_dense_residual": flops_factored_with_residual / flops_direct,
        "note": "identity validates algebra; with dense residual it cannot reduce arithmetic operations",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="Qwen/Qwen4-35B-A3B")
    parser.add_argument("--cache-dir", default="data/hf_cache")
    parser.add_argument("--out", default="results/expert_structure.json")
    parser.add_argument("--num-experts", type=int, default=8)
    parser.add_argument("--max-rank", type=int, default=128)
    args = parser.parse_args()

    ckpt = HfStreamingCheckpoint(args.repo, revision="main", cache_dir=args.cache_dir)
    rng = np.random.default_rng(SEED)
    expert_ids = sorted(int(x) for x in rng.choice(256, size=args.num_experts, replace=False))
    ranks = [8, 16, 32, 64, 128]
    ranks = [r for r in ranks if r <= args.max_rank]
    output: dict[str, Any] = {
        "seed": SEED,
        "expert_ids": expert_ids,
        "repository": args.repo,
        "revision": ckpt.api_info().get("sha"),
        "scope": "tensor-level only; no full-model quality inference",
        "tensors": {},
    }

    tensor_names = [
        "model.language_model.layers.0.mlp.experts.gate_up_proj",
        "model.language_model.layers.0.mlp.experts.down_proj",
    ]
    for tensor in tensor_names:
        print("loading", tensor)
        experts = load_experts(ckpt, tensor, expert_ids).astype(np.float32)
        record: dict[str, Any] = {
            "shape_per_expert": list(experts.shape[1:]),
            "num_experts_sampled": len(expert_ids),
            "cross_expert": cross_expert_stats(experts),
            "independent_randomized_svd": independent_svd(experts, ranks, args.max_rank, SEED),
        }
        vi, ci, meta_i = shared_input_basis(experts, args.max_rank, SEED)
        record["shared_input_subspace"] = {
            "construction": meta_i,
            "results": eval_basis_storage(experts, vi, ci, "input", ranks),
        }
        vo, co, meta_o = shared_output_basis(experts, args.max_rank, SEED)
        record["shared_output_subspace"] = {
            "construction": meta_o,
            "results": eval_basis_storage(experts, vo, co, "output", ranks),
        }
        best_residual = None
        for item in record["shared_output_subspace"]["results"]:
            if item["rank"] == min(64, args.max_rank):
                # reconstruct residual at this rank for sparse coding diagnostics
                b = vo[:, :item["rank"]].astype(np.float32)
                c = co[:, :item["rank"], :].astype(np.float32)
                recon = np.einsum("mr,ern->emn", b, c, optimize=True)
                best_residual = experts - recon
        if best_residual is not None:
            record["sparse_shared_output_residual_rank64"] = sparse_residual_stats(best_residual, [0.5, 0.75, 0.9, 0.95])
        if tensor.endswith("down_proj"):
            record["cocompute_validation"] = validate_cocompute(experts, vo, co, min(64, args.max_rank), SEED)
        output["tensors"][tensor] = record
        print("completed", tensor)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, indent=2, sort_keys=True))
    print("wrote", out)


if __name__ == "__main__":
    main()
