#!/usr/bin/env python3
"""Agent 3: bounded synthetic and real-weight probes for cross-expert representations.

The script never downloads a full checkpoint.  It uses HTTP range reads for a fixed
sample of first-dimension expert slices and writes one JSON evidence artifact.
"""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.decomposition import randomized_svd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from qwen4boom.hf_stream import HfStreamingCheckpoint, tensor_bytes_to_float32

SEED = 20261208
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
# Frequency-stratified sample from aggregate Phase 2 routing counts:
# positions 0,1,16,32,48,64,80,96,112,128,144,160,176,191,207,223 in the global frequency order.
EXPERT_IDS = [111, 164, 143, 170, 178, 2, 57, 63, 203, 191, 183, 134, 107, 239, 59, 22]


def relerr(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.linalg.norm(x - y) / (np.linalg.norm(x) + 1e-30))


def weighted_relerr(experts: np.ndarray, recon: np.ndarray, weights: np.ndarray) -> float:
    num = 0.0
    den = 0.0
    for i, w in enumerate(weights):
        num += float(w) * float(np.sum((experts[i] - recon[i]) ** 2))
        den += float(w) * float(np.sum(experts[i] ** 2))
    return float(math.sqrt(num / (den + 1e-30)))


def bits_bytes(numel: int, bits: int) -> int:
    return (numel * bits + 7) // 8


def load_routing_counts(path: Path) -> dict[str, list[int]]:
    data = json.loads(path.read_text())["layers"]
    return {str(layer): [int(x) for x in data[str(layer)]["counts"]] for layer in [0, 10, 39]}


def download_experts(
    ckpt: HfStreamingCheckpoint,
    tensor: str,
    expert_ids: list[int],
) -> np.ndarray:
    info = ckpt.tensors()[tensor]

    def one(expert: int) -> np.ndarray:
        raw = ckpt.cached_first_dim(tensor, expert, 1, namespace="agent3_slices")
        return tensor_bytes_to_float32(raw, info.dtype).reshape(info.shape[1:])

    with ThreadPoolExecutor(max_workers=len(expert_ids)) as pool:
        mats = list(pool.map(one, expert_ids))
    return np.stack(mats).astype(np.float32, copy=False)


def input_basis_spectral_curve(
    experts: np.ndarray,
    weights: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Exact Frobenius-error curve of the optimal shared input basis.

    For orthonormal B_r, the optimum is the top-r eigenspace of
    sum_i w_i W_i^T W_i.  This avoids turning a rank sweep into repeated large SVDs.
    """
    e, m, n = experts.shape
    if weights is None:
        weights = np.ones(e, dtype=np.float32)
    cov = np.zeros((n, n), dtype=np.float32)
    total = 0.0
    for i in range(e):
        w = float(weights[i])
        cov += (experts[i].T @ experts[i]) * w
        total += w * float(np.sum(experts[i] ** 2))
    eig = np.linalg.eigvalsh(cov).astype(np.float64)
    eig = np.maximum(eig, 0.0)
    descending = eig[::-1]
    cumulative = np.cumsum(descending)
    denom = float(np.sum(eig)) + 1e-30
    original = 256 * m * n * 2
    boundary_ranks = []
    for factor in [2, 3, 5]:
        boundary_ranks.append(int(256 * m * n / (factor * (n + 256 * m))))
    interesting = sorted({
        8, 16, 32, 64, 96, 128, 170, 204, 256, 341, 406, 512, 677, 768, 1016, 1024, n,
        *[r for r in boundary_ranks if 1 <= r <= n],
    })
    out = []
    for rank in interesting:
        if rank < 1 or rank > n:
            continue
        err = math.sqrt(max(0.0, 1.0 - float(cumulative[rank - 1]) / denom))
        full_bytes = 4096 + 256 * m * rank * 2 + rank * n * 2
        out.append({
            "rank": rank,
            "weighted_relative_frobenius_error_exact": err,
            "full_layer_size_ratio_estimate": full_bytes / original,
            "captured_weighted_energy": float(cumulative[rank - 1] / denom),
        })
    return out


def interesting_ranks(m: int, n: int, independent: bool = False) -> list[int]:
    if independent:
        boundary_ranks = [int(m * n / (factor * (m + n))) for factor in [2, 3, 5]]
    else:
        boundary_ranks = [int(256 * m * n / (factor * (n + 256 * m))) for factor in [2, 3, 5]]
    return sorted({
        8, 16, 32, 64, 96, 128, 170, 204, 256, 341, 406, 512, 677, 768, 1016, 1024, n,
        *[r for r in boundary_ranks if 1 <= r <= n],
    })


def shared_input_generalization_curve(
    experts: np.ndarray,
    weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """Train/shared-basis generalization screen on disjoint expert halves."""
    e, m, n = experts.shape
    if weights is None:
        weights = np.ones(e, dtype=np.float32)
    train_idx = np.arange(0, e, 2)
    test_idx = np.arange(1, e, 2)
    cov_train = np.zeros((n, n), dtype=np.float32)
    for i in train_idx:
        cov_train += (experts[i].T @ experts[i]) * float(weights[i])
    eigvals, eigvecs = np.linalg.eigh(cov_train)
    order = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, order].astype(np.float32)

    cov_test = np.zeros((n, n), dtype=np.float32)
    total_test = 0.0
    for i in test_idx:
        cov_test += (experts[i].T @ experts[i]) * float(weights[i])
        total_test += float(weights[i]) * float(np.sum(experts[i] ** 2))
    cov_test64 = cov_test.astype(np.float64)
    denom = float(np.trace(cov_test64)) + 1e-30
    original = 256 * m * n * 2
    rows = []
    for rank in interesting_ranks(m, n):
        if rank < 1 or rank > n:
            continue
        b = eigvecs[:, :rank].astype(np.float64)
        captured = float(np.sum((cov_test64 @ b) * b))
        err = math.sqrt(max(0.0, 1.0 - captured / denom))
        full_bytes = 4096 + 256 * m * rank * 2 + rank * n * 2
        rows.append({
            "rank": rank,
            "heldout_weighted_relative_frobenius_error_exact": err,
            "heldout_captured_weighted_energy": captured / denom,
            "full_layer_size_ratio_estimate": full_bytes / original,
        })
    return {
        "train_expert_positions_in_sample": [int(x) for x in train_idx],
        "heldout_expert_positions_in_sample": [int(x) for x in test_idx],
        "results": rows,
        "caveat": "basis is fitted only on train half; storage ratio is extrapolated to 256 experts and therefore does not overfit basis cost to the training subset",
    }


def matrix_dictionary_generalization(
    experts: np.ndarray,
    weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """Train/heldout matrix-space dictionary probe on disjoint expert halves."""
    e, m, n = experts.shape
    if weights is None:
        weights = np.ones(e, dtype=np.float32)
    train_idx = np.arange(0, e, 2)
    test_idx = np.arange(1, e, 2)
    flat = experts.reshape(e, -1).astype(np.float64)
    w = weights.astype(np.float64)
    w_train = w[train_idx] / w[train_idx].sum()
    x_train = flat[train_idx]
    x_test = flat[test_idx]
    mean = np.sum(x_train * w_train[:, None], axis=0)
    centered = x_train - mean
    scaled = centered * np.sqrt(w_train)[:, None]
    u, s, vt = np.linalg.svd(scaled, full_matrices=False)
    w_test = w[test_idx] / w[test_idx].sum()
    results = []
    original = 256 * m * n * 2
    for q in range(0, len(train_idx)):
        if q == 0:
            rec = np.broadcast_to(mean, x_test.shape).copy()
        else:
            atoms = vt[:q]
            coeff = (x_test - mean) @ atoms.T
            rec = mean + coeff @ atoms
        diff = x_test - rec
        num = float(np.sum(w_test[:, None] * diff * diff))
        den = float(np.sum(w_test[:, None] * x_test * x_test)) + 1e-30
        full_bytes = 4096 + (q + 1) * m * n * 2 + 256 * q * 2
        results.append({
            "dictionary_atoms": q,
            "heldout_weighted_relative_frobenius_error": math.sqrt(num / den),
            "full_layer_size_ratio_if_atoms_generalize": full_bytes / original,
        })
    return {
        "train_expert_positions_in_sample": [int(x) for x in train_idx],
        "heldout_expert_positions_in_sample": [int(x) for x in test_idx],
        "results": results,
        "caveat": "only eight train/eight heldout sampled experts; negative result is a screen, not a proof for all 256 experts",
    }


def independent_input_spectral_curve(experts: np.ndarray) -> list[dict[str, Any]]:
    """Exact aggregate Frobenius-error curve for independent per-expert input projections."""
    e, m, n = experts.shape
    totals = []
    eigvals = []
    for mat in experts:
        cov = mat.T @ mat
        eig = np.linalg.eigvalsh(cov).astype(np.float64)
        eig = np.maximum(eig, 0.0)
        eigvals.append(eig[::-1])
        totals.append(float(np.sum(eig)))
    original = 256 * m * n * 2
    boundary_ranks = [int(m * n / (factor * (m + n))) for factor in [2, 3, 5]]
    interesting = sorted({
        8, 16, 32, 64, 96, 128, 170, 204, 256, 341, 406, 512, 677, 768, 1016, 1024, n,
        *[r for r in boundary_ranks if 1 <= r <= n],
    })
    out = []
    for rank in interesting:
        if rank < 1 or rank > n:
            continue
        residual = 0.0
        total = 0.0
        for eig in eigvals:
            residual += float(np.sum(eig[rank:]))
            total += float(np.sum(eig))
        err = math.sqrt(residual / (total + 1e-30))
        full_bytes = 4096 + 256 * rank * (m + n) * 2
        out.append({
            "rank": rank,
            "relative_frobenius_error_exact": err,
            "full_layer_size_ratio_estimate": full_bytes / original,
        })
    return out


def independent_svd_results(experts: np.ndarray, ranks: list[int]) -> list[dict[str, Any]]:
    e, m, n = experts.shape
    max_rank = max(ranks)
    started = time.perf_counter()
    factors = []
    for mat in experts:
        u, s, vt = randomized_svd(mat, n_components=max_rank, random_state=SEED)
        factors.append((u, s, vt))
    decomp_s = time.perf_counter() - started
    out = []
    original = e * m * n * 2
    for rank in ranks:
        recon = []
        errors = []
        factor_bytes = 1024
        for i, (u, s, vt) in enumerate(factors):
            ui = u[:, :rank] * s[:rank]
            vi = vt[:rank]
            rec = ui @ vi
            recon.append(rec)
            errors.append(relerr(experts[i], rec))
            factor_bytes += (ui.size + vi.size) * 2
        out.append({
            "rank": rank,
            "mean_relative_frobenius_error": float(np.mean(errors)),
            "max_relative_frobenius_error": float(np.max(errors)),
            "sample_factor_bf16_bytes": factor_bytes,
            "sample_size_ratio": factor_bytes / original,
            "full_layer_factor_bf16_bytes_estimate": 256 * rank * (m + n) * 2 + 4096,
            "full_layer_size_ratio_estimate": (256 * rank * (m + n) * 2 + 4096) / (256 * m * n * 2),
            "decomposition_seconds": decomp_s,
        })
    return out


def fit_shared_input_basis(
    experts: np.ndarray,
    rank: int,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    e, m, n = experts.shape
    if weights is None:
        weights = np.ones(e, dtype=np.float32)
    scaled = np.concatenate([
        experts[i] * math.sqrt(float(weights[i])) for i in range(e)
    ], axis=0)
    _, _, vt = randomized_svd(scaled, n_components=rank, random_state=SEED)
    basis = vt.astype(np.float32)
    coeffs = np.einsum("emn,rn->emr", experts, basis, optimize=True)
    return basis, coeffs


def eval_shared_input_basis(
    experts: np.ndarray,
    ranks: list[int],
    weights: np.ndarray,
) -> list[dict[str, Any]]:
    e, m, n = experts.shape
    max_rank = max(ranks)
    started = time.perf_counter()
    basis, coeffs = fit_shared_input_basis(experts, max_rank, weights)
    fit_s = time.perf_counter() - started
    original = e * m * n * 2
    out = []
    for rank in ranks:
        b = basis[:rank]
        c = coeffs[:, :, :rank]
        recon = np.einsum("emr,rn->emn", c, b, optimize=True)
        sample_bytes = 1024 + (b.size + c.size) * 2
        full_bytes = 4096 + 256 * m * rank * 2 + rank * n * 2
        out.append({
            "rank": rank,
            "relative_frobenius_error": relerr(experts, recon),
            "routing_weighted_relative_frobenius_error": weighted_relerr(experts, recon, weights),
            "sample_factor_bf16_bytes": int(sample_bytes),
            "sample_size_ratio": float(sample_bytes / original),
            "full_layer_factor_bf16_bytes_estimate": int(full_bytes),
            "full_layer_size_ratio_estimate": float(full_bytes / (256 * m * n * 2)),
            "fit_seconds": fit_s,
        })
    return out


def expert_dictionary_pca(
    experts: np.ndarray,
    weights: np.ndarray | None = None,
) -> dict[str, Any]:
    e, m, n = experts.shape
    if weights is None:
        weights = np.ones(e, dtype=np.float32)
    w = weights.astype(np.float64)
    w = w / w.sum()
    flat = experts.reshape(e, -1).astype(np.float64)
    mean = np.sum(flat * w[:, None], axis=0)
    centered = flat - mean
    scaled = centered * np.sqrt(w)[:, None]
    u, s, vt = np.linalg.svd(scaled, full_matrices=False)
    results = []
    original = e * m * n * 2
    for q in range(0, e):
        if q == 0:
            rec_centered = np.zeros_like(centered)
        else:
            coeff_scaled = u[:, :q] * s[:q]
            rec_scaled = coeff_scaled @ vt[:q]
            rec_centered = rec_scaled / np.sqrt(w)[:, None]
        recon = (mean + rec_centered).reshape(e, m, n).astype(np.float32)
        sample_bytes = 1024 + (q + 1) * m * n * 2 + e * q * 2
        full_bytes = 4096 + (q + 1) * m * n * 2 + 256 * q * 2
        results.append({
            "dictionary_atoms": q,
            "relative_frobenius_error": relerr(experts, recon),
            "routing_weighted_relative_frobenius_error": weighted_relerr(experts, recon, weights),
            "sample_size_ratio": sample_bytes / original,
            "full_layer_size_ratio_if_atoms_generalize": full_bytes / (256 * m * n * 2),
            "sample_bytes": int(sample_bytes),
            "full_layer_bytes_estimate": int(full_bytes),
        })
    eigen = (s ** 2) / max(float(np.sum(s ** 2)), 1e-30)
    return {
        "normalized_centered_spectrum": [float(x) for x in eigen],
        "mean_only_relative_error": relerr(experts, np.broadcast_to(mean.reshape(m, n), (e, m, n))),
        "results": results,
    }


def quantize_uniform(x: np.ndarray, bits: int) -> tuple[np.ndarray, float]:
    """Row-wise symmetric integer quantization control.

    Row scales are the smallest useful baseline in this codebase.  This is still
    not Lloyd/GBTQ/optimal quantization, but it avoids overstating error through
    a single tensor-global absmax scale.
    """
    qmax = 2 ** (bits - 1) - 1
    scale_arr = np.max(np.abs(x), axis=-1, keepdims=True) / qmax
    scale_arr = np.where(scale_arr == 0.0, 1.0, scale_arr)
    q = np.clip(np.round(x / scale_arr), -qmax, qmax)
    return (q * scale_arr).astype(np.float32), float(np.mean(scale_arr))


def quantization_results(experts: np.ndarray) -> dict[str, Any]:
    e, m, n = experts.shape
    mean = experts.mean(axis=0)
    out = {"direct_scalar": [], "mean_delta_scalar": []}
    original_numel = e * m * n
    for bits in [8, 4, 2]:
        errs = []
        for mat in experts:
            rec, _ = quantize_uniform(mat, bits)
            errs.append(relerr(mat, rec))
        out["direct_scalar"].append({
            "bits": bits,
            "mean_relative_error": float(np.mean(errs)),
            "max_relative_error": float(np.max(errs)),
            "sample_payload_bytes_estimate": bits_bytes(original_numel, bits) + e * m * 4,
            "sample_size_ratio_before_codebook_metadata": (bits_bytes(original_numel, bits) + e * m * 4) / (original_numel * 2),
        })
        errs = []
        for mat in experts:
            delta = mat - mean
            rec_delta, _ = quantize_uniform(delta, bits)
            errs.append(relerr(mat, mean + rec_delta))
        out["mean_delta_scalar"].append({
            "bits": bits,
            "mean_relative_error": float(np.mean(errs)),
            "max_relative_error": float(np.max(errs)),
            "sample_payload_bytes_estimate": bits_bytes(original_numel, bits) + e * m * 4 + mean.size * 2,
            "sample_size_ratio_before_codebook_metadata": (bits_bytes(original_numel, bits) + e * m * 4 + mean.size * 2) / (original_numel * 2),
        })
    flat = experts.reshape(e, -1)
    centroid_results = []
    for clusters in sorted({1, 2, min(4, e)}):
        if clusters == 1:
            centers = flat.mean(axis=0, keepdims=True)
            labels = np.zeros(e, dtype=int)
        else:
            km = KMeans(n_clusters=clusters, n_init=4, random_state=SEED).fit(flat)
            centers = km.cluster_centers_
            labels = km.labels_
        residuals = flat - centers[labels]
        centroid_results.append({
            "clusters": int(clusters),
            "mean_relative_error_before_residual_coding": float(np.linalg.norm(residuals) / np.linalg.norm(flat)),
            "residual_to_original_energy_ratio": float(np.sum(residuals ** 2) / np.sum(flat ** 2)),
        })
    out["delta_clustering_tensor_error_before_residual_coding"] = centroid_results
    return out


def sample_rows(x: np.ndarray, count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if len(x) <= count:
        return x
    idx = rng.choice(len(x), size=count, replace=False)
    return x[idx]


def pq_evaluate_blocks(
    experts_by_layer: dict[str, np.ndarray],
    detail_layer: str,
    block_dim: int = 4,
    clusters: int = 64,
) -> dict[str, Any]:
    """Small block-VQ/RQ comparison for down-projection matrices.

    This is a tensor-error screen, not a production quantizer.  Codebooks are trained
    on bounded subsamples; indices are charged at exact physical bits.
    """
    detail = experts_by_layer[detail_layer]
    e, m, n = detail.shape
    blocks = detail.reshape(e, -1, block_dim)
    train_shared = sample_rows(blocks.reshape(-1, block_dim), 100_000, SEED)
    started = time.perf_counter()
    shared_km = MiniBatchKMeans(
        n_clusters=clusters,
        random_state=SEED,
        batch_size=8192,
        max_iter=40,
        n_init=1,
    ).fit(train_shared)

    cross_train = []
    for arr in experts_by_layer.values():
        cross_train.append(sample_rows(arr.reshape(arr.shape[0], -1, block_dim).reshape(-1, block_dim), 35_000, SEED))
    cross_km = MiniBatchKMeans(
        n_clusters=clusters,
        random_state=SEED + 1,
        batch_size=8192,
        max_iter=40,
        n_init=1,
    ).fit(np.concatenate(cross_train, axis=0))

    per_expert = []
    for i in range(min(4, e)):
        train_i = sample_rows(blocks[i], 50_000, SEED + i)
        km = MiniBatchKMeans(
            n_clusters=clusters,
            random_state=SEED + i,
            batch_size=8192,
            max_iter=40,
            n_init=1,
        ).fit(train_i)
        per_expert.append(km)

    def assign_chunked(km: MiniBatchKMeans, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        labels = np.empty(len(x), dtype=np.int32)
        for start in range(0, len(x), 100_000):
            labels[start:start + 100_000] = km.predict(x[start:start + 100_000])
        rec = km.cluster_centers_[labels].astype(np.float32)
        return labels, rec

    def eval_codebook(name: str, get_km, limit_e: int | None = None) -> dict[str, Any]:
        ee = e if limit_e is None else min(e, limit_e)
        errs = []
        mse_num = 0.0
        mse_den = 0.0
        total_blocks = 0
        residuals = []
        for i in range(ee):
            x = blocks[i].reshape(-1, block_dim)
            km = get_km(i)
            labels, rec_flat = assign_chunked(km, x)
            rec = rec_flat.reshape(m, n)
            errs.append(relerr(experts_by_layer[detail_layer][i], rec))
            diff = x - rec_flat
            mse_num += float(np.sum(diff ** 2))
            mse_den += float(np.sum(x ** 2))
            total_blocks += len(x)
            residuals.append(diff)
        index_bits = math.ceil(math.log2(clusters))
        payload = bits_bytes(total_blocks, index_bits)
        codebooks = ee * clusters * block_dim * 2 if name == "per_expert" else clusters * block_dim * 2
        return {
            "codebook": name,
            "experts_evaluated": int(ee),
            "mean_relative_frobenius_error": float(np.mean(errs)),
            "max_relative_frobenius_error": float(np.max(errs)),
            "aggregate_weighted_squared_error_ratio": float(mse_num / mse_den),
            "index_bits_per_block": index_bits,
            "bits_per_weight": index_bits / block_dim,
            "physical_bytes_indices": int(payload),
            "physical_bytes_codebooks_bf16": int(codebooks),
            "size_ratio_including_codebooks": float((payload + codebooks) / (ee * m * n * 2)),
            "residual_blocks_sample": np.concatenate([sample_rows(r, 30_000, SEED) for r in residuals], axis=0),
        }

    shared = eval_codebook("shared_cross_expert_same_layer", lambda i: shared_km, limit_e=len(per_expert))
    cross = eval_codebook("shared_cross_layer", lambda i: cross_km, limit_e=len(per_expert))
    per = eval_codebook("per_expert", lambda i: per_expert[i], limit_e=len(per_expert))

    # Residual quantization: second 64-entry codebook on residuals of the shared first stage.
    rq_train = shared["residual_blocks_sample"]
    rq_km = MiniBatchKMeans(
        n_clusters=clusters,
        random_state=SEED + 99,
        batch_size=8192,
        max_iter=40,
        n_init=1,
    ).fit(rq_train)
    rq_errs = []
    total_blocks = 0
    rq_experts = len(per_expert)
    for i in range(rq_experts):
        x = blocks[i].reshape(-1, block_dim)
        labels1, rec1 = assign_chunked(shared_km, x)
        residual = x - rec1
        labels2, rec2 = assign_chunked(rq_km, residual)
        rec = (rec1 + rec2).reshape(m, n)
        rq_errs.append(relerr(experts_by_layer[detail_layer][i], rec))
        total_blocks += len(x)
    index_bits = math.ceil(math.log2(clusters))
    rq_payload = 2 * bits_bytes(total_blocks, index_bits)
    rq_codebooks = 2 * clusters * block_dim * 2
    rq = {
        "experts_evaluated": int(rq_experts),
        "mean_relative_frobenius_error": float(np.mean(rq_errs)),
        "max_relative_frobenius_error": float(np.max(rq_errs)),
        "bits_per_weight": 2 * index_bits / block_dim,
        "physical_bytes_indices": int(rq_payload),
        "physical_bytes_codebooks_bf16": int(rq_codebooks),
        "size_ratio_including_codebooks": float((rq_payload + rq_codebooks) / (rq_experts * m * n * 2)),
    }

    for item in [shared, cross, per]:
        item.pop("residual_blocks_sample", None)
    return {
        "block_dim": block_dim,
        "clusters": clusters,
        "training_rows_shared": int(len(train_shared)),
        "training_seconds_including_cross_layer": float(time.perf_counter() - started),
        "results": [shared, cross, per],
        "two_stage_shared_residual_quantization": rq,
        "caveat": "small CPU subsample KMeans screen; not an optimized quantizer and not activation-weighted",
    }


def random_access_and_decode_model(m: int, n: int, experts_total: int = 256) -> dict[str, Any]:
    return {
        "matrix_shape": [m, n],
        "experts_total_per_layer": experts_total,
        "shared_input_basis": {
            "decode_formula": "y_i = (x B^T) A_i^T; shared xB^T reusable across active experts",
            "coefficient_bytes_per_active_expert_formula": "2*m*r for BF16 coefficients",
            "shared_basis_bytes_formula": "2*r*n per tensor, reusable across experts",
            "random_access": "yes, coefficient slabs are contiguous per expert; shared basis must also be resident or read once",
        },
        "sparse_residual": {
            "coo_bytes_per_nonzero": "2 bytes BF16 value + 4 bytes uint32 index, before block pointers",
            "bitmap_index_bytes_per_element": 0.125,
            "random_access": "possible with CSR/block index; naive COO scan is not acceptable",
        },
        "product_quantization": {
            "random_access": "yes for fixed-size blocks; indices have constant stride",
            "physical_index_bits_formula": "ceil(num_blocks*ceil(log2(K))/8), independent of empirical entropy",
        },
    }


def synthetic_tests() -> dict[str, Any]:
    rng = np.random.default_rng(SEED)
    e, m, n, rtrue = 12, 96, 64, 8
    out: dict[str, Any] = {"dimensions": {"experts": e, "m": m, "n": n}}

    # Positive control A: exact shared input basis plus small noise.
    btrue = rng.normal(size=(rtrue, n)).astype(np.float32)
    atrues = rng.normal(size=(e, m, rtrue)).astype(np.float32)
    pos = np.einsum("emr,rn->emn", atrues, btrue) + 0.01 * rng.normal(size=(e, m, n)).astype(np.float32)
    basis, coeffs = fit_shared_input_basis(pos, rtrue)
    rec = np.einsum("emr,rn->emn", coeffs[:, :, :rtrue], basis[:rtrue])
    neg = rng.normal(size=(e, m, n)).astype(np.float32)
    basis_n, coeffs_n = fit_shared_input_basis(neg, rtrue)
    rec_n = np.einsum("emr,rn->emn", coeffs_n[:, :, :rtrue], basis_n[:rtrue])
    out["shared_input_basis"] = {
        "positive_rank_error": relerr(pos, rec),
        "negative_random_rank_error": relerr(neg, rec_n),
        "positive_rank_size_ratio": (rtrue * n + e * m * rtrue) / (e * m * n),
        "negative_control_passed": relerr(neg, rec_n) > 0.70,
    }

    # Positive control B: matrix-space dictionary across experts.
    atoms = rng.normal(size=(2, m, n)).astype(np.float32)
    coeff = rng.normal(size=(e, 2)).astype(np.float32)
    dict_pos = np.einsum("ek,kmn->emn", coeff, atoms) + 0.005 * rng.normal(size=(e, m, n)).astype(np.float32)
    pd = expert_dictionary_pca(dict_pos)
    nd = expert_dictionary_pca(neg)
    out["matrix_space_dictionary"] = {
        "positive_q2_error": pd["results"][2]["relative_frobenius_error"],
        "negative_q2_error": nd["results"][2]["relative_frobenius_error"],
        "positive_spectrum_first4": pd["normalized_centered_spectrum"][:4],
        "negative_spectrum_first4": nd["normalized_centered_spectrum"][:4],
        "negative_control_passed": nd["results"][2]["relative_frobenius_error"] > 0.80,
    }

    # Positive control D: clustered experts with small deltas at fixed scalar-bit budget.
    c1 = rng.normal(size=(m, n)).astype(np.float32)
    c2 = rng.normal(size=(m, n)).astype(np.float32)
    clustered = []
    for i in range(e):
        center = c1 if i < e // 2 else c2
        clustered.append(center + 0.02 * rng.normal(size=(m, n)).astype(np.float32))
    clustered = np.stack(clustered)
    centers = np.stack([c1 if i < e // 2 else c2 for i in range(e)])
    for bits in [4, 2]:
        direct_errs = []
        delta_errs = []
        for i in range(e):
            rec, _ = quantize_uniform(clustered[i], bits)
            direct_errs.append(relerr(clustered[i], rec))
            drec, _ = quantize_uniform(clustered[i] - centers[i], bits)
            delta_errs.append(relerr(clustered[i], centers[i] + drec))
        out.setdefault("delta_quantization_positive", []).append({
            "bits": bits,
            "direct_error": float(np.mean(direct_errs)),
            "cluster_delta_error": float(np.mean(delta_errs)),
        })
    rand_direct = []
    rand_delta = []
    centers_rand = np.stack([neg[: e // 2].mean(axis=0) if i < e // 2 else neg[e // 2:].mean(axis=0) for i in range(e)])
    for i in range(e):
        rec, _ = quantize_uniform(neg[i], 4)
        rand_direct.append(relerr(neg[i], rec))
        drec, _ = quantize_uniform(neg[i] - centers_rand[i], 4)
        rand_delta.append(relerr(neg[i], centers_rand[i] + drec))
    out["delta_quantization_negative_4bit"] = {
        "direct_error": float(np.mean(rand_direct)),
        "cluster_delta_error": float(np.mean(rand_delta)),
        "negative_control_passed": float(np.mean(rand_delta)) >= 0.8 * float(np.mean(rand_direct)),
    }

    # Function-space control: different weights can be identical on a low-dimensional input subspace.
    input_rank = 8
    x = rng.normal(size=(256, n)).astype(np.float32) @ rng.normal(size=(n, n)).astype(np.float32)
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    x_low = (u[:, :input_rank] * s[:input_rank]) @ vt[:input_rank]
    w0 = rng.normal(size=(m, n)).astype(np.float32)
    null_noise = rng.normal(size=(m, n)).astype(np.float32)
    # Remove the input subspace component row-wise: differences vanish on x_low.
    v = vt[:input_rank]
    null_component = null_noise - (null_noise @ v.T) @ v
    w1 = w0 + 3.0 * null_component
    flat_cos = float(np.dot(w0.ravel(), w1.ravel()) / (np.linalg.norm(w0) * np.linalg.norm(w1)))
    y0 = x_low @ w0.T
    y1 = x_low @ w1.T
    out["function_space_control"] = {
        "weight_cosine_w0_w1": flat_cos,
        "relative_output_difference_on_low_rank_inputs": relerr(y0, y1),
        "demonstrates": "weight-space cosine is not a functional interchangeability metric",
        "real_activation_samples_available": False,
    }

    # Product-quantization control: clustered blocks should be compressible;
    # independent Gaussian blocks should not become equally compressible from the same codebook size.
    block_dim = 4
    nblocks = 4096
    prototypes = rng.normal(size=(8, block_dim)).astype(np.float32)
    prototype_ids = rng.integers(0, 8, size=nblocks)
    clustered_blocks = prototypes[prototype_ids] + 0.01 * rng.normal(size=(nblocks, block_dim)).astype(np.float32)
    random_blocks = rng.normal(size=(nblocks, block_dim)).astype(np.float32)

    def pq_block_error(x: np.ndarray) -> tuple[float, float]:
        km = KMeans(n_clusters=8, n_init=4, random_state=SEED).fit(x)
        rec = km.cluster_centers_[km.labels_].astype(np.float32)
        first = relerr(x, rec)
        resid = x - rec
        km2 = KMeans(n_clusters=8, n_init=4, random_state=SEED + 1).fit(resid)
        rec2 = rec + km2.cluster_centers_[km2.labels_].astype(np.float32)
        return first, relerr(x, rec2)

    pos_first, pos_rq = pq_block_error(clustered_blocks)
    neg_first, neg_rq = pq_block_error(random_blocks)
    index_bits = math.ceil(math.log2(8))
    out["product_quantization_control"] = {
        "block_dim": block_dim,
        "clusters_per_stage": 8,
        "physical_bits_per_weight_one_stage": index_bits / block_dim,
        "positive_clustered_error": pos_first,
        "negative_random_error": neg_first,
        "positive_clustered_two_stage_error": pos_rq,
        "negative_random_two_stage_error": neg_rq,
        "negative_control_passed": neg_first > 5.0 * max(pos_first, 1e-12),
        "physical_storage_note": "index bytes are ceil(num_blocks*index_bits/8); lower entropy alone does not reduce fixed-rate physical bytes",
    }
    return out


def fetch_current_sha(repo_id: str, timeout: int) -> str:
    """Read the current default-branch SHA without using a reusable metadata cache."""
    url = f"https://huggingface.co/api/models/{repo_id}"
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return str(json.loads(response.read().decode())["sha"])


def real_weight_tests(args: argparse.Namespace) -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[3]
    counts = load_routing_counts(repo_root / "results/phase2/imatrix_routing_summary.json")
    repo = "Qwen/Qwen4-35B-A3B"
    requested_revision = args.revision
    current_sha = fetch_current_sha(repo, args.timeout) if requested_revision == "main" else None
    resolved_revision = current_sha if requested_revision == "main" else requested_revision
    revision_cache = Path(args.cache_dir) / "revisions" / resolved_revision
    ckpt = HfStreamingCheckpoint(
        repo,
        revision=resolved_revision,
        cache_dir=revision_cache,
        timeout=args.timeout,
    )
    tensors = ckpt.tensors()
    shape_info = {}
    for layer in [0, 10, 39]:
        for kind in ["gate_up_proj", "down_proj"]:
            name = f"model.language_model.layers.{layer}.mlp.experts.{kind}"
            info = tensors[name]
            shape_info[name] = {
                "file": info.file,
                "dtype": info.dtype,
                "shape": list(info.shape),
                "bytes": info.nbytes,
                "expert_slice_bytes": info.nbytes // info.shape[0],
            }

    started = time.perf_counter()
    loaded: dict[tuple[int, str], np.ndarray] = {}
    jobs = []
    for layer in [0, 10, 39]:
        jobs.append((layer, "down_proj"))
    jobs.append((0, "gate_up_proj"))

    def load_job(job: tuple[int, str]) -> tuple[tuple[int, str], np.ndarray]:
        layer, kind = job
        name = f"model.language_model.layers.{layer}.mlp.experts.{kind}"
        return job, download_experts(ckpt, name, EXPERT_IDS)

    with ThreadPoolExecutor(max_workers=3) as pool:
        for job, arr in pool.map(load_job, jobs):
            loaded[job] = arr
    download_seconds = time.perf_counter() - started

    results: dict[str, Any] = {
        "repository": repo,
        "requested_revision": requested_revision,
        "resolved_revision": resolved_revision,
        "api_sha_at_runtime": current_sha,
        "reference_revision_when_first_measured": REVISION,
        "cache_layout": "revision-specific cache directory prevents stale shard headers or index metadata reuse",
        "checkpoint_index_total_size_bytes": 113646523896,
        "expert_ids": EXPERT_IDS,
        "sample_selection": "frequency-stratified global aggregate ranks 0,1,16,32,48,64,80,96,112,128,144,160,176,191,207,223; not a random unbiased layer sample",
        "download_seconds_parallel": download_seconds,
        "shape_info": shape_info,
        "tensors": {},
    }

    down_by_layer = {}
    for layer in [0, 10, 39]:
        down_by_layer[str(layer)] = loaded[(layer, "down_proj")]

    for (layer, kind), experts in sorted(loaded.items()):
        weights = np.array([counts[str(layer)][i] + 0.5 for i in EXPERT_IDS], dtype=np.float32)
        weights = weights / weights.sum()
        m, n = experts.shape[1:]
        if kind == "down_proj":
            ranks = [32, 64, 128, 256] if layer == 0 else [64, 128]
        else:
            ranks = [64, 128, 256]
        tensor_key = f"layer{layer}.{kind}"
        record: dict[str, Any] = {
            "shape_per_expert": [m, n],
            "routing_weights_normalized": [float(x) for x in weights],
            "routing_counts": [counts[str(layer)][i] for i in EXPERT_IDS],
            "independent_randomized_svd": independent_svd_results(experts, ranks),
            "independent_input_spectral_curve_exact": independent_input_spectral_curve(experts),
            "shared_input_spectral_curve_unweighted_exact": input_basis_spectral_curve(experts),
            "shared_input_spectral_curve_routing_weighted_exact": input_basis_spectral_curve(experts, weights),
            "shared_input_generalization_unweighted": shared_input_generalization_curve(experts),
            "shared_input_generalization_routing_weighted": shared_input_generalization_curve(experts, weights),
            "matrix_dictionary_generalization_unweighted": matrix_dictionary_generalization(experts),
            "matrix_dictionary_generalization_routing_weighted": matrix_dictionary_generalization(experts, weights),
            "shared_input_basis_unweighted": eval_shared_input_basis(experts, ranks, np.ones(len(experts), dtype=np.float32)),
            "shared_input_basis_routing_weighted": eval_shared_input_basis(experts, ranks, weights),
            "matrix_space_dictionary_unweighted": expert_dictionary_pca(experts),
            "matrix_space_dictionary_routing_weighted": expert_dictionary_pca(experts, weights),
            "scalar_and_delta_quantization": quantization_results(experts),
            "random_access_decode_model": random_access_and_decode_model(m, n),
        }
        flat = experts.reshape(len(experts), -1)
        normalized = flat / np.linalg.norm(flat, axis=1, keepdims=True)
        sim = normalized @ normalized.T
        offdiag = sim[~np.eye(len(experts), dtype=bool)]
        record["pairwise_weight_cosine"] = {
            "mean_offdiag": float(offdiag.mean()),
            "mean_abs_offdiag": float(np.abs(offdiag).mean()),
            "max_abs_offdiag": float(np.max(np.abs(offdiag))),
        }
        results["tensors"][tensor_key] = record

    results["down_proj_product_quantization_layer0"] = pq_evaluate_blocks(down_by_layer, "0")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default="/tmp/qwen4_agent3_cache")
    parser.add_argument("--revision", default="main", help="HF revision to read; use main for the live default branch or an exact SHA for replay")
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--skip-real", action="store_true")
    parser.add_argument("--out")
    args = parser.parse_args()
    if args.out is None:
        name = "agent3_synthetic_only.json" if args.skip_real else "agent3_measurements.json"
        args.out = str(Path(__file__).with_name(name))

    output: dict[str, Any] = {
        "seed": SEED,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scope": "tensor-level CPU screens; no end-to-end Qwen4 quality claim",
        "synthetic": synthetic_tests(),
    }
    if not args.skip_real:
        output["real_weights"] = real_weight_tests(args)
    output["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(output, indent=2, sort_keys=True))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
