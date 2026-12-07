#!/usr/bin/env python3
"""Bounded n-gram embedding compression experiments preserving random-row access."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import randomized_svd

from qwen4boom.compression import compression_measurements, zstd_compress, byte_entropy_bits_per_byte
from qwen4boom.hf_stream import HfStreamingCheckpoint, tensor_bytes_to_float32, float32_to_bf16_bytes

SEED = 20261207


def rel_fro(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(a))


def load_ngram_sample(ckpt: HfStreamingCheckpoint, tensor: str, blocks: int, rows_per_block: int) -> tuple[np.ndarray, np.ndarray, int]:
    info = ckpt.tensors()[tensor]
    row_data = ckpt.cached_random_row_blocks(tensor, blocks, rows_per_block, SEED, namespace="ngram_samples")
    rows = []
    indices = []
    for start, payload in row_data:
        arr = tensor_bytes_to_float32(payload, info.dtype).reshape(rows_per_block, info.shape[1])
        rows.append(arr)
        indices.extend(range(start, start + rows_per_block))
    return np.concatenate(rows), np.array(indices, dtype=np.int64), info.shape[1]


def product_quantize(rows: np.ndarray, subdim: int, clusters: int) -> dict[str, Any]:
    n, dim = rows.shape
    if dim % subdim:
        raise ValueError("subdim must divide row dimension")
    parts = dim // subdim
    indices = np.empty((n, parts), dtype=np.uint8)
    codebooks = []
    recon = np.empty_like(rows)
    started = time.perf_counter()
    for part in range(parts):
        x = rows[:, part * subdim:(part + 1) * subdim]
        km = MiniBatchKMeans(n_clusters=clusters, random_state=SEED + part, batch_size=4096, n_init=3, max_iter=100)
        km.fit(x)
        idx = km.predict(x).astype(np.uint8)
        cent = km.cluster_centers_.astype(np.float32)
        indices[:, part] = idx
        recon[:, part * subdim:(part + 1) * subdim] = cent[idx]
        codebooks.append(cent)
    elapsed = time.perf_counter() - started
    idx_blob = indices.tobytes()
    idx_zstd = len(zstd_compress(idx_blob, 9))
    codebook_bytes = sum(c.size * 2 for c in codebooks)
    original_bytes = rows.size * 2
    encoded = idx_zstd + codebook_bytes + 2048
    ops_per_row = parts * clusters * subdim * 0 + parts  # row decode is gather/add only after codebook load
    return {
        "method": "product_quantization",
        "subdim": subdim,
        "parts": parts,
        "clusters": clusters,
        "relative_frobenius_error_sample": rel_fro(rows, recon),
        "indices_raw_bytes": len(idx_blob),
        "indices_entropy_bits_per_byte": byte_entropy_bits_per_byte(idx_blob),
        "indices_zstd9_bytes": idx_zstd,
        "codebook_bf16_bytes": codebook_bytes,
        "approximate_encoded_bytes_sample": encoded,
        "approximate_size_ratio_sample": encoded / original_bytes,
        "estimated_random_row_decode_scalar_adds": int(ops_per_row),
        "random_row_access_preserved": True,
        "fit_encode_seconds": elapsed,
        "quality_category": "APPROXIMATE",
    }


def low_rank(rows: np.ndarray, ranks: list[int]) -> list[dict[str, Any]]:
    max_rank = max(ranks)
    started = time.perf_counter()
    u, s, vt = randomized_svd(rows, n_components=max_rank, random_state=SEED)
    elapsed = time.perf_counter() - started
    out = []
    n, dim = rows.shape
    original_bytes = rows.size * 2
    for rank in ranks:
        coeff = u[:, :rank] * s[:rank]
        recon = coeff @ vt[:rank]
        # Full-table extrapolation: row coefficients remain N*r and basis is r*d.
        # BF16 storage is assumed for both; this is optimistic because training/metadata costs are excluded.
        estimated_full_ratio = (rank / dim) + (rank * dim) / (10_000_000 * dim)
        sample_bytes = (coeff.size + vt[:rank].size) * 2 + 1024
        out.append({
            "method": "low_rank_factorization",
            "rank": rank,
            "relative_frobenius_error_sample": rel_fro(rows, recon),
            "sample_factor_bf16_bytes": sample_bytes,
            "sample_size_ratio": sample_bytes / original_bytes,
            "optimistic_full_table_size_ratio_estimate": estimated_full_ratio,
            "estimated_random_row_decode_scalar_multiplies": rank * dim,
            "random_row_access_preserved": True,
            "svd_seconds": elapsed,
            "quality_category": "APPROXIMATE",
        })
    return out


def index_predictor(rows: np.ndarray, indices: np.ndarray, feature_dim: int = 32) -> dict[str, Any]:
    # Deliberately simple fixed spectral/hashed index features.  This tests whether a tiny
    # learned predictor explains enough row variance to reduce residual storage.
    rng = np.random.default_rng(SEED)
    freq = rng.uniform(0.02, 3.0, size=feature_dim // 2)
    phases = rng.uniform(0, 2 * np.pi, size=feature_dim // 2)
    z = indices.astype(np.float64) / max(indices.max(), 1)
    feats = np.empty((len(indices), feature_dim), dtype=np.float32)
    feats[:, 0::2] = np.sin(z[:, None] * freq[None, :] + phases[None, :])
    feats[:, 1::2] = np.cos(z[:, None] * freq[None, :] + phases[None, :])
    xtx = feats.T @ feats + np.eye(feature_dim, dtype=np.float32) * 1e-3
    beta = np.linalg.solve(xtx, feats.T @ rows).astype(np.float32)
    pred = feats @ beta
    residual = rows - pred
    residual_bf16 = float32_to_bf16_bytes(residual)
    raw_bf16 = float32_to_bf16_bytes(rows)
    out = {
        "method": "learned_index_predictor_plus_residual",
        "feature_dim": feature_dim,
        "predictor_parameters": int(beta.size),
        "predictor_bf16_bytes": beta.size * 2,
        "relative_frobenius_error_if_predictor_omitted": rel_fro(rows, pred),
        "residual_variance_ratio": float(np.mean(residual ** 2) / np.mean(rows ** 2)),
        "raw_rows_zstd9_bytes": len(zstd_compress(raw_bf16, 9)),
        "residual_bf16_zstd9_bytes": len(zstd_compress(residual_bf16, 9)),
        "residual_compression_improvement_bytes": len(zstd_compress(raw_bf16, 9)) - len(zstd_compress(residual_bf16, 9)),
        "estimated_random_row_decode_scalar_multiplies": feature_dim * rows.shape[1],
        "random_row_access_preserved": True,
        "quality_category": "APPROXIMATE unless residual is exactly represented with a formally verified exact arithmetic scheme",
    }
    out["residual_zstd_ratio_vs_raw_zstd"] = out["residual_bf16_zstd9_bytes"] / out["raw_rows_zstd9_bytes"]
    return out


def row_dedup_and_entropy(rows: np.ndarray) -> dict[str, Any]:
    bf16 = float32_to_bf16_bytes(rows)
    row_bytes = rows.shape[1] * 2
    row_hashes = [hash(bf16[i:i + row_bytes]) for i in range(0, len(bf16), row_bytes)]
    compressed = compression_measurements(bf16, run_lzma=False)
    return {
        "raw_rows": compressed,
        "rows": rows.shape[0],
        "duplicate_rows_in_sample": len(row_hashes) - len(set(row_hashes)),
        "mean_row_byte_entropy": float(np.mean([byte_entropy_bits_per_byte(bf16[i:i + row_bytes]) for i in range(0, min(len(bf16), row_bytes * 512), row_bytes)])),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="Qwen/Qwen4-35B-A3B")
    parser.add_argument("--cache-dir", default="data/hf_cache")
    parser.add_argument("--out", default="results/ngram_compression.json")
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--rows-per-block", type=int, default=512)
    args = parser.parse_args()

    tensor = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
    ckpt = HfStreamingCheckpoint(args.repo, cache_dir=args.cache_dir)
    rows, indices, dim = load_ngram_sample(ckpt, tensor, args.blocks, args.rows_per_block)
    output: dict[str, Any] = {
        "repository": args.repo,
        "revision": ckpt.api_info().get("sha"),
        "seed": SEED,
        "tensor": tensor,
        "sample_rows": int(rows.shape[0]),
        "row_dimension": int(dim),
        "sample_method": f"{args.blocks} reproducible contiguous blocks of {args.rows_per_block} rows; not uniform independent rows",
        "lossless_baseline": row_dedup_and_entropy(rows),
        "experiments": [],
    }
    print("sample", rows.shape)
    for subdim in (16, 32, 64):
        print("pq", subdim)
        output["experiments"].append(product_quantize(rows, subdim, 256))
    output["experiments"].extend(low_rank(rows, [8, 16, 32, 64]))
    output["experiments"].append(index_predictor(rows, indices))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, indent=2, sort_keys=True))
    print("wrote", out)


if __name__ == "__main__":
    main()
