#!/usr/bin/env python3
"""Vector/additive dictionary compression and direct-LUT execution microbenchmarks."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import MiniBatchKMeans

from qwen4boom.compression import zstd_compress, byte_entropy_bits_per_byte
from qwen4boom.hf_stream import HfStreamingCheckpoint, tensor_bytes_to_float32, float32_to_bf16_bytes

SEED = 20261207


def encode_blocks(km: MiniBatchKMeans, blocks: np.ndarray) -> np.ndarray:
    out = np.empty(len(blocks), dtype=np.uint8)
    batch = 65536
    for start in range(0, len(blocks), batch):
        out[start:start + batch] = km.predict(blocks[start:start + batch]).astype(np.uint8)
    return out


def train_codebook(blocks: np.ndarray, clusters: int, seed: int, train_cap: int = 65536) -> MiniBatchKMeans:
    rng = np.random.default_rng(seed)
    if len(blocks) > train_cap:
        train = blocks[rng.choice(len(blocks), train_cap, replace=False)]
    else:
        train = blocks
    km = MiniBatchKMeans(n_clusters=clusters, random_state=seed, batch_size=8192, n_init=3, max_iter=120)
    km.fit(train)
    return km


def quantize_matrix(w: np.ndarray, block_size: int, clusters: int, additive_stages: int) -> dict[str, Any]:
    rows, n = w.shape
    if n % block_size:
        raise ValueError("block size must divide input dimension")
    groups = n // block_size
    blocks = w.reshape(rows * groups, block_size)
    total_blocks = len(blocks)
    residual = blocks.copy()
    codebooks = []
    indices_all = []
    reconstruction = np.zeros_like(blocks)
    timings = {}
    for stage in range(additive_stages):
        started = time.perf_counter()
        km = train_codebook(residual, clusters, SEED + stage)
        idx = encode_blocks(km, residual)
        cent = km.cluster_centers_.astype(np.float32)
        reconstruction += cent[idx]
        residual = blocks - reconstruction
        timings[f"stage{stage}_fit_encode_seconds"] = time.perf_counter() - started
        codebooks.append(cent)
        indices_all.append(idx)
    recon_matrix = reconstruction.reshape(rows, groups, block_size).reshape(rows, n)
    err = float(np.linalg.norm(w - recon_matrix) / np.linalg.norm(w))
    index_bytes_raw = sum(x.nbytes for x in indices_all)
    index_blob = np.concatenate(indices_all).tobytes()
    index_zstd = len(zstd_compress(index_blob, 9))
    codebook_bytes = sum(c.size * 2 for c in codebooks)  # BF16 storage assumption
    residual_bf16 = float32_to_bf16_bytes((blocks - reconstruction).astype(np.float32))
    residual_zstd = len(zstd_compress(residual_bf16, 9))
    original_bytes = w.size * 2
    approximate_bytes = index_zstd + codebook_bytes + 2048
    return {
        "block_size": block_size,
        "clusters_per_stage": clusters,
        "additive_stages": additive_stages,
        "groups_per_row": groups,
        "blocks": total_blocks,
        "relative_frobenius_error": err,
        "original_bf16_bytes": original_bytes,
        "indices_raw_bytes": index_bytes_raw,
        "indices_entropy_bits_per_byte": byte_entropy_bits_per_byte(index_blob),
        "indices_zstd9_bytes": index_zstd,
        "codebook_bf16_bytes": codebook_bytes,
        "approximate_encoded_bytes_without_residual": approximate_bytes,
        "approximate_size_ratio_without_residual": approximate_bytes / original_bytes,
        "residual_bf16_zstd9_bytes": residual_zstd,
        "approximate_encoded_bytes_with_residual": approximate_bytes + residual_zstd,
        "approximate_size_ratio_with_residual": (approximate_bytes + residual_zstd) / original_bytes,
        "quality_category": "APPROXIMATE; residual inclusion does not make the quantization mathematically lossless",
        "timings": timings,
        # Retain small arrays in memory for benchmark path only; not serialized.
        "_arrays": (indices_all, codebooks, groups),
    }


def benchmark_lut(w: np.ndarray, qres: dict[str, Any], iterations: int = 50) -> dict[str, Any]:
    rows, n = w.shape
    indices_all, codebooks, groups = qres["_arrays"]
    block_size = qres["block_size"]
    rng = np.random.default_rng(SEED)
    x = rng.normal(size=n).astype(np.float32)
    xg = x.reshape(groups, block_size)

    # Direct dense matrix-vector multiplication.
    np.matmul(w, x)
    started = time.perf_counter()
    for _ in range(iterations):
        direct_y = np.matmul(w, x)
    direct_s = (time.perf_counter() - started) / iterations

    def lut_eval() -> np.ndarray:
        # One shared dictionary per additive stage; LUT construction is per token.
        luts = [c @ xg.T for c in codebooks]  # [clusters, groups]
        idx2 = indices_all[0].reshape(rows, groups)
        out = luts[0][idx2, np.arange(groups)].sum(axis=1)
        for stage in range(1, len(codebooks)):
            idxs = indices_all[stage].reshape(rows, groups)
            out += luts[stage][idxs, np.arange(groups)].sum(axis=1)
        return out

    lut_eval()
    started = time.perf_counter()
    for _ in range(iterations):
        lut_y = lut_eval()
    lut_s = (time.perf_counter() - started) / iterations
    execution_error = float(np.linalg.norm(direct_y - lut_y) / np.linalg.norm(direct_y))
    direct_flops = 2 * rows * n
    lut_flops = len(codebooks) * (2 * len(codebooks[0]) * n + rows * groups)
    return {
        "direct_float32_matmul_seconds": direct_s,
        "lut_plus_gather_seconds": lut_s,
        "lut_slowdown_factor": lut_s / direct_s,
        "execution_output_relative_error_vs_dense_original": execution_error,
        "direct_flops_approx": direct_flops,
        "lut_construction_plus_gather_flops_approx": lut_flops,
        "lut_flop_ratio_approx": lut_flops / direct_flops,
        "cpu_benchmark_scope": "NumPy/OpenBLAS float32 on this VM; not RX 570 and not GPU",
    }


def strip_private_arrays(result: dict[str, Any]) -> dict[str, Any]:
    result = dict(result)
    result.pop("_arrays", None)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="Qwen/Qwen4-35B-A3B")
    parser.add_argument("--cache-dir", default="data/hf_cache")
    parser.add_argument("--out", default="results/dictionary_execution.json")
    args = parser.parse_args()
    tensor = "model.language_model.layers.0.mlp.experts.gate_up_proj"
    expert = 3
    ckpt = HfStreamingCheckpoint(args.repo, cache_dir=args.cache_dir)
    info = ckpt.tensors()[tensor]
    raw = ckpt.cached_first_dim(tensor, expert, 1, namespace="compression_samples")
    w = tensor_bytes_to_float32(raw, info.dtype).reshape(info.shape[1:])
    output: dict[str, Any] = {
        "repository": args.repo,
        "revision": ckpt.api_info().get("sha"),
        "seed": SEED,
        "tensor": tensor,
        "expert": expert,
        "matrix_shape": list(w.shape),
        "scope": "single-expert tensor-level approximate compression and CPU microbenchmark",
        "results": [],
    }
    for block_size in (4, 8, 16):
        for stages in (1, 2):
            print("quantizing", block_size, "stages", stages)
            q = quantize_matrix(w, block_size, 256, stages)
            bench = benchmark_lut(w, q)
            public = strip_private_arrays(q)
            public["execution_benchmark"] = bench
            output["results"].append(public)
            print(block_size, stages, "err", round(public["relative_frobenius_error"], 4), "ratio", round(public["approximate_size_ratio_without_residual"], 4), "lut slowdown", round(bench["lut_slowdown_factor"], 2))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, indent=2, sort_keys=True))
    print("wrote", out)


if __name__ == "__main__":
    main()
