#!/usr/bin/env python3
"""Run a bounded exact-lossless compression audit on representative tensor bytes."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from qwen4boom.compression import (
    bf16_component_stats,
    bitplane_stats,
    block_dedup_stats,
    compression_measurements,
    delta_codec_stats,
)
from qwen4boom.hf_stream import HfStreamingCheckpoint

SEED = 20261207


def first_matching(names: list[str], predicate) -> str | None:
    for name in names:
        if predicate(name):
            return name
    return None


def outermost_count_for_budget(info, target_bytes: int) -> int:
    rows = int(np.prod(info.shape[1:], dtype=np.int64)) if len(info.shape) > 1 else 1
    row_bytes = rows * info.itemsize
    return max(1, min(info.shape[0], target_bytes // row_bytes))


def add_case(cases: list[dict[str, Any]], label: str, name: str, start: int, count: int, notes: str) -> None:
    cases.append({"label": label, "tensor": name, "start": start, "count": count, "notes": notes})


def build_cases(ckpt: HfStreamingCheckpoint, target_bytes: int) -> list[dict[str, Any]]:
    tensors = ckpt.tensors()
    names = sorted(tensors)
    cases: list[dict[str, Any]] = []

    expert_specs = [
        ("expert_gate_up_early", "model.language_model.layers.0.mlp.experts.gate_up_proj", 3),
        ("expert_gate_up_middle", "model.language_model.layers.20.mlp.experts.gate_up_proj", 91),
        ("expert_down_late", "model.language_model.layers.39.mlp.experts.down_proj", 140),
    ]
    for label, name, expert_idx in expert_specs:
        if name in tensors:
            add_case(cases, label, name, expert_idx, 1, "one complete routed-expert matrix selected by fixed seed")

    linear_name = first_matching(names, lambda n: ".layers.0.linear_attn.in_proj_qkv.weight" in n)
    if linear_name:
        count = outermost_count_for_budget(tensors[linear_name], target_bytes)
        add_case(cases, "linear_attention_in_proj_qkv_early", linear_name, 0, count, "leading contiguous output rows")

    full_q = first_matching(names, lambda n: ".layers.3.self_attn.q_proj.weight" in n)
    if full_q:
        count = outermost_count_for_budget(tensors[full_q], target_bytes)
        add_case(cases, "full_attention_q_proj_layer3", full_q, 0, count, "leading contiguous output rows")

    for label, pattern in (("token_embeddings", "embed_tokens.weight"), ("output_head", "lm_head.weight")):
        name = first_matching(names, lambda n, p=pattern: p in n)
        if name:
            count = outermost_count_for_budget(tensors[name], target_bytes)
            add_case(cases, label, name, 0, count, "leading contiguous rows; random-access rows are not necessarily represented")

    ngram = first_matching(names, lambda n: ".ngram_embedding.shard_0.weight" in n)
    if ngram:
        count = outermost_count_for_budget(tensors[ngram], target_bytes // 2)
        add_case(cases, "ngram_embedding_shard0", ngram, 0, count, "leading contiguous n-gram rows")

    vision = first_matching(names, lambda n: ("visual" in n or "vision" in n) and n.endswith("weight") and tensors[n].nbytes > target_bytes)
    if vision:
        count = outermost_count_for_budget(tensors[vision], target_bytes)
        add_case(cases, "vision_weight_sample", vision, 0, count, "leading contiguous rows")

    return cases


def audit_payload(data: bytes, run_lzma: bool) -> dict[str, Any]:
    started = time.perf_counter()
    result = compression_measurements(data, run_lzma=run_lzma)
    result["bf16_components"] = bf16_component_stats(data)
    result["delta_transforms"] = delta_codec_stats(data)
    result["bitplanes"] = bitplane_stats(data)
    result["block_dedup_4k"] = block_dedup_stats(data, 4096)
    result["measurement_seconds"] = time.perf_counter() - started
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="Qwen/Qwen4-35B-A3B")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--cache-dir", default="data/hf_cache")
    parser.add_argument("--out", default="results/compression_audit.json")
    parser.add_argument("--target-bytes", type=int, default=4 * 1024 * 1024)
    parser.add_argument("--no-lzma", action="store_true")
    args = parser.parse_args()

    ckpt = HfStreamingCheckpoint(args.repo, args.revision, args.cache_dir)
    tensors = ckpt.tensors()
    cases = build_cases(ckpt, args.target_bytes)
    results = []
    total_downloaded = 0
    for case in cases:
        info = tensors[case["tensor"]]
        started = time.perf_counter()
        data = ckpt.cached_first_dim(case["tensor"], case["start"], case["count"], namespace="compression_samples")
        download_seconds = time.perf_counter() - started
        total_downloaded += len(data)
        entry = {
            **case,
            "dtype": info.dtype,
            "shape": list(info.shape),
            "sample_bytes": len(data),
            "download_or_cache_seconds": download_seconds,
            "audit": audit_payload(data, run_lzma=not args.no_lzma),
        }
        results.append(entry)
        print(f"{case['label']}: {len(data)/2**20:.2f} MiB zstd3={entry['audit']['zstd3']['ratio']:.4f}")

    output = {
        "repository": args.repo,
        "revision": ckpt.api_info().get("sha"),
        "seed": SEED,
        "method_scope": "EXACT lossless transforms/codecs on byte samples; no quality inference",
        "target_bytes_per_case": args.target_bytes,
        "total_sample_bytes": total_downloaded,
        "cases": results,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, indent=2, sort_keys=True))
    print(f"wrote {out}; sampled {total_downloaded/2**20:.1f} MiB")


if __name__ == "__main__":
    main()
