#!/usr/bin/env python3
"""Measure exact static Huffman coding over BF16-as-u16 symbols for representative tensors."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from qwen4boom.entropy_coding import huffman_u16_measure
from qwen4boom.hf_stream import HfStreamingCheckpoint

CASES = [
    ("expert_gate_up_early", "model.language_model.layers.0.mlp.experts.gate_up_proj", 3, 1),
    ("full_attention_q_proj_layer3", "model.language_model.layers.3.self_attn.q_proj.weight", 0, 1024),
    ("output_head", "lm_head.weight", 0, 1024),
    ("ngram_embedding_shard0", "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight", 0, 8192),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="Qwen/Qwen4-35B-A3B")
    parser.add_argument("--cache-dir", default="data/hf_cache")
    parser.add_argument("--out", default="results/huffman_u16_audit.json")
    args = parser.parse_args()
    ckpt = HfStreamingCheckpoint(args.repo, cache_dir=args.cache_dir)
    rows = []
    for label, tensor, start, count in CASES:
        data = ckpt.cached_first_dim(tensor, start, count, namespace="compression_samples")
        started = time.perf_counter()
        result = huffman_u16_measure(data)
        result["seconds"] = time.perf_counter() - started
        result.update({"label": label, "tensor": tensor, "start": start, "count": count})
        rows.append(result)
        print(label, result["ratio_including_metadata"], result["exact_roundtrip"])
    out = {
        "repository": args.repo,
        "revision": ckpt.api_info().get("sha"),
        "method_scope": "EXACT static Huffman coding over u16/BF16 symbols; includes explicit 64 KiB code-length table metadata",
        "cases": rows,
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, sort_keys=True))
    print("wrote", path)


if __name__ == "__main__":
    main()
