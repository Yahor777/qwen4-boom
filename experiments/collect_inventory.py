#!/usr/bin/env python3
"""Collect exact checkpoint metadata and construct a parameter/storage inventory."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

from qwen4boom.hf_stream import HfStreamingCheckpoint


def classify_tensor(name: str) -> str:
    # Optional/subsystem ownership takes precedence over layer-internal type.
    if name.startswith("mtp.") or ".mtp." in name or name.startswith("model.mtp"):
        return "mtp"
    if ".visual." in name or name.startswith("model.visual") or ".vision." in name:
        return "vision"
    if ".mlp.experts." in name:
        return "routed_experts"
    if ".mlp.shared_expert." in name or ".shared_expert_gate." in name:
        return "shared_expert"
    if ".mlp.gate.weight" in name:
        return "router"
    if ".ngram_embedding." in name or ".ple." in name:
        return "ngram_embeddings"
    if ".linear_attn." in name:
        return "gated_deltanet_linear_attention"
    if ".self_attn." in name:
        return "full_attention"
    if "embed_tokens.weight" in name:
        return "token_embeddings"
    if name.startswith("lm_head"):
        return "output_head"
    if "hyper_connection" in name:
        return "hyper_connection"
    if "norm" in name:
        return "normalization"
    return "other"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", default="Qwen/Qwen4-35B-A3B")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--cache-dir", default="data/hf_cache")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = HfStreamingCheckpoint(args.repo, args.revision, args.cache_dir)
    api = ckpt.api_info()
    config = json.loads(ckpt.fetch_small_file("config.json").decode())
    generation_config = json.loads(ckpt.fetch_small_file("generation_config.json").decode())
    index = ckpt.index()
    tensors = ckpt.tensors()

    rows = []
    groups: dict[str, dict[str, float]] = defaultdict(lambda: {"tensors": 0, "parameters": 0, "bytes": 0})
    dtype_groups: dict[str, dict[str, float]] = defaultdict(lambda: {"tensors": 0, "parameters": 0, "bytes": 0})
    files: dict[str, dict[str, float]] = defaultdict(lambda: {"tensors": 0, "parameters": 0, "bytes": 0})
    for name, info in sorted(tensors.items()):
        category = classify_tensor(name)
        row = {
            "name": name,
            "category": category,
            "file": info.file,
            "dtype": info.dtype,
            "shape": "x".join(map(str, info.shape)),
            "numel": info.numel,
            "bytes": info.nbytes,
            "data_offset_start": info.data_offsets[0],
            "data_offset_end": info.data_offsets[1],
        }
        rows.append(row)
        for group in (groups[category], dtype_groups[info.dtype], files[info.file]):
            group["tensors"] += 1
            group["parameters"] += info.numel
            group["bytes"] += info.nbytes

    csv_path = out_dir / "tensor_inventory.csv"
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    total_params = sum(x.numel for x in tensors.values())
    total_bytes = sum(x.nbytes for x in tensors.values())
    summary = {
        "repository": args.repo,
        "requested_revision": args.revision,
        "checkpoint_revision_sha": api.get("sha"),
        "last_modified": api.get("lastModified"),
        "config": config,
        "generation_config": generation_config,
        "index_metadata": index.get("metadata", {}),
        "tensor_count": len(tensors),
        "parameter_count": total_params,
        "parameter_count_billion": total_params / 1e9,
        "checkpoint_payload_bytes": total_bytes,
        "checkpoint_payload_gib": total_bytes / 2**30,
        "index_total_size_bytes": index.get("metadata", {}).get("total_size"),
        "by_category": dict(sorted(groups.items())),
        "by_dtype": dict(sorted(dtype_groups.items())),
        "by_file": dict(sorted(files.items())),
        "unclassified_tensors": [r["name"] for r in rows if r["category"] == "other"],
    }
    (out_dir / "model_inventory.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps({
        "tensors": len(tensors),
        "parameters_billion": round(total_params / 1e9, 4),
        "payload_gib": round(total_bytes / 2**30, 3),
        "categories": {k: round(v["bytes"] / 2**30, 3) for k, v in sorted(groups.items())},
        "unclassified": len(summary["unclassified_tensors"]),
    }, indent=2))


if __name__ == "__main__":
    main()
