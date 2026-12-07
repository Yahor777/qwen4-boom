#!/usr/bin/env python3
"""Build a measurement-driven compression portfolio and Pareto frontier."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def dominated(a: dict[str, Any], b: dict[str, Any], dims: list[str]) -> bool:
    """Return True if b dominates a (all no worse, one strictly better)."""
    return all(b[d] <= a[d] for d in dims) and any(b[d] < a[d] for d in dims)


def pareto_front(candidates: list[dict[str, Any]], dims: list[str]) -> list[dict[str, Any]]:
    usable = [c for c in candidates if all(c.get(d) is not None for d in dims)]
    front = []
    for i, cand in enumerate(usable):
        if not any(i != j and dominated(cand, other, dims) for j, other in enumerate(usable)):
            front.append(cand)
    return sorted(front, key=lambda x: (x["size_ratio"], x["quality_error"]))


def load_json(path: str) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def main() -> None:
    candidates: list[dict[str, Any]] = []

    comp = load_json("results/compression_audit.json")
    for case in comp["cases"]:
        label = case["label"]
        for codec in ("zstd1", "zstd3", "zstd9", "zstd19", "zlib6"):
            r = case["audit"][codec]
            candidates.append({
                "tensor_group": label,
                "method": codec,
                "quality_category": "EXACT",
                "size_ratio": r["ratio"],
                "quality_error": 0.0,
                "runtime_overhead": None,
                "memory_traffic_ratio": r["ratio"],
                "source": "results/compression_audit.json",
            })
        candidates.append({
            "tensor_group": label,
            "method": "bitplane_zstd9_exact",
            "quality_category": "EXACT",
            "size_ratio": case["audit"]["bitplanes"]["ratio_vs_original"],
            "quality_error": 0.0,
            "runtime_overhead": None,
            "memory_traffic_ratio": case["audit"]["bitplanes"]["ratio_vs_original"],
            "source": "results/compression_audit.json",
        })

    huff = load_json("results/huffman_u16_audit.json")
    for case in huff["cases"]:
        candidates.append({
            "tensor_group": case["label"],
            "method": "static_huffman_u16_exact",
            "quality_category": "EXACT",
            "size_ratio": case["ratio_including_metadata"],
            "quality_error": 0.0,
            "runtime_overhead": None,
            "memory_traffic_ratio": case["ratio_including_metadata"],
            "source": "results/huffman_u16_audit.json",
        })

    expert = load_json("results/expert_structure.json")
    for tensor, record in expert["tensors"].items():
        tensor_label = tensor.rsplit(".", 1)[-1]
        for row in record["independent_randomized_svd"]:
            candidates.append({
                "tensor_group": f"layer0_experts_{tensor_label}",
                "method": f"independent_svd_rank{row['rank']}_no_residual",
                "quality_category": "APPROXIMATE",
                "size_ratio": row["approximate_size_ratio_without_residual"],
                "quality_error": row["mean_relative_frobenius_error"],
                "runtime_overhead": None,
                "memory_traffic_ratio": row["approximate_size_ratio_without_residual"],
                "source": "results/expert_structure.json",
            })
        for family in ("shared_input_subspace", "shared_output_subspace"):
            for row in record[family]["results"]:
                candidates.append({
                    "tensor_group": f"layer0_experts_{tensor_label}",
                    "method": f"{family}_rank{row['rank']}_no_residual",
                    "quality_category": "APPROXIMATE",
                    "size_ratio": row["approximate_size_ratio_without_residual"],
                    "quality_error": row["relative_frobenius_error"],
                    "runtime_overhead": None,
                    "memory_traffic_ratio": row["approximate_size_ratio_without_residual"],
                    "source": "results/expert_structure.json",
                })

    dictionary = load_json("results/dictionary_execution.json")
    for row in dictionary["results"]:
        candidates.append({
            "tensor_group": "layer0_expert_gate_up",
            "method": f"additive_vq_block{row['block_size']}_stages{row['additive_stages']}_no_residual",
            "quality_category": "APPROXIMATE",
            "size_ratio": row["approximate_size_ratio_without_residual"],
            "quality_error": row["relative_frobenius_error"],
            "runtime_overhead": row["execution_benchmark"]["lut_slowdown_factor"],
            "memory_traffic_ratio": row["approximate_size_ratio_without_residual"],
            "source": "results/dictionary_execution.json",
        })

    ngram = load_json("results/ngram_compression.json")
    for row in ngram["experiments"]:
        if row["method"] == "product_quantization":
            candidates.append({
                "tensor_group": "ngram_embedding_shard0",
                "method": f"pq_subdim{row['subdim']}",
                "quality_category": "APPROXIMATE",
                "size_ratio": row["approximate_size_ratio_sample"],
                "quality_error": row["relative_frobenius_error_sample"],
                "runtime_overhead": None,
                "memory_traffic_ratio": row["approximate_size_ratio_sample"],
                "source": "results/ngram_compression.json",
            })
        elif row["method"] == "low_rank_factorization":
            candidates.append({
                "tensor_group": "ngram_embedding_shard0",
                "method": f"lowrank_rank{row['rank']}",
                "quality_category": "APPROXIMATE",
                "size_ratio": row["optimistic_full_table_size_ratio_estimate"],
                "quality_error": row["relative_frobenius_error_sample"],
                "runtime_overhead": None,
                "memory_traffic_ratio": row["optimistic_full_table_size_ratio_estimate"],
                "source": "results/ngram_compression.json",
            })

    size_quality_dims = ["size_ratio", "quality_error"]
    size_quality_runtime_dims = ["size_ratio", "quality_error", "runtime_overhead"]
    front_sq = pareto_front(candidates, size_quality_dims)
    front_sqr = pareto_front(candidates, size_quality_runtime_dims)

    out = {
        "method": "multiobjective nondominated sorting; smaller is better in every dimension; missing runtime values excluded from runtime frontier",
        "candidate_count": len(candidates),
        "size_quality_frontier": front_sq,
        "size_quality_runtime_frontier": front_sqr,
        "candidates": candidates,
    }
    Path("results/pareto_portfolio.json").write_text(json.dumps(out, indent=2, sort_keys=True))
    with open("results/pareto_candidates.csv", "w", newline="") as fh:
        fieldnames = ["tensor_group", "method", "quality_category", "size_ratio", "quality_error", "runtime_overhead", "memory_traffic_ratio", "source"]
        writer = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in candidates:
            writer.writerow({k: row.get(k) for k in fieldnames})
    print("candidates", len(candidates), "size_quality_frontier", len(front_sq), "runtime_frontier", len(front_sqr))
    for row in front_sq[:15]:
        print(row["tensor_group"], row["method"], round(row["size_ratio"], 3), round(row["quality_error"], 3))


if __name__ == "__main__":
    main()
