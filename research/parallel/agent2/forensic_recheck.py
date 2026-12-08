#!/usr/bin/env python3
"""Cheap independent metadata/accounting recheck for Agent 2 forensic audit.

Uses only small safetensors headers/index plus repository JSON/CSV artifacts.
No checkpoint payload, GPU, training, or large decomposition job.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from qwen4boom.hf_stream import HfStreamingCheckpoint  # noqa: E402

OUT = ROOT / "research" / "parallel" / "agent2" / "forensic_metrics.json"


def main():
    revision = "e45bb9529f2e6c3f4c2c91984926a3e1619f296d"
    ckpt = HfStreamingCheckpoint("Qwen/Qwen4-35B-A3B", revision=revision, cache_dir=ROOT / "research" / "parallel" / "agent2" / "hf_cache")
    tensors = ckpt.tensors()
    payload = sum(x.nbytes for x in tensors.values())
    params = sum(x.numel for x in tensors.values())
    per_file_header = {}
    overlaps = []
    for x in tensors.values():
        per_file_header[x.file] = x.header_len + 8
    by_file = defaultdict(list)
    for x in tensors.values():
        by_file[x.file].append(x)
    for file, xs in by_file.items():
        iv = sorted((x.data_offsets[0], x.data_offsets[1], x.name) for x in xs)
        for a, b in zip(iv, iv[1:]):
            if b[0] < a[1]:
                overlaps.append({"file": file, "a": a[2], "b": b[2]})
    rows = list(csv.DictReader((ROOT / "results" / "tensor_inventory.csv").open()))
    inv_total = sum(int(r["bytes"]) for r in rows)
    inv_params = sum(int(r["numel"]) for r in rows)
    rows_by_name = {r["name"]: r for r in rows}
    inventory_mismatches = []
    row_name_counts = Counter(r["name"] for r in rows)
    for name, count in sorted(row_name_counts.items()):
        if count != 1:
            inventory_mismatches.append({"name": name, "field": "csv_row_count", "csv": str(count), "fresh": "1"})
        if name not in tensors:
            inventory_mismatches.append({"name": name, "field": "presence", "csv": "present", "fresh": None})
    for name, info in tensors.items():
        row = rows_by_name.get(name)
        if row is None:
            inventory_mismatches.append({"name": name, "field": "presence", "csv": None, "fresh": "present"})
            continue
        fresh = {
            "file": info.file,
            "dtype": info.dtype,
            "shape": "x".join(map(str, info.shape)),
            "numel": str(info.numel),
            "bytes": str(info.nbytes),
            "data_offset_start": str(info.data_offsets[0]),
            "data_offset_end": str(info.data_offsets[1]),
        }
        for field, fresh_value in fresh.items():
            if row[field] != fresh_value:
                inventory_mismatches.append({"name": name, "field": field, "csv": row[field], "fresh": fresh_value})
    inv_offsets_ok = (
        inv_total == payload
        and inv_params == params
        and len(rows_by_name) == len(rows) == len(tensors)
        and not inventory_mismatches
    )

    core = json.loads((ROOT / "results" / "phase2" / "core_gguf_tensor_sizes.json").read_text())
    exp = [i for i in core if "exps" in i["name"]]
    def layer(i): return int(i["name"].split(".")[1])
    main_exp_bytes = sum(i["n_bytes"] for i in exp if layer(i) < 40)
    mtp_exp_bytes = sum(i["n_bytes"] for i in exp if layer(i) == 40)
    all_exp_bytes = main_exp_bytes + mtp_exp_bytes
    total_core = sum(i["n_bytes"] for i in core)
    blk40_total = sum(i["n_bytes"] for i in core if i["name"].startswith("blk.40."))
    nonexp = total_core - all_exp_bytes
    main_params = 40 * 256 * 3 * 2048 * 512
    mtp_params = 256 * 3 * 2048 * 512
    budgets = {}
    for ple_gb in (2.56, 2.88):
        rem = 10e9 - ple_gb * 1e9 - nonexp
        budgets[f"ple_{ple_gb}gb"] = {
            "remaining_expert_decimal_gb": rem / 1e9,
            "bits_main_only_denominator": rem * 8 / main_params,
            "bits_main_plus_mtp_denominator": rem * 8 / (main_params + mtp_params),
        }

    cfg = json.loads((ROOT / "results" / "model_inventory.json").read_text())["config"]["text_config"]
    full_layers = sum(1 for x in cfg["layer_types"] if x == "full_attention")
    kv_bytes_per_token_bf16 = full_layers * 2 * cfg["num_key_value_heads"] * cfg["head_dim"] * 2
    kv = {
        "full_attention_layers": full_layers,
        "bytes_per_token_bf16": kv_bytes_per_token_bf16,
        "decimal_gb_at_128k": kv_bytes_per_token_bf16 * 128_000 / 1e9,
        "decimal_gb_at_1m": kv_bytes_per_token_bf16 * 1_000_000 / 1e9,
    }

    out = {
        "checkpoint": {
            "revision": revision,
            "tensor_count": len(tensors),
            "parameter_count": params,
            "payload_bytes": payload,
            "safetensors_header_bytes_unique_files": sum(per_file_header.values()),
            "serialized_size_lower_bound_bytes": payload + sum(per_file_header.values()),
            "inventory_matches_fresh_headers": inv_offsets_ok,
            "inventory_mismatch_count": len(inventory_mismatches),
            "inventory_mismatches_preview": inventory_mismatches[:10],
            "overlapping_tensor_ranges": overlaps,
            "weight_map_duplicate_names_possible": len(tensors) != len(rows),
        },
        "scope": {
            "main_routed_params": main_params,
            "mtp_routed_params": mtp_params,
            "core_total_decimal_gb": total_core / 1e9,
            "main_expert_decimal_gb": main_exp_bytes / 1e9,
            "mtp_expert_decimal_gb": mtp_exp_bytes / 1e9,
            "all_expert_decimal_gb": all_exp_bytes / 1e9,
            "nonexpert_decimal_gb": nonexp / 1e9,
            "blk40_total_decimal_gb": blk40_total / 1e9,
            "reported_mixed_scope_bits": all_exp_bytes * 8 / main_params,
            "consistent_main_only_bits": main_exp_bytes * 8 / main_params,
            "consistent_main_plus_mtp_bits": all_exp_bytes * 8 / (main_params + mtp_params),
            "budgets": budgets,
        },
        "kv_cache_lower_bound_bf16": kv,
    }
    OUT.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps(out, indent=2, sort_keys=True))

if __name__ == "__main__":
    main()
