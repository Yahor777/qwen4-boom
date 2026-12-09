"""Inventory remote Qwen4 GGUF tensor allocations using only small HTTP range reads.

The script downloads at most the GGUF header prefix (default 16 MiB per model),
never tensor payloads, and derives tensor sizes from GGUF type/shape metadata.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import gguf
from gguf.constants import GGMLQuantizationType
from gguf.gguf_reader import GGUFReader, ReaderTensor
from gguf.quants import GGML_QUANT_SIZES


def light_build_tensors(self: GGUFReader, start_offs: int, fields: list[Any]) -> None:
    tensors = []
    for field in fields:
        _name_len, name_data, _n_dims, dims, raw_dtype, offset_tensor = field.parts
        quant_type = GGMLQuantizationType(raw_dtype[0])
        n_elems = int(np.prod(dims))
        block_size, type_size = GGML_QUANT_SIZES[quant_type]
        tensors.append(
            ReaderTensor(
                name=str(bytes(name_data), encoding="utf-8"),
                tensor_type=quant_type,
                shape=dims,
                n_elements=n_elems,
                n_bytes=n_elems * type_size // block_size,
                data_offset=int(start_offs + offset_tensor[0]),
                data=None,
                field=field,
            )
        )
    self.tensors = tensors


GGUFReader._build_tensors = light_build_tensors  # noqa: SLF001 - intentional metadata-only reader patch


MODELS: dict[str, dict[str, str]] = {
    "unsloth_UD-IQ1_S": {
        "family": "unsloth",
        "quant": "UD-IQ1_S",
        "url": "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf",
        "api_path": "UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf",
        "engram_api_path": "UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf",
    },
    "unsloth_UD-IQ2_XXS": {
        "family": "unsloth",
        "quant": "UD-IQ2_XXS",
        "url": "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
        "api_path": "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf",
        "engram_api_path": "UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf",
    },
    "unsloth_UD-IQ3_XXS": {
        "family": "unsloth",
        "quant": "UD-IQ3_XXS",
        "url": "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf",
        "api_path": "UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf",
        "engram_api_path": "UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf",
    },
    "unsloth_UD-Q4_K_XL": {
        "family": "unsloth",
        "quant": "UD-Q4_K_XL",
        "url": "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        "api_path": "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
        "engram_api_path": "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
    },
    "gsq_rco_IQ2_S": {
        "family": "gsq_rco",
        "quant": "IQ2_S",
        "url": "https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf",
        "api_path": "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf",
        "engram_api_path": "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
    },
    "gsq_rco_Q2_K_XL": {
        "family": "gsq_rco",
        "quant": "Q2_K_XL",
        "url": "https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-Q2_K_XL-00001-of-00002.gguf",
        "api_path": "Qwen4-35B-A3B-GSQ-RCO-Q2_K_XL-00001-of-00002.gguf",
        "engram_api_path": "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
    },
    "gsq_rco_IQ3_XXS": {
        "family": "gsq_rco",
        "quant": "IQ3_XXS",
        "url": "https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        "api_path": "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        "engram_api_path": "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
    },
    "gsq_rco_IQ3_S": {
        "family": "gsq_rco",
        "quant": "IQ3_S",
        "url": "https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
        "api_path": "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
        "engram_api_path": "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
    },
}

API_REPOS = {
    "unsloth": "https://huggingface.co/api/models/unsloth/Qwen4-35B-A3B-GGUF?blobs=true",
    "gsq_rco": "https://huggingface.co/api/models/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF?blobs=true",
}

LAYER_RE = re.compile(r"^blk\.(\d+)\.")


def layer_of(name: str) -> int | None:
    match = LAYER_RE.match(name)
    return int(match.group(1)) if match else None


def component_of(name: str) -> str:
    layer = layer_of(name)
    if name == "token_embd.weight":
        return "token_embedding"
    if name.startswith("output"):
        return "lm_head"
    if layer == 40 or ".nextn." in name:
        if ".ffn_" in name and "_exps." in name:
            return "mtp_routed_experts"
        return "mtp_other"
    if layer is not None and ".ffn_gate_exps." in name or layer is not None and ".ffn_up_exps." in name or layer is not None and ".ffn_down_exps." in name:
        return "main_routed_experts"
    if layer is not None and ".ffn_" in name and "_shexp." in name:
        return "shared_experts"
    if layer is not None and ".ffn_gate_inp" in name:
        return "routers"
    if layer is not None and ".hc_" in name:
        return "hyper_connections"
    if layer is not None and ".ssm_" in name or layer is not None and ".attn_qkv_gate." in name:
        return "gated_deltanet"
    if layer is not None and ".attn_" in name or layer is not None and ".indexer." in name:
        return "sparse_attention"
    if layer is not None and ".ple_" in name:
        return "ple_projections"
    return "other_core"


def fetch_json(url: str) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.load(response)


def fetch_header(url: str, path: Path, bytes_to_read: int) -> None:
    if path.exists() and path.stat().st_size == bytes_to_read:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"Range": f"bytes=0-{bytes_to_read - 1}"})
    chunks: list[bytes] = []
    remaining = bytes_to_read
    with urllib.request.urlopen(request, timeout=180) as response:
        while remaining:
            chunk = response.read(min(1024 * 1024, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        # Do not drain the rest of the body: a server that ignores Range may
        # otherwise stream a multi-gigabyte GGUF into this metadata-only probe.
    data = b"".join(chunks)
    if len(data) < bytes_to_read:
        raise RuntimeError(f"short HTTP range response: got {len(data)} bytes, expected {bytes_to_read}")
    path.write_bytes(data)


def summarize(reader: GGUFReader) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = []
    for tensor in reader.tensors:
        layer = layer_of(tensor.name)
        rows.append(
            {
                "tensor": tensor.name,
                "component": component_of(tensor.name),
                "layer": "" if layer is None else layer,
                "type": tensor.tensor_type.name,
                "shape": "x".join(str(x) for x in tensor.shape),
                "elements": tensor.n_elements,
                "bytes": tensor.n_bytes,
            }
        )
    summary: dict[str, Any] = {
        "tensor_count": len(rows),
        "data_offset": reader.data_offset,
        "alignment": reader.alignment,
        "component_bytes": {},
        "component_elements": {},
        "type_bytes": {},
        "type_counts": {},
    }
    comp_bytes: defaultdict[str, int] = defaultdict(int)
    comp_elems: defaultdict[str, int] = defaultdict(int)
    type_bytes: defaultdict[str, int] = defaultdict(int)
    type_counts: Counter[str] = Counter()
    for row in rows:
        comp_bytes[row["component"]] += int(row["bytes"])
        comp_elems[row["component"]] += int(row["elements"])
        type_bytes[row["type"]] += int(row["bytes"])
        type_counts[row["type"]] += 1
    summary["component_bytes"] = dict(sorted(comp_bytes.items()))
    summary["component_elements"] = dict(sorted(comp_elems.items()))
    summary["type_bytes"] = dict(sorted(type_bytes.items()))
    summary["type_counts"] = dict(sorted(type_counts.items()))
    return rows, summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("results/phase5/global_optimization"))
    parser.add_argument("--cache-dir", type=Path, default=Path(".cache/phase5/gguf_headers"))
    parser.add_argument("--header-bytes", type=int, default=16 * 1024 * 1024)
    parser.add_argument("--models", nargs="*", default=sorted(MODELS))
    args = parser.parse_args()

    api_sizes: dict[str, dict[str, int]] = {}
    for family, url in API_REPOS.items():
        payload = fetch_json(url)
        api_sizes[family] = {
            sibling["rfilename"]: int(sibling["size"])
            for sibling in payload.get("siblings", [])
            if sibling.get("size") is not None
        }

    all_rows: list[dict[str, Any]] = []
    inventories: dict[str, Any] = {}
    for model_key in args.models:
        spec = MODELS[model_key]
        header_path = args.cache_dir / f"{model_key}.gguf-header"
        fetch_header(spec["url"], header_path, args.header_bytes)
        reader = GGUFReader(str(header_path))
        rows, summary = summarize(reader)
        logical_tensor_bytes = sum(int(row["bytes"]) for row in rows)
        file_size = api_sizes[spec["family"]].get(spec["api_path"])
        engram_file_size = api_sizes[spec["family"]].get(spec["engram_api_path"])
        inventories[model_key] = {
            **spec,
            "header_prefix_bytes_downloaded": args.header_bytes,
            "file_size_bytes": file_size,
            "engram_file_size_bytes": engram_file_size,
            "logical_tensor_bytes": logical_tensor_bytes,
            "container_metadata_alignment_bytes": None if file_size is None else file_size - logical_tensor_bytes,
            **summary,
        }
        for row in rows:
            all_rows.append({"model": model_key, **row})
        print(model_key, "tensors", len(rows), "logical GB", round(logical_tensor_bytes / 1e9, 6))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "gguf_inventory.json").open("w") as handle:
        json.dump({"evidence_type": "MEASURED_REMOTE_GGUF_HEADERS", "models": inventories}, handle, indent=2, sort_keys=True)

    fieldnames = ["model", "tensor", "component", "layer", "type", "shape", "elements", "bytes"]
    with (args.out_dir / "gguf_tensor_allocation_raw.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)


if __name__ == "__main__":
    main()
