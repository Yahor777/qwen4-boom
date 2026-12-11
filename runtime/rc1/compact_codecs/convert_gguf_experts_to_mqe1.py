#!/usr/bin/env python3
"""Extract real expert slices from a Qwen4 GGUF shard and encode diagnostic MQE1 blobs.

The source is an already quantized diagnostic GGUF, not the original BF16 checkpoint.
The output is therefore a format/loader diagnostic, not a quality-approved candidate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

try:
    from .mqe1_codec import DOWN_SHAPE, GATE_SHAPE, UP_SHAPE, decode_expert, encode_expert
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from mqe1_codec import DOWN_SHAPE, GATE_SHAPE, UP_SHAPE, decode_expert, encode_expert


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def tensor_map(path: Path):
    from gguf import GGUFReader
    reader = GGUFReader(str(path))
    return {t.name: t for t in reader.tensors}


def dequant_expert(t, expert: int) -> np.ndarray:
    from gguf.quants import dequantize
    if len(t.shape) != 3 or int(t.shape[2]) <= expert:
        raise ValueError(f"{t.name}: shape {tuple(int(x) for x in t.shape)} does not contain expert {expert}")
    vals = dequantize(t.data[int(expert)], t.tensor_type)
    return vals


def convert(args) -> dict:
    tensors = tensor_map(args.gguf_shard)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    t0 = time.time()
    for layer in args.layers:
        names = {
            "gate": f"blk.{layer}.ffn_gate_exps.weight",
            "up": f"blk.{layer}.ffn_up_exps.weight",
            "down": f"blk.{layer}.ffn_down_exps.weight",
        }
        missing = [x for x in names.values() if x not in tensors]
        if missing:
            raise ValueError(f"missing expert tensors for layer {layer}: {missing}")
        blob_path = args.output_dir / f"moe_l{layer}_k{len(args.experts)}_b{args.bits}.mqepack"
        offset = 0
        layer_entries = []
        with blob_path.open("wb") as out:
            for expert in args.experts:
                mats = {}
                expected = {"gate": GATE_SHAPE, "up": UP_SHAPE, "down": DOWN_SHAPE}
                for kind, name in names.items():
                    vals = dequant_expert(tensors[name], int(expert))
                    if vals.shape != expected[kind]:
                        raise ValueError(f"{name} expert{expert}: dequantized shape {vals.shape}, expected {expected[kind]}")
                    mats[kind] = vals.astype(np.float32, copy=False)
                buf = encode_expert(mats["gate"], mats["up"], mats["down"], int(args.bits))
                out.write(buf)
                dec, meta = decode_expert(buf)
                quantization_error = {}
                for k in mats:
                    diff = dec[k].astype(np.float64) - mats[k].astype(np.float64)
                    quantization_error[k] = {
                        "relative_l2": float(np.sqrt(np.sum(diff * diff)) / max(np.sqrt(np.sum(mats[k].astype(np.float64) ** 2)), 1e-30)),
                        "max_abs": float(np.max(np.abs(diff))),
                    }
                layer_entries.append({
                    "expert": int(expert), "offset": offset, "bytes": len(buf),
                    "source_types": {k: str(tensors[n].tensor_type) for k, n in names.items()},
                    "decode_check_finite": bool(all(np.isfinite(dec[k]).all() for k in dec)),
                    "decode_check_shape": bool(all(dec[k].shape == mats[k].shape for k in dec)),
                    "quantization_error_vs_gguf_source": quantization_error,
                })
                offset += len(buf)
        entries.append({
            "layer": int(layer), "path": str(blob_path), "bytes": blob_path.stat().st_size,
            "sha256": sha256_file(blob_path), "entries": layer_entries,
        })
    result = {
        "schema": "qwen4boom.phase13.mqe1_conversion.v1",
        "status": "DIAGNOSTIC_FORMAT_CONVERSION_QUALITY_NO_GO",
        "input": {
            "gguf_shard": str(args.gguf_shard),
            "sha256": "SKIPPED_BY_USER" if args.skip_source_hash else sha256_file(args.gguf_shard),
            "source_semantics": "already-quantized GGUF expert tensors; not original BF16 checkpoint",
        },
        "bits": int(args.bits),
        "layers": entries,
        "quality_status": "QUALITY_NO_GO_FROM_PR44/PR45; diagnostic format conversion only",
        "wall_time_s": time.time() - t0,
    }
    manifest_path = args.output_dir / "MQE1_CONVERSION.json"
    manifest_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    result["manifest_path"] = str(manifest_path)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf-shard", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--layers", type=int, nargs="+", default=[10])
    ap.add_argument("--experts", type=int, nargs="+", required=True)
    ap.add_argument("--bits", type=int, choices=[2, 4], default=4)
    ap.add_argument("--skip-source-hash", action="store_true")
    args = ap.parse_args(argv)
    print(json.dumps(convert(args), indent=2))


if __name__ == "__main__":
    main()
