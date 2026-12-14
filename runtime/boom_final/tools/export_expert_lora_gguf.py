#!/usr/bin/env python3
"""Export trained Qwen4 expert LoRA tensors as a llama.cpp GGUF adapter.

Input is a directory containing prooffit_L<layer>_lora.pt files written by the
REAP66 recovery fitting experiments.  Missing layers are skipped by default so
partial-layer pilots can be evaluated without inventing zero tensors.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/ubuntu/repos/llama.cpp/gguf-py")
import gguf


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_layers(spec):
    if spec == "all":
        return list(range(40))
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return sorted(set(out))


def load_layer(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    required = ["Ag", "Bg", "Au", "Bu", "Ad", "Bd"]
    missing = [k for k in required if k not in state]
    if missing:
        raise ValueError(f"{path}: missing keys {missing}")
    return {k: state[k].detach().to(torch.float32).numpy() for k in required}


def validate_shapes(layer, z, rank):
    expected = {
        "Ag": (66, rank, 2048),
        "Bg": (66, rank, 512),
        "Au": (66, rank, 2048),
        "Bu": (66, rank, 512),
        "Ad": (66, rank, 512),
        "Bd": (66, rank, 2048),
    }
    for key, shape in expected.items():
        if tuple(z[key].shape) != shape:
            raise ValueError(f"layer {layer} {key} shape {tuple(z[key].shape)}, expected {shape}")
        if not np.isfinite(z[key]).all():
            raise ValueError(f"layer {layer} {key} contains non-finite values")


def add_pair(writer, prefix, a_native, b_native, dtype):
    """Add one pair in llama.cpp's GGUF LoRA layout.

    a_native is (experts, rank, input); GGUFWriter reverses numpy dimensions,
    producing GGUF ne=[input, rank, experts].
    b_native is (experts, rank, output); transpose the last two numpy axes so
    GGUFWriter produces GGUF ne=[rank, output, experts].
    """
    npdtype = "<f2" if dtype == "f16" else "<f4"
    a = np.ascontiguousarray(a_native, dtype=npdtype)
    b = np.ascontiguousarray(np.transpose(b_native, (0, 2, 1)), dtype=npdtype)
    writer.add_tensor(prefix + ".lora_a", a)
    writer.add_tensor(prefix + ".lora_b", b)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="all")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=8.0)
    ap.add_argument("--file-template", default="prooffit_L{layer}_lora.pt")
    ap.add_argument("--allow-missing", action="store_true", default=True)
    ap.add_argument("--require-all", action="store_true")
    ap.add_argument("--dtype", choices=["f32", "f16"], default="f32")
    ap.add_argument("--json-out")
    args = ap.parse_args(argv)

    layers = parse_layers(args.layers)
    in_dir = Path(args.input_dir)
    loaded = {}
    missing = []
    for layer in layers:
        path = in_dir / args.file_template.format(layer=layer)
        if not path.exists():
            missing.append(layer)
            continue
        z = load_layer(path)
        validate_shapes(layer, z, args.rank)
        loaded[layer] = z

    if args.require_all and missing:
        raise RuntimeError(f"missing layer checkpoints: {missing}")
    if not loaded:
        raise RuntimeError("no layer checkpoints found")

    writer = gguf.GGUFWriter(args.out, "qwen4exp", use_temp_file=False)
    writer.add_type("adapter")
    writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, args.alpha)
    writer.add_string("moep.flashnext_fit", json.dumps({
        "method": "reap66-recovery-offline-expert-lora",
        "rank": args.rank,
        "layers": sorted(loaded),
        "missing_layers": missing,
        "source": "prooffit torch checkpoints",
    }, separators=(",", ":")))

    tensor_count = 0
    for layer in sorted(loaded):
        z = loaded[layer]
        add_pair(writer, f"blk.{layer}.ffn_down_exps.weight", z["Ad"], z["Bd"], args.dtype)
        add_pair(writer, f"blk.{layer}.ffn_gate_exps.weight", z["Ag"], z["Bg"], args.dtype)
        add_pair(writer, f"blk.{layer}.ffn_up_exps.weight", z["Au"], z["Bu"], args.dtype)
        tensor_count += 6

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=False)

    # Validate the container metadata and exact tensor shapes independently.
    reader = gguf.GGUFReader(args.out)
    shapes = {t.name: list(t.shape) for t in reader.tensors}
    bad = []
    for layer in sorted(loaded):
        for kind, inn, out in [("down", 512, 2048), ("gate", 2048, 512), ("up", 2048, 512)]:
            prefix = f"blk.{layer}.ffn_{kind}_exps.weight"
            if shapes.get(prefix + ".lora_a") != [inn, args.rank, 66]:
                bad.append((prefix + ".lora_a", shapes.get(prefix + ".lora_a"), [inn, args.rank, 66]))
            if shapes.get(prefix + ".lora_b") != [args.rank, out, 66]:
                bad.append((prefix + ".lora_b", shapes.get(prefix + ".lora_b"), [args.rank, out, 66]))
    if bad:
        raise RuntimeError(f"written GGUF shape validation failed: {bad[:4]}")

    result = {
        "schema": "qwen4boom.expert-lora-adapter-export.v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "out": args.out,
        "bytes": os.path.getsize(args.out),
        "sha256": sha256_file(args.out),
        "rank": args.rank,
        "alpha": args.alpha,
        "dtype": args.dtype,
        "layers_written": sorted(loaded),
        "layers_missing": missing,
        "tensor_count": tensor_count,
        "shape_validation": "PASS",
    }
    text = json.dumps(result, indent=2)
    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w") as f:
            f.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
