#!/usr/bin/env python3
"""Deterministic raw sidecar format for the small CP row denoiser."""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

MAGIC = b"CPMLP13\0"
VERSION = 1
HEADER = struct.Struct("<8sII")
PARAM_FLOATS = 16 * 8 + 128 * 136 + 128 + 128 * 128 + 128
PARAM_BYTES = PARAM_FLOATS * 4
ORDER = ["head__weight", "net__0__weight", "net__0__bias", "net__2__weight", "net__2__bias"]
SHAPES = {
    "head__weight": (16, 8),
    "net__0__weight": (128, 136),
    "net__0__bias": (128,),
    "net__2__weight": (128, 128),
    "net__2__bias": (128,),
}


def write_mlp_raw(npz_path: Path, out_path: Path) -> dict:
    z = np.load(npz_path)
    if sorted(z.files) != sorted(ORDER):
        raise ValueError("unexpected MLP npz keys")
    blobs = []
    total = 0
    for key in ORDER:
        arr = np.ascontiguousarray(z[key], dtype="<f4")
        if arr.shape != SHAPES[key]:
            raise ValueError(f"unexpected shape for {key}: {arr.shape}")
        blobs.append(arr.tobytes())
        total += len(arr.tobytes())
    if total != PARAM_BYTES:
        raise ValueError("parameter byte mismatch")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(HEADER.pack(MAGIC, VERSION, PARAM_FLOATS))
        for blob in blobs:
            f.write(blob)
    return {"path": str(out_path), "size_bytes": HEADER.size + PARAM_BYTES, "parameter_floats": PARAM_FLOATS}


def read_mlp_raw(path: Path) -> dict[str, np.ndarray]:
    data = path.read_bytes()
    if len(data) != HEADER.size + PARAM_BYTES:
        raise ValueError("unexpected MLP raw size")
    magic, version, count = HEADER.unpack_from(data, 0)
    if magic != MAGIC or version != VERSION or count != PARAM_FLOATS:
        raise ValueError("invalid MLP raw header")
    pos = HEADER.size
    out = {}
    for key in ORDER:
        shape = SHAPES[key]
        n = int(np.prod(shape))
        arr = np.frombuffer(data[pos:pos + n * 4], dtype="<f4").reshape(shape).copy()
        out[key] = arr
        pos += n * 4
    return out
