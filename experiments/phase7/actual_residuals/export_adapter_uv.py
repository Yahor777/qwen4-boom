#!/usr/bin/env python3
"""Export the frozen rank16 PLE adapter as row-major float32 v followed by u."""

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "results/phase6/ple_sensitive_coding/PHASE5_FROZEN_ADAPTERS_BF16.npz"
OUTDIR = Path("/home/ubuntu/data/phase7_actual")
OUT = OUTDIR / "embed_lowrank16_row_uv.f32"
EXPECTED_SHA256 = "b09c38a5fd7d44cdd70e71d9175e22ee972ee932c7d51c39d8388888984211a0"


def bf16_array(x):
    return (x.astype(np.uint32) << 16).view(np.float32).copy()


def main():
    raw = SRC.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != EXPECTED_SHA256:
        raise RuntimeError(f"adapter sha256 mismatch: {digest}")
    z = np.load(SRC)
    v = bf16_array(z["embed_lowrank16_row/v"])
    u = bf16_array(z["embed_lowrank16_row/u"])
    if v.shape != (2048, 16) or u.shape != (16, 2048):
        raise RuntimeError(f"unexpected shapes v={v.shape} u={u.shape}")
    OUTDIR.mkdir(parents=True, exist_ok=True)
    payload = np.concatenate([v.reshape(-1), u.reshape(-1)]).astype("<f4")
    tmp = OUT.with_suffix(".tmp")
    payload.tofile(tmp)
    tmp.replace(OUT)
    manifest = {
        "source": str(SRC),
        "source_sha256": digest,
        "output": str(OUT),
        "output_sha256": hashlib.sha256(OUT.read_bytes()).hexdigest(),
        "layout": "row-major float32: v[2048,16] followed by u[16,2048]; values are exact BF16 deployment values widened to float32",
        "dtype": "float32",
        "bytes": OUT.stat().st_size,
    }
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
