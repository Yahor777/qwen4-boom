#!/usr/bin/env python3
"""Export a low-rank tanh adapter in the qadp binary format used by llama-perplexity."""

import argparse
import hashlib
import json
import os
import struct
import sys
import time

import numpy as np


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", default="result_norm")
    ap.add_argument("--input-dim", type=int, default=2048)
    ap.add_argument("--hidden-dim", type=int, default=8)
    ap.add_argument("--output-dim", type=int, default=2048)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--npz", help="optional npz with x_mean,x_std,b1,b2,w1,w2")
    ap.add_argument("--zero", action="store_true", help="write an exact zero adapter control")
    ap.add_argument("--random-seed", type=int, help="write a random bounded negative-control adapter")
    ap.add_argument("--random-std", type=float, default=0.02)
    ap.add_argument("--json-out")
    args = ap.parse_args(argv)

    di, dh, do = args.input_dim, args.hidden_dim, args.output_dim
    if args.npz:
        z = np.load(args.npz)
        x_mean = z["x_mean"].astype("<f4")
        x_std = z["x_std"].astype("<f4")
        b1 = z["b1"].astype("<f4")
        b2 = z["b2"].astype("<f4")
        w1 = z["w1"].astype("<f4")
        w2 = z["w2"].astype("<f4")
    else:
        x_mean = np.zeros(di, dtype="<f4")
        x_std = np.ones(di, dtype="<f4")
        b1 = np.zeros(dh, dtype="<f4")
        b2 = np.zeros(do, dtype="<f4")
        w1 = np.zeros((dh, di), dtype="<f4")
        w2 = np.zeros((do, dh), dtype="<f4")
    if args.random_seed is not None:
        rng = np.random.default_rng(args.random_seed)
        w1 = rng.normal(0.0, args.random_std, size=(dh, di)).astype("<f4")
        w2 = rng.normal(0.0, args.random_std, size=(do, dh)).astype("<f4")
    if args.zero:
        w1.fill(0)
        w2.fill(0)
        b1.fill(0)
        b2.fill(0)

    expected = {
        "x_mean": (di,), "x_std": (di,), "b1": (dh,), "b2": (do,),
        "w1": (dh, di), "w2": (do, dh),
    }
    arrays = {"x_mean": x_mean, "x_std": x_std, "b1": b1, "b2": b2, "w1": w1, "w2": w2}
    for name, shape in expected.items():
        if arrays[name].shape != shape:
            raise ValueError(f"{name} shape {arrays[name].shape}, expected {shape}")
    if np.any(arrays["x_std"] == 0):
        raise ValueError("x_std contains zero")

    target = args.target.encode()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as f:
        f.write(b"QADP0001")
        f.write(struct.pack("<5If", len(target), di, dh, do, 0, args.scale))
        f.write(target)
        for name in ["x_mean", "x_std", "b1", "b2", "w1", "w2"]:
            f.write(arrays[name].astype("<f4", copy=False).tobytes(order="C"))
    meta = {
        "schema": "qwen4boom.lowrank-adapter-export.v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "out": args.out,
        "sha256": sha256_file(args.out),
        "bytes": os.path.getsize(args.out),
        "target": args.target,
        "input_dim": di,
        "hidden_dim": dh,
        "output_dim": do,
        "scale": args.scale,
        "zero_control": bool(args.zero),
        "random_seed": args.random_seed,
    }
    text = json.dumps(meta, indent=2)
    if args.json_out:
        with open(args.json_out, "w") as f:
            f.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
