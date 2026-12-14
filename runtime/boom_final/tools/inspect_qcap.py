#!/usr/bin/env python3
"""Inspect and optionally export llama.cpp qcap tensor-capture files.

qcap records are written by the local QWEN_CAPTURE_DIR perplexity hook.  This
parser is intentionally dependency-light and validates magic, sizes and shape.
"""

import argparse
import hashlib
import json
import os
import struct
import sys

import numpy as np

HEADER = struct.Struct("<8s4I8qQ")
MAGIC = b"QCAP0001"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def iter_qcap(path):
    with open(path, "rb") as f:
        index = 0
        while True:
            raw = f.read(HEADER.size)
            if not raw:
                return
            if len(raw) != HEADER.size:
                raise ValueError(f"truncated header at record {index}")
            magic, name_len, elem_type, ndim, flags, ne0, ne1, ne2, ne3, nb0, nb1, nb2, nb3, payload_bytes = HEADER.unpack(raw)
            if magic != MAGIC:
                raise ValueError(f"bad magic at record {index}: {magic!r}")
            name = f.read(name_len).decode("utf-8")
            if len(name.encode()) != name_len:
                raise ValueError(f"truncated name at record {index}")
            if flags != 1:
                raise ValueError(f"unsupported flags {flags} at record {index}")
            if payload_bytes % 4:
                raise ValueError(f"non-f32 payload size at record {index}")
            data = np.frombuffer(f.read(payload_bytes), dtype="<f4")
            if data.nbytes != payload_bytes:
                raise ValueError(f"truncated payload at record {index}")
            shape = (int(ne3), int(ne2), int(ne1), int(ne0))
            expected = int(ne0) * int(ne1) * int(ne2) * int(ne3)
            if data.size != expected:
                raise ValueError(f"shape/payload mismatch at record {index}: {data.size} vs {expected}")
            yield {
                "index": index,
                "name": name,
                "elem_type": int(elem_type),
                "ne": [int(ne0), int(ne1), int(ne2), int(ne3)],
                "nb": [int(nb0), int(nb1), int(nb2), int(nb3)],
                "shape_outer_first": shape,
                "array": data.reshape(shape),
            }
            index += 1


def inspect_file(path, export_npz=None):
    rows = []
    arrays = {}
    for rec in iter_qcap(path):
        a = rec["array"]
        finite = np.isfinite(a)
        rows.append({
            "index": rec["index"],
            "name": rec["name"],
            "elem_type": rec["elem_type"],
            "ne": rec["ne"],
            "shape_outer_first": rec["shape_outer_first"],
            "elements": int(a.size),
            "finite_fraction": float(finite.mean()) if a.size else 1.0,
            "mean": float(a.mean()) if a.size else 0.0,
            "std": float(a.std()) if a.size else 0.0,
            "abs_max": float(np.abs(a).max()) if a.size else 0.0,
            "payload_sha256": hashlib.sha256(a.tobytes()).hexdigest(),
        })
        key = f"record_{rec['index']}"
        arrays[key] = a
    result = {
        "path": path,
        "bytes": os.path.getsize(path),
        "sha256": sha256_file(path),
        "record_count": len(rows),
        "records": rows,
    }
    if export_npz:
        np.savez_compressed(export_npz, **arrays)
        result["export_npz"] = export_npz
    return result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--export-npz", help="only valid with exactly one input file")
    ap.add_argument("--json-out")
    args = ap.parse_args(argv)
    if args.export_npz and len(args.files) != 1:
        ap.error("--export-npz requires exactly one input file")
    out = [inspect_file(p, args.export_npz) for p in args.files]
    text = json.dumps(out if len(out) != 1 else out[0], indent=2)
    if args.json_out:
        with open(args.json_out, "w") as f:
            f.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
