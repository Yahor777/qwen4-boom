#!/usr/bin/env python3
"""Check Python reference quantization against runtime mixed-PLE debug output."""

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, "/home/ubuntu/repos/llama.cpp/gguf-py")
DATA = Path("/home/ubuntu/data/phase8_reference")
OUT = ROOT / "results/phase8/reference_correct"
PLE = Path("/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf")
DEBUG = DATA / "mixed_ple/combined10/ple_debug.bin"
ALLOC = DATA / "ple_alloc_combined10.csv"

CENTERS = {
    1: np.array([-0.8020263314247131, 0.7969827055931091], dtype=np.float32),
    2: np.array([-1.5098345279693604, -0.4535883367061615, 0.4509848952293396, 1.4992868900299072], dtype=np.float32),
}


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def bf16_round_np(x):
    arr = np.ascontiguousarray(x, dtype=np.float32)
    bits = arr.view(np.uint32)
    rounding_bias = ((bits >> 16) & 1) + 0x7FFF
    return (((bits + rounding_bias) >> 16).astype(np.uint32) << 16).view(np.float32)


def scalar_quant_runtime_compatible(x, bits):
    ss = 0.0
    for v in x:
        ss += float(v) * float(v)
    scale = np.float32(np.sqrt(ss / 128.0) + np.float32(1e-20))
    scale = bf16_round_np(np.array([scale], dtype=np.float32))[0]
    centers = CENTERS[bits]
    boundaries = (centers[:-1] + centers[1:]) / 2
    idx = np.searchsorted(boundaries, x / scale, side="right")
    return bf16_round_np(centers[idx].astype(np.float32) * scale).astype(np.float32)


def main():
    if not DEBUG.exists():
        raise RuntimeError(f"missing runtime debug output {DEBUG}")
    alloc = {}
    with ALLOC.open() as f:
        for row in csv.DictReader(f):
            alloc[int(row["row_id"])] = int(row["bits"])
    dtype = np.dtype([("row_id", "<i4"), ("head", "<i4"), ("input", "<f4", (128,)), ("output", "<f4", (128,))])
    raw = np.fromfile(DEBUG, dtype=dtype)
    if len(raw) == 0:
        raise RuntimeError("empty runtime debug output")
    seen = {}
    for rec in raw:
        key = (int(rec["row_id"]), int(rec["head"]))
        if key not in seen:
            seen[key] = (rec["input"].copy(), rec["output"].copy())
    keys = list(seen)
    sample = keys if len(keys) <= 512 else [keys[int(i)] for i in np.linspace(0, len(keys) - 1, 512).astype(int)]
    sys.path.insert(0, "/home/ubuntu/repos/llama.cpp/gguf-py")
    from gguf import GGUFReader
    reader = GGUFReader(str(PLE))
    tensor = next(t for t in reader.tensors if t.name == "per_layer_token_embd.weight")
    raw_table = tensor.data
    exact = 0
    input_exact = 0
    bit_mismatch = 0
    max_abs = 0.0
    max_rel = 0.0
    rows_missing_alloc = 0
    for key in sample:
        rid, _head = key
        inp, out = seen[key]
        u16 = np.frombuffer(raw_table[rid].tobytes() if hasattr(raw_table[rid], "tobytes") else raw_table[rid], dtype="<u2").copy()
        table_row = (u16.astype(np.uint32) << 16).view(np.float32)
        input_exact += int(np.array_equal(table_row, inp))
        bits = alloc.get(rid)
        if bits is None:
            rows_missing_alloc += 1
            continue
        py = scalar_quant_runtime_compatible(inp, bits)
        exact += int(np.array_equal(py, out))
        bit_mismatch += int(np.sum(py != out))
        diff = np.abs(py - out)
        max_abs = max(max_abs, float(diff.max()))
        max_rel = max(max_rel, float((diff / np.maximum(np.abs(py), 1e-20)).max()))
    result = {
        "debug_path": str(DEBUG),
        "debug_sha256": sha256_file(DEBUG),
        "allocation_sha256": sha256_file(ALLOC),
        "records": int(len(raw)),
        "unique_row_head_records": int(len(keys)),
        "sample_rows": int(len(sample)),
        "rows_missing_alloc": rows_missing_alloc,
        "input_rows_exactly_match_ple_table": int(input_exact),
        "input_exact_fraction": input_exact / max(1, len(sample)),
        "exact_quantized_rows": int(exact),
        "exact_row_fraction": exact / max(1, len(sample)),
        "mismatched_scalar_positions": int(bit_mismatch),
        "mismatched_scalar_fraction": bit_mismatch / max(1, len(sample) * 128),
        "max_abs_diff": max_abs,
        "max_rel_diff": max_rel,
        "evidence": "MEASURED runtime/Python equivalence on runtime-dumped BF16 input rows using allocation-selected Scalar1/Scalar2",
    }
    (OUT / "MIXED_PLE_RUNTIME_EQUIVALENCE.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
