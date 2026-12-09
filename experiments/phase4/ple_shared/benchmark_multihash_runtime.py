#!/usr/bin/env python3
"""Memory/latency microbenchmark for dense deterministic multi-hash lookup. CPU-only."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments" / "phase4" / "ple_shared"))
from ple_common import artifact_dir, json_dump
from train_multihash import hash_slots

WIDTH = 128


def bf16_u16(x: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(x, dtype=np.float32)
    return ((arr.view(np.uint32) + 0x8000) >> 16).astype(np.uint16)


def decode_batch(dense: np.ndarray, flat: np.ndarray) -> np.ndarray:
    vals = dense[flat.reshape(-1)].astype(np.float32).reshape(len(flat), flat.shape[1], WIDTH)
    return vals.sum(axis=1)


def main() -> None:
    name = "multihash_strict_calibration_b1000m_h8"
    z = np.load(artifact_dir() / f"{name}.npz")
    slots = int(z["slots_per_hash"][0])
    h = int(z["hashes"][0])
    total_slots = slots * h
    dense = np.zeros((total_slots, WIDTH), dtype=np.uint16)
    dense[z["uniq_slots"].astype(np.int64)] = bf16_u16(z["table"].astype(np.float32))
    rows = np.load(ROOT / "results" / "phase4" / "ple_shared" / "row_trace_arrays.npz")["math_validation_row_ids"].astype(np.uint32)
    rng = np.random.default_rng(20261209)
    random_rows = rng.choice(rows, size=min(8192, len(rows)), replace=False)
    flat = hash_slots(random_rows, h, slots)
    # Warm-up and correctness checksum.
    warm = decode_batch(dense, flat[:128])
    t0 = time.perf_counter()
    out = decode_batch(dense, flat)
    random_wall = time.perf_counter() - t0
    hot_rows = random_rows[:512]
    hot_flat = hash_slots(hot_rows, h, slots)
    decode_batch(dense, hot_flat)
    t0 = time.perf_counter()
    for _ in range(8):
        decode_batch(dense, hot_flat)
    hot_wall = (time.perf_counter() - t0) / 8
    result = {
        "evidence": "MEASURED vectorized in-RAM decode microbenchmark; cache hit rate not directly measured because perf counters are unavailable",
        "artifact": name,
        "slots_per_hash": slots,
        "hashes": h,
        "dense_table_bytes": int(dense.nbytes),
        "random_rows": int(len(random_rows)),
        "random_wall_time_s": random_wall,
        "random_rows_per_s": float(len(random_rows) / random_wall),
        "random_lookups_per_s": float(len(random_rows) * h / random_wall),
        "random_effective_bytes_per_s": float(len(random_rows) * h * WIDTH * 2 / random_wall),
        "hot_rows": int(len(hot_rows)),
        "hot_wall_time_s": hot_wall,
        "hot_rows_per_s": float(len(hot_rows) / hot_wall),
        "hot_over_random_speedup": float((len(hot_rows) / hot_wall) / (len(random_rows) / random_wall)),
        "checksum": float(out[:8].sum() + warm[:1].sum()),
        "scope": "dense BF16 table resident in RAM; lookup sums H full-width vectors; no full-table decompression",
    }
    json_dump(ROOT / "results" / "phase4" / "ple_shared" / "multihash_runtime_benchmark.json", result)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
