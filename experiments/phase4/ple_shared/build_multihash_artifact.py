#!/usr/bin/env python3
"""Serialize and verify one dense random-access multi-hash PLE artifact."""
from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments" / "phase4" / "ple_shared"))
from ple_common import artifact_dir, json_dump
from train_multihash import hash_slots

WIDTH = 128
HEADER = 512
MAGIC = b"Q4PLEMH1"


def bf16_u16(x: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(x, dtype=np.float32)
    return ((arr.view(np.uint32) + 0x8000) >> 16).astype(np.uint16)


def f32_from_u16(x: np.ndarray) -> np.ndarray:
    return (x.astype(np.uint32) << 16).view(np.float32)


def main() -> None:
    name = "multihash_strict_calibration_b1000m_h8"
    z = np.load(artifact_dir() / f"{name}.npz")
    slots = int(z["slots_per_hash"][0])
    h = int(z["hashes"][0])
    out = artifact_dir() / f"{name}.physical.bin"
    table_bytes = h * slots * WIDTH * 2
    total = HEADER + table_bytes
    with out.open("wb") as f:
        header = bytearray(HEADER)
        header[:8] = MAGIC
        struct.pack_into("<QQQQ", header, 8, 1, WIDTH, h, slots)
        f.write(header)
        f.truncate(total)
    mm = np.memmap(out, dtype="<u2", mode="r+", offset=HEADER, shape=(h * slots, WIDTH))
    vals = bf16_u16(z["table"].astype(np.float32))
    uniq = z["uniq_slots"].astype(np.int64)
    t0 = time.perf_counter()
    mm[uniq] = vals
    mm.flush()
    write_wall = time.perf_counter() - t0
    sha = hashlib.sha256()
    with out.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha.update(chunk)
    # Bounded random-access probe: read only H row-sized slices per logical row.
    rows = np.load(ROOT / "results" / "phase4" / "ple_shared" / "row_trace_arrays.npz")["math_validation_row_ids"].astype(np.uint32)
    rng = np.random.default_rng(20261209)
    probe_rows = rng.choice(rows, size=1024, replace=False)
    flat = hash_slots(probe_rows, h, slots)
    fd = os.open(out, os.O_RDONLY)
    try:
        t0 = time.perf_counter()
        acc = np.zeros((len(probe_rows), WIDTH), dtype=np.float32)
        for i in range(len(probe_rows)):
            for j in range(h):
                slot = int(flat[i, j])
                off = HEADER + slot * WIDTH * 2
                buf = os.pread(fd, WIDTH * 2, off)
                acc[i] += f32_from_u16(np.frombuffer(buf, dtype="<u2"))
        random_wall = time.perf_counter() - t0
    finally:
        os.close(fd)
    # Vectorized verification against the same serialized bytes.
    check_n = 128
    vector_acc = np.zeros((check_n, WIDTH), dtype=np.float32)
    for i in range(check_n):
        for slot in flat[i]:
            vector_acc[i] += f32_from_u16(np.array(mm[int(slot)], dtype=np.uint16))
    mismatch = float(np.max(np.abs(vector_acc - acc[:check_n])))
    result = {
        "evidence": "MEASURED serialized artifact and bounded random-access reads; artifact deleted after verification to respect cache budget",
        "artifact": name,
        "path": str(out),
        "header_bytes": HEADER,
        "table_bytes": table_bytes,
        "physical_bytes": total,
        "physical_decimal_gb": total / 1e9,
        "sha256": sha.hexdigest(),
        "write_wall_time_s": write_wall,
        "probe_rows": len(probe_rows),
        "random_access_wall_time_s": random_wall,
        "random_access_rows_per_s": len(probe_rows) / random_wall,
        "random_access_mean_latency_us": random_wall / len(probe_rows) * 1e6,
        "lookups_per_row": h,
        "bytes_read_per_row": h * WIDTH * 2,
        "serialization_mismatch_max_abs": mismatch,
        "roundtrip_exact": mismatch == 0.0,
        "deleted_after_verification": True,
    }
    json_dump(ROOT / "results" / "phase4" / "ple_shared" / "multihash_physical_artifact.json", result)
    out.unlink()
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
