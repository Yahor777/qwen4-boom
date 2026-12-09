#!/usr/bin/env python3
"""Shared utilities for Phase 4 PLE compression experiments. CPU-only."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "off")

ROOT = Path(__file__).resolve().parents[3]
WIDTH = 128
TOTAL_ROWS = 160_003_584
ROW_BYTES = 256
PLE_PATH = Path("/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf")
PLE_DATA_OFFSET = 192
RESULTS = ROOT / "results" / "phase4" / "ple_shared"
ARTIFACTS = ROOT / "data" / "phase4" / "artifacts"


def bf16_round_np(x: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(x, dtype=np.float32)
    bits = arr.view(np.uint32)
    return (((bits + 0x8000) >> 16).astype(np.uint32) << 16).view(np.float32)


def f32_from_bf16_u16(x: np.ndarray) -> np.ndarray:
    return (x.astype(np.uint32) << 16).view(np.float32)


def ple_memmap() -> np.memmap:
    return np.memmap(PLE_PATH, dtype="<u2", mode="r", offset=PLE_DATA_OFFSET, shape=(TOTAL_ROWS, WIDTH))


def load_rows(row_ids: np.ndarray) -> np.ndarray:
    mm = ple_memmap()
    return f32_from_bf16_u16(np.array(mm[row_ids.astype(np.int64)], dtype=np.uint16))


def load_trace_arrays() -> dict[str, np.ndarray]:
    z = np.load(RESULTS / "row_trace_arrays.npz")
    return {k: z[k] for k in z.files}


def domains() -> list[str]:
    return sorted({k[: -len("_calibration_row_ids")] for k in load_trace_arrays() if k.endswith("_calibration_row_ids")})


def union_rows_and_counts(arrays: dict[str, np.ndarray], split: str) -> tuple[np.ndarray, np.ndarray]:
    counts: dict[int, int] = {}
    for key in arrays:
        suffix = f"_{split}_row_ids"
        if not key.endswith(suffix):
            continue
        domain = key[: -len(suffix)]
        ids = arrays[key]
        cnt = arrays[f"{domain}_{split}_counts"]
        for row, count in zip(ids.tolist(), cnt.tolist()):
            counts[int(row)] = counts.get(int(row), 0) + int(count)
    ids = np.array(sorted(counts), dtype=np.uint32)
    cnt = np.array([counts[int(r)] for r in ids.tolist()], dtype=np.float32)
    return ids, cnt


def relative_errors(x: np.ndarray, rec: np.ndarray) -> np.ndarray:
    num = np.linalg.norm(rec.astype(np.float32) - x.astype(np.float32), axis=1)
    den = np.linalg.norm(x.astype(np.float32), axis=1)
    return num / np.maximum(den, 1e-30)


def error_summary(errors: np.ndarray, weights: np.ndarray | None = None) -> dict[str, float]:
    out = {
        "mean": float(errors.mean()),
        "median": float(np.median(errors)),
        "p90": float(np.percentile(errors, 90)),
        "p99": float(np.percentile(errors, 99)),
        "max": float(errors.max()),
    }
    if weights is not None:
        out["weighted_mean"] = float(np.average(errors, weights=weights.astype(np.float64)))
    return out


def json_dump(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


SCALAR_LLOYD_CENTERS = {
    1: np.array([-0.8020263314247131, 0.7969827055931091], dtype=np.float32),
    2: np.array([-1.5098345279693604, -0.4535883367061615, 0.4509848952293396, 1.4992868900299072], dtype=np.float32),
}


def scalar_rms_quantize(x: np.ndarray, bits: int) -> np.ndarray:
    """Phase 2 scalarN-RMS baseline: per-row BF16 RMS scale plus Lloyd centers."""
    if bits not in SCALAR_LLOYD_CENTERS:
        raise ValueError(f"no Phase 2 Lloyd center baseline for scalar{bits}")
    scale = np.sqrt(np.mean(x.astype(np.float32) ** 2, axis=1, keepdims=True)) + 1e-20
    scale = bf16_round_np(scale)
    centers = SCALAR_LLOYD_CENTERS[bits]
    boundaries = (centers[:-1] + centers[1:]) / 2
    idx = np.searchsorted(boundaries, x / scale, side="right")
    return bf16_round_np(centers[idx].astype(np.float32) * scale)


def scalar_affine_row_quantize(x: np.ndarray, bits: int) -> np.ndarray:
    """Phase 3 scalar_affine_rowN baseline: BF16 min and scale per row."""
    levels = (1 << bits) - 1
    x32 = x.astype(np.float32, copy=False)
    lo = x32.min(axis=1, keepdims=True)
    hi = x32.max(axis=1, keepdims=True)
    scale = bf16_round_np((hi - lo) / levels + 1e-30)
    q = np.rint((x32 - lo) / scale).clip(0, levels)
    return bf16_round_np(lo + q * scale)


def pack_codes(codes: np.ndarray, bits: int) -> bytes:
    codes = np.asarray(codes, dtype=np.uint16)
    n, m = codes.shape
    shifts = np.arange(bits, dtype=np.uint16)
    bit_matrix = ((codes[:, :, None] >> shifts[None, None, :]) & 1).astype(np.uint8)
    flat = bit_matrix.reshape(n, m * bits)
    assert (m * bits) % 8 == 0
    return np.packbits(flat, axis=1, bitorder="little").tobytes()


def unpack_codes(buf: bytes | memoryview, rows: np.ndarray, m: int, bits: int) -> np.ndarray:
    row_bytes = (m * bits) // 8
    arr = np.frombuffer(buf, dtype=np.uint8)
    selected = arr.reshape(-1, row_bytes)[rows.astype(np.int64)]
    bit_matrix = np.unpackbits(selected, axis=1, bitorder="little")
    powers = (1 << np.arange(bits, dtype=np.uint32)).astype(np.uint32)
    codes = np.empty((len(rows), m), dtype=np.uint32)
    for j in range(m):
        codes[:, j] = bit_matrix[:, j * bits:(j + 1) * bits].astype(np.uint32) @ powers
    return codes


def additive_decode(codes: np.ndarray, codebooks: np.ndarray) -> np.ndarray:
    codes = codes.astype(np.int64, copy=False)
    out = np.zeros((codes.shape[0], WIDTH), dtype=np.float32)
    for j in range(codes.shape[1]):
        out += codebooks[j, codes[:, j], :]
    return bf16_round_np(out)


def additive_encode_greedy(x: np.ndarray, codebooks: np.ndarray) -> np.ndarray:
    residual = x.astype(np.float32, copy=True)
    m = codebooks.shape[0]
    codes = np.empty((len(x), m), dtype=np.uint16)
    half_c2 = np.sum(codebooks.astype(np.float32) ** 2, axis=2) * 0.5
    for j in range(m):
        cb = codebooks[j].astype(np.float32, copy=False)
        scores = residual @ cb.T - half_c2[j][None, :]
        idx = scores.argmax(axis=1)
        codes[:, j] = idx.astype(np.uint16)
        residual -= cb[idx]
    return codes


def benchmark_additive_decode(packed: bytes, codes_shape: tuple[int, int], bits: int, codebooks: np.ndarray, rows: int = 8192, seed: int = 20261209) -> dict:
    rng = np.random.default_rng(seed)
    order = rng.choice(codes_shape[0], size=min(rows, codes_shape[0]), replace=False)
    # warm up
    codes = unpack_codes(packed, order[:128], codes_shape[1], bits)
    additive_decode(codes, codebooks)
    t0 = time.perf_counter()
    codes = unpack_codes(packed, order, codes_shape[1], bits)
    rec = additive_decode(codes, codebooks)
    wall = time.perf_counter() - t0
    return {
        "rows": int(len(order)),
        "wall_time_s": wall,
        "rows_per_s": float(len(order) / wall),
        "checksum": float(np.sum(rec[:8])),
        "random_access_scope": "arbitrary row subset; no full-table decompression",
    }


def artifact_dir() -> Path:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    return ARTIFACTS
