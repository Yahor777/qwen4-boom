#!/usr/bin/env python3
"""Shared CPU-only utilities for Phase12 quality-first PLE compression."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments" / "phase11" / "working_model_rc1"))
sys.path.insert(0, str(ROOT / "experiments" / "phase10" / "value_metric_ple"))
sys.path.insert(0, str(ROOT / "experiments" / "phase9" / "context_gated_ple"))
sys.path.insert(0, str(ROOT / "experiments"))

from phase11_common import compare_forward, load_all, unseen_masks  # noqa: E402
from phase9_common import decomposed_ple_forward  # noqa: E402
from ngram_trace_analysis import PLE_HEAD_VOCAB_SIZES  # noqa: E402

OUT = ROOT / "results" / "phase12" / "ple_quality"
RESEARCH = ROOT / "research" / "phase12" / "ple_quality"
P11_RESEARCH = ROOT / "research" / "phase11" / "working_model_rc1"
P10_OUT = ROOT / "results" / "phase10" / "value_metric_ple"
WIDTH = 128
HEADS = 16
VALID_ROW_END = 160_003_086
TOTAL_ROWS = 160_003_584
SECTION_ALIGNMENT = 4096


def align_section(x: int) -> int:
    return (x + SECTION_ALIGNMENT - 1) & ~(SECTION_ALIGNMENT - 1)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def json_dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({k for r in rows for k in r})
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def savez_deterministic(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for name in sorted(arrays):
            bio = BytesIO()
            np.save(bio, arrays[name], allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            zf.writestr(info, bio.getvalue(), compresslevel=6)


def bf16_round(x: np.ndarray) -> np.ndarray:
    x = np.ascontiguousarray(x, dtype=np.float32)
    bits = x.view(np.uint32)
    bias = ((bits >> 16) & 1) + 0x7FFF
    return (((bits + bias) >> 16).astype(np.uint32) << 16).view(np.float32)


def bf16_bits(x: np.ndarray) -> np.ndarray:
    return (bf16_round(x).view(np.uint32) >> 16).astype(np.uint16)


def bf16_from_bits(x: np.ndarray) -> np.ndarray:
    return (np.asarray(x, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def fp16_round_scalar(x: float) -> float:
    return float(np.asarray([x], dtype=np.float32).astype(np.float16).astype(np.float32)[0])


def generic_direct_layout(payload_per_row: list[float], metadata_per_head: list[int]) -> dict:
    assert len(payload_per_row) == HEADS and len(metadata_per_head) == HEADS
    metadata_offsets = []
    off = 0
    for meta in metadata_per_head:
        off = align_section(off)
        metadata_offsets.append(off)
        off += int(meta)
    metadata_len = align_section(off)
    payload_offsets = []
    poff = 0
    total_payload_unaligned = 0
    for h, payload in enumerate(payload_per_row):
        poff = align_section(poff)
        payload_offsets.append(poff)
        size = int(round(PLE_HEAD_VOCAB_SIZES[h] * payload))
        poff += size
        total_payload_unaligned += size
    payload_len = align_section(poff)
    total = SECTION_ALIGNMENT + metadata_len + payload_len
    return {
        "header_bytes": SECTION_ALIGNMENT,
        "metadata_offsets": metadata_offsets,
        "metadata_len": metadata_len,
        "payload_offsets": payload_offsets,
        "payload_len": payload_len,
        "payload_unaligned": total_payload_unaligned,
        "total_bytes": total,
        "total_decimal_gb": total / 1e9,
    }


def rel_l2_rows(x: np.ndarray, q: np.ndarray) -> np.ndarray:
    return np.linalg.norm(q.astype(np.float64) - x.astype(np.float64), axis=1) / (np.linalg.norm(x.astype(np.float64), axis=1) + 1e-12)


def summarize(vals) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    return {"mean": float(np.mean(a)), "p90": float(np.percentile(a, 90)), "p99": float(np.percentile(a, 99)), "max": float(np.max(a))}
