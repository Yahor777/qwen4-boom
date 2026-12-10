#!/usr/bin/env python3
"""Shared CPU-only utilities for Phase10 direct value-metric PLE coding."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments" / "phase9" / "context_gated_ple"))
sys.path.insert(0, str(ROOT / "experiments" / "phase5" / "ple_compensation"))
sys.path.insert(0, str(ROOT / "experiments" / "phase8" / "ple_deployment"))
sys.path.insert(0, str(ROOT / "experiments"))

from phase9_common import HEADS, HIDDEN, WIDTH, load_teacher, load_weights  # noqa: E402
from runtime_reference import head_for_rows  # noqa: E402

OUT = ROOT / "results" / "phase10" / "value_metric_ple"
RESEARCH = ROOT / "research" / "phase10" / "value_metric_ple"
TOTAL_ROWS = 160_003_584
BASE_BYTES_PER_ROW = 17
SCALE_CODEBOOK_BYTES_PER_HEAD = 256 * 2
SCALE_CODEBOOK_BYTES = HEADS * SCALE_CODEBOOK_BYTES_PER_HEAD
HEADER_BYTES = 64
PR34_CAPTURE = ROOT / "data" / "phase10" / "ple_independent_compact_capture.npz"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def json_dump(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({k for r in rows for k in r})
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def collect_teacher_rows() -> dict:
    """Unique real BF16 row values keyed by row id, with occurrence diagnostics.

    Encoding uses each row's own original values, which is permitted. Validation occurrence
    counts are diagnostic evaluation strata only and are never used by encoders/selectors.
    """
    _z, seqs = load_teacher()
    rows = {}
    cal_counts = {}
    val_counts = {}
    mismatches = 0
    for s in seqs:
        emb = s["embedding"].reshape(256, HEADS, WIDTH)
        for t in range(256):
            for h in range(HEADS):
                rid = int(s["rows"][t, h])
                val = emb[t, h].astype(np.float32, copy=True)
                if rid in rows:
                    mismatches += int(not np.array_equal(rows[rid]["value"].view(np.uint16), val.view(np.uint16)))
                else:
                    rows[rid] = {"value": val, "head": int(head_for_rows(np.array([rid]))[0])}
                target = val_counts if s["split"] == "validation" else cal_counts
                target[rid] = target.get(rid, 0) + 1
    ids = np.array(sorted(rows), dtype=np.int64)
    return {
        "ids": ids,
        "pos": {int(r): i for i, r in enumerate(ids)},
        "values": np.stack([rows[int(r)]["value"] for r in ids]).astype(np.float32),
        "heads": np.array([rows[int(r)]["head"] for r in ids], dtype=np.int8),
        "cal_counts": np.array([cal_counts.get(int(r), 0) for r in ids], dtype=np.int32),
        "val_counts": np.array([val_counts.get(int(r), 0) for r in ids], dtype=np.int32),
        "duplicate_value_mismatches": mismatches,
        "sequences": seqs,
    }


def gram_blocks() -> dict:
    w = load_weights()
    vw = w["value_proj"].float().numpy().astype(np.float64)
    kw = w["key_proj"].float().numpy().astype(np.float64)
    out = {"value": [], "key": [], "joint_scaled": {}, "value_proj": vw, "key_proj": kw, "weights": w}
    for h in range(HEADS):
        sl = slice(h * WIDTH, (h + 1) * WIDTH)
        gv = vw[:, sl].T @ vw[:, sl]
        gk = kw[:, sl].T @ kw[:, sl]
        ratio = float(np.trace(gv) / (np.trace(gk) + 1e-30))
        out["value"].append(gv)
        out["key"].append(gk)
        for lam in (0.01, 0.03, 0.1):
            out["joint_scaled"][lam] = out["joint_scaled"].get(lam, []) + [gv + lam * ratio * gk]
    return out


def value_metrics(x: np.ndarray, q: np.ndarray, vw_block: np.ndarray) -> dict:
    dx = (q - x).astype(np.float64) @ vw_block.T
    vx = x.astype(np.float64) @ vw_block.T
    dn = np.linalg.norm(dx, axis=1)
    vn = np.linalg.norm(vx, axis=1) + 1e-12
    cos = np.sum(dx * vx, axis=1) / ((dn + 1e-12) * vn)
    exact_cos = np.sum((q.astype(np.float64) @ vw_block.T) * vx, axis=1) / ((np.linalg.norm(q.astype(np.float64) @ vw_block.T, axis=1) + 1e-12) * vn)
    return {
        "value_rel_l2": dn / vn,
        "value_cosine": exact_cos,
        "value_error_cosine": cos,
    }


def pack_signs(s: np.ndarray) -> np.ndarray:
    bits = (s > 0).astype(np.uint8)
    packed = np.zeros((s.shape[0], 16), dtype=np.uint8)
    for bit in range(8):
        packed |= bits[:, bit::8] << bit
    return packed


def unpack_signs(packed: np.ndarray) -> np.ndarray:
    n = packed.shape[0]
    bits = np.zeros((n, 128), dtype=np.uint8)
    for bit in range(8):
        bits[:, bit::8] = ((packed >> bit) & 1).astype(np.uint8)
    return np.where(bits, 1.0, -1.0).astype(np.float64)


def objective_rows(x: np.ndarray, q: np.ndarray, g: np.ndarray) -> np.ndarray:
    r = q.astype(np.float64) - x.astype(np.float64)
    return np.sum((r @ g) * r, axis=1)


def rel_rows(x: np.ndarray, q: np.ndarray) -> np.ndarray:
    return np.linalg.norm(q - x, axis=1) / (np.linalg.norm(x, axis=1) + 1e-12)
