#!/usr/bin/env python3
"""Shared CPU-only utilities for Phase 11 working-model RC1 PLE compression."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments" / "phase9" / "context_gated_ple"))
sys.path.insert(0, str(ROOT / "experiments" / "phase10" / "value_metric_ple"))
sys.path.insert(0, str(ROOT / "experiments" / "phase5" / "ple_compensation"))
sys.path.insert(0, str(ROOT / "experiments" / "phase8" / "ple_deployment"))

from phase9_common import HEADS, HIDDEN, WIDTH, decomposed_ple_forward, load_teacher, load_weights, rel_l2  # noqa: E402
from phase10_common import collect_teacher_rows, gram_blocks  # noqa: E402

OUT = ROOT / "results" / "phase11" / "working_model_rc1"
RESEARCH = ROOT / "research" / "phase11" / "working_model_rc1"
P10_OUT = ROOT / "results" / "phase10" / "value_metric_ple"
TOTAL_ROWS = 160_003_584
VALID_ROW_END = 160_003_086
TRAILING_ROWS = TOTAL_ROWS - VALID_ROW_END
HEADER_BYTES = 64


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_npz_content(path: Path) -> str:
    """Hash NPZ semantic array contents independent of ZIP timestamps/compression metadata."""
    h = hashlib.sha256()
    z = np.load(path)
    for name in sorted(z.files):
        arr = np.ascontiguousarray(z[name])
        h.update(name.encode("utf-8"))
        h.update(arr.dtype.str.encode("ascii"))
        h.update(json.dumps(list(arr.shape), separators=(",", ":")).encode("ascii"))
        h.update(arr.tobytes(order="C"))
    return h.hexdigest()


def json_dump(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def savez_deterministic(path: Path, **arrays: np.ndarray) -> None:
    """Write a deterministic-order compressed npz with fixed ZIP metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for name in sorted(arrays):
            bio = BytesIO()
            np.save(bio, arrays[name], allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            zf.writestr(info, bio.getvalue(), compresslevel=6)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({k for r in rows for k in r})
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def summarize(vals: list[float] | np.ndarray) -> dict:
    a = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(a)),
        "p90": float(np.percentile(a, 90)),
        "p99": float(np.percentile(a, 99)),
        "max": float(np.max(a)),
    }


def compare_forward(q: dict, exact: dict) -> dict[str, np.ndarray]:
    return {
        "key_rel": rel_l2(q["key"], exact["key"]).numpy(),
        "value_rel": rel_l2(q["value"], exact["value"]).numpy(),
        "gate_abs": (q["gate"] - exact["gate"]).abs().reshape(q["gate"].shape[0], -1).mean(dim=1).numpy(),
        "gated_rel": rel_l2(q["gated"], exact["gated"]).numpy(),
        "output_rel": rel_l2(q["out"], exact["out"]).numpy(),
    }


def calibration_row_union(seqs: list[dict]) -> set[int]:
    return set(np.concatenate([s["rows"].reshape(-1) for s in seqs if s["split"] == "calibration"]).tolist())


def unseen_masks(seqs: list[dict]) -> dict:
    cal_union = calibration_row_union(seqs)
    out = {}
    for s in seqs:
        unseen = np.array([[int(r) not in cal_union for r in rr] for rr in s["rows"]], dtype=bool)
        out[s["index"]] = {
            "per_head": unseen,
            "majority": unseen.mean(axis=1) >= 0.5,
            "bigram_majority": unseen[:, :8].mean(axis=1) >= 0.5,
            "trigram_majority": unseen[:, 8:].mean(axis=1) >= 0.5,
        }
    return out


def load_all():
    torch.set_grad_enabled(False)
    rows = collect_teacher_rows()
    return rows, rows["sequences"], load_weights(), gram_blocks()


def nominal_layout_bytes(payloads: list[float], metadata_per_head: list[float], header_bytes: int = HEADER_BYTES) -> dict:
    from ngram_trace_analysis import PLE_HEAD_VOCAB_SIZES
    per_head = []
    total = header_bytes
    for h, (payload, meta) in enumerate(zip(payloads, metadata_per_head)):
        rows = int(PLE_HEAD_VOCAB_SIZES[h])
        b = rows * payload + meta
        per_head.append({"head": h, "rows": rows, "payload_bytes_per_row": payload, "metadata_bytes": meta, "total_bytes": b})
        total += b
    return {
        "header_bytes": header_bytes,
        "per_head": per_head,
        "total_bytes": int(round(total)),
        "total_decimal_gb": total / 1e9,
        "mean_payload_bytes_per_row_weighted": (total - header_bytes - sum(metadata_per_head)) / VALID_ROW_END,
    }
