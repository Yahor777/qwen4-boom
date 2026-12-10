#!/usr/bin/env python3
"""Shared CPU-only utilities for Phase 9 context-gated PLE analysis."""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments" / "phase5" / "ple_compensation"))
sys.path.insert(0, str(ROOT / "experiments" / "phase7" / "ple_variable_rate"))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))

from phase5_common import (  # noqa: E402
    CACHE,
    HC,
    HIDDEN,
    LOCAL as P5_LOCAL,
    REPO,
    REVISION,
    WIDTH,
    bf16_round_np,
    causal_depthwise_conv,
    load_ple_weights,
    ple_forward,
    rms_norm_group,
    scalar_rms_quantize_rows,
)
from ngram_trace_analysis import PLE_HEAD_OFFSETS, PLE_HEAD_VOCAB_SIZES  # noqa: E402
from qwen4boom.hf_stream import HfStreamingCheckpoint  # noqa: E402

OUT = ROOT / "results" / "phase9" / "context_gated_ple"
RESEARCH = ROOT / "research" / "phase9" / "context_gated_ple"
P7 = ROOT / "results" / "phase7" / "ple_variable_rate"
TEACHER_PATH = P5_LOCAL / "teacher_activations_s256_all.npz"
TOTAL_ROWS = 160_003_584
HEADS = 16
SEQ_LEN = 256
SCALAR1_BYTES = 18
SCALAR2_BYTES = 34
INDEX_OVERHEAD = 21_250_480
MIXED_HEADER_BYTES = 64
TOTAL_ROWS_F = float(TOTAL_ROWS)

# Frozen Phase7/Phase8 thresholds. They are calibration/encoding-side artifacts, not Phase9 tuning.
MIXED_THRESHOLDS = {
    0.07: 1.7982016801834106,
    0.10: 1.7186084985733032,
    0.42: 1.4141610860824585,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def json_dump(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def load_teacher() -> tuple[np.lib.npyio.NpzFile, list[dict]]:
    z = np.load(TEACHER_PATH)
    manifest = json.loads((ROOT / "results" / "phase5" / "ple_compensation" / "TEACHER_EXTRACTION_MANIFEST.json").read_text())
    seqs = []
    for m in manifest["sequences_meta"]:
        p = f"s{m['index']}"
        seqs.append({
            "index": int(m["index"]),
            "domain": m["domain"],
            "split": m["split"],
            "tokens": z[f"{p}_tokens"].astype(np.int64),
            "rows": z[f"{p}_rows"].astype(np.int64),
            "embedding": z[f"{p}_ple_embedding"].astype(np.float32),
            "hidden": z[f"{p}_hidden_r"].astype(np.float32),
            "key": z[f"{p}_key"].astype(np.float32),
            "value": z[f"{p}_value"].astype(np.float32),
            "out": z[f"{p}_ple_out"].astype(np.float32),
            "text_sha256": m["text_sha256"],
            "source_sha256": m["source_sha256"],
        })
    return z, seqs


def load_weights() -> dict[str, torch.Tensor]:
    ck = HfStreamingCheckpoint(REPO, revision=REVISION, cache_dir=CACHE, timeout=60)
    return load_ple_weights(ck)


def splitmix64(x: np.ndarray) -> np.ndarray:
    z = x.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return z.astype(np.float64) / float(1 << 64)


def row_stats() -> dict:
    z = np.load(P7 / "ROW_STATS.npz")
    return {
        "ids": z["row_id"].astype(np.int64),
        "pos": {int(r): i for i, r in enumerate(z["row_id"].astype(np.int64))},
        "counts": z["calibration_count"].astype(np.int32),
        "sensitivity": z["sensitivity_proxy"].astype(np.float64),
        "in_validation": z["in_validation_sample"].astype(np.int8),
    }


def lookup_stats(row_ids: np.ndarray, stats: dict) -> tuple[np.ndarray, np.ndarray]:
    idx = np.array([stats["pos"][int(r)] for r in row_ids.reshape(-1)], dtype=np.int64)
    return stats["counts"][idx].reshape(row_ids.shape), stats["sensitivity"][idx].reshape(row_ids.shape)


def scalar_quantize_embedding_rows(rows: np.ndarray, bits: int) -> np.ndarray:
    flat = rows.reshape(-1, WIDTH).astype(np.float32)
    return scalar_rms_quantize_rows(flat, bits).reshape(rows.shape).astype(np.float32)


def quantized_embedding(seq: dict, representation: str, stats: dict) -> np.ndarray:
    rows = seq["embedding"].reshape(SEQ_LEN, HEADS, WIDTH)
    row_ids = seq["rows"]
    if representation == "exact":
        qrows = rows.astype(np.float32)
    elif representation == "scalar1":
        qrows = scalar_quantize_embedding_rows(rows, 1)
    elif representation == "scalar2":
        qrows = scalar_quantize_embedding_rows(rows, 2)
    elif representation.startswith("mixed"):
        # mixed7_combined, mixed7_random, mixed10_combined, mixed10_random
        parts = representation.split("_")
        frac = float(parts[0][5:]) / 100.0
        mode = parts[1]
        flat_ids = row_ids.reshape(-1)
        counts, sens = lookup_stats(flat_ids, stats)
        if mode == "combined":
            score = (1.0 + np.log1p(counts.reshape(-1))) * sens.reshape(-1)
            bits = (score >= MIXED_THRESHOLDS[frac]).astype(np.uint8) + 1
        elif mode == "random":
            bits = (splitmix64(flat_ids) < frac).astype(np.uint8) + 1
        else:
            raise ValueError(representation)
        qflat = np.empty((len(flat_ids), WIDTH), dtype=np.float32)
        flat_rows = rows.reshape(-1, WIDTH)
        for bit in (1, 2):
            mask = bits == bit
            if np.any(mask):
                qflat[mask] = scalar_rms_quantize_rows(flat_rows[mask], int(bit))
        qrows = qflat.reshape(rows.shape)
    else:
        raise ValueError(representation)
    return qrows.reshape(SEQ_LEN, HEADS * WIDTH).astype(np.float32)


def decomposed_ple_forward(
    emb: torch.Tensor,
    hidden: torch.Tensor,
    w: dict[str, torch.Tensor],
    key_input: torch.Tensor | None = None,
    value_input: torch.Tensor | None = None,
    gate_override: torch.Tensor | None = None,
    conv_mode: str = "normal",
) -> dict[str, torch.Tensor]:
    """Exact decomposed Qwen4 PLE delta path for [seq,2048] emb and [seq,8192] hidden.

    key_input/value_input optionally supply already projected components. gate_override is the
    pre-sigmoid signed-square-root gate [seq,4,1]. conv_mode: normal, none, or oracle_exact_conv
    (caller passes exact conv through gate_override tuple is not used; use forward_components).
    """
    key = emb @ w["key_proj"].t() if key_input is None else key_input
    value = emb @ w["value_proj"].t() if value_input is None else value_input
    key_normed = rms_norm_group(key, w["norm_key"], HIDDEN).unflatten(-1, (HC, HIDDEN))
    query_normed = rms_norm_group(hidden, w["norm_query"], HIDDEN).unflatten(-1, (HC, HIDDEN))
    gate_dot = (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(HIDDEN)
    gate_pre = gate_dot.abs().clamp_min(1e-6).sqrt() * gate_dot.sign()
    if gate_override is not None:
        gate_used = gate_override
    else:
        gate_used = gate_pre
    gate_sig = torch.sigmoid(gate_used)
    gated = gate_sig * value.unsqueeze(-2)
    flat = gated.flatten(-2)
    normed = rms_norm_group(flat, w["norm_conv"], HIDDEN)
    if conv_mode == "none":
        conv = torch.zeros_like(flat)
    else:
        conv = causal_depthwise_conv(normed, w["conv1d"], dilation=3, activation=True)
    return {
        "key": key,
        "key_normed": key_normed,
        "query_normed": query_normed,
        "value": value,
        "gate_dot": gate_dot,
        "gate_pre": gate_pre,
        "gate": gate_sig,
        "gated": flat,
        "gated_normed": normed,
        "conv": conv,
        "out": flat + conv,
    }


def rel_l2(a: torch.Tensor, b: torch.Tensor, dim: int = -1, eps: float = 1e-12) -> torch.Tensor:
    return torch.linalg.vector_norm(a - b, dim=dim) / (torch.linalg.vector_norm(b, dim=dim) + eps)


def cosine(a: torch.Tensor, b: torch.Tensor, dim: int = -1, eps: float = 1e-12) -> torch.Tensor:
    return (a * b).sum(dim=dim) / ((torch.linalg.vector_norm(a, dim=dim) * torch.linalg.vector_norm(b, dim=dim)) + eps)


def average_ranks_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x).reshape(-1)
    vals, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts).astype(np.float64)
    starts = ends - counts + 1.0
    means = (starts + ends) / 2.0
    return means[inverse]


def spearman_np(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x).reshape(-1)
    y = np.asarray(y).reshape(-1)
    if len(x) < 2 or np.all(x == x[0]) or np.all(y == y[0]):
        return float("nan")
    rx = average_ranks_np(x)
    ry = average_ranks_np(y)
    rx -= rx.mean(); ry -= ry.mean()
    return float((rx * ry).sum() / math.sqrt(float((rx * rx).sum() * (ry * ry).sum()) + 1e-30))


def pearson_np(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).reshape(-1); y = np.asarray(y, dtype=np.float64).reshape(-1)
    if len(x) < 2 or np.all(x == x[0]) or np.all(y == y[0]):
        return float("nan")
    x = x - x.mean(); y = y - y.mean()
    return float((x * y).sum() / math.sqrt(float((x * x).sum() * (y * y).sum()) + 1e-30))


def mixed_total_bytes(scalar2_rows: int) -> int:
    return MIXED_HEADER_BYTES + INDEX_OVERHEAD + TOTAL_ROWS * SCALAR1_BYTES + scalar2_rows * (SCALAR2_BYTES - SCALAR1_BYTES)


def nominal_mixed_rows(frac: float) -> int:
    return int(round(TOTAL_ROWS * frac))


def relnp(a: np.ndarray, b: np.ndarray, axis=-1, eps=1e-12) -> np.ndarray:
    return np.linalg.norm(a - b, axis=axis) / (np.linalg.norm(b, axis=axis) + eps)
