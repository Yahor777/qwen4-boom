#!/usr/bin/env python3
"""Export compact-scale mixed6 runtime handoff artifacts and deterministic test vectors."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "experiments" / "phase8" / "ple_deployment"))
sys.path.insert(0, str(ROOT / "experiments" / "phase5" / "ple_compensation"))

from analyze_representation import scales_of  # noqa: E402
from phase9_common import HEADS, OUT, WIDTH, json_dump, sha256_file  # noqa: E402
from runtime_reference import (  # noqa: E402
    SCALAR_CENTERS,
    bf16_from_u16,
    bf16_u16,
    combined_score,
    counts_for_rows,
    head_for_rows,
    sensitivity_proxy_rows,
    splitmix64_raw,
    splitmix64_uniform,
)
from phase5_common import bf16_round_np  # noqa: E402

FRAC = 0.06
THRESHOLD6 = 1.831162929534912


def quantize_with_scale_index(rows: np.ndarray, scale: np.ndarray, bits: int) -> np.ndarray:
    # Exact nested sign-first codec: the first Scalar2 bitplane is the Scalar1 bitplane.
    c2 = SCALAR_CENTERS[2]
    y = rows.astype(np.float32) / scale.astype(np.float32)
    sign_positive = y >= ((c2[1] + c2[2]) / 2)
    if bits == 1:
        centers = SCALAR_CENTERS[1]
        idx = sign_positive.astype(np.int64)
        return bf16_round_np(centers[idx].astype(np.float32) * scale.astype(np.float32))
    ay = np.abs(y)
    neg_boundary = (abs(float(c2[0])) + abs(float(c2[1]))) / 2
    pos_boundary = (float(c2[2]) + float(c2[3])) / 2
    mag = ay >= np.where(sign_positive, pos_boundary, neg_boundary)
    mag_index = np.where(sign_positive, mag, ~mag).astype(np.int64)
    idx = sign_positive.astype(np.int64) * 2 + mag_index
    return bf16_round_np(c2[idx].astype(np.float32) * scale.astype(np.float32))


def compact_scale(rows: np.ndarray, heads: np.ndarray, codebook: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    orig = scales_of(rows.reshape(-1, 1, WIDTH)).reshape(-1)
    out = np.empty_like(orig, dtype=np.float32)
    indices = np.zeros(len(orig), dtype=np.uint8)
    for h in range(HEADS):
        mask = heads == h
        if not np.any(mask):
            continue
        cb = codebook[h].astype(np.float32)
        lc = np.log2(cb)
        vals = np.log2(orig[mask])
        idx = np.argmin((vals[:, None] - lc[None, :]) ** 2, axis=1)
        indices[mask] = idx.astype(np.uint8)
        out[mask] = cb[idx]
    return out.reshape(-1, 1), indices


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    codebook = np.load(OUT / "SCALE_CODEBOOKS.npz")["codebook"].astype(np.float32)
    # Raw deployment table: 16 heads × 256 BF16 little-endian centroids.
    f32 = np.ascontiguousarray(codebook.reshape(-1), dtype=np.float32)
    u16 = (f32.view(np.uint32) >> 16).astype("<u2")
    (OUT / "COMPACT_SCALE_CODEBOOKS_BF16.bin").write_bytes(u16.tobytes())

    src = np.load(ROOT / "results" / "phase8" / "ple_deployment" / "HANDOFF_SOURCE_ROWS.npz")
    counts_z = np.load(ROOT / "results" / "phase8" / "ple_deployment" / "CALIBRATION_COUNTS.npz")
    gram_z = np.load(ROOT / "results" / "phase8" / "ple_deployment" / "RUNTIME_GRAM_BLOCKS.npz")
    gram = gram_z["within_head_blocks"].astype(np.float32)
    count_ids = counts_z["row_id_u32"].astype(np.int64)
    counts = counts_z["count_u32"].astype(np.uint32)

    row_ids = src["row_id"].astype(np.int64)
    rows = bf16_from_u16(src["row_bf16_u16"].copy()).astype(np.float32)
    heads = head_for_rows(row_ids)
    scale, scale_idx = compact_scale(rows, heads, codebook)
    q1 = quantize_with_scale_index(rows, scale, 1)
    q2 = quantize_with_scale_index(rows, scale, 2)
    sens = sensitivity_proxy_rows(rows, heads, gram)
    c = counts_for_rows(row_ids, count_ids, counts)
    score = combined_score(rows, row_ids, count_ids, counts, gram)
    bits_combined = (score >= THRESHOLD6).astype(np.uint8) + 1
    bits_random = (splitmix64_uniform(row_ids) < FRAC).astype(np.uint8) + 1
    mixed = np.empty((2, len(rows), WIDTH), dtype=np.float32)
    for bi, bits in enumerate((bits_combined, bits_random)):
        for bit in (1, 2):
            mask = bits == bit
            if np.any(mask):
                mixed[bi, mask] = quantize_with_scale_index(rows[mask], scale[mask], bit)

    np.savez_compressed(
        OUT / "COMPACT_MIXED6_TEST_VECTORS.npz",
        row_id=row_ids,
        row_bf16_u16=src["row_bf16_u16"],
        head=heads,
        calibration_count=c,
        sensitivity_proxy=sens,
        combined_score=score,
        splitmix64_raw=splitmix64_raw(row_ids),
        scale_index=scale_idx,
        scale_bf16_u16=bf16_u16(scale),
        scalar1_compact_bf16_u16=bf16_u16(q1),
        scalar2_compact_bf16_u16=bf16_u16(q2),
        assignment_bits=np.stack([bits_combined, bits_random]).astype(np.uint8),
        mixed_compact_bf16_u16=bf16_u16(mixed),
        selector_names=np.array(["combined_frequency_sensitivity", "random"]),
        target_fraction=np.array([FRAC], dtype=np.float64),
        lookup_tokens=src["lookup_tokens"],
        lookup_expected_rows=src["lookup_expected_rows"],
        token_input_bf16_u16=src["token_input_bf16_u16"],
        token_row_ids=src["token_row_ids"],
        padding_row_id=src["padding_row_id"],
        padding_row_bf16_u16=src["padding_row_bf16_u16"],
    )

    config = {
        "format": "qwen4-ple-compactscale-mixed6-v1",
        "total_rows": 160_003_584,
        "target_scalar2_fraction": FRAC,
        "nominal_scalar2_rows": int(round(160_003_584 * FRAC)),
        "combined_threshold": THRESHOLD6,
        "random_threshold": FRAC,
        "scale_codebook_sha256": sha256_file(OUT / "COMPACT_SCALE_CODEBOOKS_BF16.bin"),
        "scale_codebook_layout": "8192 bytes = 16 heads × 256 uint8 indices worth of little-endian BF16 centroids; row stores one uint8 index",
        "test_vectors_sha256": sha256_file(OUT / "COMPACT_MIXED6_TEST_VECTORS.npz"),
        "phase8_required_artifacts": [
            "CALIBRATION_COUNTS.npz",
            "RUNTIME_GRAM_BLOCKS.npz",
            "runtime_reference.py",
        ],
        "strict_arithmetic": "same as Phase8: float64 left-to-right scale accumulation, pairwise Gram sums, round-to-nearest-even BF16, no fast-math/reassociation/FMA contraction",
        "validation_warning": "bounded diagnostic vector set; exact full-table allocation still requires offline exact quota pass",
    }
    json_dump(OUT / "COMPACT_MIXED6_SELECTOR.json", config)
    print(json.dumps({"event": "phase9_compact_export", "wall_time_s": time.time() - t0, **{k: config[k] for k in ("scale_codebook_sha256", "test_vectors_sha256")}}))


if __name__ == "__main__":
    main()
