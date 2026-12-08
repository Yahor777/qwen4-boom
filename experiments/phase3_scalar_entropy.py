#!/usr/bin/env python3
"""Measured entropy coding potential for high-bit scalar PLE indices."""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import zstandard as zstd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))

import phase3_ple_compression as p3


def affine_encode(x: np.ndarray, bits: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    levels = (1 << bits) - 1
    lo = x.min(axis=1, keepdims=True)
    hi = x.max(axis=1, keepdims=True)
    scale = p3.bf16_round((hi - lo) / levels + 1e-30)
    q = np.rint((x - lo) / scale).clip(0, levels).astype(np.uint8)
    return q, lo.astype(np.float32), scale.astype(np.float32)


def cb_affine_encode(x: np.ndarray, centers: np.ndarray, bits: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    levels = (1 << bits) - 1
    lo = x.min(axis=1, keepdims=True)
    hi = x.max(axis=1, keepdims=True)
    scale = p3.bf16_round((hi - lo) / levels + 1e-30)
    z = (x - lo) / (scale * levels)
    q = np.argmin(np.abs(z[..., None] - centers), axis=-1).astype(np.uint8)
    return q, lo.astype(np.float32), scale.astype(np.float32)


def pack_rows(q: np.ndarray, bits: int) -> list[bytes]:
    return [p3.pack_fixed_bits_le(row, bits) for row in q]


def zstd_blocks(packed: list[bytes], rows_per_block: int, level: int = 19) -> tuple[float, float]:
    cctx = zstd.ZstdCompressor(level=level)
    total = 0
    raw_total = 0
    compressed = []
    for st in range(0, len(packed), rows_per_block):
        raw = b"".join(packed[st:st + rows_per_block])
        comp = cctx.compress(raw)
        compressed.append(comp)
        total += len(comp) + 8  # uint64 block offset table amortized
        raw_total += len(raw)
    return total / len(packed), total / raw_total, compressed


def order0_entropy_bytes(q: np.ndarray, bits: int) -> float:
    # Per-component order-0 Shannon entropy, aggregated over the flattened index stream.
    counts = np.bincount(q.reshape(-1), minlength=1 << bits).astype(np.float64)
    p = counts / counts.sum()
    h = -float(np.sum(p[p > 0] * np.log2(p[p > 0])))
    return h * q.shape[1] / 8


def main() -> None:
    t0 = time.time()
    outdir = ROOT / "results" / "phase3" / "cpu2"
    traces = p3.trace_domains()
    fit_ids, eval_ids, meta = p3.choose_rows(traces, 12288, 1536)
    all_ids = np.sort(np.unique(np.concatenate([fit_ids, eval_ids])))
    u16 = p3.fetch_rows(all_ids, workers=8)
    pos = {int(r): i for i, r in enumerate(all_ids.tolist())}
    ev = p3.bf16_u16_to_f32(u16[[pos[int(r)] for r in eval_ids.tolist()]]).reshape(len(eval_ids), p3.WIDTH).copy()
    with (outdir / "ple_scalar_codebook_state.pkl").open("rb") as f:
        cb_state = pickle.load(f)

    records = []
    for method, bits in (("scalar_affine_row3", 3), ("scalar_affine_row4", 4), ("scalar_cb_affine_row4", 4), ("scalar_affine_row5", 5), ("scalar_cb_affine_row5", 5)):
        if method.startswith("scalar_affine"):
            q, lo, scale = affine_encode(ev, bits)
        else:
            x = cb_state[method]
            q, lo, scale = cb_affine_encode(ev, x["centers"], bits)
        packed = pack_rows(q, bits)
        base_payload = len(packed[0]) + 4
        rec = {
            "method": "entropy_" + method,
            "base_fixed_bytes_per_row": float(base_payload),
            "index_order0_entropy_bytes_per_row": order0_entropy_bytes(q, bits) + 4,
            "index_zero_fraction": float(np.mean(q == 0)),
            "index_max_fraction": float(np.mean(q == (1 << bits) - 1)),
        }
        for rows_per_block in (16, 64):
            bpr, ratio, compressed = zstd_blocks(packed, rows_per_block)
            rec[f"zstd_block{rows_per_block}_payload_bytes_per_row"] = bpr + 4  # zero+scale remain outside index payload
            rec[f"zstd_block{rows_per_block}_index_ratio"] = ratio
            rec[f"zstd_block{rows_per_block}_count"] = len(compressed)
            dctx = zstd.ZstdDecompressor()
            # Conservative Python decode upper bound: whole bounded block only, never the full table.
            reps = 200
            t1 = time.perf_counter()
            for _ in range(reps):
                for comp in compressed[:32]:
                    dctx.decompress(comp)
            dt = time.perf_counter() - t1
            rec[f"zstd_block{rows_per_block}_decode_us_per_block_python"] = dt * 1e6 / (reps * min(32, len(compressed)))
        records.append(rec)

    out = outdir / "scalar_entropy_estimate.json"
    out.write_text(json.dumps({"records": records, "note": "zstd measured on heldout sample order; block offset table uint64 included; zero/scale bytes added separately"}, indent=2) + "\n")
    print(json.dumps({"records": len(records), "wall_time_s": time.time() - t0, "out": str(out)}, indent=2))


if __name__ == "__main__":
    main()
