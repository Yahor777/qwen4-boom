#!/usr/bin/env python3
"""Tensor-level screen for sensitivity-aware scalar PLE quantization.

This uses projection-aware surrogate sensitivity, not full end-to-end Jacobians.
All methods use the same logical per-row byte layout: bitpacked scalar indices plus
one BF16 scale; shared centers are negligible at table scale and are accounted in
the report metadata.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, "/home/ubuntu/repos/llama.cpp/gguf-py")

from gguf import GGUFReader  # noqa: E402
from ngram_quantization_screen import fit_projections, load_gguf_rows, quantize_scalar  # noqa: E402
from ngram_trace_analysis import PLE_HEAD_OFFSETS  # noqa: E402

ROW_WIDTH = 128
TOTAL_ROWS = 160_003_584
SEED = 20261208


def bf16_scalar(x: np.ndarray) -> np.ndarray:
    u32 = (x.astype(np.float32).view(np.uint32) + 0x8000) >> 16
    return (u32.astype(np.uint32) << 16).view(np.float32)


def pack_indices(idx: np.ndarray, bits: int) -> bytes:
    flat = idx.reshape(-1).astype(np.uint8)
    if bits == 1:
        packed = np.packbits(flat, bitorder="little")
    elif bits == 2:
        if len(flat) % 4:
            flat = np.pad(flat, (0, 4 - len(flat) % 4))
        packed = np.packbits(np.repeat(flat, 4)[:, None].astype(np.uint8))  # placeholder never used
        raise ValueError("use pack_indices_rows for 2-bit rows")
    else:
        raise ValueError(bits)
    return packed.tobytes()


def pack_indices_rows(idx: np.ndarray, bits: int) -> bytes:
    """Pack row-major indices, zero-padding the final row to a byte boundary."""
    out = bytearray()
    for row in idx:
        acc = 0
        nbits = 0
        for v in row:
            acc |= int(v) << nbits
            nbits += bits
            while nbits >= 8:
                out.append(acc & 0xFF)
                acc >>= 8
                nbits -= 8
        if nbits:
            out.append(acc & 0xFF)
    return bytes(out)


def unpack_indices_rows(data: bytes, nrows: int, bits: int, width: int = ROW_WIDTH) -> np.ndarray:
    out = np.zeros((nrows, width), dtype=np.uint8)
    pos = 0
    per_row = (width * bits + 7) // 8
    for r in range(nrows):
        acc = 0
        nbits = 0
        vals = []
        for b in data[pos:pos + per_row]:
            acc |= b << nbits
            nbits += 8
            while nbits >= bits and len(vals) < width:
                vals.append(acc & ((1 << bits) - 1))
                acc >>= bits
                nbits -= bits
        if len(vals) != width:
            raise ValueError("short packed row")
        out[r] = vals
        pos += per_row
    if pos != len(data):
        raise ValueError("trailing packed bytes")
    return out


def weighted_scale(e: np.ndarray, q: np.ndarray, hdiag: np.ndarray | None = None, hfull: np.ndarray | None = None) -> np.ndarray:
    if hfull is not None:
        hq = q @ hfull
        num = np.sum(hq * e, axis=1)
        den = np.sum(hq * q, axis=1)
    else:
        num = (q * e) @ hdiag
        den = (q * q) @ hdiag
    safe_den = np.where(np.abs(den) > 1e-12, den, 1.0)
    scale = np.where(np.abs(den) > 1e-12, num / safe_den, 0.0)
    scale = np.nan_to_num(scale, nan=0.0, posinf=0.0, neginf=0.0)
    return bf16_scalar(scale).astype(np.float32)


def assign_diagonal(e: np.ndarray, scale: np.ndarray, centers: np.ndarray, hdiag: np.ndarray) -> np.ndarray:
    boundaries = (centers[:-1] + centers[1:]) / 2
    z = e / np.maximum(scale.reshape(-1, 1), 1e-20)
    # For positive centers/scales, nearest-neighbor assignment can use sorted boundaries.
    # Negative scales are rare and invalid for this codec; clamp them to tiny positive.
    if np.any(scale <= 0):
        z = e / np.maximum(scale.reshape(-1, 1), 1e-8)
    return np.searchsorted(boundaries, z, side="right").astype(np.uint8)


def quantize_weighted(rows: np.ndarray, centers: np.ndarray, hdiag: np.ndarray, hfull: np.ndarray | None, iterations: int = 4) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Initialize with RMS scale and ordinary nearest centers.
    scale = bf16_scalar(np.sqrt(np.mean(rows * rows, axis=1) + 1e-20)).astype(np.float32)
    idx = assign_diagonal(rows, scale, centers, hdiag)
    for _ in range(iterations):
        q = centers[idx].astype(np.float32)
        new_scale = weighted_scale(rows, q, hdiag=hdiag, hfull=hfull)
        new_idx = assign_diagonal(rows, np.maximum(new_scale, 1e-8), centers, hdiag)
        if np.array_equal(new_idx, idx) and np.allclose(new_scale, scale, rtol=0, atol=0):
            idx, scale = new_idx, new_scale
            break
        idx, scale = new_idx, new_scale
    recon = centers[idx].astype(np.float32) * scale.reshape(-1, 1)
    return idx, scale, recon


def serialize_rows(idx: np.ndarray, scales: np.ndarray, bits: int) -> bytes:
    scales_u16 = ((scales.astype(np.float32).view(np.uint32) + 0x8000) >> 16).astype(np.uint16)
    return pack_indices_rows(idx, bits) + scales_u16.tobytes()


def deserialize_rows(data: bytes, nrows: int, bits: int, centers: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    index_bytes = nrows * ((ROW_WIDTH * bits + 7) // 8)
    idx = unpack_indices_rows(data[:index_bytes], nrows, bits)
    su16 = np.frombuffer(data[index_bytes:index_bytes + 2*nrows], dtype=np.uint16)
    scales = (su16.astype(np.uint32) << 16).view(np.float32)
    if len(data) != index_bytes + 2*nrows:
        raise ValueError("bad serialized length")
    return idx, scales


def metrics(rows: np.ndarray, recon: np.ndarray, hdiag: np.ndarray, hfull: np.ndarray) -> dict[str, float]:
    d = recon - rows
    mse = np.mean(d*d, axis=1)
    rel = np.linalg.norm(d, axis=1)/(np.linalg.norm(rows, axis=1)+1e-20)
    wd = np.sum((d @ hfull) * d, axis=1)
    wr = np.sum((rows @ hfull) * rows, axis=1)
    wrel = np.sqrt(np.maximum(wd, 0)/(wr+1e-20))
    return {
        "mse_mean": float(mse.mean()),
        "relative_frobenius_mean": float(rel.mean()),
        "weighted_relative_error_mean": float(wrel.mean()),
        "weighted_relative_error_p50": float(np.percentile(wrel, 50)),
        "weighted_relative_error_p90": float(np.percentile(wrel, 90)),
        "weighted_relative_error_max": float(wrel.max()),
    }


def projection_error(rows: np.ndarray, recon: np.ndarray, proj_slice: np.ndarray) -> dict[str, float]:
    a = rows @ proj_slice.T
    b = recon @ proj_slice.T
    rel = np.linalg.norm(b-a, axis=1)/(np.linalg.norm(a, axis=1)+1e-20)
    return {"projection_relative_error_mean": float(rel.mean()), "projection_relative_error_p90": float(np.percentile(rel, 90))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit-per-head", type=int, default=128)
    ap.add_argument("--eval-per-head", type=int, default=192)
    ap.add_argument("--out", default=str(ROOT / "results" / "phase2c" / "sensitivity_tensor_screen.json"))
    args = ap.parse_args()

    t0 = time.time()
    reader = GGUFReader("/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf")
    key_proj, value_proj = fit_projections()
    proj = np.concatenate([key_proj, value_proj], axis=0).astype(np.float32)
    centers = {}
    screen = json.loads((ROOT / "results" / "phase2" / "ngram_quantization_screen.json").read_text())
    for bits in [1, 2]:
        item = next(x for x in screen["results"] if x["method"] == f"scalar_lloyd_{bits}bit_rms")
        centers[bits] = np.array(item["codebook"], dtype=np.float32)

    rng = np.random.default_rng(SEED)
    all_results = []
    for head in [0, 1, 2, 8, 15]:
        start = int(PLE_HEAD_OFFSETS[head])
        end = int(PLE_HEAD_OFFSETS[head+1]) if head+1 < len(PLE_HEAD_OFFSETS) else TOTAL_ROWS
        nrows_head = end-start
        ids_local = rng.choice(nrows_head, size=args.fit_per_head+args.eval_per_head, replace=False)
        fit_ids = start + np.sort(ids_local[:args.fit_per_head])
        eval_ids = start + np.sort(ids_local[args.fit_per_head:])
        fit_rows = load_gguf_rows(reader, fit_ids)
        eval_rows = load_gguf_rows(reader, eval_ids)
        ps = proj[:, head*ROW_WIDTH:(head+1)*ROW_WIDTH]
        hfull = (ps.T @ ps).astype(np.float32)
        hdiag = np.maximum(np.diag(hfull).astype(np.float32), 1e-12)
        # normalize H scale; relative comparisons are scale-invariant and this improves conditioning
        scale_h = float(np.mean(hdiag))
        hfull = (hfull / scale_h).astype(np.float32)
        hdiag = (hdiag / scale_h).astype(np.float32)

        for bits in [1, 2]:
            cb = centers[bits]
            methods = {}
            _, sc_rms, rec = quantize_scalar(eval_rows, cb, "rms")
            methods["rms_fixed_scale"] = (None, sc_rms, rec)
            # identity iterative LS scaling, same byte layout
            one = np.ones(ROW_WIDTH, dtype=np.float32)
            idx, sc, rec = quantize_weighted(eval_rows, cb, one, None)
            methods["identity_opt_scale"] = (idx, sc, rec)
            idx, sc, rec = quantize_weighted(eval_rows, cb, hdiag, None)
            methods["diagonal_sensitivity_scale"] = (idx, sc, rec)
            idx, sc, rec = quantize_weighted(eval_rows, cb, hdiag, hfull)
            methods["blockdiag_sensitivity_scale"] = (idx, sc, rec)
            base = None
            for name, (idx, sc, rec) in methods.items():
                m = metrics(eval_rows, rec, hdiag, hfull)
                m.update(projection_error(eval_rows, rec, ps))
                row_bytes = ROW_WIDTH*bits/8 + 2
                item = {
                    "head": head, "bits": bits, "method": name, "bytes_per_row_logical": row_bytes,
                    "fit_rows": int(len(fit_rows)), "eval_rows": int(len(eval_rows)), **m,
                }
                if name == "rms_fixed_scale":
                    base = m["weighted_relative_error_mean"]
                item["weighted_error_ratio_vs_rms"] = m["weighted_relative_error_mean"]/base if base else 1.0
                if idx is not None:
                    blob = serialize_rows(idx, sc, bits)
                    idx2, sc2 = deserialize_rows(blob, len(idx), bits, cb)
                    item["serialization_roundtrip_exact"] = bool(np.array_equal(idx, idx2) and np.array_equal(sc.astype(np.float32), sc2.astype(np.float32)))
                    item["serialized_payload_bytes"] = len(blob)
                all_results.append(item)
        print("done head", head, flush=True)

    out = {
        "seed": SEED,
        "scope": "tensor-level surrogate screen; H is projection energy of PLE key/value projections, not full downstream Jacobian",
        "fit_per_head": args.fit_per_head,
        "eval_per_head": args.eval_per_head,
        "wall_time_s": time.time()-t0,
        "results": all_results,
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2)+"\n")
    print(json.dumps({"out": str(path), "wall_time_s": out["wall_time_s"]}, indent=2))


if __name__ == "__main__":
    main()
