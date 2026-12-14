#!/usr/bin/env python3
"""Stream the Qwen4 GGUF PLE tensor into PLENC1 PVQ-encoded row records.

This is a diagnostic converter. Its input is the already quantized GGUF tensor, not
the original BF16 training checkpoint. Full output requires a complete pass over
160,003,086 rows; --max-rows is for bounded integration tests only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

try:
    from .ple_constants import TOTAL_ROWS, VALID_ROW_END, bf16_bits, bf16_from_bits
    from .ple_rc1_format import CONFIGS, head_for_row, pack_row_payload
    from .ple_direct_builder import INPUT_HEADER, INPUT_MAGIC, INPUT_RECORD_FIXED, INPUT_VERSION
    from .pvq_exact import exact_block_cd, exact_scale_index, initial_assign, rms_scale
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from ple_constants import TOTAL_ROWS, VALID_ROW_END, bf16_bits, bf16_from_bits
    from ple_rc1_format import CONFIGS, head_for_row, pack_row_payload
    from ple_direct_builder import INPUT_HEADER, INPUT_MAGIC, INPUT_RECORD_FIXED, INPUT_VERSION
    from pvq_exact import exact_block_cd, exact_scale_index, initial_assign, rms_scale


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_codebooks(codebooks_path: Path, grams_path: Path):
    cb = np.load(codebooks_path)
    grams = np.load(grams_path)
    shape_bits = [cb[f"head{h}_shape_bf16_bits"] for h in range(16)]
    scale_bits = [cb[f"head{h}_scale_bf16_bits"] for h in range(16)]
    gram_list = [grams[f"head{h}_value_gram_f64"] for h in range(16)]
    return shape_bits, scale_bits, gram_list


def encode_rows_exact(x_bits: np.ndarray, config_id: int, shape_bits: np.ndarray, scale_bits: np.ndarray, gram: np.ndarray) -> list[bytes]:
    cfg = CONFIGS[int(config_id)]
    x = bf16_from_bits(x_bits).astype(np.float64)
    cb = bf16_from_bits(shape_bits).astype(np.float32)
    sc_cb = bf16_from_bits(scale_bits).astype(np.float32)
    g = gram.astype(np.float64)
    sc0 = rms_scale(x)
    y = x / sc0[:, None]
    shape, assignment = initial_assign(y, cb.astype(np.float64), g, int(cfg["block"]))
    shape, assignment, _ = exact_block_cd(y, cb.astype(np.float64), assignment, g, int(cfg["block"]), sweeps=2)
    scale_idx, _scale = exact_scale_index(x, shape, g, sc_cb)
    return [pack_row_payload(assignment[i], int(scale_idx[i]), int(config_id)) for i in range(len(x))]


def gguf_ple_tensor(path: Path):
    from gguf import GGUFReader
    reader = GGUFReader(str(path))
    matches = [t for t in reader.tensors if t.name == "per_layer_token_embd.weight"]
    if len(matches) != 1:
        raise ValueError(f"expected exactly one per_layer_token_embd.weight tensor, got {len(matches)}")
    t = matches[0]
    shape = tuple(int(x) for x in t.shape)
    if len(shape) != 2 or shape[0] != 128 or shape[1] != TOTAL_ROWS:
        raise ValueError(f"unexpected PLE tensor shape {shape}; expected (128,{TOTAL_ROWS})")
    return t


def convert(args) -> dict:
    t = gguf_ple_tensor(args.gguf_shard)
    shape_bits, scale_bits, grams = load_codebooks(args.codebooks, args.grams)
    if len(args.head_config_ids) != 16:
        raise ValueError("exactly 16 head config ids required")
    for x in args.head_config_ids:
        if int(x) not in CONFIGS:
            raise ValueError(f"unknown config id {x}")
    start = int(args.start_row)
    if start < 0 or start >= VALID_ROW_END:
        raise ValueError("start-row outside valid PLE rows")
    count = VALID_ROW_END - start if args.max_rows is None else min(int(args.max_rows), VALID_ROW_END - start)
    if count <= 0:
        raise ValueError("no rows selected")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    source_sha = "SKIPPED_BY_USER" if args.skip_source_hash else sha256_file(args.gguf_shard)
    t0 = time.time()
    written = 0
    with args.output.open("wb") as out:
        out.write(INPUT_HEADER.pack(INPUT_MAGIC, INPUT_VERSION, 0, count, 0))
        for chunk_start in range(start, start + count, int(args.chunk_rows)):
            chunk_end = min(start + count, chunk_start + int(args.chunk_rows))
            raw = t.data[chunk_start:chunk_end]
            vals = __import__("gguf").quants.dequantize(raw, t.tensor_type)
            if vals.shape != (chunk_end - chunk_start, 128):
                raise ValueError(f"dequantized shape {vals.shape}, expected {(chunk_end-chunk_start,128)}")
            bits = bf16_bits(vals)
            pos = 0
            while pos < len(bits):
                rid = chunk_start + pos
                h, _local = head_for_row(rid)
                run = 1
                while pos + run < len(bits):
                    hh, _ = head_for_row(chunk_start + pos + run)
                    if hh != h:
                        break
                    run += 1
                payloads = encode_rows_exact(
                    bits[pos:pos + run], int(args.head_config_ids[h]), shape_bits[h], scale_bits[h], grams[h]
                )
                for j, payload in enumerate(payloads):
                    out.write(INPUT_RECORD_FIXED.pack(chunk_start + pos + j))
                    out.write(payload)
                pos += run
            written = chunk_end - start
            if args.progress_rows and written % args.progress_rows < args.chunk_rows:
                print(json.dumps({"event": "progress", "rows_written": written}), flush=True)
    elapsed = time.time() - t0
    result = {
        "schema": "qwen4boom.phase13.plenc1_conversion.v1",
        "status": "DIAGNOSTIC_PARTIAL" if count != VALID_ROW_END or start != 0 else "COMPLETE_RECORD_STREAM_QUALITY_NO_GO",
        "input": {
            "gguf_shard": str(args.gguf_shard),
            "tensor": "per_layer_token_embd.weight",
            "tensor_type": str(t.tensor_type),
            "sha256": source_sha,
            "source_semantics": "already-quantized GGUF tensor; not original BF16 checkpoint",
        },
        "output": {
            "path": str(args.output),
            "format": "PLENC1 record stream",
            "bytes": args.output.stat().st_size,
            "sha256": sha256_file(args.output),
        },
        "rows": {"start": start, "written": written, "valid_row_end": VALID_ROW_END},
        "head_config_ids": [int(x) for x in args.head_config_ids],
        "quality_status": "QUALITY_NO_GO_FROM_PR42; diagnostic format conversion only",
        "wall_time_s": elapsed,
        "rows_per_second": written / max(elapsed, 1e-12),
    }
    manifest_path = args.output.with_suffix(args.output.suffix + ".manifest.json")
    manifest_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    result["manifest_path"] = str(manifest_path)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf-shard", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--codebooks", type=Path, default=Path(__file__).parent / "assets" / "PLE_RC1_CODEBOOKS_BF16.npz")
    ap.add_argument("--grams", type=Path, default=Path(__file__).parent / "assets" / "PVQ_ENCODING_GRAM_BLOCKS.npz")
    ap.add_argument("--head-config-ids", type=int, nargs=16, default=[1] * 16)
    ap.add_argument("--start-row", type=int, default=0)
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--chunk-rows", type=int, default=256)
    ap.add_argument("--progress-rows", type=int, default=0)
    ap.add_argument("--skip-source-hash", action="store_true")
    args = ap.parse_args(argv)
    print(json.dumps(convert(args), indent=2))


if __name__ == "__main__":
    main()
