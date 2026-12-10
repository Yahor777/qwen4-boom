#!/usr/bin/env python3
"""Streaming exact PVQ encoder for canonical raw BF16 PLE rows.

This encoder is an offline one-time packing tool.  It streams the original row-major PLE table in
bounded chunks and emits PLENC1 records for streaming_builder.py.  After the direct container is
built, inference does not use the original PLE, teacher activations, or this encoder.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "experiments" / "phase10" / "value_metric_ple"))
from explore_metric_vector_codebooks import continuous_scale_for_shape, exact_block_cd, exact_scale_index, initial_assign, rms_scale  # noqa: E402
from ple_rc1_format import CONFIGS, bf16_from_bits, head_for_row, pack_row_payload  # noqa: E402
from streaming_builder import INPUT_HEADER, INPUT_MAGIC, INPUT_RECORD_FIXED, INPUT_VERSION  # noqa: E402

VALID_ROW_END = 160_003_086
TOTAL_ROWS = 160_003_584
ROW_BYTES = 256


def encode_rows_exact(
    x_bits: np.ndarray,
    head: int,
    config_id: int,
    shape_bits: np.ndarray,
    scale_bits: np.ndarray,
    gram: np.ndarray,
) -> list[bytes]:
    """Encode a batch of rows with the same head/config using the exact Phase10 objective."""
    cfg = CONFIGS[int(config_id)]
    x = bf16_from_bits(x_bits).astype(np.float64)
    cb = bf16_from_bits(shape_bits).astype(np.float32)
    sc_cb = bf16_from_bits(scale_bits).astype(np.float32)
    g = gram.astype(np.float64)
    sc0 = rms_scale(x)
    y = x / sc0[:, None]
    shape, assignment = initial_assign(y, cb.astype(np.float64), g, int(cfg["block"]))
    shape, assignment, _cd = exact_block_cd(y, cb.astype(np.float64), assignment, g, int(cfg["block"]), sweeps=2)
    scale_idx, _scale = exact_scale_index(x, shape, g, sc_cb)
    return [pack_row_payload(assignment[i], int(scale_idx[i]), int(config_id)) for i in range(len(x))]


def load_encoding_inputs(config_path: Path, gram_path: Path) -> tuple[list[int], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    cfg = json.loads(config_path.read_text())
    cb = np.load(ROOT / cfg["codebook_artifact"])
    grams = np.load(ROOT / cfg.get("encoding_gram_artifact", "research/phase11/working_model_rc1/PVQ_ENCODING_GRAM_BLOCKS.npz"))
    head_config_ids = [int(x) for x in cfg["head_config_ids"]]
    shape = [bf16_from_bits(cb[f"head{h}_shape_bf16_bits"]) for h in range(16)]
    scale = [bf16_from_bits(cb[f"head{h}_scale_bf16_bits"]) for h in range(16)]
    # Keep BF16-bit codebooks for exact decode-compatible multiplication and float32 grams as stored float64.
    shape_bits = [cb[f"head{h}_shape_bf16_bits"] for h in range(16)]
    scale_bits = [cb[f"head{h}_scale_bf16_bits"] for h in range(16)]
    gram_list = [grams[f"head{h}_value_gram_f64"] for h in range(16)]
    return head_config_ids, shape_bits, scale_bits, gram_list


def encode_stream(
    raw_path: Path,
    output_path: Path,
    head_config_ids: list[int],
    shape_bits: list[np.ndarray],
    scale_bits: list[np.ndarray],
    grams: list[np.ndarray],
    chunk_rows: int = 1024,
    max_rows: int | None = None,
    allow_partial_raw: bool = False,
) -> dict:
    if raw_path.resolve() == output_path.resolve():
        raise ValueError("input and output paths must differ")
    size = raw_path.stat().st_size
    full_size_ok = size in (VALID_ROW_END * ROW_BYTES, TOTAL_ROWS * ROW_BYTES)
    if not full_size_ok and (not allow_partial_raw or size % ROW_BYTES != 0 or size == 0):
        raise ValueError(f"raw BF16 PLE size must be {VALID_ROW_END * ROW_BYTES} or {TOTAL_ROWS * ROW_BYTES}, got {size}")
    available = size // ROW_BYTES
    count = min(VALID_ROW_END, available, available if max_rows is None else max_rows)
    if count <= 0:
        raise ValueError("no rows selected")
    mm = np.memmap(raw_path, dtype="<u2", mode="r", shape=(available, 128))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    written = 0
    with output_path.open("wb") as out:
        out.write(INPUT_HEADER.pack(INPUT_MAGIC, INPUT_VERSION, 0, count, 0))
        for start in range(0, count, chunk_rows):
            end = min(count, start + chunk_rows)
            bits = np.asarray(mm[start:end])
            # Rows are canonical contiguous global row ids.  Group by head inside the chunk.
            pos = 0
            while pos < end - start:
                rid = start + pos
                h, _local = head_for_row(rid)
                run = 1
                while pos + run < end - start:
                    hh, _ = head_for_row(start + pos + run)
                    if hh != h:
                        break
                    run += 1
                xb = bits[pos:pos + run]
                payloads = encode_rows_exact(xb, h, head_config_ids[h], shape_bits[h], scale_bits[h], grams[h])
                for j, payload in enumerate(payloads):
                    out.write(INPUT_RECORD_FIXED.pack(start + pos + j))
                    out.write(payload)
                pos += run
            written = end
    return {"rows_written": written, "wall_time_s": time.time() - t0, "rows_per_second": written / max(time.time() - t0, 1e-12), "output_bytes": output_path.stat().st_size}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_bf16", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--chunk-rows", type=int, default=1024)
    ap.add_argument("--max-rows", type=int, default=None, help="diagnostic partial encode only")
    args = ap.parse_args()
    head_config_ids, shape_bits, scale_bits, grams = load_encoding_inputs(args.config, Path("unused"))
    result = encode_stream(args.raw_bf16, args.output, head_config_ids, shape_bits, scale_bits, grams, args.chunk_rows, args.max_rows)
    print(json.dumps({"event": "phase11_streaming_encoder", **result}, sort_keys=True))


if __name__ == "__main__":
    main()
