#!/usr/bin/env python3
"""Streaming CP encoder for canonical raw BF16 PLE rows.

This is an offline one-time builder tool. It streams bounded chunks, invokes the
optimized native two-pass Viterbi encoder independently per row, and writes a
compact row_id+payload stream for cp_format.build_direct_container. Inference never
uses the original table, teacher activations, or this encoder.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from phase13_common import ROOT, VALID_ROW_END, WIDTH, bf16_from_bits
from cp_format import CPS3_STREAM_MAGIC, ENCODED_STREAM_MAGIC, write_encoded_stream
from cp_trellis import convert_bf16_cp_payload_to_log8, encode_cp_rows_native, load_hyb_lut

ROW_BYTES = WIDTH * 2


def encode_stream(raw_path: Path, output_path: Path, bits_per_value: float, scale_format: str, chunk_rows: int = 1024, max_rows: int | None = None, allow_partial_raw: bool = False, threads: int = 8, scale3_table: np.ndarray | None = None, input_offset: int = 0) -> dict:
    size = raw_path.stat().st_size - input_offset
    if input_offset < 0 or size <= 0:
        raise ValueError("invalid input offset")
    if size % ROW_BYTES or size == 0 or (not allow_partial_raw and size < VALID_ROW_END * ROW_BYTES):
        raise ValueError(f"raw BF16 row table size must be a nonzero multiple of {ROW_BYTES}; full table expected unless --allow-partial-raw")
    available = size // ROW_BYTES
    count = min(VALID_ROW_END, available, available if max_rows is None else max_rows)
    mm = np.memmap(raw_path, dtype="<u2", mode="r", offset=input_offset, shape=(available, WIDTH))
    _centers, lut = load_hyb_lut()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = output_path.parent
    t0 = time.perf_counter()
    total_payload_bytes = 0
    # Stream chunk-at-a-time through temporary chunk payloads, then concatenate to
    # avoid holding the full encoded output in RAM. Payloads are small but the full
    # table is multi-GB, so disk streaming is intentional.
    chunk_files = []
    try:
        for start in range(0, count, chunk_rows):
            end = min(count, start + chunk_rows)
            rows = bf16_from_bits(np.asarray(mm[start:end])).astype(np.float32)
            # The canonical log8 payloads are produced by BF16-scale encoding followed
            # by deterministic conversion. Quantizing the unrounded float32 alpha
            # directly can cross an integer log8 boundary and does not match the
            # reference vectors/artifacts.
            encode_scale_format = "bf16" if scale_format == "log8" else scale_format
            payload, _elapsed = encode_cp_rows_native(rows, lut, bits_per_value, encode_scale_format, ROOT, threads=threads)
            if scale_format == "log8":
                payload = convert_bf16_cp_payload_to_log8(payload, bits_per_value)
            if scale3_table is not None:
                if bits_per_value != 1.0 or scale_format != "log8":
                    raise ValueError("scale3 transport requires CP1 log8 base encoding")
                table = np.asarray(scale3_table, dtype=np.int64)
                q = payload[:, -1].astype(np.int64)
                payload[:, -1] = np.argmin(np.abs(q[:, None] - table[None, :]), axis=1).astype(np.uint8)
            ids = np.arange(start, end, dtype=np.uint32)
            cp = tmp_dir / f".{output_path.name}.chunk{start}.bin"
            write_encoded_stream(cp, ids, payload, CPS3_STREAM_MAGIC if scale3_table is not None else ENCODED_STREAM_MAGIC)
            chunk_files.append(cp)
            total_payload_bytes += payload.nbytes
        # Concatenate chunk streams while replacing headers with one top-level stream.
        # The chunk writer uses a fixed record size, so this is simple bounded I/O.
        from cp_format import ENCODED_STREAM_HEADER, VERSION
        row_bytes = total_payload_bytes // count
        stream_magic = CPS3_STREAM_MAGIC if scale3_table is not None else ENCODED_STREAM_MAGIC
        with output_path.open("wb") as out:
            out.write(ENCODED_STREAM_HEADER.pack(stream_magic, VERSION, row_bytes, count, 0))
            for cp in chunk_files:
                with cp.open("rb") as inp:
                    inp.seek(ENCODED_STREAM_HEADER.size)
                    while True:
                        rec = inp.read(4 + row_bytes)
                        if not rec:
                            break
                        out.write(rec)
    finally:
        for cp in chunk_files:
            cp.unlink(missing_ok=True)
    elapsed = time.perf_counter() - t0
    return {"rows_written": count, "wall_time_s": elapsed, "rows_per_second": count / max(elapsed, 1e-12), "output_bytes": output_path.stat().st_size, "payload_bytes": total_payload_bytes, "input_offset": input_offset}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_bf16", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--bits-per-value", type=float, required=True, choices=[1.0, 1.5, 2.0])
    ap.add_argument("--scale-format", choices=["log8", "bf16"], required=True)
    ap.add_argument("--chunk-rows", type=int, default=1024)
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--allow-partial-raw", action="store_true")
    ap.add_argument("--scale3-table", type=str, default=None, help="comma-separated eight integer log8-q centers; writes CPS3E13 scale-index transport")
    ap.add_argument("--input-offset", type=int, default=0, help="byte offset of the first BF16 row; use 192 for the canonical ngram GGUF")
    args = ap.parse_args()
    table = np.array([int(x) for x in args.scale3_table.split(",")], dtype=np.uint8) if args.scale3_table else None
    if table is not None and len(table) != 8:
        raise ValueError("--scale3-table must contain exactly8 comma-separated integers")
    result = encode_stream(args.raw_bf16, args.output, args.bits_per_value, args.scale_format, args.chunk_rows, args.max_rows, args.allow_partial_raw, args.threads, table, args.input_offset)
    print(json.dumps({"event": "phase13_cp_streaming_encoder", **result}, sort_keys=True))


if __name__ == "__main__":
    main()
