#!/usr/bin/env python3
"""Streaming CP encoder for canonical raw BF16 PLE rows.

This is an offline one-time builder tool. It streams bounded chunks, invokes the
optimized native two-pass Viterbi encoder independently per row, and writes a
compact row_id+payload stream for cp_format.build_direct_container. Inference never
uses the original table, teacher activations, or this encoder.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import tempfile
import time
from pathlib import Path

import numpy as np

from phase13_common import ROOT, VALID_ROW_END, WIDTH, bf16_from_bits, cp_code_bytes
from cp_format import CPS3_STREAM_MAGIC, ENCODED_STREAM_MAGIC, write_encoded_stream
from cp_trellis import convert_bf16_cp_payload_to_log8, encode_cp_rows_native, load_hyb_lut

ROW_BYTES = WIDTH * 2


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_text_atomic(path: Path, text: str) -> None:
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        Path(tmp_name).unlink(missing_ok=True)
        raise


def _stream_row_bytes(bits_per_value: float, scale_format: str) -> int:
    return cp_code_bytes(bits_per_value) + (1 if scale_format == "log8" else 2)


def _valid_checkpoint_chunk(path: Path, magic: bytes, row_bytes: int, count: int) -> bool:
    from cp_format import ENCODED_STREAM_HEADER, VERSION
    if not path.exists() or path.stat().st_size != ENCODED_STREAM_HEADER.size + count * (4 + row_bytes):
        return False
    hdr = path.read_bytes()[:ENCODED_STREAM_HEADER.size]
    try:
        got_magic, version, got_row_bytes, got_count, _reserved = ENCODED_STREAM_HEADER.unpack(hdr)
    except struct.error:
        return False
    return got_magic == magic and version == VERSION and got_row_bytes == row_bytes and got_count == count


def encode_stream(raw_path: Path, output_path: Path, bits_per_value: float, scale_format: str, chunk_rows: int = 1024, max_rows: int | None = None, allow_partial_raw: bool = False, threads: int = 8, scale3_table: np.ndarray | None = None, input_offset: int = 0, checkpoint_dir: Path | None = None, backend: str = "native", device: str = "cuda", torch_batch_rows: int = 64) -> dict:
    """Encode a stream while preventing overlapping writers for the same output.

    The lock is an open-file-description lock, so it is released automatically if
    a preparation job is killed; the small lock file itself may remain harmlessly.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "posix":
        import fcntl
        lock_path = output_path.parent / f".{output_path.name}.lock"
        with os.fdopen(os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o666), "w") as lockf:
            try:
                fcntl.flock(lockf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"another encoder is already writing {output_path}") from exc
            try:
                return _encode_stream_unlocked(raw_path, output_path, bits_per_value, scale_format, chunk_rows, max_rows, allow_partial_raw, threads, scale3_table, input_offset, checkpoint_dir, backend, device, torch_batch_rows)
            finally:
                fcntl.flock(lockf.fileno(), fcntl.LOCK_UN)
    return _encode_stream_unlocked(raw_path, output_path, bits_per_value, scale_format, chunk_rows, max_rows, allow_partial_raw, threads, scale3_table, input_offset, checkpoint_dir, backend, device, torch_batch_rows)


def _encode_stream_unlocked(raw_path: Path, output_path: Path, bits_per_value: float, scale_format: str, chunk_rows: int = 1024, max_rows: int | None = None, allow_partial_raw: bool = False, threads: int = 8, scale3_table: np.ndarray | None = None, input_offset: int = 0, checkpoint_dir: Path | None = None, backend: str = "native", device: str = "cuda", torch_batch_rows: int = 64) -> dict:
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
    tmp_dir = output_path.parent if checkpoint_dir is None else checkpoint_dir
    tmp_dir.mkdir(parents=True, exist_ok=True)
    row_bytes = _stream_row_bytes(bits_per_value, scale_format)
    stream_magic = CPS3_STREAM_MAGIC if scale3_table is not None else ENCODED_STREAM_MAGIC
    if scale3_table is not None and row_bytes != 17:
        raise ValueError("internal CPS3 transport row size mismatch")
    if checkpoint_dir is not None:
        params = {
            "bits_per_value": bits_per_value,
            "scale_format": scale_format,
            "scale3_table": [int(x) for x in scale3_table] if scale3_table is not None else None,
            "chunk_rows": chunk_rows,
            "row_bytes": row_bytes,
            "input_offset": input_offset,
            "input_path": str(raw_path.resolve()),
            "input_size_bytes": raw_path.stat().st_size,
            "input_sha256": _sha256_file(raw_path),
            "hyb_lut_sha256": hashlib.sha256(np.ascontiguousarray(lut).tobytes()).hexdigest(),
            "backend": backend,
            "device": device if backend == "torch" else "native",
            "torch_batch_rows": torch_batch_rows if backend == "torch" else 0,
        }
        mp = checkpoint_dir / "checkpoint_params.json"
        if mp.exists():
            try:
                existing_params = json.loads(mp.read_text())
            except json.JSONDecodeError as exc:
                raise ValueError("checkpoint manifest is unreadable; refusing to trust checkpoint chunks") from exc
            if existing_params != params:
                raise ValueError("checkpoint parameters do not match existing checkpoint directory")
        else:
            _write_text_atomic(mp, json.dumps(params, indent=2, sort_keys=True) + "\n")
    t0 = time.perf_counter()
    total_payload_bytes = 0
    reused_chunks = 0
    encoded_chunks = 0
    chunk_files = []
    completed = False
    try:
        for start in range(0, count, chunk_rows):
            end = min(count, start + chunk_rows)
            chunk_count = end - start
            cp = tmp_dir / f".{output_path.name}.chunk{start}.bin"
            if checkpoint_dir is not None and _valid_checkpoint_chunk(cp, stream_magic, row_bytes, chunk_count):
                reused_chunks += 1
            else:
                rows = bf16_from_bits(np.asarray(mm[start:end])).astype(np.float32)
                # The canonical log8 payloads are produced by BF16-scale encoding followed
                # by deterministic conversion. Quantizing the unrounded float32 alpha
                # directly can cross an integer log8 boundary and does not match the
                # reference vectors/artifacts.
                encode_scale_format = "bf16" if scale_format == "log8" else scale_format
                if backend == "torch":
                    from torch_cp_encoder import encode_cp_rows_torch
                    payload, _elapsed = encode_cp_rows_torch(rows, lut, bits_per_value, encode_scale_format, device=device, batch_rows=torch_batch_rows)
                elif backend == "native":
                    payload, _elapsed = encode_cp_rows_native(rows, lut, bits_per_value, encode_scale_format, ROOT, threads=threads)
                else:
                    raise ValueError(f"unknown encoder backend: {backend}")
                if scale_format == "log8":
                    payload = convert_bf16_cp_payload_to_log8(payload, bits_per_value)
                if scale3_table is not None:
                    if bits_per_value != 1.0 or scale_format != "log8":
                        raise ValueError("scale3 transport requires CP1 log8 base encoding")
                    table = np.asarray(scale3_table, dtype=np.int64)
                    q = payload[:, -1].astype(np.int64)
                    payload[:, -1] = np.argmin(np.abs(q[:, None] - table[None, :]), axis=1).astype(np.uint8)
                ids = np.arange(start, end, dtype=np.uint32)
                if checkpoint_dir is not None:
                    # Deterministic temporary names are overwritten on restart; a hard
                    # stop cannot accumulate one orphan per retry.
                    tmp_cp = cp.with_name(cp.name + ".tmp")
                    try:
                        write_encoded_stream(tmp_cp, ids, payload, stream_magic)
                        os.replace(tmp_cp, cp)
                    except BaseException:
                        tmp_cp.unlink(missing_ok=True)
                        raise
                else:
                    write_encoded_stream(cp, ids, payload, stream_magic)
                encoded_chunks += 1
            chunk_files.append(cp)
            total_payload_bytes += row_bytes * chunk_count
        # Concatenate chunk streams while replacing headers with one top-level stream.
        # The final output is replaced atomically only after successful concatenation.
        from cp_format import ENCODED_STREAM_HEADER, VERSION
        tmp_out = output_path.parent / f".{output_path.name}.assemble.tmp"
        try:
            with tmp_out.open("wb") as out:
                out.write(ENCODED_STREAM_HEADER.pack(stream_magic, VERSION, row_bytes, count, 0))
                for cp in chunk_files:
                    with cp.open("rb") as inp:
                        inp.seek(ENCODED_STREAM_HEADER.size)
                        shutil.copyfileobj(inp, out, 1024 * 1024)
            os.replace(tmp_out, output_path)
        except BaseException:
            tmp_out.unlink(missing_ok=True)
            raise
        completed = True
    finally:
        # Checkpoint chunks are intentionally retained after interruption so a retry
        # can skip already encoded rows. Once the final stream is complete they are
        # redundant and removed. Non-checkpoint temporary chunks are always removed.
        if checkpoint_dir is None or completed:
            for cp in chunk_files:
                cp.unlink(missing_ok=True)
    elapsed = time.perf_counter() - t0
    return {"rows_written": count, "wall_time_s": elapsed, "rows_per_second": count / max(elapsed, 1e-12), "output_bytes": output_path.stat().st_size, "payload_bytes": total_payload_bytes, "input_offset": input_offset, "checkpoint_chunks_reused": reused_chunks, "checkpoint_chunks_encoded": encoded_chunks}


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
    ap.add_argument("--checkpoint-dir", type=Path, default=None, help="retain atomic per-chunk checkpoints for resume after interruption")
    ap.add_argument("--backend", choices=["native", "torch"], default="native", help="native CPU or batched PyTorch exact Viterbi backend")
    ap.add_argument("--device", default="cuda", help="PyTorch device for --backend torch")
    ap.add_argument("--torch-batch-rows", type=int, default=64, help="rows per PyTorch Viterbi batch")
    args = ap.parse_args()
    table = np.array([int(x) for x in args.scale3_table.split(",")], dtype=np.uint8) if args.scale3_table else None
    if table is not None and len(table) != 8:
        raise ValueError("--scale3-table must contain exactly8 comma-separated integers")
    result = encode_stream(args.raw_bf16, args.output, args.bits_per_value, args.scale_format, args.chunk_rows, args.max_rows, args.allow_partial_raw, args.threads, table, args.input_offset, args.checkpoint_dir, args.backend, args.device, args.torch_batch_rows)
    print(json.dumps({"event": "phase13_cp_streaming_encoder", **result}, sort_keys=True))


if __name__ == "__main__":
    main()
