#!/usr/bin/env python3
"""End-to-end surrogate evaluation of custom n-gram row quantization.

Rows used by a bounded evaluation text are temporarily replaced in the BF16 GGUF
by their compressed-then-reconstructed values.  The original row bytes are backed
up and restored in the same process.  This isolates numerical quality: it does
not measure compressed storage or decode speed.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import ctypes

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, "/home/ubuntu/repos/llama.cpp/gguf-py")

from gguf import GGUFReader  # noqa: E402
from gguf.constants import GGMLQuantizationType  # noqa: E402
from gguf.quants import dequantize  # noqa: E402
from ngram_trace_analysis import ple_rows_for_tokens  # noqa: E402
from ngram_quantization_screen import quantize_scalar  # noqa: E402

ROW_BYTES = 256


def bf16_bytes_from_float32(x: np.ndarray) -> np.ndarray:
    u32 = x.astype(np.float32).view(np.uint32)
    return ((u32 + 0x8000) >> 16).astype(np.uint16)


def float32_from_bf16_uint16(x: np.ndarray) -> np.ndarray:
    return (x.astype(np.uint32) << 16).view(np.float32)


def write_rows(path: Path, data_offset: int, row_ids: np.ndarray, rows_u16: np.ndarray) -> None:
    fd = os.open(path, os.O_WRONLY)
    try:
        for i, row in enumerate(row_ids):
            os.pwrite(fd, rows_u16[i].tobytes(), data_offset + int(row) * ROW_BYTES)
        os.fsync(fd)
    finally:
        os.close(fd)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default="/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf")
    ap.add_argument("--core", default="/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
    ap.add_argument("--text", default=str(ROOT / "data" / "phase2" / "validation_2048.txt"))
    ap.add_argument("--tokenizer", default="/home/ubuntu/data/qwen_tokenizer/tokenizer-compat/tokenizer.json")
    ap.add_argument("--screen", default=str(ROOT / "results" / "phase2" / "ngram_quantization_screen.json"))
    ap.add_argument("--method", default="scalar_lloyd_2bit_rms")
    ap.add_argument("--chunks", type=int, default=4)
    ap.add_argument("--backup", default="/home/ubuntu/models/qwen4-ista/ngram_row_backup_validation.npz")
    ap.add_argument("--out", default=str(ROOT / "results" / "phase2" / "ngram_surrogate_validation.json"))
    ap.add_argument("--no-run", action="store_true")
    args = ap.parse_args()

    gguf_methods = {
        "gguf_q2_0": (42, GGMLQuantizationType.Q2_0, 36),
        "gguf_q1_0": (41, GGMLQuantizationType.Q1_0, 18),
    }
    is_gguf_method = args.method in gguf_methods
    centers = None
    scale_mode = None
    if not is_gguf_method:
        screen = json.loads(Path(args.screen).read_text())
        item = next(x for x in screen["results"] if x["method"] == args.method)
        scale_mode = args.method.rsplit("_", 1)[1]
        centers = np.array(item["codebook"], dtype=np.float32)

    tokenizer = Tokenizer.from_file(args.tokenizer)
    text_path = Path(args.text).resolve()
    text = text_path.read_text(encoding="utf-8")
    tokens = tokenizer.encode(text, add_special_tokens=False).ids
    token_rows, _ = ple_rows_for_tokens(tokens)
    row_ids = np.array(sorted(set(int(x) for x in token_rows.reshape(-1))), dtype=np.int64)

    gguf = Path(args.gguf)
    reader = GGUFReader(str(gguf))
    tensor = reader.tensors[0]
    data_offset = int(tensor.data_offset)
    raw = tensor.data[row_ids].copy()
    backup = Path(args.backup)
    backup.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(backup, row_ids=row_ids, raw=raw, data_offset=np.array([data_offset], dtype=np.int64))

    rows = float32_from_bf16_uint16(raw.view(np.uint16).reshape(len(row_ids), 128)).copy()
    if is_gguf_method:
        type_id, gguf_type, row_bytes = gguf_methods[args.method]
        lib = ctypes.CDLL("/home/ubuntu/repos/llama.cpp/build-cuda/bin/libggml-base.so.1")
        lib.ggml_quantize_init.argtypes = [ctypes.c_int]
        lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
        lib.ggml_quantize_chunk.restype = ctypes.c_size_t
        lib.ggml_quantize_init(type_id)
        src = np.ascontiguousarray(rows, dtype=np.float32)
        packed = np.zeros((len(rows), row_bytes), dtype=np.uint8)
        written = lib.ggml_quantize_chunk(type_id, src.ctypes.data, packed.ctypes.data, 0, len(rows), 128, None)
        if written != packed.size:
            raise RuntimeError(f"ggml quantization wrote {written}, expected {packed.size}")
        recon = dequantize(packed, gguf_type).reshape(rows.shape).astype(np.float32)
    else:
        _, _, recon = quantize_scalar(rows, centers, scale_mode)
    recon_u16 = bf16_bytes_from_float32(recon)
    baseline_weight_mse = float(np.mean((recon - rows) ** 2))

    result: dict[str, object] = {
        "method": args.method,
        "text": str(text_path),
        "tokens": len(tokens),
        "unique_rows_replaced": int(len(row_ids)),
        "backup": str(backup),
        "weight_mse_replaced_rows": baseline_weight_mse,
        "warning": "surrogate BF16 replacement measures numerical quality only, not compressed size/speed",
    }

    patched = False
    try:
        write_rows(gguf, data_offset, row_ids, recon_u16)
        patched = True
        if not args.no_run:
            cmd = [
                "/home/ubuntu/repos/llama.cpp/build-cuda/bin/llama-perplexity",
                "-m", args.core,
                "--ple", str(gguf),
                "-ngl", "99", "-cmoe", "-c", "512", "-t", "4", "-tb", "4",
                "--seed", "20261207", "-f", str(text_path), "--chunks", str(args.chunks),
            ]
            t0 = time.perf_counter()
            proc = subprocess.run(cmd, cwd="/home/ubuntu/repos/llama.cpp", text=True, capture_output=True, timeout=600)
            result["returncode"] = proc.returncode
            result["wall_time_s"] = time.perf_counter() - t0
            result["log_tail"] = "\n".join((proc.stdout + proc.stderr).splitlines()[-30:])
            for line in (proc.stdout + proc.stderr).splitlines():
                if "Final estimate: PPL =" in line:
                    result["ppl_line"] = line.strip()
    finally:
        if patched:
            # Restore exact original bytes even when the evaluation fails.
            write_rows(gguf, data_offset, row_ids, raw.view(np.uint16).reshape(len(row_ids), 128))
            result["restored_exact_original_rows"] = True

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: result.get(k) for k in ["method", "unique_rows_replaced", "ppl_line", "returncode", "restored_exact_original_rows"]}, indent=2))


if __name__ == "__main__":
    main()
