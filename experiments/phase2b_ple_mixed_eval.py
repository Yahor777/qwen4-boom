#!/usr/bin/env python3
"""End-to-end surrogate evaluation for mixed-bit PLE rows.

The BF16 table is temporarily patched with compressed-then-reconstructed rows and
restored exactly in the same process.  Selection/fitting must use calibration or
validation inputs only; this script itself never learns from heldout text.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, "/home/ubuntu/repos/llama.cpp/gguf-py")

from gguf import GGUFReader  # noqa: E402
from ngram_trace_analysis import ple_rows_for_tokens, PLE_HEAD_OFFSETS  # noqa: E402
from ngram_quantization_screen import quantize_scalar  # noqa: E402
from ngram_surrogate_eval import bf16_bytes_from_float32, float32_from_bf16_uint16, write_rows  # noqa: E402

ROW_BYTES = 256
TOTAL_ROWS = 160_003_584


def head_for_rows(row_ids: np.ndarray) -> np.ndarray:
    offsets = np.array(PLE_HEAD_OFFSETS + [TOTAL_ROWS], dtype=np.int64)
    return np.searchsorted(offsets, row_ids, side="right") - 1


def load_centers(screen_path: Path) -> dict[int, np.ndarray]:
    screen = json.loads(screen_path.read_text())
    out = {}
    for bits in [1, 2, 3, 4]:
        item = next(x for x in screen["results"] if x["method"] == f"scalar_lloyd_{bits}bit_rms")
        out[bits] = np.array(item["codebook"], dtype=np.float32)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--two-bit-heads", required=True, help="comma-separated PLE heads stored at 2 bits; all other rows at 1 bit")
    ap.add_argument("--text", default=str(ROOT / "data" / "phase2" / "validation_2048.txt"))
    ap.add_argument("--chunks", type=int, default=4)
    ap.add_argument("--backup", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-run", action="store_true")
    args = ap.parse_args()

    gguf = Path("/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf")
    core = "/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
    tokenizer = Tokenizer.from_file("/home/ubuntu/data/qwen_tokenizer/tokenizer-compat/tokenizer.json")
    text_path = Path(args.text).resolve()
    tokens = tokenizer.encode(text_path.read_text(encoding="utf-8"), add_special_tokens=False).ids
    token_rows, _ = ple_rows_for_tokens(tokens)
    row_ids = np.array(sorted(set(int(x) for x in token_rows.reshape(-1))), dtype=np.int64)
    heads = head_for_rows(row_ids)
    two_heads = set(int(x) for x in args.two_bit_heads.split(",") if x != "")
    bits = np.where(np.isin(heads, list(two_heads)), 2, 1).astype(np.uint8)

    centers = load_centers(ROOT / "results" / "phase2" / "ngram_quantization_screen.json")
    reader = GGUFReader(str(gguf))
    tensor = reader.tensors[0]
    data_offset = int(tensor.data_offset)
    raw = tensor.data[row_ids].copy()
    backup = Path(args.backup)
    backup.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(backup, row_ids=row_ids, raw=raw, data_offset=np.array([data_offset], dtype=np.int64))
    rows = float32_from_bf16_uint16(raw.view(np.uint16).reshape(len(row_ids), 128)).copy()
    recon = np.empty_like(rows)
    for b in [1, 2]:
        mask = bits == b
        if np.any(mask):
            _, _, recon[mask] = quantize_scalar(rows[mask], centers[b], "rms")
    recon_u16 = bf16_bytes_from_float32(recon)

    offsets = np.array(PLE_HEAD_OFFSETS + [TOTAL_ROWS], dtype=np.int64)
    rows_per_head = np.diff(offsets)
    rows_2bit = int(sum(rows_per_head[h] for h in two_heads))
    total_bytes_estimate = TOTAL_ROWS * 18 + rows_2bit * 16
    avg_bytes_full_table = total_bytes_estimate / TOTAL_ROWS
    logical_gb_full_table = total_bytes_estimate / 1e9
    result = {
        "two_bit_heads": sorted(two_heads),
        "text": str(text_path),
        "tokens": len(tokens),
        "unique_rows_replaced": int(len(row_ids)),
        "validation_rows_at_2bit": int(np.sum(bits == 2)),
        "validation_rows_at_1bit": int(np.sum(bits == 1)),
        "full_table_rows_at_2bit": rows_2bit,
        "average_bytes_per_row_full_table": avg_bytes_full_table,
        "logical_full_table_decimal_gb_estimate": logical_gb_full_table,
        "warning": "surrogate numerical quality only; storage estimate excludes bitpacked index overhead, scales, metadata and alignment",
    }
    patched = False
    try:
        write_rows(gguf, data_offset, row_ids, recon_u16)
        patched = True
        if not args.no_run:
            cmd = [
                "/home/ubuntu/repos/llama.cpp/build-cuda/bin/llama-perplexity",
                "-m", core, "--ple", str(gguf), "-ngl", "99", "-cmoe", "-c", "512", "-t", "4", "-tb", "4",
                "--seed", "20261208", "-f", str(text_path), "--chunks", str(args.chunks),
            ]
            t0 = time.perf_counter()
            proc = subprocess.run(cmd, cwd="/home/ubuntu/repos/llama.cpp", text=True, capture_output=True, timeout=600)
            result["returncode"] = proc.returncode
            result["wall_time_s"] = time.perf_counter() - t0
            result["log_tail"] = "\n".join((proc.stdout + proc.stderr).splitlines()[-25:])
            for line in (proc.stdout + proc.stderr).splitlines():
                if "Final estimate: PPL =" in line:
                    result["ppl_line"] = line.strip()
    finally:
        if patched:
            write_rows(gguf, data_offset, row_ids, raw.view(np.uint16).reshape(len(row_ids), 128))
            result["restored_exact_original_rows"] = True
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: result.get(k) for k in ["two_bit_heads", "ppl_line", "returncode", "restored_exact_original_rows"]}, indent=2))


if __name__ == "__main__":
    main()
