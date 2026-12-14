#!/usr/bin/env python3
"""Patch PLE rows temporarily and run Phase 2C math evaluations."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, "/home/ubuntu/repos/llama.cpp/gguf-py")

from gguf import GGUFReader  # noqa: E402
from ngram_trace_analysis import ple_rows_for_tokens  # noqa: E402
from ngram_quantization_screen import quantize_scalar  # noqa: E402
from ngram_surrogate_eval import bf16_bytes_from_float32, float32_from_bf16_uint16, write_rows  # noqa: E402
from phase2b_ple_mixed_eval import load_centers  # noqa: E402

CORE = "/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
PLE = Path("/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf")
TOK = "/home/ubuntu/data/qwen_tokenizer/tokenizer-compat/tokenizer.json"


def collect_rows() -> tuple[np.ndarray, dict[str, int]]:
    tokenizer = Tokenizer.from_file(TOK)
    corpus = (ROOT / "data" / "phase2c" / "math_independent_corpus.txt").read_text(encoding="utf-8")
    ids = tokenizer.encode(corpus, add_special_tokens=True).ids
    rows, _ = ple_rows_for_tokens(ids)
    all_rows = set(int(x) for x in rows.reshape(-1))
    aligned_path = ROOT / "data" / "phase2c" / "math_answer_aligned.txt"
    if aligned_path.exists():
        aids = tokenizer.encode(aligned_path.read_text(encoding="utf-8"), add_special_tokens=True).ids
        arows, _ = ple_rows_for_tokens(aids)
        all_rows.update(int(x) for x in arows.reshape(-1))
    meta = json.loads((ROOT / "data" / "phase2c" / "math_probe_metadata.json").read_text())
    n_mc_tokens = 0
    for t in meta["tasks"]:
        for a in t["answers"]:
            qids = tokenizer.encode(t["question"] + " " + a, add_special_tokens=True).ids
            n_mc_tokens += len(qids)
            rr, _ = ple_rows_for_tokens(qids)
            all_rows.update(int(x) for x in rr.reshape(-1))
    return np.array(sorted(all_rows), dtype=np.int64), {"corpus_tokens": len(ids), "mc_answer_sequence_tokens": n_mc_tokens, "unique_rows": len(all_rows)}


def quantized_rows(rows: np.ndarray, method: str, centers: dict[int, np.ndarray]) -> np.ndarray:
    if method == "scalar_lloyd_1bit":
        return quantize_scalar(rows, centers[1], "rms")[2]
    if method == "scalar_lloyd_2bit":
        return quantize_scalar(rows, centers[2], "rms")[2]
    raise ValueError(method)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--mode", choices=["kl", "mc"], required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--base-logits", default="/home/ubuntu/data/phase2c/math_bf16_logits.bin")
    ap.add_argument("--one-bit-head", type=int, default=None, help="quantize only rows belonging to this PLE head; incompatible with scalar all-rows methods")
    ap.add_argument("--bits-for-one-head", type=int, default=1)
    args = ap.parse_args()

    row_ids, meta = collect_rows()
    centers = load_centers(ROOT / "results" / "phase2" / "ngram_quantization_screen.json")
    reader = GGUFReader(str(PLE))
    tensor = reader.tensors[0]
    data_offset = int(tensor.data_offset)
    raw = tensor.data[row_ids].copy()
    rows = float32_from_bf16_uint16(raw.view(np.uint16).reshape(len(row_ids), 128)).copy()
    if args.one_bit_head is not None:
        from phase2b_ple_mixed_eval import head_for_rows
        heads = head_for_rows(row_ids)
        recon = rows.copy()
        mask = heads == args.one_bit_head
        if np.any(mask):
            recon[mask] = quantize_scalar(rows[mask], centers[args.bits_for_one_head], "rms")[2]
    else:
        recon = quantized_rows(rows, args.method, centers)
    recon_u16 = bf16_bytes_from_float32(recon)
    backup = Path("/home/ubuntu/data/phase2c") / f"backup_{args.tag}.npz"
    np.savez_compressed(backup, row_ids=row_ids, raw=raw, data_offset=np.array([data_offset], dtype=np.int64))

    dump = ROOT / "results" / "phase2c" / (f"kld_{args.tag}.csv" if args.mode == "kl" else f"mc_{args.tag}.csv")
    if dump.exists():
        dump.unlink()
    env = os.environ.copy()
    if args.mode == "kl":
        env["KLD_TOKEN_DUMP_PATH"] = str(dump)
        cmd = [
            "/home/ubuntu/repos/llama.cpp/build-cuda/bin/llama-perplexity",
            "-m", CORE, "--ple", str(PLE), "-ngl", "99", "-cmoe", "-c", "512", "-t", "4", "-tb", "4",
            "--seed", "20261208", "--kl-divergence", "--kl-divergence-base", args.base_logits,
        ]
    else:
        env["MC_DUMP_PATH"] = str(dump)
        cmd = [
            "/home/ubuntu/repos/llama.cpp/build-cuda/bin/llama-perplexity",
            "-m", CORE, "--ple", str(PLE), "-ngl", "99", "-cmoe", "-c", "512", "-t", "4", "-tb", "4",
            "--seed", "20261208", "-f", str(ROOT / "data" / "phase2c" / "math_mc120.bin"), "--multiple-choice",
        ]

    result = {"method": args.method, "mode": args.mode, "tag": args.tag, **meta}
    patched = False
    try:
        write_rows(PLE, data_offset, row_ids, recon_u16)
        patched = True
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd="/home/ubuntu/repos/llama.cpp", env=env, text=True, capture_output=True, timeout=args.timeout)
        result.update({"returncode": proc.returncode, "wall_time_s": time.perf_counter()-t0, "log_tail": "\n".join((proc.stdout+proc.stderr).splitlines()[-80:])})
    finally:
        if patched:
            write_rows(PLE, data_offset, row_ids, raw.view(np.uint16).reshape(len(row_ids), 128))
            result["restored_exact_original_rows"] = True
    result["dump_path"] = str(dump)
    result["dump_exists"] = dump.exists()
    out = ROOT / "results" / "phase2c" / f"run_{args.tag}.json"
    out.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps({"tag": args.tag, "returncode": result.get("returncode"), "dump_exists": result["dump_exists"], "wall_time_s": result.get("wall_time_s")}, indent=2))


if __name__ == "__main__":
    main()
