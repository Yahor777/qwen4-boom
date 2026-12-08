#!/usr/bin/env python3
"""CPU-only end-to-end PLE patch evaluation for selected Phase 3 codecs.

The BF16 PLE GGUF is patched only in rows used by a bounded heldout probe, then
restored byte-exactly in the same process.  Row selection follows llama.cpp
perplexity chunking: every 256-token chunk is evaluated as an independent
sequence, so n-gram history restarts at each chunk boundary.  Baseline runs can
write KL base logits; codec runs compare against those logits with llama-perplexity.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, "/home/ubuntu/repos/llama.cpp/gguf-py")

from gguf import GGUFReader
from ngram_trace_analysis import PLE_HEAD_OFFSETS, ple_rows_for_tokens
from phase3_ple_compression import PQ, bf16_round, rms_scale
from phase3_scalar_highbit import affine_quantize, symmetric_quantize

ROW_BYTES = 256
LLAMA_CTX_TOKENS = 256
LLAMA_CHUNKS = 2
CORE = "/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
PLE = "/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf"
LLAMA_PPL = "/home/ubuntu/repos/llama.cpp/build-cpu/bin/llama-perplexity"
TOKENIZER = ROOT / "data" / "phase3_hf_cache" / "small" / "tokenizer-compat" / "tokenizer.json"


def bf16_u16(x: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(x, dtype=np.float32)
    return ((arr.view(np.uint32) + 0x8000) >> 16).astype(np.uint16)


def f32_from_u16(x: np.ndarray) -> np.ndarray:
    return (x.astype(np.uint32) << 16).view(np.float32)


def load_state(path: Path):
    import __main__
    __main__.PQ = PQ
    with path.open("rb") as f:
        return pickle.load(f)


def write_rows(path: Path, data_offset: int, row_ids: np.ndarray, rows_u16: np.ndarray) -> None:
    fd = os.open(path, os.O_WRONLY)
    try:
        for i, row in enumerate(row_ids):
            os.pwrite(fd, rows_u16[i].astype("<u2").tobytes(), data_offset + int(row) * ROW_BYTES)
        os.fsync(fd)
    finally:
        os.close(fd)


def ple_rows_for_chunked_probe(tokens: list[int], chunk_tokens: int = LLAMA_CTX_TOKENS, chunks: int = LLAMA_CHUNKS) -> np.ndarray:
    n_chunks = min(chunks, len(tokens) // chunk_tokens)
    parts = []
    for chunk in range(n_chunks):
        rows, _ = ple_rows_for_tokens(tokens[chunk * chunk_tokens : (chunk + 1) * chunk_tokens])
        parts.append(rows)
    if not parts:
        return np.empty((0, 16), dtype=np.int64)
    return np.concatenate(parts, axis=0)


def scaled_pq_reconstruct(rows: np.ndarray, pq: PQ) -> np.ndarray:
    scale = rms_scale(rows).reshape(-1, 1)
    idx = pq.encode(rows / scale)
    return bf16_round(pq.decode(idx) * scale)


def sparse_correct(rows: np.ndarray, base: np.ndarray, k: int) -> np.ndarray:
    residual = bf16_round(rows - base)
    part = np.argpartition(-np.abs(residual), k, axis=1)[:, :k]
    rec = base.copy()
    for j in range(k):
        ii = part[:, j]
        vals = bf16_round(residual[np.arange(len(rows)), ii])
        rec[np.arange(len(rows)), ii] = bf16_round(rec[np.arange(len(rows)), ii] + vals)
    return bf16_round(rec)


def reconstruct(method: str, rows: np.ndarray, state: dict, row_ids: np.ndarray | None = None) -> np.ndarray:
    if method == "zero_ple":
        return np.zeros_like(rows)
    if method.startswith("random_retain") and method.endswith("_exact"):
        if row_ids is None:
            raise ValueError(f"{method} requires row ids")
        pct = int(method[len("random_retain"):-len("_exact")])
        x = row_ids.astype(np.uint64)
        mixed = (x * np.uint64(2862933555777941757) + np.uint64(3037000493)) & np.uint64((1 << 64) - 1)
        keep = (mixed % np.uint64(100)) < np.uint64(pct)
        rec = np.zeros_like(rows)
        rec[keep] = rows[keep]
        return bf16_round(rec)
    if method in state and isinstance(state[method], dict) and "centers" in state[method]:
        obj = state[method]
        centers = obj["centers"].astype(np.float32)
        bits = int(obj["bits"])
        levels = (1 << bits) - 1
        if obj["kind"] == "affine":
            lo = rows.min(axis=1, keepdims=True)
            hi = rows.max(axis=1, keepdims=True)
            scale = bf16_round((hi - lo) / levels + 1e-30)
            z = (rows - lo) / (scale * levels)
            idx = np.argmin(np.abs(z[..., None] - centers), axis=-1)
            return bf16_round(lo + centers[idx] * scale * levels)
        if obj["kind"] == "meanrms":
            mean = rows.mean(axis=1, keepdims=True)
            scale = rms_scale(rows).reshape(-1, 1)
            z = (rows - mean) / scale
            idx = np.argmin(np.abs(z[..., None] - centers), axis=-1)
            return bf16_round(mean + centers[idx] * scale)
    if method in state and (method.endswith("_structural_exact") or method.endswith("_combined_exact")):
        if row_ids is None:
            raise ValueError(f"{method} requires row ids")
        meta = state["importance_meta"]
        hs = meta["hs"].astype(np.float32)
        heads = np.searchsorted(np.array(PLE_HEAD_OFFSETS, dtype=np.int64), row_ids, side="right") - 1
        energy = np.empty(len(rows), dtype=np.float32)
        for h in range(16):
            mask = heads == h
            if np.any(mask):
                x = rows[mask].astype(np.float32, copy=False)
                energy[mask] = np.sqrt(np.maximum(np.sum((x @ hs[h]) * x, axis=1), 0.0))
        ref = np.sort(meta["energy_reference"].astype(np.float32))
        epct = np.searchsorted(ref, energy, side="right") / len(ref)
        counts = np.array([meta["cal_counts"].get(int(r), 0) for r in row_ids.tolist()], dtype=np.float32)
        freq = np.log1p(counts) / np.log1p(float(meta["max_count"]))
        breadth = np.array([meta["breadth_cal"].get(int(r), 0) for r in row_ids.tolist()], dtype=np.float32) / float(meta.get("breadth_domains", 6))
        if method.endswith("_structural_exact"):
            score = epct
        else:
            w = meta["weights"]
            score = w["energy"] * epct + w["frequency"] * freq + w["domain_breadth"] * breadth
        keep = score >= float(state[method]["threshold"])
        rec = np.zeros_like(rows)
        rec[keep] = rows[keep]
        return bf16_round(rec)
    if method.startswith("compositional_") and method in state:
        if row_ids is None:
            raise ValueError(f"{method} requires row ids")
        byrow = state[method]["row_predictions"]
        rec = np.zeros_like(rows)
        missing = 0
        for i, row in enumerate(row_ids.tolist()):
            pred = byrow.get(int(row))
            if pred is None:
                missing += 1
            else:
                rec[i] = pred
        if missing:
            print(json.dumps({"warning": "missing compositional row predictions", "missing": missing, "rows": len(row_ids)}), file=sys.stderr)
        return bf16_round(rec)
    if method in state and isinstance(state[method], dict) and method.startswith("retain_"):
        if row_ids is None:
            raise ValueError(f"{method} requires row ids")
        hot = state[method]["hot_rows"].astype(np.uint32)
        pos = np.searchsorted(hot, row_ids.astype(np.uint32))
        valid = pos < len(hot)
        mask = valid & (hot[np.clip(pos, 0, max(len(hot) - 1, 0))] == row_ids.astype(np.uint32))
        rec = np.zeros_like(rows)
        rec[mask] = rows[mask]
        return bf16_round(rec)
    if method == "tier_recurrent_exact_calibsingle_scalar4_zero_unseen" and method in state:
        if row_ids is None:
            raise ValueError(f"{method} requires row ids")
        obj = state[method]
        rec = np.zeros_like(rows)
        rec4 = affine_quantize(rows, 4)[0]
        for key, source in (("exact_rows", rows), ("scalar4_rows", rec4)):
            arr = obj[key].astype(np.uint32)
            pos = np.searchsorted(arr, row_ids.astype(np.uint32))
            valid = pos < len(arr)
            mask = valid & (arr[np.clip(pos, 0, max(len(arr) - 1, 0))] == row_ids.astype(np.uint32))
            rec[mask] = source[mask]
        return bf16_round(rec)
    if method in state and isinstance(state[method], dict) and "hot_rows" in state[method]:
        if row_ids is None:
            raise ValueError(f"{method} requires row ids")
        obj = state[method]
        hot = obj["hot_rows"].astype(np.uint32)
        pos = np.searchsorted(hot, row_ids.astype(np.uint32))
        valid = (pos < len(hot))
        mask = valid & (hot[np.clip(pos, 0, max(len(hot) - 1, 0))] == row_ids.astype(np.uint32))
        rec = affine_quantize(rows, int(obj.get("low_bits", 4)))[0]
        if obj.get("mode") == "scalar6 recurrent rows":
            rec[mask] = affine_quantize(rows[mask], 6)[0]
        else:
            rec[mask] = rows[mask]
        return bf16_round(rec)
    if method.startswith("scalar_affine_row"):
        return affine_quantize(rows, int(method.rsplit("row", 1)[1]))[0]
    if method.startswith("scalar_affine_g"):
        tail = method[len("scalar_affine_g"):]
        group_s, bits_s = tail.split("_b", 1)
        return affine_quantize(rows, int(bits_s), int(group_s))[0]
    if method.startswith("scalar_symmetric"):
        return symmetric_quantize(rows, int(method.rsplit("symmetric", 1)[1]))[0]
    if method.startswith("scaled_pq4_k1024_sparse") and "scaled_pq4_k1024" in state.get("pq", {}):
        base = scaled_pq_reconstruct(rows, state["pq"]["scaled_pq4_k1024"])
        return sparse_correct(rows, base, int(method.rsplit("sparse", 1)[1]))
    if method.startswith("scaled_") and method in state.get("pq", {}):
        return scaled_pq_reconstruct(rows, state["pq"][method])
    encoded = state["encoded"]
    if method in ("scaled_pq8_k256", "entropy_scaled_pq8_k256"):
        return scaled_pq_reconstruct(rows, encoded["scaled_pq8_k256"]["pq"])
    if method == "scaled_pq4_sparse8":
        base = scaled_pq_reconstruct(rows, encoded["scaled_pq4_k256"]["pq"])
        return sparse_correct(rows, base, 8)
    if method == "scaled_pq4_sparse4":
        base = scaled_pq_reconstruct(rows, encoded["scaled_pq4_k256"]["pq"])
        return sparse_correct(rows, base, 4)
    if method == "scaled_pq8_sparse8":
        base = scaled_pq_reconstruct(rows, encoded["scaled_pq8_k256"]["pq"])
        return sparse_correct(rows, base, 8)
    if method == "bf16_exact":
        return rows.copy()
    raise ValueError(f"unsupported end-to-end method {method}")


def run_llama(text: Path, out_json: Path, base_file: Path | None, kl: bool, timeout: int = 1800) -> dict:
    cmd = [
        LLAMA_PPL,
        "-m", CORE,
        "--ple", PLE,
        "-ngl", "0",
        "-c", "256",
        "-t", "8",
        "-tb", "32",
        "--seed", "20261208",
        "-f", str(text),
        "--chunks", str(LLAMA_CHUNKS),
    ]
    if base_file is not None:
        cmd += ["--kl-divergence-base", str(base_file)]
    if kl:
        cmd += ["--kl-divergence"]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd="/home/ubuntu/repos/llama.cpp", text=True, capture_output=True, timeout=timeout)
    wall = time.perf_counter() - t0
    log = proc.stdout + proc.stderr
    rec = {
        "returncode": proc.returncode,
        "wall_time_s": wall,
        "cmd": cmd,
        "log_tail": "\n".join(log.splitlines()[-80:]),
    }
    m = re.search(r"Final estimate: PPL = ([0-9.]+) \+\/- ([0-9.]+)", log)
    if m:
        rec["ppl"] = float(m.group(1))
        rec["ppl_stderr"] = float(m.group(2))
    mq = re.search(r"Mean PPL\(Q\)\s+:\s+([0-9.]+)\s+±\s+([0-9.]+)", log)
    if mq:
        rec["ppl"] = float(mq.group(1))
        rec["ppl_stderr"] = float(mq.group(2))
    mb = re.search(r"Mean PPL\(base\)\s+:\s+([0-9.]+)\s+±\s+([0-9.]+)", log)
    if mb:
        rec["ppl_base_recalc"] = float(mb.group(1))
    ml = re.search(r"Mean ln\(PPL\(Q\)/PPL\(base\)\)\s+:\s+(-?[0-9.]+)\s+±\s+([0-9.]+)", log)
    if ml:
        rec["delta_nll_mean"] = float(ml.group(1))
        rec["delta_nll_stderr"] = float(ml.group(2))
    mp = re.search(r"RMS Δp\s+:\s+([0-9.]+)\s+±\s+([0-9.]+)\s+%", log)
    if mp:
        rec["rms_delta_p_pct"] = float(mp.group(1))
    mt = re.search(r"Same top p:\s+([0-9.]+)\s+±\s+([0-9.]+)\s+%", log)
    if mt:
        rec["same_top_p_pct"] = float(mt.group(1))
    m = re.search(r"Mean    KLD:\s+([0-9.]+)\s+±\s+([0-9.]+)", log)
    if m:
        rec["mean_kld"] = float(m.group(1))
        rec["mean_kld_stderr"] = float(m.group(2))
    for label, pattern in [
        ("median_kld", r"Median  KLD:\s+([0-9.]+)"),
        ("p90_kld", r"90\.0%\s+KLD:\s+([0-9.]+)"),
        ("max_kld", r"Maximum KLD:\s+([0-9.]+)"),
    ]:
        mm = re.search(pattern, log)
        if mm:
            rec[label] = float(mm.group(1))
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rec, indent=2) + "\n")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--state", default=str(ROOT / "results" / "phase3" / "cpu2" / "ple_codec_state.pkl"))
    ap.add_argument("--base-file", default=None)
    ap.add_argument("--write-base", action="store_true")
    ap.add_argument("--kl", action="store_true")
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "phase3" / "cpu2" / "endtoend"))
    args = ap.parse_args()

    text_path = Path(args.text).resolve()
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    tokens = tokenizer.encode(text_path.read_text(encoding="utf-8"), add_special_tokens=False).ids
    token_rows = ple_rows_for_chunked_probe(tokens)
    row_ids = np.array(sorted(set(int(x) for x in token_rows.reshape(-1))), dtype=np.int64)

    gguf = Path(PLE)
    reader = GGUFReader(str(gguf))
    tensor = reader.tensors[0]
    data_offset = int(tensor.data_offset)
    raw = tensor.data[row_ids].copy()
    rows = f32_from_u16(raw.view(np.uint16).reshape(len(row_ids), 128)).copy()

    out_dir = Path(args.out_dir)
    tag = f"{args.tag}_{args.method}"
    if args.method == "bf16_exact" or args.write_base:
        rec = run_llama(text_path, out_dir / f"{tag}.json", Path(args.base_file) if args.base_file else None, False)
        if rec.get("returncode") != 0:
            raise RuntimeError(f"llama-perplexity failed with returncode {rec.get('returncode')}")
        rec.update({"method": "bf16_exact", "text": str(text_path), "tokens": len(tokens), "unique_rows": len(row_ids)})
        (out_dir / f"{tag}.json").write_text(json.dumps(rec, indent=2) + "\n")
        print(json.dumps({k: rec.get(k) for k in ["ppl", "returncode", "wall_time_s"]}, indent=2))
        return

    state_path = Path(args.state)
    state = load_state(state_path) if state_path.exists() else {}
    recon = reconstruct(args.method, rows, state, row_ids)
    weight_rel = float(np.linalg.norm(recon - rows, axis=1).mean() / (np.linalg.norm(rows, axis=1).mean() + 1e-20))
    recon_u16 = bf16_u16(recon)
    patched = False
    restored = False
    rec = {}
    try:
        patched = True
        write_rows(gguf, data_offset, row_ids, recon_u16)
        rec = run_llama(text_path, out_dir / f"{tag}.json", Path(args.base_file) if args.base_file else None, args.kl)
    finally:
        if patched:
            write_rows(gguf, data_offset, row_ids, raw.view(np.uint16).reshape(len(row_ids), 128))
            restored = bool(np.array_equal(np.asarray(tensor.data[row_ids]).copy(), raw))
    if patched and not restored:
        raise RuntimeError("failed to restore original PLE rows byte-exactly")
    if rec.get("returncode") != 0:
        raise RuntimeError(f"llama-perplexity failed with returncode {rec.get('returncode')}")
    if args.kl and rec.get("mean_kld") is None:
        raise RuntimeError("llama-perplexity did not report mean KLD")
    rec.update({
        "method": args.method,
        "text": str(text_path),
        "tokens": len(tokens),
        "unique_rows_replaced": len(row_ids),
        "weight_relative_mean_replaced_rows": weight_rel,
        "restored_exact_original_rows": restored,
    })
    (out_dir / f"{tag}.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps({k: rec.get(k) for k in ["method", "ppl", "mean_kld", "returncode", "wall_time_s", "restored_exact_original_rows"]}, indent=2))


if __name__ == "__main__":
    main()
