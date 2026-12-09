#!/usr/bin/env python3
"""Controlled end-to-end PLE patch evaluation for Phase 4 candidates. CPU-only.

This patches a bounded probe's PLE rows in the BF16 GGUF, runs llama-perplexity,
and byte-exactly restores rows in the same process. The core remains IQ3_XXS:
this is a controlled surrogate substrate, not full-BF16 model validation.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import resource
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "experiments" / "phase4" / "ple_shared"))

from ngram_trace_analysis import ple_rows_for_tokens
from ple_common import WIDTH, additive_decode, additive_encode_greedy, artifact_dir, bf16_round_np, scalar_rms_quantize
from train_multihash import gather_sum, hash_slots

ROW_BYTES = 256
PLE = Path("/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf")
CORE = "/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
LLAMA_PPL = "/home/ubuntu/repos/llama.cpp/build/bin/llama-perplexity"
TOKENIZER = ROOT / "data" / "phase4_hf_cache" / "small" / "tokenizer-compat" / "tokenizer.json"
BACKUP_DIR = ROOT / "data" / "phase4" / "ple_shared" / "endtoend_restore_backups"
PATCH_LOCK = ROOT / "data" / "phase4" / "ple_shared" / "endtoend.patch.lock"
DATA_OFFSET = 192
TOTAL_ROWS = 160_003_584
LLAMA_CTX_TOKENS = 256
LLAMA_CHUNKS = 2


def bf16_u16(x: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(x, dtype=np.float32)
    return ((arr.view(np.uint32) + 0x8000) >> 16).astype(np.uint16)


def f32_from_u16(x: np.ndarray) -> np.ndarray:
    return (x.astype(np.uint32) << 16).view(np.float32)


def ple_rows_for_chunked_probe(tokens: list[int]) -> np.ndarray:
    parts = []
    for chunk in range(min(LLAMA_CHUNKS, len(tokens) // LLAMA_CTX_TOKENS)):
        rows, _ = ple_rows_for_tokens(tokens[chunk * LLAMA_CTX_TOKENS:(chunk + 1) * LLAMA_CTX_TOKENS])
        parts.append(rows)
    return np.concatenate(parts, axis=0) if parts else np.empty((0, 16), dtype=np.int64)


def affine_quantize(x: np.ndarray, bits: int) -> np.ndarray:
    lo = x.min(axis=1, keepdims=True)
    hi = x.max(axis=1, keepdims=True)
    levels = (1 << bits) - 1
    scale = bf16_round_np((hi - lo) / levels + 1e-30)
    q = np.rint((x - lo) / scale).clip(0, levels)
    return bf16_round_np(lo + q * scale)


def reconstruct_additive(rows: np.ndarray, row_ids: np.ndarray, base_name: str) -> np.ndarray:
    z = np.load(artifact_dir() / f"{base_name}.npz")
    books = z["codebooks"].astype(np.float32)
    valid_ids = z["validation_row_ids"].astype(np.uint32)
    valid_codes = z["validation_codes"]
    pos = {int(r): i for i, r in enumerate(valid_ids.tolist())}
    missing = np.array([int(r) not in pos for r in row_ids.tolist()], dtype=bool)
    codes = np.empty((len(row_ids), books.shape[0]), dtype=np.uint16)
    for i, row in enumerate(row_ids.tolist()):
        p = pos.get(int(row))
        if p is not None:
            codes[i] = valid_codes[p]
    if missing.any():
        codes[missing] = additive_encode_greedy(rows[missing], books)
    return additive_decode(codes, books)


def reconstruct_corrective(rows: np.ndarray, row_ids: np.ndarray, base_name: str, latent: int) -> np.ndarray:
    import torch
    from train_corrective import CorrectiveNet
    base = reconstruct_additive(rows, row_ids, base_name)
    suffix = base_name.replace("additive_", "")
    art = artifact_dir() / f"corrective_{base_name}_z{latent}.npz"
    pt = artifact_dir() / f"corrective_{base_name}_z{latent}.pt"
    if not art.exists() or not pt.exists():
        raise FileNotFoundError(f"missing corrective artifacts for {base_name} z{latent}")
    zdata = np.load(art)
    valid_ids = zdata["validation_row_ids"].astype(np.uint32)
    zvals = zdata["zval16"].astype(np.float32)
    pos = {int(r): i for i, r in enumerate(valid_ids.tolist())}
    zz = np.zeros((len(row_ids), latent), dtype=np.float32)
    missing = []
    for i, row in enumerate(row_ids.tolist()):
        p = pos.get(int(row))
        if p is None:
            missing.append(int(row))
        else:
            zz[i] = zvals[p]
    if missing:
        raise ValueError(f"corrective latent missing for {len(missing)} rows; probe must stay inside validation row set")
    payload = torch.load(pt, map_location="cpu", weights_only=False)
    net = CorrectiveNet(latent)
    net.load_state_dict(payload["state_dict"])
    net.eval()
    with torch.no_grad():
        inp_base = torch.from_numpy(base.astype(np.float32))
        inp_z = torch.from_numpy(zz.astype(np.float32))
        pred = net(inp_base, inp_z).numpy()
    return bf16_round_np(pred)


def reconstruct_multihash(rows: np.ndarray, row_ids: np.ndarray, name: str) -> np.ndarray:
    z = np.load(artifact_dir() / f"{name}.npz")
    table = z["table"].astype(np.float32)
    uniq = z["uniq_slots"].astype(np.int64)
    slots = int(z["slots_per_hash"][0])
    h = int(z["hashes"][0])
    flat = hash_slots(row_ids.astype(np.uint32), h, slots)
    return gather_sum(table, uniq, flat)


def reconstruct(method: str, rows: np.ndarray, row_ids: np.ndarray) -> np.ndarray:
    if method == "bf16_exact":
        return rows.copy()
    if method == "zero_ple":
        return np.zeros_like(rows)
    if method.startswith("scalar") and method.endswith("_rms"):
        return scalar_rms_quantize(rows, int(method[len("scalar"):-len("_rms")]))
    if method.startswith("scalar_affine_row"):
        return affine_quantize(rows, int(method.rsplit("row", 1)[1]))
    if method.startswith("additive_"):
        return reconstruct_additive(rows, row_ids, method)
    if method.startswith("corrective_"):
        m = re.match(r"corrective_(additive_m\d+_k\d+)_z(\d+)$", method)
        if not m:
            raise ValueError(method)
        return reconstruct_corrective(rows, row_ids, m.group(1), int(m.group(2)))
    if method.startswith("multihash_"):
        return reconstruct_multihash(rows, row_ids, method)
    raise ValueError(f"unsupported method {method}")


def write_rows(path: Path, row_ids: np.ndarray, rows_u16: np.ndarray) -> None:
    fd = os.open(path, os.O_WRONLY)
    try:
        for i, row in enumerate(row_ids):
            os.pwrite(fd, rows_u16[i].astype("<u2").tobytes(), DATA_OFFSET + int(row) * ROW_BYTES)
        os.fsync(fd)
    finally:
        os.close(fd)


def write_restore_backup(path: Path, row_ids: np.ndarray, rows_u16: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez(f, row_ids=row_ids.astype(np.int64), rows_u16=rows_u16.astype(np.uint16))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    dir_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def restore_rows_and_verify(row_ids: np.ndarray, rows_u16: np.ndarray) -> bool:
    write_rows(PLE, row_ids, rows_u16)
    mm = np.memmap(PLE, dtype="<u2", mode="r", offset=DATA_OFFSET, shape=(TOTAL_ROWS, WIDTH))
    return bool(np.array_equal(np.array(mm[row_ids], dtype=np.uint16), rows_u16))


def restore_stale_backups() -> list[str]:
    restored = []
    if not BACKUP_DIR.exists():
        return restored
    for path in sorted(BACKUP_DIR.glob("*.npz")):
        data = np.load(path)
        if restore_rows_and_verify(data["row_ids"].astype(np.int64), data["rows_u16"].astype(np.uint16)):
            path.unlink()
            restored.append(path.name)
        else:
            raise RuntimeError(f"failed to restore stale PLE backup {path}")
    return restored


def termination_exit(signum, _frame) -> None:
    raise SystemExit(128 + signum)


def acquire_patch_lock(path: Path = PATCH_LOCK) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        raise SystemExit("another end-to-end PLE patch benchmark is already running") from None
    return fd


def run_llama(text: Path, out_json: Path, base_file: Path | None, kl: bool, timeout: int = 3600) -> dict:
    cmd = [
        LLAMA_PPL, "-m", CORE, "--ple", str(PLE), "-ngl", "0", "-c", str(LLAMA_CTX_TOKENS),
        "-t", "8", "-tb", "32", "--seed", "20261209", "-f", str(text), "--chunks", str(LLAMA_CHUNKS),
    ]
    if base_file is not None:
        base_file.parent.mkdir(parents=True, exist_ok=True)
        cmd += ["--kl-divergence-base", str(base_file.resolve())]
    if kl:
        cmd += ["--kl-divergence"]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd="/home/ubuntu/repos/llama.cpp", text=True, capture_output=True, timeout=timeout, env=env)
    wall = time.perf_counter() - t0
    log = proc.stdout + proc.stderr
    rec = {"returncode": proc.returncode, "wall_time_s": wall, "cmd": cmd, "log_tail": "\n".join(log.splitlines()[-100:]), "child_peak_rss_bytes": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024}
    patterns = [
        ("ppl", r"Final estimate: PPL = ([0-9.]+) \+\/- ([0-9.]+)", 1),
        ("ppl", r"Mean PPL\(Q\)\s+:\s+([0-9.]+)", 1),
        ("ppl_base_recalc", r"Mean PPL\(base\)\s+:\s+([0-9.]+)", 1),
        ("delta_nll_mean", r"Mean ln\(PPL\(Q\)/PPL\(base\)\)\s+:\s+(-?[0-9.]+)", 1),
        ("rms_delta_p_pct", r"RMS Δp\s+:\s+([0-9.]+)", 1),
        ("same_top_p_pct", r"Same top p:\s+([0-9.]+)", 1),
        ("mean_kld", r"Mean    KLD:\s+([0-9.]+)", 1),
        ("median_kld", r"Median  KLD:\s+([0-9.]+)", 1),
        ("p90_kld", r"90\.0%\s+KLD:\s+([0-9.]+)", 1),
        ("max_kld", r"Maximum KLD:\s+([0-9.]+)", 1),
    ]
    for key, pat, group in patterns:
        m = re.search(pat, log)
        if m:
            rec[key] = float(m.group(group))
    lm = re.search(r"llama_model_load:.*in\s+([0-9.]+)\s+ms", log)
    if lm:
        rec["model_load_time_s"] = float(lm.group(1)) / 1000.0
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rec, indent=2) + "\n")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--base-file", default=None)
    ap.add_argument("--write-base", action="store_true")
    ap.add_argument("--kl", action="store_true")
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "phase4" / "ple_shared" / "endtoend"))
    args = ap.parse_args()

    _patch_lock_fd = acquire_patch_lock()
    stale_restored = restore_stale_backups()
    if stale_restored:
        print(json.dumps({"restored_stale_backups": stale_restored}), flush=True)
    text_path = Path(args.text).resolve()
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    tokens = tokenizer.encode(text_path.read_text(encoding="utf-8"), add_special_tokens=False).ids
    token_rows = ple_rows_for_chunked_probe(tokens)
    row_ids = np.array(sorted(set(int(x) for x in token_rows.reshape(-1))), dtype=np.int64)
    mm = np.memmap(PLE, dtype="<u2", mode="r", offset=DATA_OFFSET, shape=(TOTAL_ROWS, WIDTH))
    raw = np.array(mm[row_ids], dtype=np.uint16)
    rows = f32_from_u16(raw).copy()
    out_dir = Path(args.out_dir)
    tag = f"{args.tag}_{args.method}"
    if args.method == "bf16_exact" or args.write_base:
        rec = run_llama(text_path, out_dir / f"{tag}.json", Path(args.base_file) if args.base_file else None, False)
        if rec.get("returncode") != 0:
            raise RuntimeError(f"llama-perplexity failed rc={rec.get('returncode')}")
        rec.update({"method": "bf16_exact", "text": str(text_path), "tokens": len(tokens), "unique_rows": len(row_ids), "evidence": "MEASURED controlled surrogate runtime"})
        (out_dir / f"{tag}.json").write_text(json.dumps(rec, indent=2) + "\n")
        print(json.dumps({k: rec.get(k) for k in ["ppl", "returncode", "wall_time_s"]}, sort_keys=True), flush=True)
        return

    recon = reconstruct(args.method, rows, row_ids)
    weight_rel = float(np.linalg.norm(recon - rows, axis=1).mean() / (np.linalg.norm(rows, axis=1).mean() + 1e-20))
    recon_u16 = bf16_u16(recon)
    backup_path = BACKUP_DIR / f"{tag}.npz"
    write_restore_backup(backup_path, row_ids, raw)
    patched = False
    restored = False
    rec = {}
    watched_signals = [signal.SIGTERM, signal.SIGINT]
    old_handlers = {sig: signal.getsignal(sig) for sig in watched_signals}
    try:
        for sig in watched_signals:
            signal.signal(sig, termination_exit)
        patched = True
        write_rows(PLE, row_ids, recon_u16)
        rec = run_llama(text_path, out_dir / f"{tag}.json", Path(args.base_file) if args.base_file else None, args.kl)
    finally:
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)
        if patched:
            restored = restore_rows_and_verify(row_ids, raw)
            if restored:
                backup_path.unlink(missing_ok=True)
    if patched and not restored:
        raise RuntimeError("failed to restore original PLE rows byte-exactly")
    if rec.get("returncode") != 0:
        raise RuntimeError(f"llama-perplexity failed rc={rec.get('returncode')}")
    if args.kl and rec.get("mean_kld") is None:
        raise RuntimeError("llama-perplexity did not report mean KLD")
    rec.update({
        "method": args.method,
        "text": str(text_path),
        "tokens": len(tokens),
        "unique_rows_replaced": len(row_ids),
        "weight_relative_mean_replaced_rows": weight_rel,
        "restored_exact_original_rows": restored,
        "evidence": "MEASURED controlled surrogate runtime; SURROGATE relative to full BF16 model",
    })
    (out_dir / f"{tag}.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps({k: rec.get(k) for k in ["method", "ppl", "mean_kld", "same_top_p_pct", "returncode", "wall_time_s", "restored_exact_original_rows"]}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
