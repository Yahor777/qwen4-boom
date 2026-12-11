#!/usr/bin/env python3
"""Build exact external PLE replacement caches for Phase13 controlled evaluation."""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments"))
from ngram_trace_analysis import PLE_EOS_TOKEN_ID, PLE_HEAD_OFFSETS, PLE_HEAD_VOCAB_SIZES, ple_rows_for_tokens  # noqa: E402

DATA = Path("/home/ubuntu/data/phase13_quality")
PLE_GGUF = Path("/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf")
TOKENIZER = Path("/home/ubuntu/data/qwen_tokenizer/tokenizer-compat/tokenizer.json")
CORPUS = ROOT / "data/phase8/independent_domains/phase8_balanced_corpus.txt"
AGENT3 = ROOT / "research/phase13/shared/agent3/research/phase11/working_model_rc1"
WIDTH = 128
HEADS = 16
TOL = 1e-11
IQ4_VALUES = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.float32)
IQ4_MID = (IQ4_VALUES[:-1] + IQ4_VALUES[1:]) * 0.5


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def bf16_round_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    u = x.view(np.uint32).copy()
    bias = ((u >> 16) & 1) + np.uint32(0x7FFF)
    u = u + bias
    return ((u >> 16) << 16).view(np.float32)


def bf16_from_bits(x: np.ndarray) -> np.ndarray:
    return (np.asarray(x, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def bf16_bits(x: np.ndarray) -> np.ndarray:
    return (bf16_round_np(np.asarray(x, dtype=np.float32)).view(np.uint32) >> 16).astype(np.uint16)


def fp16_bits(x: np.ndarray | float) -> np.ndarray:
    return np.asarray(x, dtype=np.float32).astype(np.float16).view(np.uint16)


def fp16_from_bits(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.uint16).view(np.float16).astype(np.float32)


def round_away(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def head_for_rows(row_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    offsets = np.array(PLE_HEAD_OFFSETS, dtype=np.int64)
    heads = np.searchsorted(offsets, row_ids.astype(np.int64), side="right") - 1
    locals_ = row_ids.astype(np.int64) - offsets[heads]
    if np.any(heads < 0) or np.any(heads >= HEADS):
        raise ValueError("row id outside PLE heads")
    if np.any(locals_ < 0) or np.any(locals_ >= np.array(PLE_HEAD_VOCAB_SIZES)[heads]):
        raise ValueError("row id outside head range")
    return heads.astype(np.int16), locals_


def gguf_tensor_offset(path: Path) -> int:
    # The ngram shard has one tensor; parse enough of GGUF v3 to locate aligned tensor data.
    with path.open("rb") as f:
        magic, ver, nt, nkv = struct.unpack("<4sIQQ", f.read(24))
        if magic != b"GGUF" or ver != 3 or nt != 1:
            raise ValueError("unexpected ngram GGUF header")
        def read_str():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8")
        def skip_value(t):
            fixed = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:8,8:8,9:8,10:1}
            if t in fixed:
                f.seek(fixed[t], 1); return
            if t == 11:
                n = struct.unpack("<Q", f.read(8))[0]; f.seek(n, 1); return
            if t == 12:
                st = struct.unpack("<I", f.read(4))[0]
                n = struct.unpack("<Q", f.read(8))[0]
                for _ in range(n): skip_value(st)
                return
            raise ValueError(f"unknown GGUF type {t}")
        for _ in range(nkv):
            read_str(); t = struct.unpack("<I", f.read(4))[0]; skip_value(t)
        name = read_str()
        nd = struct.unpack("<I", f.read(4))[0]
        dims = struct.unpack("<" + "Q" * nd, f.read(8 * nd))
        typ = struct.unpack("<I", f.read(4))[0]
        off = struct.unpack("<Q", f.read(8))[0]
        if name != "per_layer_token_embd.weight" or dims != (128, 160003584) or typ != 30 or off != 0:
            raise ValueError(f"unexpected tensor metadata {name} {dims} type{typ} off{off}")
        return ((f.tell() + 31) // 32) * 32


def corpus_row_ids() -> tuple[np.ndarray, dict]:
    text = CORPUS.read_text()
    tok = Tokenizer.from_file(str(TOKENIZER))
    ids = tok.encode(text, add_special_tokens=False).ids
    rows_continuous, _ = ple_rows_for_tokens(ids)
    # llama.cpp perplexity clears KV before every 512-token chunk and temporarily
    # substitutes BOS at the first token when the vocab requests add_bos.  Include
    # all three boundary interpretations so the replacement cache is fail-closed
    # rather than silently dependent on tokenizer/chunking assumptions.
    rows_variants = [rows_continuous.reshape(-1)]
    for first_mode in ("original", "bos"):
        rows_reset = []
        for c in range(7):
            x = list(ids[c * 512:(c + 1) * 512])
            if first_mode == "bos":
                x[0] = PLE_EOS_TOKEN_ID
            rr, _ = ple_rows_for_tokens(x)
            rows_reset.append(rr)
        rows_variants.append(np.concatenate(rows_reset).reshape(-1))
    all_rows = np.concatenate(rows_variants)
    runtime_rows_path = ROOT / "research/phase13/shared/agent4/runtime_rows_phase8_balanced.npy"
    runtime_rows = np.array([], dtype=np.uint32)
    if runtime_rows_path.exists():
        # Includes deterministic model-warmup rows.  Without them a strict external
        # replacement aborts before evaluation even though all evaluation chunks are covered.
        runtime_rows = np.load(runtime_rows_path).astype(np.uint32)
        all_rows = np.concatenate([all_rows, runtime_rows])
    uniq = np.unique(all_rows.astype(np.uint32))
    heads, locals_ = head_for_rows(uniq)
    meta = {
        "corpus": str(CORPUS), "corpus_sha256": sha256_file(CORPUS),
        "tokenizer_sha256": sha256_file(TOKENIZER), "token_count": len(ids),
        "unique_row_count": int(len(uniq)), "row_occurrences": int(rows_continuous.size),
        "coverage_policy": "union of continuous rows, independently reset 512-token chunks with original/BOS first token, and measured runtime warmup rows; superset is intentional because external replacement is fail-closed",
        "runtime_row_count": int(len(runtime_rows)),
        "head_unique_counts": {str(h): int(np.sum(heads == h)) for h in range(HEADS)},
    }
    return uniq, meta


def load_rows(row_ids: np.ndarray) -> np.ndarray:
    off = gguf_tensor_offset(PLE_GGUF)
    mm = np.memmap(PLE_GGUF, dtype="<u2", mode="r", offset=off, shape=(160003584, WIDTH))
    bits = np.asarray(mm[row_ids.astype(np.int64)], dtype=np.uint16)
    return bf16_from_bits(bits).astype(np.float32)


def scalar_centers(bits: int) -> np.ndarray:
    x = json.loads((ROOT / "results/phase2/ngram_quantization_screen.json").read_text())
    hits = [r for r in x["results"] if r["method"] == f"scalar_lloyd_{bits}bit_rms"]
    if len(hits) != 1 or "codebook" not in hits[0]:
        raise KeyError(f"missing scalar_lloyd_{bits}bit_rms")
    return np.asarray(hits[0]["codebook"], dtype=np.float32)


def codec_scalar(rows: np.ndarray, bits: int) -> np.ndarray:
    centers = scalar_centers(bits)
    scales = bf16_round_np(np.sqrt(np.mean(rows * rows, axis=1) + 1e-20).astype(np.float32))
    norm = rows / scales.reshape(-1, 1)
    boundaries = (centers[:-1] + centers[1:]) * 0.5
    idx = np.searchsorted(boundaries, norm, side="right")
    return bf16_round_np(centers[idx] * scales.reshape(-1, 1)).astype(np.float32)


def codec_q8(rows: np.ndarray) -> np.ndarray:
    out = np.zeros_like(rows, dtype=np.float32)
    for b in range(4):
        xb = rows[:, b*32:(b+1)*32]
        amax = np.max(np.abs(xb), axis=1)
        d = (amax / 127.0).astype(np.float32)
        # encoding rounds through fp16 scale exactly like GGUF payload.
        d = fp16_from_bits(fp16_bits(d))
        idd = np.divide(1.0, d, out=np.zeros_like(d), where=d != 0)
        q = round_away(xb * idd[:, None]).clip(-127, 127)
        out[:, b*32:(b+1)*32] = q * d[:, None]
    return out.astype(np.float32)


def codec_q4(rows: np.ndarray) -> np.ndarray:
    out = np.zeros_like(rows, dtype=np.float32)
    for b in range(4):
        xb = rows[:, b*32:(b+1)*32]
        imax = np.argmax(np.abs(xb), axis=1)
        maxv = xb[np.arange(len(xb)), imax]
        d = (maxv / -8.0).astype(np.float32)
        d = fp16_from_bits(fp16_bits(d))
        idd = np.divide(1.0, d, out=np.zeros_like(d), where=d != 0)
        xi = np.minimum(15, np.floor(xb * idd[:, None] + 8.5)).clip(0, 15).astype(np.int16) - 8
        out[:, b*32:(b+1)*32] = xi.astype(np.float32) * d[:, None]
    return out.astype(np.float32)


def best_index_iq4nl_array(x: np.ndarray) -> np.ndarray:
    return (15 - np.sum(np.asarray(x)[..., None] < IQ4_MID, axis=-1)).astype(np.uint8)


def quantize_iq4nl_block_np(xb: np.ndarray, ntry: int = 7) -> tuple[float, np.ndarray]:
    if float(np.max(np.abs(xb))) < 1e-15:
        return 0.0, np.zeros(32, dtype=np.uint8)
    jmax = int(np.argmax(np.abs(xb)))
    maxv = float(xb[jmax])
    values = IQ4_VALUES.astype(np.float32)
    d0 = -maxv / float(values[0]) if ntry > 0 else maxv / float(values[0])
    nt = 2 * ntry + 2 if ntry >= 0 else 1
    idt = np.zeros(nt, dtype=np.float64)
    idt[0] = 1.0 / d0 if d0 else 0.0
    for t in range(1, nt):
        idt[t] = (t - 1 - ntry + float(values[0])) / maxv if maxv else 0.0
    z = xb.astype(np.float64)[None, :] * idt[:, None]
    qidx_lanes = best_index_iq4nl_array(z)
    q = values[qidx_lanes].astype(np.float64)
    weight = (xb.astype(np.float64) ** 2)[None, :]
    sqx = np.sum(weight * q * xb.astype(np.float64)[None, :], axis=1)
    sq2 = np.sum(weight * q * q, axis=1)
    d = sqx[0] / sq2[0] if sq2[0] > 0 else 0.0
    best = d * sqx[0]
    for t in range(1, nt):
        if sq2[t] > 0 and sqx[t] * sqx[t] > best * sq2[t]:
            d = sqx[t] / sq2[t]
            best = d * sqx[t]
    if ntry > 0:
        idd = 1.0 / d if d else 0.0
        qidx = best_index_iq4nl_array(xb.astype(np.float64) * idd)
    else:
        qidx = qidx_lanes[0]
    d = float(fp16_from_bits(fp16_bits(np.array([d], dtype=np.float32)))[0])
    return d, qidx


def codec_iq4(rows: np.ndarray) -> np.ndarray:
    out = np.zeros_like(rows, dtype=np.float32)
    for i in range(len(rows)):
        for b in range(4):
            xb = rows[i, b*32:(b+1)*32]
            d, qidx = quantize_iq4nl_block_np(xb, ntry=7)
            out[i, b*32:(b+1)*32] = IQ4_VALUES[qidx].astype(np.float32) * np.float32(d)
    return out


def rms_scale(x: np.ndarray) -> np.ndarray:
    return np.sqrt(np.sum(x * x, axis=1) / WIDTH) + 1e-20


def mahalanobis_assign(xb: np.ndarray, centers: np.ndarray, gb: np.ndarray) -> np.ndarray:
    xg = xb @ gb
    cg = centers @ gb
    d = np.sum(xg * xb, axis=1)[:, None] - 2.0 * xg @ centers.T + np.sum(cg * centers, axis=1)[None, :]
    return np.argmin(d, axis=1)


def initial_assign(y: np.ndarray, codebooks: np.ndarray, g: np.ndarray, block: int):
    nb = WIDTH // block
    q = np.zeros_like(y)
    assignment = np.zeros((len(y), nb), dtype=np.int32)
    for b in range(nb):
        sl = slice(b * block, (b + 1) * block)
        a = mahalanobis_assign(y[:, sl], codebooks[b].astype(np.float64), g[sl, sl])
        assignment[:, b] = a
        q[:, sl] = codebooks[b][a]
    return q, assignment


def exact_block_cd(y: np.ndarray, codebooks: np.ndarray, assignment: np.ndarray, g: np.ndarray, block: int, sweeps: int = 2):
    nb = WIDTH // block
    q = np.zeros_like(y)
    for b in range(nb):
        sl = slice(b * block, (b + 1) * block)
        q[:, sl] = codebooks[b][assignment[:, b]]
    cg_cache, quad_cache = [], []
    for b in range(nb):
        sl = slice(b * block, (b + 1) * block)
        c = codebooks[b].astype(np.float64)
        cgc = c @ g[sl, sl] @ c.T
        cg_cache.append(cgc)
        quad_cache.append(np.diag(cgc).copy())
    for _ in range(sweeps):
        r = q - y
        u = r @ g.T
        changes = 0
        for b in range(nb):
            sl = slice(b * block, (b + 1) * block)
            gb = g[sl, sl]
            c = codebooks[b].astype(np.float64)
            cur = q[:, sl]
            ub = u[:, sl]
            cgc = cg_cache[b]
            cur_idx = assignment[:, b]
            interaction = cgc[:, cur_idx].T
            score = ub @ c.T - interaction + 0.5 * quad_cache[b][None, :]
            best = np.argmin(score, axis=1)
            chosen = c[best]
            dd = chosen - cur
            delta = 2.0 * np.sum(dd * ub, axis=1) + np.sum((dd @ gb) * dd, axis=1)
            m = (best != cur_idx) & (delta < -TOL)
            if np.any(m):
                q[m, sl] = chosen[m]
                r[m, sl] += dd[m]
                u[m] += dd[m] @ g[sl, :]
                assignment[m, b] = best[m]
                changes += int(np.sum(m))
        if changes == 0:
            break
    return q, assignment


def exact_scale_index(x: np.ndarray, shape: np.ndarray, g: np.ndarray, cb: np.ndarray):
    x64 = x.astype(np.float64)
    shape32 = shape.astype(np.float32)
    vals = np.empty((len(x64), len(cb)), dtype=np.float64)
    gt = g.T
    for j, sc in enumerate(cb.astype(np.float32)):
        q = bf16_round_np(sc * shape32).astype(np.float64)
        r = q - x64
        vals[:, j] = np.sum((r @ gt) * r, axis=1)
    idx = np.argmin(vals, axis=1)
    return idx.astype(np.uint8), cb[idx].astype(np.float64)


def pvq17_encode(rows: np.ndarray, row_ids: np.ndarray) -> tuple[np.ndarray, dict]:
    cb = np.load(AGENT3 / "PLE_RC1_CODEBOOKS_BF16.npz")
    grams = np.load(AGENT3 / "PVQ_ENCODING_GRAM_BLOCKS.npz")
    heads, _locals = head_for_rows(row_ids)
    out = np.zeros_like(rows, dtype=np.float32)
    payload_diag = {"heads": {}, "total_rows": int(len(rows))}
    assignments_all = np.zeros((len(rows), 16), dtype=np.uint8)
    scale_idx_all = np.zeros(len(rows), dtype=np.uint8)
    for h in range(HEADS):
        sel = np.where(heads == h)[0]
        if not len(sel):
            continue
        x = rows[sel].astype(np.float64)
        cbits = cb[f"head{h}_shape_bf16_bits"]
        scbits = cb[f"head{h}_scale_bf16_bits"]
        codebooks = bf16_from_bits(cbits).astype(np.float32)
        scale_cb = bf16_from_bits(scbits).astype(np.float32)
        g = grams[f"head{h}_value_gram_f64"].astype(np.float64)
        sc0 = rms_scale(x)
        y = x / sc0[:, None]
        shape, assignment = initial_assign(y, codebooks.astype(np.float64), g, 8)
        shape, assignment = exact_block_cd(y, codebooks.astype(np.float64), assignment, g, 8, sweeps=2)
        scale_idx, scale = exact_scale_index(x, shape, g, scale_cb)
        q = bf16_round_np(scale.astype(np.float32).reshape(-1, 1) * shape.astype(np.float32)).astype(np.float32)
        out[sel] = q
        assignments_all[sel] = assignment.astype(np.uint8)
        scale_idx_all[sel] = scale_idx
        payload_diag["heads"][str(h)] = {"rows": int(len(sel)), "mean_scale": float(scale.mean())}
    return out, {"assignments_sha256": hashlib.sha256(assignments_all.tobytes()).hexdigest(), "scale_indices_sha256": hashlib.sha256(scale_idx_all.tobytes()).hexdigest(), **payload_diag}


def pack_indices(indices: np.ndarray, bits: int) -> bytes:
    idx = np.asarray(indices, dtype=np.uint8).reshape(-1)
    if bits == 8:
        return idx.tobytes()
    out = np.zeros((len(idx) * bits + 7) // 8, dtype=np.uint8)
    for pos, val in enumerate(idx):
        bitpos = pos * bits
        for bit in range(bits):
            if int(val) & (1 << bit):
                out[(bitpos + bit) // 8] |= np.uint8(1 << ((bitpos + bit) % 8))
    return out.tobytes()


def validate_pvq17_payloads(row_ids: np.ndarray, rows: np.ndarray) -> dict:
    # Re-encode the 128 committed test rows and compare PLENC1 payload bytes exactly.
    tv = np.load(AGENT3 / "PLE_RC1_TEST_VECTORS.npz")
    test_ids = tv["row_id"].astype(np.uint32)
    pos = {int(r): i for i, r in enumerate(row_ids)}
    # Test rows are not necessarily all in the corpus; load them directly.
    test_rows = load_rows(test_ids)
    q, diag = pvq17_encode(test_rows, test_ids)
    # Reproduce payload bytes by rerunning encoder internals is intentionally avoided here:
    # validate exact decoded bits instead against committed decoded vectors. Payload validation
    # is performed separately by comparing sparse-artifact rows that overlap the committed artifact.
    got_bits = bf16_bits(q)
    want = tv["decoded_bf16_bits"].astype(np.uint16)
    mismatches = int(np.sum(got_bits != want))
    return {"test_rows": int(len(test_ids)), "decoded_bit_mismatches": mismatches, "decoded_exact": mismatches == 0, "encoder_diagnostic": {"assignments_sha256": diag["assignments_sha256"], "scale_indices_sha256": diag["scale_indices_sha256"]}}


def write_replacement(path: Path, row_ids: np.ndarray, rows: np.ndarray):
    order = np.argsort(row_ids)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(struct.pack("<8sIIQ", b"PLEXR1\0\0", 1, WIDTH, len(row_ids)))
        for i in order:
            f.write(struct.pack("<I", int(row_ids[i])))
            f.write(np.asarray(rows[i], dtype="<f4").tobytes())


def read_header(path: Path):
    raw = path.read_bytes()[:32]
    magic, version, width, count = struct.unpack("<8sIIQ", raw[:24])
    return {"magic": magic.decode("ascii", "replace"), "version": version, "width": width, "count": count}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--codecs", default="bf16_exact,gguf_q8_0,gguf_q4_0,gguf_iq4_nl,scalar_lloyd4_rms,scalar_lloyd3_rms,scalar_lloyd2_rms,pvq17_m17")
    args = ap.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    outdir = DATA / "replacements"
    outdir.mkdir(parents=True, exist_ok=True)
    row_ids, meta = corpus_row_ids()
    rows = load_rows(row_ids)
    np.save(DATA / "eval_row_ids.npy", row_ids)
    manifest = {"schema": "qwen4boom.phase13.ple-replacements.v1", "created_at_unix": time.time(), **meta, "ple_gguf": str(PLE_GGUF), "ple_gguf_sha256": "7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49", "format": "PLEXR1 sorted u32 row_id + 128 float32 values", "codecs": {}}
    # Validate exact input extraction: conversion bits roundtrip must be exact.
    assert np.array_equal(bf16_bits(rows), bf16_bits(bf16_round_np(rows)))
    for codec in [x.strip() for x in args.codecs.split(",") if x.strip()]:
        t0 = time.perf_counter()
        if codec == "bf16_exact":
            q = rows.copy()
        elif codec == "gguf_q8_0":
            q = codec_q8(rows)
        elif codec == "gguf_q4_0":
            q = codec_q4(rows)
        elif codec == "gguf_iq4_nl":
            q = codec_iq4(rows)
        elif codec.startswith("scalar_lloyd"):
            bits = int(codec[len("scalar_lloyd")])
            q = codec_scalar(rows, bits)
        elif codec == "pvq17_m17":
            q, diag = pvq17_encode(rows, row_ids)
        else:
            raise KeyError(codec)
        path = outdir / f"{codec}.plexr1"
        write_replacement(path, row_ids, q.astype(np.float32))
        rel = np.linalg.norm(q - rows, axis=1) / np.maximum(np.linalg.norm(rows, axis=1), 1e-20)
        entry = {"file": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size, "rows": len(row_ids), "build_wall_s": time.perf_counter() - t0, "replacement_mean_relative_l2": float(rel.mean()), "replacement_p90_relative_l2": float(np.quantile(rel, 0.9)), "exact_input_control": bool(codec == "bf16_exact" and np.array_equal(q, rows))}
        if codec == "pvq17_m17":
            entry["encoder_diagnostic"] = diag
        manifest["codecs"][codec] = entry
    manifest["pvq17_committed_test_vector_validation"] = validate_pvq17_payloads(row_ids, rows)
    (DATA / "PLE_REPLACEMENT_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"event": "phase13_replacements_built", "rows": len(row_ids), "codecs": list(manifest["codecs"]), "pvq17_validation": manifest["pvq17_committed_test_vector_validation"]}, indent=2))


if __name__ == "__main__":
    main()
