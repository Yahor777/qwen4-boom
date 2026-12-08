#!/usr/bin/env python3
"""Phase 3 CPU-only random-access PLE compression study.

Uses real tokenizer lookup traces and HTTP range reads of selected BF16 rows.
This is a bounded offline compression screen: end-to-end NLL/KL require a full
runtime artifact and are reported separately rather than inferred here.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
import zstandard as zstd
from sklearn.cluster import MiniBatchKMeans
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))

from ngram_trace_analysis import PLE_HEAD_OFFSETS, PLE_HEAD_VOCAB_SIZES, ple_rows_for_tokens
from qwen4boom.hf_stream import HfStreamingCheckpoint, tensor_bytes_to_float32

REPO = "Qwen/Qwen4-35B-A3B"
REVISION = "e45bb9529f2e6c3f4c2c91984926a3e1619f296d"
CACHE = ROOT / "data" / "phase3_hf_cache"
SHARD_ROWS = 1_250_028
TOTAL_ROWS = 160_003_584
WIDTH = 128
ROW_BYTES = 256
SEED = 20261208

DOMAINS = {
    "math": "data/phase2b/math_2048.txt",
    "code_python": "data/phase2b/python_2048.txt",
    "code_javascript": "data/phase2b/javascript_2048.txt",
    "multilingual_polish": "data/phase2b/polish_2048.txt",
    "multilingual_russian": "data/phase2b/russian_2048.txt",
    "structured_json": "data/phase2b/json_tool_2048.txt",
}


def bf16_round(x: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(x, dtype=np.float32)
    bits = arr.view(np.uint32)
    rounded = ((bits + 0x8000) >> 16).astype(np.uint32) << 16
    return rounded.view(np.float32)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def head_of_rows(rows: np.ndarray) -> np.ndarray:
    return np.searchsorted(np.array(PLE_HEAD_OFFSETS, dtype=np.int64), rows, side="right") - 1


def trace_domains() -> dict:
    tokenizer = Tokenizer.from_file(str(CACHE / "small" / "tokenizer-compat" / "tokenizer.json"))
    out = {}
    for domain, rel in DOMAINS.items():
        text = (ROOT / rel).read_text(encoding="utf-8")
        mid = len(text) // 2
        out[domain] = {}
        for split, part in [("calibration", text[:mid]), ("heldout", text[mid:])]:
            ids = tokenizer.encode(part, add_special_tokens=False).ids
            rows, _ = ple_rows_for_tokens(ids)
            flat = rows.reshape(-1).astype(np.int64)
            uniq, counts = np.unique(flat, return_counts=True)
            out[domain][split] = {
                "tokens": len(ids),
                "unique_rows": len(uniq),
                "row_ids": uniq,
                "counts": counts.astype(np.int32),
                "positions": rows.shape[0],
            }
    return out


def add_counts(dst: dict[int, int], ids: np.ndarray, counts: np.ndarray) -> None:
    for r, c in zip(ids.tolist(), counts.tolist()):
        dst[int(r)] = dst.get(int(r), 0) + int(c)


def choose_rows(traces: dict, fit_rows: int, eval_per_domain: int) -> tuple[np.ndarray, np.ndarray, dict]:
    rng = np.random.default_rng(SEED)
    calib_ids = sorted({int(r) for d in traces.values() for r in d["calibration"]["row_ids"].tolist()})
    fit = np.sort(rng.choice(np.array(calib_ids, dtype=np.int64), size=min(fit_rows, len(calib_ids)), replace=False))
    eval_parts = []
    domain_sample = {}
    for domain, d in traces.items():
        ids = d["heldout"]["row_ids"]
        take = min(eval_per_domain, len(ids))
        sel = np.sort(rng.choice(ids, size=take, replace=False))
        eval_parts.append(sel)
        domain_sample[domain] = sel
    eval_ids = np.sort(np.unique(np.concatenate(eval_parts)))
    counts = {"calibration": {}, "heldout": {}, "domains": {}}
    for d in traces.values():
        add_counts(counts["calibration"], d["calibration"]["row_ids"], d["calibration"]["counts"])
        add_counts(counts["heldout"], d["heldout"]["row_ids"], d["heldout"]["counts"])
    for domain, d in traces.items():
        h = {}
        add_counts(h, d["heldout"]["row_ids"], d["heldout"]["counts"])
        counts["domains"][domain] = h
    meta = {
        "calibration_unique_rows": len(calib_ids),
        "heldout_union_unique_rows": len({int(r) for d in traces.values() for r in d["heldout"]["row_ids"].tolist()}),
        "fit_rows": len(fit),
        "eval_rows": len(eval_ids),
        "domain_eval_rows": {k: len(v) for k, v in domain_sample.items()},
        "counts": counts,
        "domain_sample": domain_sample,
    }
    return fit, eval_ids, meta


def row_tensor_name(row: int) -> tuple[str, int]:
    shard = row // SHARD_ROWS
    local = row % SHARD_ROWS
    return f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{shard}.weight", local


def fetch_rows(ids: np.ndarray, workers: int = 64) -> np.ndarray:
    cache_path = CACHE / "phase3_row_cache.npz"
    cached_ids = np.empty(0, dtype=np.int64)
    cached = np.empty((0, WIDTH), dtype=np.uint16)
    if cache_path.exists():
        z = np.load(cache_path)
        cached_ids, cached = z["ids"], z["u16"]
    pos = {int(r): i for i, r in enumerate(cached_ids.tolist())}
    missing = [int(r) for r in ids.tolist() if int(r) not in pos]
    if missing:
        ck = HfStreamingCheckpoint(REPO, revision=REVISION, cache_dir=CACHE, timeout=30)
        tensor_info = ck.tensors()
        # Resolve each safetensors file once, then send row ranges directly to the
        # CDN URL.  Thousands of requests to the Hugging Face /resolve endpoint
        # otherwise trigger HTTP 429 even though the payload is only 512 bytes.
        resolved = {}
        for row in missing:
            name, _ = row_tensor_name(row)
            fn = tensor_info[name].file
            if fn not in resolved:
                url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{fn}"
                last_exc = None
                for attempt in range(8):
                    try:
                        rr = requests.head(url, allow_redirects=True, timeout=30)
                        rr.raise_for_status()
                        resolved[fn] = rr.url
                        break
                    except Exception as exc:
                        last_exc = exc
                        time.sleep(8.0 * (attempt + 1))
                else:
                    raise RuntimeError(f"failed to resolve {fn}: {last_exc}")

        def one(row: int) -> tuple[int, np.ndarray]:
            name, local = row_tensor_name(row)
            info = tensor_info[name]
            row_bytes = WIDTH * info.itemsize
            absolute = info.data_start_absolute + local * row_bytes
            url = resolved[info.file]
            last = None
            for attempt in range(8):
                try:
                    rr = requests.get(url, headers={"Range": f"bytes={absolute}-{absolute + row_bytes - 1}"}, timeout=30)
                    if rr.status_code == 429:
                        time.sleep(2.0 * (attempt + 1))
                        continue
                    rr.raise_for_status()
                    if len(rr.content) != row_bytes:
                        raise IOError(f"short row fetch: {len(rr.content)}")
                    return row, np.frombuffer(rr.content, dtype="<u2").copy()
                except Exception as exc:
                    last = exc
                    time.sleep(1.0 + attempt)
            raise RuntimeError(f"row {row} fetch failed: {last}")

        t0 = time.time()
        fetched_count = 0
        # Incremental batches preserve progress if a network failure occurs.
        for st in range(0, len(missing), 2048):
            batch = missing[st:st + 2048]
            with ThreadPoolExecutor(max_workers=workers) as ex:
                fetched = list(ex.map(one, batch))
            add_ids = np.array([r for r, _ in fetched], dtype=np.int64)
            add = np.stack([x for _, x in fetched]).astype(np.uint16)
            cached_ids = np.concatenate([cached_ids, add_ids])
            cached = np.concatenate([cached, add], axis=0)
            fetched_count += len(batch)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache_path, ids=cached_ids, u16=cached)
        print(json.dumps({"fetched_rows": fetched_count, "fetch_seconds": time.time() - t0}), flush=True)
    pos = {int(r): i for i, r in enumerate(cached_ids.tolist())}
    idx = np.array([pos[int(r)] for r in ids.tolist()], dtype=np.int64)
    return cached[idx].copy()


def nearest(x: np.ndarray, centers: np.ndarray) -> np.ndarray:
    out = np.empty(len(x), dtype=np.int32)
    centers32 = centers.astype(np.float32, copy=False)
    c2 = (centers32 * centers32).sum(axis=1)
    for st in range(0, len(x), 512):
        xb = x[st:st + 512].astype(np.float32, copy=False)
        d = xb @ centers32.T
        d *= -2.0
        d += c2[None, :]
        d += (xb * xb).sum(axis=1)[:, None]
        out[st:st + len(xb)] = d.argmin(axis=1)
    return out


def kmeans(x: np.ndarray, k: int, seed: int) -> np.ndarray:
    km = MiniBatchKMeans(
        n_clusters=k,
        random_state=seed,
        batch_size=min(2048, len(x)),
        max_iter=160,
        n_init=2,
        reassignment_ratio=0.01,
    ).fit(x)
    return bf16_round(km.cluster_centers_.astype(np.float32))


class PQ:
    def __init__(self, subdim: int, k: int):
        self.subdim = subdim
        self.k = k
        self.parts = WIDTH // subdim
        self.centers: list[np.ndarray] = []

    def fit(self, x: np.ndarray, seed: int) -> "PQ":
        self.centers = []
        for p in range(self.parts):
            part = x[:, p * self.subdim:(p + 1) * self.subdim]
            self.centers.append(kmeans(part, self.k, seed + 31 * p))
        return self

    def encode(self, x: np.ndarray) -> np.ndarray:
        idx = np.empty((len(x), self.parts), dtype=np.uint8 if self.k <= 256 else np.uint16)
        for p, c in enumerate(self.centers):
            idx[:, p] = nearest(x[:, p * self.subdim:(p + 1) * self.subdim], c)
        return idx

    def decode(self, idx: np.ndarray) -> np.ndarray:
        rec = np.empty((len(idx), WIDTH), dtype=np.float32)
        for p, c in enumerate(self.centers):
            rec[:, p * self.subdim:(p + 1) * self.subdim] = c[idx[:, p]]
        return bf16_round(rec)

    @property
    def codebook_bytes(self) -> int:
        return int(sum(c.size for c in self.centers) * 2)


def pack_fixed_bits_le(values: np.ndarray, bits: int) -> bytes:
    """Pack one row of unsigned indices in little-endian fixed-width bit order."""
    values = np.asarray(values, dtype=np.uint64).reshape(-1)
    out = bytearray((len(values) * bits + 7) // 8)
    for pos, value in enumerate(values):
        bit = pos * bits
        v = int(value)
        for j in range(bits):
            if (v >> j) & 1:
                out[(bit + j) // 8] |= 1 << ((bit + j) % 8)
    return bytes(out)


def unpack_fixed_bits_le(data: bytes, count: int, bits: int) -> np.ndarray:
    out = np.zeros(count, dtype=np.uint32)
    for pos in range(count):
        bit = pos * bits
        value = 0
        for j in range(bits):
            value |= ((data[(bit + j) // 8] >> ((bit + j) % 8)) & 1) << j
        out[pos] = value
    return out


def rms_scale(x: np.ndarray) -> np.ndarray:
    return bf16_round(np.sqrt(np.mean(x * x, axis=1) + 1e-20)).astype(np.float32)


def fit_rvq(x: np.ndarray, stages: int, k: int, seed: int) -> list[np.ndarray]:
    centers = []
    residual = x.copy()
    for s in range(stages):
        c = kmeans(residual, k, seed + 1000 * s)
        centers.append(c)
        residual = bf16_round(residual - c[nearest(residual, c)])
    return centers


def encode_rvq(x: np.ndarray, centers: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    residual = x.copy()
    rec = np.zeros_like(x)
    indices = []
    for c in centers:
        idx = nearest(residual, c)
        add = c[idx]
        rec = bf16_round(rec + add)
        residual = bf16_round(residual - add)
        indices.append(idx)
    max_k = max(len(c) for c in centers)
    dtype = np.uint8 if max_k <= 256 else np.uint16 if max_k <= 65536 else np.uint32
    return np.stack(indices, axis=1).astype(dtype), bf16_round(rec)


def entropy_block_bytes(data: bytes, rows: int, bytes_per_row: int, rows_per_block: int, level: int = 19) -> tuple[float, float]:
    cctx = zstd.ZstdCompressor(level=level)
    total = 0
    raw = 0
    for st in range(0, rows, rows_per_block):
        chunk = data[st * bytes_per_row:min(rows, st + rows_per_block) * bytes_per_row]
        if not chunk:
            continue
        total += len(cctx.compress(chunk))
        raw += len(chunk)
    per_row = total / rows + 8 / rows_per_block
    return float(per_row), float(total / max(raw, 1))


def entropy_bits_columns(idx: np.ndarray, k: int) -> float:
    total = 0.0
    for col in range(idx.shape[1]):
        counts = np.bincount(idx[:, col], minlength=k).astype(np.float64)
        p = counts[counts > 0] / counts.sum()
        total += float(-(p * np.log2(p)).sum())
    return total


def load_projections() -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    cache_path = CACHE / "phase3_projections.npz"
    if cache_path.exists():
        z = np.load(cache_path)
        proj = z["proj"]
    else:
        ck = HfStreamingCheckpoint(REPO, revision=REVISION, cache_dir=CACHE, timeout=60)
        arrays = []
        for name in [
            "model.language_model.layers.1.ple.key_proj.weight",
            "model.language_model.layers.1.ple.value_proj.weight",
        ]:
            info = ck.tensors()[name]
            arrays.append(tensor_bytes_to_float32(ck.read_tensor(name, max_bytes=64 * 1024 * 1024), info.dtype).reshape(info.shape))
        proj = np.concatenate(arrays, axis=0).astype(np.float32)
        np.savez(cache_path, proj=proj)
    hs, chol, inv = [], [], []
    for h in range(16):
        ps = proj[:, h * WIDTH:(h + 1) * WIDTH]
        hh = (ps.T @ ps).astype(np.float32)
        scale = float(np.mean(np.diag(hh)))
        hh = hh / max(scale, 1e-20)
        hh = hh + np.eye(WIDTH, dtype=np.float32) * 1e-3
        ll = np.linalg.cholesky(hh).astype(np.float32)
        hs.append(hh)
        chol.append(ll)
        inv.append(np.linalg.inv(ll).astype(np.float32))
    return proj, hs, chol, inv


def weighted_metrics(rows: np.ndarray, recon: np.ndarray, ids: np.ndarray, counts_lookup: dict, domain_counts: dict, proj: np.ndarray, hs: list[np.ndarray]) -> dict:
    heads = head_of_rows(ids)
    d = bf16_round(recon - rows)
    rel = np.linalg.norm(d, axis=1) / (np.linalg.norm(rows, axis=1) + 1e-20)
    wrel = np.empty(len(rows), dtype=np.float32)
    prel = np.empty(len(rows), dtype=np.float32)
    for h in range(16):
        ix = np.where(heads == h)[0]
        if not len(ix):
            continue
        dd = d[ix]
        rr = rows[ix]
        hh = hs[h]
        wd = np.sum((dd @ hh) * dd, axis=1)
        wr = np.sum((rr @ hh) * rr, axis=1)
        wrel[ix] = np.sqrt(np.maximum(wd, 0) / (wr + 1e-20))
        ps = proj[:, h * WIDTH:(h + 1) * WIDTH]
        a = rr @ ps.T
        b = recon[ix] @ ps.T
        prel[ix] = np.linalg.norm(b - a, axis=1) / (np.linalg.norm(a, axis=1) + 1e-20)
    freq = np.array([counts_lookup["heldout"].get(int(r), 0) for r in ids], dtype=np.float32)
    calfreq = np.array([counts_lookup["calibration"].get(int(r), 0) for r in ids], dtype=np.float32)
    def wavg(x: np.ndarray, w: np.ndarray) -> float:
        return float(np.average(x, weights=w)) if w.sum() else float("nan")
    out = {
        "relative_l2_mean": float(rel.mean()),
        "relative_l2_p90": float(np.percentile(rel, 90)),
        "weighted_relative_mean": float(wrel.mean()),
        "weighted_relative_p90": float(np.percentile(wrel, 90)),
        "projection_relative_mean": float(prel.mean()),
        "projection_relative_p90": float(np.percentile(prel, 90)),
        "frequency_weighted_relative": wavg(rel, freq),
        "frequency_weighted_projection": wavg(prel, freq),
        "cold_unseen_calibration_rel_mean": float(rel[calfreq == 0].mean()) if np.any(calfreq == 0) else float("nan"),
        "hot_calibration_rel_mean": float(rel[calfreq > 0].mean()) if np.any(calfreq > 0) else float("nan"),
        "eval_rows": int(len(rows)),
    }
    for domain, lookup in domain_counts.items():
        w = np.array([lookup.get(int(r), 0) for r in ids], dtype=np.float32)
        out[f"domain_{domain}_projerr"] = wavg(prel, w)
        out[f"domain_{domain}_cover_rows"] = int((w > 0).sum())
    return out


def evaluate_method(name: str, family: str, rows: np.ndarray, recon: np.ndarray, ids: np.ndarray, counts_lookup: dict, domain_counts: dict, proj: np.ndarray, hs: list[np.ndarray], bytes_per_row: float, codebook_bytes: int, residual_bytes_per_row: float, access: str, notes: str) -> dict:
    m = weighted_metrics(rows, recon, ids, counts_lookup, domain_counts, proj, hs)
    total = bytes_per_row * TOTAL_ROWS + codebook_bytes
    return {
        "method": name,
        "family": family,
        "bytes_per_row": float(bytes_per_row),
        "total_bytes": float(total),
        "total_gib": float(total / 2**30),
        "compression_vs_bf16": float(ROW_BYTES / bytes_per_row),
        "codebook_bytes": int(codebook_bytes),
        "residual_bytes_per_row": float(residual_bytes_per_row),
        "random_access_model": access,
        "notes": notes,
        **m,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit-rows", type=int, default=12288)
    ap.add_argument("--eval-per-domain", type=int, default=1536)
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "phase3" / "cpu2"))
    args = ap.parse_args()
    t0 = time.time()
    outdir = Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    traces = trace_domains()
    fit_ids, eval_ids, meta = choose_rows(traces, args.fit_rows, args.eval_per_domain)
    all_ids = np.sort(np.unique(np.concatenate([fit_ids, eval_ids])))
    u16 = fetch_rows(all_ids)
    lookup_pos = {int(r): i for i, r in enumerate(all_ids.tolist())}
    fit_u16 = u16[[lookup_pos[int(r)] for r in fit_ids.tolist()]]
    eval_u16 = u16[[lookup_pos[int(r)] for r in eval_ids.tolist()]]
    fit_rows = bf16_u16_to_f32(fit_u16).reshape(len(fit_ids), WIDTH).copy()
    ev = bf16_u16_to_f32(eval_u16).reshape(len(eval_ids), WIDTH).copy()

    proj, hs, chol, inv = load_projections()
    counts_lookup = meta["counts"]
    domain_counts = counts_lookup["domains"]
    records = []
    encoded = {}

    def add(name, family, recon, bpr, cb, residual=0.0, access="fixed_offset_direct_row", notes=""):
        records.append(evaluate_method(name, family, ev, bf16_round(recon), eval_ids, counts_lookup, domain_counts, proj, hs, bpr, cb, residual, access, notes))

    add("bf16_exact", "exact baseline", ev, 256.0, 0, notes="точная исходная таблица BF16")

    # PQ family, with and without per-row RMS scaling.
    pqs = {}
    for subdim in (8, 4):
        pq = PQ(subdim, 256).fit(fit_rows, SEED + subdim)
        idx = pq.encode(ev)
        rec = pq.decode(idx)
        bpr = WIDTH / subdim
        name = f"pq{subdim}_k256"
        encoded[name] = {"idx": idx, "pq": pq}
        add(name, "product quantization", rec, bpr, pq.codebook_bytes, notes="u8 code на субвектор; fixed offset")
        pqs[subdim] = (pq, idx, rec)

        fs = rms_scale(fit_rows).reshape(-1, 1)
        fitn = fit_rows / fs
        pqs_scaled = PQ(subdim, 256).fit(fitn, SEED + 100 + subdim)
        es = rms_scale(ev).reshape(-1, 1)
        idxs = pqs_scaled.encode(ev / es)
        recs = pqs_scaled.decode(idxs) * es
        name = f"scaled_pq{subdim}_k256"
        encoded[name] = {"idx": idxs, "pq": pqs_scaled, "scale": es.reshape(-1)}
        add(name, "scaled product quantization", recs, bpr + 2, pqs_scaled.codebook_bytes, notes="BF16 RMS scale на строку")

    # Full-row VQ probes duplicate/similar-row structure.
    for k in (256, 1024):
        if len(fit_rows) < k:
            continue
        c = kmeans(fit_rows, k, SEED + 300 + k)
        idx = nearest(ev, c)
        rec = c[idx]
        bits = math.ceil(math.log2(k))
        bpr = bits / 8
        add(f"rowvq_k{k}", "joint row/vector quantization", rec, bpr, int(c.size * 2), access="fixed_bit_offset_direct_row", notes="один centroid целой строки; проверка похожих строк")
        encoded[f"rowvq_k{k}"] = {"idx": idx, "centers": c}

    # Residual vector quantization and scaled multi-stage variant.
    rvqs = {}
    for stages in (2, 4, 8):
        centers = fit_rvq(fit_rows, stages, 256, SEED + 500 + stages)
        idx, rec = encode_rvq(ev, centers)
        add(f"rvq{stages}_k256", "residual vector quantization", rec, float(stages), len(centers) * 256 * WIDTH * 2, notes=f"{stages} residual stages")
        rvqs[stages] = (centers, idx, rec)

    for stages in (2, 4):
        fs = rms_scale(fit_rows).reshape(-1, 1)
        centers = fit_rvq(fit_rows / fs, stages, 256, SEED + 700 + stages)
        es = rms_scale(ev).reshape(-1, 1)
        idx, recn = encode_rvq(ev / es, centers)
        rec = recn * es
        add(f"scaled_rvq{stages}_k256", "scaled residual vector quantization", rec, float(stages + 2), len(centers) * 256 * WIDTH * 2, notes="RMS scale + residual stages")
        encoded[f"scaled_rvq{stages}_k256"] = {"idx": idx, "scale": es.reshape(-1), "centers": centers}
        rvqs[f"scaled{stages}"] = (centers, idx, rec)

    # Sensitivity-whitened PQ. This is the principled new variant: quantize in
    # coordinates where the measured key/value projection Gram matrix is Euclidean.
    fit_heads = head_of_rows(fit_ids)
    ev_heads = head_of_rows(eval_ids)
    fit_w = np.empty_like(fit_rows)
    ev_w = np.empty_like(ev)
    for h in range(16):
        fi = np.where(fit_heads == h)[0]
        ei = np.where(ev_heads == h)[0]
        if len(fi):
            fit_w[fi] = fit_rows[fi] @ chol[h]
        if len(ei):
            ev_w[ei] = ev[ei] @ chol[h]
    sens_pq = PQ(8, 256).fit(fit_w, SEED + 900)
    sens_idx = sens_pq.encode(ev_w)
    sens_z = sens_pq.decode(sens_idx)
    sens_rec = np.empty_like(ev)
    for h in range(16):
        ei = np.where(ev_heads == h)[0]
        if len(ei):
            sens_rec[ei] = sens_z[ei] @ inv[h]
    add("sensitivity_pq8_k256", "sensitivity-whitened PQ", sens_rec, 16.0, sens_pq.codebook_bytes + 16 * WIDTH * WIDTH * 4 * 2, access="fixed_offset_plus_head_matrix_decode", notes="PQ в координатах whitening по key/value projection Gram")
    encoded["sensitivity_pq8_k256"] = {"idx": sens_idx}

    # Sparse fixed-k residual correction over two bases.
    bases = {
        "scaled_pq8": encoded["scaled_pq8_k256"],
    }
    # reconstruct bases exactly as above
    pq = encoded["scaled_pq8_k256"]["pq"]
    base_pq_rec = pq.decode(encoded["scaled_pq8_k256"]["idx"]) * encoded["scaled_pq8_k256"]["scale"].reshape(-1, 1)
    pq4 = encoded["scaled_pq4_k256"]["pq"]
    base_pq4_rec = pq4.decode(encoded["scaled_pq4_k256"]["idx"]) * encoded["scaled_pq4_k256"]["scale"].reshape(-1, 1)
    for label, base_rec, base_bpr in [
        ("scaled_pq8", base_pq_rec, 18.0),
        ("scaled_pq4", base_pq4_rec, 34.0),
        ("scaled_rvq4", rvqs["scaled4"][2], 6.0),
    ]:
        residual = bf16_round(ev - base_rec)
        for kcorr in (4, 8, 16):
            if label in ("scaled_pq8", "scaled_pq4") and kcorr == 16:
                continue
            part = np.argpartition(-np.abs(residual), kcorr, axis=1)[:, :kcorr]
            rec = base_rec.copy()
            for j in range(kcorr):
                ii = part[:, j]
                vals = bf16_round(residual[np.arange(len(ev)), ii])
                rec[np.arange(len(ev)), ii] = bf16_round(rec[np.arange(len(ev)), ii] + vals)
            extra = 3 * kcorr
            base_cb = 65536 if label.startswith("scaled_pq") else 4 * 256 * WIDTH * 2
            add(f"{label}_sparse{kcorr}", "sparse residual correction hybrid", rec, base_bpr + extra, base_cb, residual=extra, notes=f"fixed top-{kcorr} residual entries: u8 coordinate + BF16 value")

    # Adaptive precision. Physical random access needs a row directory; accounted as 4.25 bytes/row.
    # Compare frequency and sensitivity-energy importance at 10% high-precision rows.
    calfreq = np.array([counts_lookup["calibration"].get(int(r), 0) for r in eval_ids], dtype=np.float32)
    energy = np.empty(len(ev), dtype=np.float32)
    for h in range(16):
        ix = np.where(ev_heads == h)[0]
        if len(ix):
            energy[ix] = np.sqrt(np.maximum(np.sum((ev[ix] @ hs[h]) * ev[ix], axis=1), 0))
    high = encoded["scaled_pq4_k256"]
    hpq = high["pq"]
    high_rec = hpq.decode(high["idx"]) * high["scale"].reshape(-1, 1)
    low_centers = encoded["scaled_rvq2_k256"]["centers"]
    low_rec = rvqs["scaled2"][2]
    nhot = max(1, int(round(0.10 * len(ev))))
    for label, score in [("frequency", calfreq), ("sensitivity_energy", energy)]:
        order = np.argsort(-score, kind="stable")
        hotmask = np.zeros(len(ev), dtype=bool)
        hotmask[order[:nhot]] = True
        rec = low_rec.copy()
        rec[hotmask] = high_rec[hotmask]
        bpr = 4.25 + 0.10 * 34.0 + 0.90 * 4.0
        add(f"adaptive_{label}_hot10", "adaptive precision by row importance", rec, bpr, 0, access="row_directory_plus_variable_length_partition", notes="10% rows high precision; 4-byte offset + 2-bit type directory accounted")

    # Entropy-coded variants. Quality identical to the underlying quantization; storage is measured empirically.
    pq8idx = encoded["pq8_k256"]["idx"].astype(np.uint8)
    pq8perrow, pq8ratio = entropy_block_bytes(pq8idx.tobytes(), len(ev), 16, 256)
    add("entropy_pq8_k256", "entropy-coded PQ", pqs[8][2], pq8perrow, encoded["pq8_k256"]["pq"].codebook_bytes, access="compressed_block_random_access_256rows", notes=f"zstd level19 measured on eval sample; independent entropy={entropy_bits_columns(pq8idx,256):.2f} bits/row")
    spqidx = encoded["scaled_pq8_k256"]["idx"].astype(np.uint8)
    spqcomp, _ = entropy_block_bytes(spqidx.tobytes(), len(ev), 16, 256)
    spqrec = encoded["scaled_pq8_k256"]["pq"].decode(spqidx) * encoded["scaled_pq8_k256"]["scale"].reshape(-1, 1)
    add("entropy_scaled_pq8_k256", "entropy-coded scaled PQ", spqrec, spqcomp + 2.0, encoded["scaled_pq8_k256"]["pq"].codebook_bytes, access="compressed_block_random_access_256rows", notes="entropy-coded indices plus uncompressed BF16 row scales")

    raw_bf16 = eval_u16.reshape(len(eval_ids), WIDTH).astype("<u2").tobytes()
    zperrow, zratio = entropy_block_bytes(raw_bf16, len(ev), ROW_BYTES, 64)
    add("zstd_bf16_exact_block64", "exact entropy coding", ev, zperrow, 0, access="compressed_block_random_access_64rows", notes=f"lossless zstd level19; compressed/raw ratio {zratio:.4f}")

    # Serialize trained codec state needed by optional end-to-end patch evaluation.
    with (outdir / "ple_codec_state.pkl").open("wb") as f:
        pickle.dump({"encoded": encoded, "rvqs": rvqs, "fit_ids": fit_ids, "eval_ids": eval_ids}, f)

    # Serialize results.
    fieldnames = sorted({k for r in records for k in r})
    with (outdir / "ple_compression_results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        w.writerows(records)

    duplicate_count = int(len(ev) - len(np.unique(eval_u16.reshape(len(eval_ids), -1), axis=0)))
    norms = np.linalg.norm(ev, axis=1)
    sample_nn = []
    rng = np.random.default_rng(SEED)
    for ii in rng.choice(len(ev), min(512, len(ev)), replace=False):
        dist = np.linalg.norm(ev - ev[int(ii)], axis=1) / (norms + 1e-20)
        dist[int(ii)] = np.inf
        sample_nn.append(float(dist.min() / (np.linalg.norm(ev[int(ii)]) / (norms.mean() + 1e-20) + 1e-20)))
    summary = {
        "wall_time_s": time.time() - t0,
        "checkpoint_revision": REVISION,
        "structure": {
            "shards": 128,
            "rows_per_shard": SHARD_ROWS,
            "total_rows": TOTAL_ROWS,
            "width": WIDTH,
            "dtype": "BF16",
            "row_bytes": ROW_BYTES,
        },
        "trace_meta": {k: v for k, v in meta.items() if k not in ("counts", "domain_sample")},
        "exact_duplicate_rows_in_eval": duplicate_count,
        "eval_overlap_calibration_fraction": float(np.mean(calfreq > 0)),
        "entropy": {
            "pq8_measured_bytes_per_row": pq8perrow,
            "pq8_zstd_ratio": pq8ratio,
            "bf16_exact_measured_bytes_per_row": zperrow,
            "bf16_zstd_ratio": zratio,
        },
        "records": records,
    }
    (outdir / "ple_compression_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"records": len(records), "wall_time_s": summary["wall_time_s"], "out": str(outdir)}, indent=2))


if __name__ == "__main__":
    main()
