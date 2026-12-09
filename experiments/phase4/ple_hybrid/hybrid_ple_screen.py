#!/usr/bin/env python3
"""Bounded Phase 4 screen for exact-row + sparse-reference hybrid PLE compression.

Uses real tokenizer traces and HTTP range reads of pinned BF16 safetensors.  The
screen is calibration-fitted and heldout-evaluated; it is not end-to-end model
validation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[3]
import sys
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))

from ngram_trace_analysis import PLE_HEAD_OFFSETS, ple_rows_for_tokens
from qwen4boom.hf_stream import HfStreamingCheckpoint, tensor_bytes_to_float32

REPO = "Qwen/Qwen4-35B-A3B"
REVISION = "e45bb9529f2e6c3f4c2c91984926a3e1619f296d"
CACHE = ROOT / "data" / "phase4_hf_cache"
TOTAL_ROWS = 160_003_584
SHARD_ROWS = 1_250_028
WIDTH = 128
ROW_BYTES = 256
SEED = 20261209
HEADER_BYTES = 64
EXACT_BITMAP_BYTES = (TOTAL_ROWS + 7) // 8
BLOCK_RANK_ENTRIES = (TOTAL_ROWS + 4095) // 4096
BLOCK_RANK_BYTES = BLOCK_RANK_ENTRIES * 4

DOMAINS = {
    "english": None,
    "multilingual_russian": "data/phase2b/russian_2048.txt",
    "multilingual_polish": "data/phase2b/polish_2048.txt",
    "math": "data/phase2b/math_2048.txt",
    "code_python": "data/phase2b/python_2048.txt",
    "code_javascript": "data/phase2b/javascript_2048.txt",
    "structured_json": "data/phase2b/json_tool_2048.txt",
}
WIKITEXT_URL = "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def bf16_round(x: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(x, dtype=np.float32)
    bits = arr.view(np.uint32)
    return (((bits + 0x8000) >> 16).astype(np.uint32) << 16).view(np.float32)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def head_of_rows(rows: np.ndarray) -> np.ndarray:
    return np.searchsorted(np.array(PLE_HEAD_OFFSETS, dtype=np.int64), rows, side="right") - 1


def row_tensor_name(row: int) -> tuple[str, int]:
    shard = row // SHARD_ROWS
    local = row % SHARD_ROWS
    return f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{shard}.weight", local


def resolve_shard_urls(ck: HfStreamingCheckpoint, tensor_info: dict) -> dict[str, str]:
    resolved = {}
    for shard in range(128):
        name, _ = row_tensor_name(shard * SHARD_ROWS)
        fn = tensor_info[name].file
        if fn in resolved:
            continue
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{fn}"
        last_exc = None
        for attempt in range(6):
            try:
                rr = requests.head(url, allow_redirects=True, timeout=30)
                rr.raise_for_status()
                resolved[fn] = rr.url
                break
            except Exception as exc:
                last_exc = exc
                time.sleep(2.0 * (attempt + 1))
        else:
            raise RuntimeError(f"failed to resolve {fn}: {last_exc}")
    return resolved


def fetch_rows(ids: np.ndarray, workers: int = 48) -> np.ndarray:
    """Fetch row ids as uint16 BF16 words, with an incremental npz cache."""
    cache_path = CACHE / "row_cache.npz"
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
        resolved = resolve_shard_urls(ck, tensor_info)

        def one(row: int) -> tuple[int, np.ndarray]:
            name, local = row_tensor_name(row)
            info = tensor_info[name]
            absolute = info.data_start_absolute + local * ROW_BYTES
            url = resolved[info.file]
            last = None
            for attempt in range(8):
                try:
                    rr = requests.get(url, headers={"Range": f"bytes={absolute}-{absolute + ROW_BYTES - 1}"}, timeout=30)
                    if rr.status_code == 429:
                        time.sleep(2.0 * (attempt + 1))
                        continue
                    rr.raise_for_status()
                    if len(rr.content) != ROW_BYTES:
                        raise IOError(f"short row fetch: {len(rr.content)}")
                    return row, np.frombuffer(rr.content, dtype="<u2").copy()
                except Exception as exc:
                    last = exc
                    time.sleep(0.5 + attempt)
            raise RuntimeError(f"row {row} fetch failed: {last}")

        t0 = time.time()
        fetched_count = 0
        for st in range(0, len(missing), 1024):
            batch = missing[st:st + 1024]
            with ThreadPoolExecutor(max_workers=workers) as ex:
                fetched = list(ex.map(one, batch))
            add_ids = np.array([r for r, _ in fetched], dtype=np.int64)
            add = np.stack([x for _, x in fetched]).astype(np.uint16)
            cached_ids = np.concatenate([cached_ids, add_ids])
            cached = np.concatenate([cached, add], axis=0)
            fetched_count += len(batch)
            CACHE.mkdir(parents=True, exist_ok=True)
            np.savez(cache_path, ids=cached_ids, u16=cached)
        print(json.dumps({"fetched_rows": fetched_count, "fetch_seconds": time.time() - t0}), flush=True)
    pos = {int(r): i for i, r in enumerate(cached_ids.tolist())}
    idx = np.array([pos[int(r)] for r in ids.tolist()], dtype=np.int64)
    return cached[idx].copy()


def fetch_reference_blocks(blocks: int, rows_per_block: int, workers: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Fetch deterministic contiguous row blocks with few HTTP requests."""
    cache_path = CACHE / f"reference_blocks_{blocks}x{rows_per_block}.npz"
    if cache_path.exists():
        z = np.load(cache_path)
        return z["ids"].astype(np.int64), z["u16"].astype(np.uint16)
    rng = np.random.default_rng(SEED + 17)
    specs = []
    for _ in range(blocks):
        shard = int(rng.integers(0, 128))
        start = int(rng.integers(0, SHARD_ROWS - rows_per_block))
        specs.append((shard, start))
    specs = sorted(set(specs))
    ck = HfStreamingCheckpoint(REPO, revision=REVISION, cache_dir=CACHE, timeout=60)
    tensor_info = ck.tensors()
    resolved = resolve_shard_urls(ck, tensor_info)

    def one(spec: tuple[int, int]) -> tuple[int, int, bytes]:
        shard, start = spec
        row = shard * SHARD_ROWS + start
        name, local = row_tensor_name(row)
        info = tensor_info[name]
        nbytes = rows_per_block * ROW_BYTES
        absolute = info.data_start_absolute + local * ROW_BYTES
        url = resolved[info.file]
        last = None
        for attempt in range(7):
            try:
                rr = requests.get(url, headers={"Range": f"bytes={absolute}-{absolute + nbytes - 1}"}, timeout=90)
                rr.raise_for_status()
                if len(rr.content) != nbytes:
                    raise IOError(f"short block fetch {len(rr.content)} != {nbytes}")
                return shard, start, rr.content
            except Exception as exc:
                last = exc
                time.sleep(1.0 + attempt)
        raise RuntimeError(f"block {spec} fetch failed: {last}")

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        got = list(ex.map(one, specs))
    ids_parts = []
    data_parts = []
    for shard, start, data in got:
        rows = np.frombuffer(data, dtype="<u2").reshape(rows_per_block, WIDTH).copy()
        ids = shard * SHARD_ROWS + start + np.arange(rows_per_block, dtype=np.int64)
        ids_parts.append(ids)
        data_parts.append(rows)
    ids = np.concatenate(ids_parts)
    u16 = np.concatenate(data_parts, axis=0)
    order = np.argsort(ids)
    ids, u16 = ids[order], u16[order]
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, ids=ids, u16=u16)
    print(json.dumps({"reference_rows": len(ids), "reference_fetch_seconds": time.time() - t0}), flush=True)
    return ids, u16


def ensure_tokenizer() -> Tokenizer:
    ck = HfStreamingCheckpoint(REPO, revision=REVISION, cache_dir=CACHE, timeout=60)
    data = ck.fetch_small_file("tokenizer-compat/tokenizer.json")
    path = CACHE / "small" / "tokenizer-compat" / "tokenizer.json"
    return Tokenizer.from_file(str(path))


def ensure_english(tokenizer: Tokenizer) -> Path:
    out = ROOT / "data" / "phase4_inputs" / "english_2048.txt"
    if out.exists():
        return out
    raw_path = ROOT / "data" / "phase4_inputs" / "wikitext-2-wiki.test.raw"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if not raw_path.exists():
        data = requests.get(WIKITEXT_URL, timeout=120).content
        zpath = raw_path.with_suffix(".zip")
        zpath.write_bytes(data)
        with zipfile.ZipFile(zpath) as zf:
            raw_path.write_bytes(zf.read("wikitext-2-raw/wiki.test.raw"))
        zpath.unlink()
    ids = tokenizer.encode(raw_path.read_text(encoding="utf-8"), add_special_tokens=False).ids[:2048]
    out.write_text(tokenizer.decode(ids, skip_special_tokens=False), encoding="utf-8")
    return out


def trace_domains(tokenizer: Tokenizer) -> tuple[dict, dict]:
    traces = {}
    manifest = {"tokenizer": "tokenizer-compat/tokenizer.json", "split": "first_character_half=calibration,second=heldout", "domains": {}}
    for domain, rel in DOMAINS.items():
        path = ensure_english(tokenizer) if rel is None else ROOT / rel
        text = path.read_text(encoding="utf-8")
        mid = len(text) // 2
        traces[domain] = {}
        sha = sha256_file(path)
        for split, part in (("calibration", text[:mid]), ("heldout", text[mid:])):
            ids = tokenizer.encode(part, add_special_tokens=False).ids
            rows, _ = ple_rows_for_tokens(ids)
            flat = rows.reshape(-1).astype(np.int64)
            uniq, counts = np.unique(flat, return_counts=True)
            traces[domain][split] = {
                "tokens": len(ids),
                "row_ids": uniq,
                "counts": counts.astype(np.int32),
                "unique_rows": len(uniq),
                "accesses": len(flat),
            }
        manifest["domains"][domain] = {
            "path": str(path.relative_to(ROOT)),
            "sha256": sha,
            "bytes": path.stat().st_size,
            "calibration_tokens": traces[domain]["calibration"]["tokens"],
            "heldout_tokens": traces[domain]["heldout"]["tokens"],
            "calibration_unique_rows": traces[domain]["calibration"]["unique_rows"],
            "heldout_unique_rows": traces[domain]["heldout"]["unique_rows"],
        }
    return traces, manifest


def add_counts(dst: dict[int, int], ids: np.ndarray, counts: np.ndarray) -> None:
    for r, c in zip(ids.tolist(), counts.tolist()):
        dst[int(r)] = dst.get(int(r), 0) + int(c)


def choose_rows(traces: dict, fit_rows: int, eval_per_domain: int) -> tuple[np.ndarray, np.ndarray, dict, dict]:
    rng = np.random.default_rng(SEED)
    calib_ids = sorted({int(r) for d in traces.values() for r in d["calibration"]["row_ids"].tolist()})
    fit = np.sort(rng.choice(np.array(calib_ids, dtype=np.int64), size=min(fit_rows, len(calib_ids)), replace=False))
    eval_parts = {}
    for domain, d in traces.items():
        ids = d["heldout"]["row_ids"]
        take = min(eval_per_domain, len(ids))
        eval_parts[domain] = np.sort(rng.choice(ids, size=take, replace=False))
    eval_ids = np.sort(np.unique(np.concatenate(list(eval_parts.values()))))
    counts = {"calibration": {}, "heldout": {}}
    domain_counts = {}
    breadth = {}
    for domain, d in traces.items():
        add_counts(counts["calibration"], d["calibration"]["row_ids"], d["calibration"]["counts"])
        add_counts(counts["heldout"], d["heldout"]["row_ids"], d["heldout"]["counts"])
        hc = {}
        add_counts(hc, d["heldout"]["row_ids"], d["heldout"]["counts"])
        domain_counts[domain] = hc
        for row in np.unique(d["calibration"]["row_ids"]).tolist():
            breadth[int(row)] = breadth.get(int(row), 0) + 1
    return fit, eval_ids, {"counts": counts, "domain_counts": domain_counts, "breadth": breadth}, eval_parts


def load_projections() -> tuple[list[np.ndarray], int]:
    cache_path = CACHE / "projections.npz"
    if cache_path.exists():
        z = np.load(cache_path)
        proj = z["proj"]
        payload_bytes = int(np.asarray(z["payload_bytes"]).item())
    else:
        ck = HfStreamingCheckpoint(REPO, revision=REVISION, cache_dir=CACHE, timeout=90)
        arrays = []
        payload_bytes = 0
        for name in [
            "model.language_model.layers.1.ple.key_proj.weight",
            "model.language_model.layers.1.ple.value_proj.weight",
        ]:
            info = ck.tensors()[name]
            raw = ck.read_tensor(name, max_bytes=64 * 1024 * 1024)
            payload_bytes += len(raw)
            arrays.append(tensor_bytes_to_float32(raw, info.dtype).reshape(info.shape))
        proj = np.concatenate(arrays, axis=0).astype(np.float32)
        np.savez(cache_path, proj=proj, payload_bytes=np.array([payload_bytes], dtype=np.int64))
    hs = []
    for h in range(16):
        ps = proj[:, h * WIDTH:(h + 1) * WIDTH]
        hs.append((ps.T @ ps).astype(np.float32))
    return hs, payload_bytes


def projection_norms(x: np.ndarray, ids: np.ndarray, hs: list[np.ndarray]) -> np.ndarray:
    heads = head_of_rows(ids)
    out = np.empty(len(x), dtype=np.float64)
    for h in range(16):
        ix = np.where(heads == h)[0]
        if len(ix):
            xx = x[ix].astype(np.float32, copy=False)
            hh = hs[h]
            out[ix] = np.maximum(np.sum((xx @ hh) * xx, axis=1), 0.0)
    return out


def topk_nearest(x: np.ndarray, refs: np.ndarray, k: int, chunk: int = 256) -> np.ndarray:
    """Euclidean top-k reference indices using GEMM chunks."""
    refs32 = refs.astype(np.float32, copy=False)
    r2 = (refs32 * refs32).sum(axis=1)
    out = np.empty((len(x), k), dtype=np.int32)
    for st in range(0, len(x), chunk):
        xb = x[st:st + chunk].astype(np.float32, copy=False)
        dist = (xb * xb).sum(axis=1)[:, None] - 2.0 * (xb @ refs32.T) + r2[None, :]
        part = np.argpartition(dist, kth=np.arange(k), axis=1)[:, :k]
        # Sort only the selected k entries.
        order = np.take_along_axis(dist, part, axis=1).argsort(axis=1)
        out[st:st + len(xb)] = np.take_along_axis(part, order, axis=1).astype(np.int32)
    return out


def coefficients_lsr(x: np.ndarray, refs: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Unconstrained least-squares coefficients, BF16-rounded, for rows x."""
    coeffs = np.empty_like(idx, dtype=np.float32)
    k = idx.shape[1]
    for i in range(len(x)):
        c = refs[idx[i]].T  # width x k
        g = c.T @ c
        g.flat[:: k + 1] += 1e-6
        coeffs[i] = np.linalg.solve(g, c.T @ x[i])
    return bf16_round(coeffs).astype(np.float32)


def reconstruct(x: np.ndarray, refs: np.ndarray, idx: np.ndarray, mode: str) -> tuple[np.ndarray, np.ndarray]:
    k = idx.shape[1]
    if mode == "nearest_uniform":
        coeff = np.full_like(idx, 1.0 / k, dtype=np.float32)
    elif mode == "locally_linear":
        coeff = coefficients_lsr(x, refs, idx)
    else:
        raise ValueError(mode)
    rec = np.zeros_like(x, dtype=np.float32)
    for j in range(k):
        rec += refs[idx[:, j]] * coeff[:, j, None]
    return bf16_round(rec).astype(np.float32), coeff


def feature_scores(ids: np.ndarray, rows: np.ndarray, counts: dict, breadth: dict, max_count: int, hs: list[np.ndarray], density_ref_energy: np.ndarray, density_values: np.ndarray) -> tuple[np.ndarray, dict]:
    energy = np.sqrt(projection_norms(rows, ids, hs)).astype(np.float32)
    epct = np.searchsorted(np.sort(density_ref_energy), energy, side="right") / len(density_ref_energy)
    freq = np.array([counts["calibration"].get(int(r), 0) for r in ids.tolist()], dtype=np.float32)
    freq = np.log1p(freq) / math.log1p(max_count)
    br = np.array([breadth.get(int(r), 0) for r in ids.tolist()], dtype=np.float32) / len(DOMAINS)
    den = density_values.astype(np.float32)
    dpct = den  # already percentile-like [0,1]
    score = 0.40 * epct + 0.30 * freq + 0.20 * br + 0.10 * dpct
    return score.astype(np.float32), {"energy": energy, "energy_percentile": epct, "frequency_score": freq, "breadth_score": br, "density_score": dpct}


def density_proxy(x: np.ndarray, fit_rows: np.ndarray) -> np.ndarray:
    """Calibration-only inverse nearest-distance proxy in raw inverse-distance units."""
    idx = topk_nearest(x, fit_rows, min(2, len(fit_rows)))
    d0 = np.linalg.norm(x - fit_rows[idx[:, 0]], axis=1)
    if idx.shape[1] > 1:
        d1 = np.linalg.norm(x - fit_rows[idx[:, 1]], axis=1)
        d = np.where(d0 < 1e-12, d1, d0)
    else:
        d = d0
    return (1.0 / (1.0 + d)).astype(np.float32)


def density_percentile(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    ref = np.sort(reference.astype(np.float32))
    return (np.searchsorted(ref, values, side="right") / len(ref)).astype(np.float32)


def exact_row_count(exact_fraction: float) -> int:
    """Integer number of retained rows for a target fraction (round-half-up)."""
    return int(math.floor(exact_fraction * TOTAL_ROWS + 0.5))


def hybrid_bytes_per_row(exact_fraction: float, reference_count: int, k: int, coefficients: bool) -> tuple[float, dict]:
    exact_rows = exact_row_count(exact_fraction)
    exact_bytes = float(exact_rows * 256)
    ref_bytes = reference_count * 256.0
    nonexact = TOTAL_ROWS - exact_rows
    index_width = max(1, math.ceil(math.log2(max(reference_count, 2)) / 8))
    per_sparse = k * index_width + (2 * k if coefficients else 0)
    sparse_bytes = float(nonexact * per_sparse)
    total = float(HEADER_BYTES + EXACT_BITMAP_BYTES + BLOCK_RANK_BYTES) + exact_bytes + ref_bytes + sparse_bytes
    return float(total / TOTAL_ROWS), {
        "total_bytes": float(total),
        "exact_rows": int(exact_rows),
        "nonexact_rows": int(nonexact),
        "exact_payload_bytes": float(exact_bytes),
        "reference_payload_bytes": float(ref_bytes),
        "sparse_payload_bytes": float(sparse_bytes),
        "bitmap_bytes": int(EXACT_BITMAP_BYTES),
        "block_rank_bytes": int(BLOCK_RANK_BYTES),
        "header_bytes": int(HEADER_BYTES),
        "index_width_bytes": int(index_width),
        "sparse_bytes_per_nonexact_row": float(per_sparse),
    }


def scalar_lloyd_recon(rows: np.ndarray, centers: list[float], scale_mode: str = "rms") -> np.ndarray:
    centers_arr = np.array(centers, dtype=np.float32)
    scales = np.sqrt(np.mean(rows * rows, axis=1) + 1e-20)
    scales = bf16_round(scales).reshape(-1, 1)
    normalized = rows / scales
    boundaries = (centers_arr[:-1] + centers_arr[1:]) / 2
    idx = np.searchsorted(boundaries, normalized, side="right")
    return bf16_round(centers_arr[idx] * scales).astype(np.float32)


def scalar_affine_row4(rows: np.ndarray) -> np.ndarray:
    mins = rows.min(axis=1).astype(np.float32)
    maxs = rows.max(axis=1).astype(np.float32)
    scale = bf16_round((maxs - mins) / 15.0).reshape(-1, 1)
    z = bf16_round(mins).reshape(-1, 1)
    q = np.rint((rows - z) / scale).clip(0, 15).astype(np.uint8)
    return bf16_round(q.astype(np.float32) * scale + z).astype(np.float32)


def evaluate_errors(rows: np.ndarray, recon: np.ndarray, ids: np.ndarray, hs: list[np.ndarray], counts: dict, eval_parts: dict, id_pos: dict) -> tuple[dict, np.ndarray, np.ndarray]:
    diff = recon - rows
    rel = np.linalg.norm(diff, axis=1) / (np.linalg.norm(rows, axis=1) + 1e-20)
    dpn = projection_norms(diff.astype(np.float32), ids, hs)
    rpn = projection_norms(rows.astype(np.float32), ids, hs)
    proj = np.sqrt(dpn / (rpn + 1e-20)).astype(np.float32)
    hc = np.array([counts["heldout"].get(int(r), 0) for r in ids.tolist()], dtype=np.int32)
    cc = np.array([counts["calibration"].get(int(r), 0) for r in ids.tolist()], dtype=np.int32)

    def mean_or_nan(mask: np.ndarray, arr: np.ndarray) -> float:
        return float(arr[mask].mean()) if np.any(mask) else float("nan")

    out = {
        "relative_l2_mean": float(rel.mean()),
        "relative_l2_p50": float(np.percentile(rel, 50)),
        "relative_l2_p90": float(np.percentile(rel, 90)),
        "relative_l2_max": float(rel.max()),
        "projection_relative_mean": float(proj.mean()),
        "projection_relative_p50": float(np.percentile(proj, 50)),
        "projection_relative_p90": float(np.percentile(proj, 90)),
        "projection_relative_max": float(proj.max()),
        "frequency_weighted_projection": float(np.average(proj, weights=np.maximum(hc, 1))),
        "seen_calibration_projection_mean": mean_or_nan(cc > 0, proj),
        "unseen_calibration_projection_mean": mean_or_nan(cc == 0, proj),
        "singleton_heldout_projection_mean": mean_or_nan(hc == 1, proj),
        "rare_le2_heldout_projection_mean": mean_or_nan((hc > 0) & (hc <= 2), proj),
        "frequent_gt2_heldout_projection_mean": mean_or_nan(hc > 2, proj),
    }
    worst = float("nan")
    for domain, sample in eval_parts.items():
        ix = np.array([id_pos[int(r)] for r in sample.tolist() if int(r) in id_pos], dtype=np.int64)
        if len(ix):
            val = float(proj[ix].mean())
            out[f"domain_{domain}_projection_mean"] = val
            out[f"domain_{domain}_rows"] = int(len(ix))
            worst = val if math.isnan(worst) else max(worst, val)
    out["worst_domain_projection_mean"] = worst
    return out, rel.astype(np.float32), proj


def load_scalar_centers() -> dict[int, list[float]]:
    path = ROOT / "results" / "phase2" / "ngram_quantization_screen.json"
    data = json.loads(path.read_text())
    out = {}
    for bits in (1, 2):
        item = next(x for x in data["results"] if x["method"] == f"scalar_lloyd_{bits}bit_rms")
        out[bits] = item["codebook"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit-rows", type=int, default=4096)
    ap.add_argument("--eval-per-domain", type=int, default=384)
    ap.add_argument("--reference-blocks", type=int, default=132)
    ap.add_argument("--rows-per-block", type=int, default=512)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "phase4" / "ple_hybrid"))
    args = ap.parse_args()
    t0 = time.time()
    outdir = Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    tokenizer = ensure_tokenizer()
    traces, manifest = trace_domains(tokenizer)
    fit_ids, eval_ids, meta, eval_parts = choose_rows(traces, args.fit_rows, args.eval_per_domain)
    counts = meta["counts"]
    breadth = meta["breadth"]

    ref_ids_all, ref_u16_all = fetch_reference_blocks(args.reference_blocks, args.rows_per_block)
    # Reference blocks are generated solely from the fixed seed and table size.
    # They are not filtered by heldout membership: filtering would make the
    # compression-time selector depend on the evaluation split.  Overlap is
    # measured below as a random-coverage statistic, not used as an input.
    heldout_union = set()
    for d in traces.values():
        heldout_union.update(int(x) for x in d["heldout"]["row_ids"].tolist())
    reference_heldout_overlap_rows = int(sum(int(r) in heldout_union for r in ref_ids_all.tolist()))

    all_sparse_ids = np.sort(np.unique(np.concatenate([fit_ids, eval_ids])))
    sparse_u16 = fetch_rows(all_sparse_ids, workers=args.workers)
    pos_all = {int(r): i for i, r in enumerate(all_sparse_ids.tolist())}
    fit_rows = bf16_u16_to_f32(sparse_u16[[pos_all[int(r)] for r in fit_ids.tolist()]]).reshape(len(fit_ids), WIDTH).copy()
    ev = bf16_u16_to_f32(sparse_u16[[pos_all[int(r)] for r in eval_ids.tolist()]]).reshape(len(eval_ids), WIDTH).copy()
    ref_rows_all = bf16_u16_to_f32(ref_u16_all).reshape(len(ref_ids_all), WIDTH).copy()

    hs, projection_payload_bytes = load_projections()
    max_count = max(counts["calibration"].values()) if counts["calibration"] else 1

    # Fixed density proxy: distance to calibration fit rows only.  Heldout is not used.
    print(json.dumps({"stage": "density_fit"}) , flush=True)
    fit_density_raw = density_proxy(fit_rows, fit_rows)
    ref_density_raw = density_proxy(ref_rows_all, fit_rows)
    eval_density_raw = density_proxy(ev, fit_rows)
    fit_density = density_percentile(fit_density_raw, ref_density_raw)
    ref_density = density_percentile(ref_density_raw, ref_density_raw)
    eval_density = density_percentile(eval_density_raw, ref_density_raw)
    ref_energy = np.sqrt(projection_norms(ref_rows_all, ref_ids_all, hs)).astype(np.float32)

    fit_score, fit_feats = feature_scores(fit_ids, fit_rows, counts, breadth, max_count, hs, ref_energy, fit_density)
    ref_score, ref_feats = feature_scores(ref_ids_all, ref_rows_all, counts, breadth, max_count, hs, ref_energy, ref_density)
    eval_score, eval_feats = feature_scores(eval_ids, ev, counts, breadth, max_count, hs, ref_energy, eval_density)

    dictionaries = {}
    dictionaries["calib_fit4096"] = (fit_ids, fit_rows)
    for size in (4096, 16384, 65536):
        if len(ref_ids_all) >= size:
            sel = np.argsort(-ref_score)[:size]
            sel = np.sort(sel)
            dictionaries[f"block_score{size}"] = (ref_ids_all[sel], ref_rows_all[sel])

    # Persist the exact dictionary row ids used downstream.  This small CSV is
    # needed for independent leakage audits: raw downloaded blocks may contain
    # heldout rows, but the selected dictionaries must not (except the
    # calibration-fit dictionary, where overlap is legitimate calibration reuse).
    selection_rows = []
    for dname, (dids, _) in dictionaries.items():
        for rank, row in enumerate(dids.tolist()):
            selection_rows.append({"dictionary": dname, "rank": rank, "row_id": int(row)})
    with (outdir / "REFERENCE_SELECTION.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dictionary", "rank", "row_id"], lineterminator="\n")
        w.writeheader()
        w.writerows(selection_rows)

    centers = load_scalar_centers()
    id_pos = {int(r): i for i, r in enumerate(eval_ids.tolist())}
    aggregate = []
    raw_rows = []
    nearest_cache = {}

    def add_record(method: str, family: str, recon: np.ndarray, bytes_per_row: float, size_meta: dict, exact_mask: np.ndarray, raw: bool, extra: dict) -> None:
        metrics, rel, proj = evaluate_errors(ev, recon, eval_ids, hs, counts, eval_parts, id_pos)
        rec = {
            "method": method,
            "family": family,
            "bytes_per_row": float(bytes_per_row),
            "row_evidence_type": "MEASURED",
            "measurement_scope": "heldout_row_level_sample",
            "size_evidence_type": "ANALYTICAL",
            "size_accounting_scope": "exact_full_table_layout_projection",
            "eval_rows": int(len(eval_ids)),
            **size_meta,
            **metrics,
            **extra,
        }
        aggregate.append(rec)
        if raw:
            hc = np.array([counts["heldout"].get(int(r), 0) for r in eval_ids.tolist()], dtype=np.int32)
            cc = np.array([counts["calibration"].get(int(r), 0) for r in eval_ids.tolist()], dtype=np.int32)
            for i, row in enumerate(eval_ids.tolist()):
                raw_rows.append({
                    "method": method,
                    "row_id": int(row),
                    "relative_l2": float(rel[i]),
                    "projection_relative": float(proj[i]),
                    "heldout_count": int(hc[i]),
                    "calibration_count": int(cc[i]),
                    "seen_in_calibration": int(cc[i] > 0),
                    "heldout_singleton": int(hc[i] == 1),
                    "is_exact_row": int(exact_mask[i]),
                })

    # Baselines.
    add_record("bf16_exact", "baseline", ev, 256.0, {"total_bytes": float(TOTAL_ROWS * 256)}, np.ones(len(eval_ids), dtype=bool), True, {})
    for bits in (1, 2):
        recon = scalar_lloyd_recon(ev, centers[bits])
        payload = 18.0 if bits == 1 else 34.0
        codebook_bytes = len(centers[bits]) * 4
        total = TOTAL_ROWS * payload + codebook_bytes
        add_record(f"scalar_lloyd_{bits}bit_rms", "scalar baseline", recon, payload + codebook_bytes / TOTAL_ROWS, {"total_bytes": float(total), "codebook_bytes": int(codebook_bytes)}, np.zeros(len(eval_ids), dtype=bool), True, {})
    recon4 = scalar_affine_row4(ev)
    add_record("scalar_affine_row4", "scalar baseline", recon4, 68.0, {"total_bytes": float(TOTAL_ROWS * 68)}, np.zeros(len(eval_ids), dtype=bool), True, {})

    fractions = (0.001, 0.01, 0.10)
    exact_masks = {}
    exact_hit_stats = {}
    for frac in fractions:
        threshold = float(np.quantile(ref_score, 1.0 - frac))
        mask = eval_score >= threshold
        exact_masks[frac] = mask
        exact_hit_stats[str(frac)] = {
            "threshold": threshold,
            "eval_exact_hit_rate": float(mask.mean()),
            "target_fraction": frac,
            "reference_score_exact_rate": float((ref_score >= threshold).mean()),
        }
        # Experiment A: exact rows retained, all others zero.
        recon = np.zeros_like(ev)
        recon[mask] = ev[mask]
        exact_rows = exact_row_count(frac)
        size_meta = {
            "total_bytes": float(HEADER_BYTES + EXACT_BITMAP_BYTES + BLOCK_RANK_BYTES + exact_rows * 256),
            "exact_rows": int(exact_rows),
            "nonexact_rows": int(TOTAL_ROWS - exact_rows),
            "reference_payload_bytes": 0.0,
        }
        bpr = size_meta["total_bytes"] / TOTAL_ROWS
        add_record(f"exact_only_f{frac:g}", "exact retention", recon, bpr, size_meta, mask, True, {"exact_fraction_target": frac, "eval_exact_hit_rate": float(mask.mean())})

    # Calibration-coverage upper bound.  It is not validation tuning: exact-row
    # capacity at every tested fraction is larger than the union of rows observed
    # in calibration, so this generous selector retains every calibration row and
    # fills remaining capacity by sensitivity/density.  It bounds what frequency-
    # aware exact retention can do for seen rows while leaving unseen rows sparse.
    calib_union_count = len(counts["calibration"])
    coverage_masks = {}
    coverage_hit_stats = {}
    eval_calfreq = np.array([counts["calibration"].get(int(r), 0) for r in eval_ids.tolist()], dtype=np.int32)
    ref_calfreq = np.array([counts["calibration"].get(int(r), 0) for r in ref_ids_all.tolist()], dtype=np.int32)
    unseen_ref_scores = ref_score[ref_calfreq == 0]
    for frac in fractions:
        capacity = exact_row_count(frac)
        remaining = max(0, capacity - calib_union_count)
        unseen_table_count = TOTAL_ROWS - calib_union_count
        unseen_fraction = remaining / max(1, unseen_table_count)
        threshold = float(np.quantile(unseen_ref_scores, 1.0 - unseen_fraction)) if remaining and len(unseen_ref_scores) else float("inf")
        mask = (eval_calfreq > 0) | (eval_score >= threshold)
        coverage_masks[frac] = mask
        coverage_hit_stats[str(frac)] = {
            "threshold": threshold,
            "capacity_rows": int(capacity),
            "calibration_union_rows": int(calib_union_count),
            "remaining_capacity_rows": int(remaining),
            "unseen_fill_fraction_of_unseen_table": float(unseen_fraction),
            "eval_exact_hit_rate": float(mask.mean()),
        }

    # Precompute nearest-neighbor indices once per dictionary.
    for dname, (dids, drows) in dictionaries.items():
        print(json.dumps({"stage": "nearest", "dictionary": dname, "rows": len(dids)}), flush=True)
        nearest_cache[dname] = topk_nearest(ev, drows, 3)

    # Experiment B: sparse-only (f=0). Experiment C: hybrid exact+sparse.
    fzero = 0.0
    all_fractions = (fzero,) + fractions
    for frac in all_fractions:
        exact_mask = np.zeros(len(eval_ids), dtype=bool) if frac == 0 else exact_masks[frac]
        for dname, (dids, drows) in dictionaries.items():
            rcount = len(dids)
            idx3 = nearest_cache[dname]
            for mode in ("nearest_uniform", "locally_linear"):
                coeffs_mode = mode == "locally_linear"
                for k in (1, 2, 3):
                    sparse_recon, coeffs = reconstruct(ev, drows, idx3[:, :k], mode)
                    hybrid_recon = sparse_recon.copy()
                    hybrid_recon[exact_mask] = ev[exact_mask]
                    bpr, size_meta = hybrid_bytes_per_row(frac, rcount, k, coeffs_mode)
                    tag = "sparse" if frac == 0 else "hybrid"
                    method = f"{tag}_{mode}_k{k}_{dname}" + ("" if frac == 0 else f"_f{frac:g}")
                    raw = dname in ("calib_fit4096", "block_score65536")
                    add_record(method, f"{tag} reconstruction", hybrid_recon, bpr, size_meta, exact_mask, raw, {
                        "exact_fraction_target": float(frac),
                        "eval_exact_hit_rate": float(exact_mask.mean()),
                        "k": int(k),
                        "dictionary": dname,
                        "reference_count": int(rcount),
                        "reconstruction_mode": mode,
                        "coefficient_mean_abs": float(np.abs(coeffs).mean()),
                        "coefficient_p90_abs": float(np.percentile(np.abs(coeffs), 90)),
                    })

    # Evaluate the generous calibration-coverage upper bound for exact-only and
    # the central locally-linear k=3 hybrids.  These are diagnostic upper bounds,
    # not new tuned candidates.
    for frac in fractions:
        mask = coverage_masks[frac]
        recon = np.zeros_like(ev)
        recon[mask] = ev[mask]
        exact_rows = exact_row_count(frac)
        size_meta = {
            "total_bytes": float(HEADER_BYTES + EXACT_BITMAP_BYTES + BLOCK_RANK_BYTES + exact_rows * 256),
            "exact_rows": int(exact_rows),
            "nonexact_rows": int(TOTAL_ROWS - exact_rows),
            "reference_payload_bytes": 0.0,
        }
        add_record(f"exact_only_calib_coverage_upper_f{frac:g}", "exact retention upper bound", recon, size_meta["total_bytes"] / TOTAL_ROWS, size_meta, mask, True, {"exact_fraction_target": frac, "eval_exact_hit_rate": float(mask.mean()), "selection_mode": "calibration_coverage_upper_bound"})
        for dname, (dids, drows) in dictionaries.items():
            idx3 = nearest_cache[dname]
            sparse_recon, coeffs = reconstruct(ev, drows, idx3[:, :3], "locally_linear")
            hybrid_recon = sparse_recon.copy()
            hybrid_recon[mask] = ev[mask]
            bpr, size_meta = hybrid_bytes_per_row(frac, len(dids), 3, True)
            raw = dname in ("calib_fit4096", "block_score65536")
            add_record(f"hybrid_locally_linear_k3_{dname}_calib_coverage_upper_f{frac:g}", "hybrid reconstruction upper bound", hybrid_recon, bpr, size_meta, mask, raw, {
                "exact_fraction_target": float(frac),
                "eval_exact_hit_rate": float(mask.mean()),
                "k": 3,
                "dictionary": dname,
                "reference_count": int(len(dids)),
                "reconstruction_mode": "locally_linear",
                "selection_mode": "calibration_coverage_upper_bound",
                "coefficient_mean_abs": float(np.abs(coeffs).mean()),
                "coefficient_p90_abs": float(np.percentile(np.abs(coeffs), 90)),
            })

    manifest.update({
        "repo": REPO,
        "revision": REVISION,
        "seed": SEED,
        "fit_rows": int(len(fit_ids)),
        "eval_rows_union": int(len(eval_ids)),
        "eval_per_domain": {k: int(len(v)) for k, v in eval_parts.items()},
        "reference_blocks": int(args.reference_blocks),
        "reference_rows_per_block": int(args.rows_per_block),
        "reference_rows_candidate_pool": int(len(ref_ids_all)),
        "reference_rows_heldout_overlap_random": int(reference_heldout_overlap_rows),
        "projection_payload_bytes": int(projection_payload_bytes),
        "row_cache_bytes_estimate": int((CACHE / "row_cache.npz").stat().st_size) if (CACHE / "row_cache.npz").exists() else 0,
        "cache_bytes_total": int(sum(p.stat().st_size for p in CACHE.rglob("*") if p.is_file())),
        "selection_formula": "0.40*sensitivity_percentile+0.30*log_frequency_scaled+0.20*domain_breadth+0.10*local_density_percentile",
        "exact_hit_stats": exact_hit_stats,
        "calibration_coverage_upper_hit_stats": coverage_hit_stats,
        "wall_time_s": time.time() - t0,
    })
    (outdir / "RUN_MANIFEST.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    fieldnames = sorted({k for r in aggregate for k in r})
    with (outdir / "HYBRID_AGGREGATE.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        w.writerows(aggregate)
    raw_fields = sorted({k for r in raw_rows for k in r})
    with (outdir / "HYBRID_ROW_MEASUREMENTS.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=raw_fields, lineterminator="\n")
        w.writeheader()
        w.writerows(raw_rows)
    print(json.dumps({"aggregate_rows": len(aggregate), "raw_rows": len(raw_rows), "wall_time_s": time.time() - t0, "outdir": str(outdir)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
