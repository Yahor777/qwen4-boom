#!/usr/bin/env python3
"""Screen n-gram table quantization methods on real rows and traced token use.

This is a weight/function-preserving screening experiment, not a claim of
end-to-end model equivalence.  Methods are fitted only on calibration rows;
heldout text is not used here.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import KMeans
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261207
sys.path.insert(0, "/home/ubuntu/repos/llama.cpp/gguf-py")

from gguf import GGUFReader  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

from ngram_trace_analysis import ple_rows_for_tokens  # noqa: E402
from qwen4boom.hf_stream import HfStreamingCheckpoint, tensor_bytes_to_float32  # noqa: E402

ROW_WIDTH = 128
ROW_BYTES = 256
N_ROWS = 160003584


def bf16_roundtrip_scalar(x: np.ndarray) -> np.ndarray:
    u32 = (x.astype(np.float32).view(np.uint32) + 0x8000) >> 16
    return (u32.astype(np.uint32) << 16).view(np.float32)


def load_gguf_rows(reader: GGUFReader, row_ids: np.ndarray) -> np.ndarray:
    tensor = reader.tensors[0]
    raw = tensor.data[row_ids]
    if str(tensor.tensor_type).endswith("BF16"):
        u16 = raw.view(np.uint16).reshape(len(row_ids), ROW_WIDTH)
        return (u16.astype(np.uint32) << 16).view(np.float32).copy()
    vals = dequantize(raw, tensor.tensor_type)
    return vals.reshape(len(row_ids), ROW_WIDTH).astype(np.float32)


def sample_rows(reader: GGUFReader, n: int, seed: int, offset: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    row_ids = np.sort(rng.choice(N_ROWS, size=n + offset, replace=False).astype(np.int64))[offset:offset + n]
    return row_ids, load_gguf_rows(reader, row_ids)


def lloyd_max_codebook(x: np.ndarray, bits: int, iterations: int = 80) -> np.ndarray:
    levels = 1 << bits
    qs = np.linspace(0.0, 1.0, levels + 1)
    boundaries = np.quantile(x, qs[1:-1]).astype(np.float64)
    centers = np.quantile(x, (qs[:-1] + qs[1:]) / 2).astype(np.float64)
    flat = x.astype(np.float64, copy=False)
    for _ in range(iterations):
        idx = np.searchsorted(boundaries, flat, side="right")
        new = centers.copy()
        for k in range(levels):
            sel = idx == k
            if np.any(sel):
                new[k] = flat[sel].mean()
        if np.allclose(new, centers, rtol=0, atol=1e-10):
            centers = new
            break
        centers = new
        boundaries = (centers[:-1] + centers[1:]) / 2
    return centers.astype(np.float32)


def quantize_scalar(rows: np.ndarray, centers: np.ndarray, scale_mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if scale_mode == "rms":
        scales = np.sqrt(np.mean(rows * rows, axis=1) + 1e-20)
    elif scale_mode == "maxabs":
        scales = np.max(np.abs(rows), axis=1) + 1e-20
    elif scale_mode == "p99":
        scales = np.percentile(np.abs(rows), 99, axis=1) + 1e-20
    else:
        raise ValueError(scale_mode)
    scales = bf16_roundtrip_scalar(scales).reshape(-1, 1)
    normalized = rows / scales
    boundaries = (centers[:-1] + centers[1:]) / 2
    idx = np.searchsorted(boundaries, normalized, side="right").astype(np.uint8)
    recon = centers[idx].astype(np.float32) * scales
    return idx, scales.reshape(-1), recon


def row_metrics(reference: np.ndarray, recon: np.ndarray) -> dict[str, float]:
    diff = recon - reference
    ref_norm = np.linalg.norm(reference, axis=1) + 1e-20
    rel = np.linalg.norm(diff, axis=1) / ref_norm
    cos = np.sum(reference * recon, axis=1) / (ref_norm * (np.linalg.norm(recon, axis=1) + 1e-20))
    mse = np.mean(diff * diff, axis=1)
    return {
        "relative_frobenius_mean": float(rel.mean()),
        "relative_frobenius_p50": float(np.percentile(rel, 50)),
        "relative_frobenius_p90": float(np.percentile(rel, 90)),
        "relative_frobenius_max": float(rel.max()),
        "cosine_mean": float(cos.mean()),
        "cosine_p10": float(np.percentile(cos, 10)),
        "cosine_min": float(cos.min()),
        "mse_mean": float(mse.mean()),
    }


def build_embedding(reader: GGUFReader, rows: np.ndarray, lookup: dict[int, np.ndarray] | None = None) -> np.ndarray:
    out = np.empty((rows.shape[0], 16 * ROW_WIDTH), dtype=np.float32)
    for i in range(rows.shape[0]):
        for h in range(16):
            row = int(rows[i, h])
            vals = lookup[row] if lookup is not None else load_gguf_rows(reader, np.array([row], dtype=np.int64))[0]
            out[i, h * ROW_WIDTH:(h + 1) * ROW_WIDTH] = vals
    return out


def fit_projections() -> tuple[np.ndarray, np.ndarray]:
    ckpt = HfStreamingCheckpoint("Qwen/Qwen4-35B-A3B", revision="e45bb9529f2e6c3f4c2c91984926a3e1619f296d", cache_dir=ROOT / "data" / "hf_cache")
    out = []
    for name in [
        "model.language_model.layers.1.ple.key_proj.weight",
        "model.language_model.layers.1.ple.value_proj.weight",
    ]:
        info = ckpt.tensors()[name]
        arr = tensor_bytes_to_float32(ckpt.read_tensor(name, max_bytes=64 * 1024 * 1024), info.dtype).reshape(info.shape)
        out.append(arr.astype(np.float32))
    return out[0], out[1]


def eval_functional(reader: GGUFReader, reference_rows: dict[int, np.ndarray], reconstructed_rows: dict[int, np.ndarray], token_rows: np.ndarray, key_proj: np.ndarray, value_proj: np.ndarray, n_positions: int) -> dict[str, Any]:
    rng = np.random.default_rng(SEED + 99)
    pos = np.sort(rng.choice(token_rows.shape[0], size=min(n_positions, token_rows.shape[0]), replace=False))
    subset = token_rows[pos]
    base = build_embedding(reader, subset, reference_rows)
    recon = build_embedding(reader, subset, reconstructed_rows)
    diff = recon - base
    ref_norm = np.linalg.norm(base, axis=1) + 1e-20
    rel = np.linalg.norm(diff, axis=1) / ref_norm
    result = {
        "positions": int(len(pos)),
        "embedding_relative_error_mean": float(rel.mean()),
        "embedding_relative_error_p50": float(np.percentile(rel, 50)),
        "embedding_relative_error_p90": float(np.percentile(rel, 90)),
        "embedding_relative_error_max": float(rel.max()),
    }
    for label, proj in [("key", key_proj), ("value", value_proj)]:
        ref_out = base @ proj.T
        rec_out = recon @ proj.T
        d = rec_out - ref_out
        rn = np.linalg.norm(ref_out, axis=1) + 1e-20
        rr = np.linalg.norm(d, axis=1) / rn
        result[f"{label}_relative_error_mean"] = float(rr.mean())
        result[f"{label}_relative_error_p50"] = float(np.percentile(rr, 50))
        result[f"{label}_relative_error_p90"] = float(np.percentile(rr, 90))
        result[f"{label}_relative_error_max"] = float(rr.max())
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bf16-gguf", default="/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf")
    ap.add_argument("--tokenizer", default="/home/ubuntu/data/qwen_tokenizer/tokenizer-compat/tokenizer.json")
    ap.add_argument("--fit-rows", type=int, default=4096)
    ap.add_argument("--eval-rows", type=int, default=4096)
    ap.add_argument("--positions", type=int, default=384)
    ap.add_argument("--out", default=str(ROOT / "results" / "phase2" / "ngram_quantization_screen.json"))
    args = ap.parse_args()

    reader = GGUFReader(args.bf16_gguf)
    fit_ids, fit_rows = sample_rows(reader, args.fit_rows, SEED)
    eval_ids, eval_rows = sample_rows(reader, args.eval_rows, SEED + 1000, offset=args.fit_rows)

    results: list[dict[str, Any]] = []
    reconstructions: dict[str, np.ndarray] = {}

    for bits in [1, 2, 3, 4]:
        for scale_mode in ["rms", "maxabs", "p99"]:
            if scale_mode == "maxabs":
                # maxabs normalization is scale-invariant only if the book spans normalized data;
                # fit it separately like every other mode.
                pass
            if scale_mode == "rms":
                scales = bf16_roundtrip_scalar(np.sqrt(np.mean(fit_rows * fit_rows, axis=1) + 1e-20))
            elif scale_mode == "maxabs":
                scales = bf16_roundtrip_scalar(np.max(np.abs(fit_rows), axis=1) + 1e-20)
            else:
                scales = bf16_roundtrip_scalar(np.percentile(np.abs(fit_rows), 99, axis=1) + 1e-20)
            centers = lloyd_max_codebook((fit_rows / scales.reshape(-1, 1)).reshape(-1), bits)
            idx, _, recon = quantize_scalar(eval_rows, centers, scale_mode)
            per_row_bytes = ROW_WIDTH * bits / 8 + 2 + len(centers) * 2 / N_ROWS
            key = f"scalar_lloyd_{bits}bit_{scale_mode}"
            reconstructions[key] = recon
            results.append({
                "method": key,
                "family": "scalar Lloyd-Max with per-row BF16 scale",
                "bits_per_component_before_metadata": bits,
                "approximate_bytes_per_row": per_row_bytes,
                "approximate_total_table_gib": per_row_bytes * N_ROWS / 2**30,
                "size_ratio_vs_bf16": per_row_bytes / ROW_BYTES,
                "random_row_access_preserved": True,
                "fit_rows": fit_ids.tolist()[:16],
                "eval_row_weight_metrics": row_metrics(eval_rows, recon),
                "codebook": centers.tolist(),
            })

    # Product-vector quantization baselines at comparable bit rates.  They preserve random row access
    # but do not use a per-row scale.
    for subdim, clusters in [(4, 16), (4, 64), (4, 256), (8, 256)]:
        parts = ROW_WIDTH // subdim
        bits_per_component = np.log2(clusters) / subdim
        indices = np.empty((args.eval_rows, parts), dtype=np.uint8)
        recon = np.empty_like(eval_rows)
        bytes_codebook = 0
        for part in range(parts):
            xfit = fit_rows[:, part * subdim:(part + 1) * subdim]
            xe = eval_rows[:, part * subdim:(part + 1) * subdim]
            km = KMeans(n_clusters=clusters, random_state=SEED + part, n_init=4, max_iter=100).fit(xfit)
            idx = km.predict(xe).astype(np.uint8)
            cent = km.cluster_centers_.astype(np.float32)
            indices[:, part] = idx
            recon[:, part * subdim:(part + 1) * subdim] = cent[idx]
            bytes_codebook += cent.size * 2
        per_row_bytes = parts * np.log2(clusters) / 8 + bytes_codebook / N_ROWS
        key = f"pq_subdim{subdim}_k{clusters}"
        reconstructions[key] = recon
        results.append({
            "method": key,
            "family": "independent product quantization without row scale",
            "bits_per_component_before_metadata": float(bits_per_component),
            "approximate_bytes_per_row": per_row_bytes,
            "approximate_total_table_gib": per_row_bytes * N_ROWS / 2**30,
            "size_ratio_vs_bf16": per_row_bytes / ROW_BYTES,
            "random_row_access_preserved": True,
            "eval_row_weight_metrics": row_metrics(eval_rows, recon),
        })

    # Frequency-weighted functional reconstruction for validation text.
    tokenizer = Tokenizer.from_file(args.tokenizer)
    validation_text = (ROOT / "data" / "phase2" / "validation.txt").read_text(encoding="utf-8")
    tokens = tokenizer.encode(validation_text, add_special_tokens=False).ids
    token_rows, _ = ple_rows_for_tokens(tokens)
    needed = sorted(set(int(x) for x in token_rows.reshape(-1)))
    base_needed = load_gguf_rows(reader, np.array(needed, dtype=np.int64))
    base_lookup = {int(r): base_needed[i] for i, r in enumerate(needed)}

    key_proj, value_proj = fit_projections()

    # The scalar/PQ models above were fitted/evaluated on random rows.  For a bounded functional
    # screen, re-quantize only rows used by validation tokens with the fitted scalar methods.  This
    # evaluates reconstruction under the real lookup distribution without fitting on validation.
    for item in results:
        method = item["method"]
        if not method.startswith("scalar_lloyd_"):
            continue
        bits = int(method.split("_")[2].replace("bit", ""))
        scale_mode = method.rsplit("_", 1)[1]
        centers = np.array(item["codebook"], dtype=np.float32)
        _, _, recon_needed = quantize_scalar(base_needed, centers, scale_mode)
        rec_lookup = {int(r): recon_needed[i] for i, r in enumerate(needed)}
        item["validation_functional_metrics"] = eval_functional(reader, base_lookup, rec_lookup, token_rows, key_proj, value_proj, args.positions)

    out = {
        "method": "bounded weight-level and embedding-path screening; fitted on calibration/uniform rows only",
        "seed": SEED,
        "fit_random_rows": int(args.fit_rows),
        "eval_random_rows": int(args.eval_rows),
        "source_table": args.bf16_gguf,
        "results": sorted(results, key=lambda x: (x["approximate_bytes_per_row"], x["method"])),
        "limits": [
            "no end-to-end perplexity or downstream quality is claimed here",
            "random-row weight error and traced embedding error are complementary, neither alone is sufficient",
            "validation functional metrics use validation lookups but not validation-fitted codebooks",
        ],
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "out": str(out_path),
        "best_by_weight_error": min(results, key=lambda x: x["eval_row_weight_metrics"]["relative_frobenius_mean"])["method"],
        "smallest": results[0]["method"] if results else None,
    }, indent=2))


if __name__ == "__main__":
    main()
