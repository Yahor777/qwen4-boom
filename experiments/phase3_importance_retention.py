#!/usr/bin/env python3
"""Importance-aware PLE retention using sensitivity, frequency, and domain breadth."""
from __future__ import annotations

import csv
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, "/home/ubuntu/repos/llama.cpp/gguf-py")

import phase3_ple_compression as p3
from gguf import GGUFReader
from ngram_trace_analysis import ple_rows_for_tokens
from tokenizers import Tokenizer

PLE = "/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf"
HEADER_BYTES = 64
FRACTIONS = (0.50, 0.25, 0.10, 0.01)


def trace_domain(path: Path) -> dict:
    tokenizer = Tokenizer.from_file(str(p3.CACHE / "small" / "tokenizer-compat" / "tokenizer.json"))
    text = path.read_text(encoding="utf-8")
    out = {}
    for split, part in (("calibration", text[: len(text) // 2]), ("heldout", text[len(text) // 2 :])):
        ids = tokenizer.encode(part, add_special_tokens=False).ids
        rows, _ = ple_rows_for_tokens(ids)
        flat = rows.reshape(-1).astype(np.int64)
        uniq, counts = np.unique(flat, return_counts=True)
        out[split] = {"row_ids": uniq, "counts": counts.astype(np.int32)}
    return out


def f32_from_u16(x: np.ndarray) -> np.ndarray:
    return (x.astype(np.uint32) << 16).view(np.float32)


def head_energy(rows: np.ndarray, ids: np.ndarray, hs: list[np.ndarray]) -> np.ndarray:
    out = np.empty(len(rows), dtype=np.float32)
    heads = p3.head_of_rows(ids)
    for h in range(16):
        mask = heads == h
        if not np.any(mask):
            continue
        x = rows[mask].astype(np.float32, copy=False)
        hh = hs[h]
        out[mask] = np.sqrt(np.maximum(np.sum((x @ hh) * x, axis=1), 0.0))
    return out


def percentile_scores(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    ref = np.sort(reference.astype(np.float32))
    return np.searchsorted(ref, values, side="right") / len(ref)


def retained_exact_bytes(nrows: int) -> tuple[int, str]:
    sparse = HEADER_BYTES + nrows * (256 + 4)
    bitmap = HEADER_BYTES + (p3.TOTAL_ROWS + 7) // 8 + nrows * 256 + 4 * ((p3.TOTAL_ROWS + 4095) // 4096)
    if sparse <= bitmap:
        return sparse, "sparse_sorted_exact_rows_else_zero"
    return bitmap, "bitmap_plus_blocked_rank_exact_rows_else_zero"


def main() -> None:
    t0 = time.time()
    outdir = ROOT / "results" / "phase3" / "cpu2"
    base_traces = p3.trace_domains()
    fit_ids, eval_ids, meta = p3.choose_rows(base_traces, 12288, 1536)
    traces = dict(base_traces)
    english_path = ROOT / "data" / "phase2b" / "english_2048.txt"
    if english_path.exists():
        traces["english"] = trace_domain(english_path)
    all_ids = np.sort(np.unique(np.concatenate([fit_ids, eval_ids])))
    u16 = p3.fetch_rows(all_ids, workers=8)
    pos = {int(r): i for i, r in enumerate(all_ids.tolist())}
    fit_rows = p3.bf16_u16_to_f32(u16[[pos[int(r)] for r in fit_ids.tolist()]]).reshape(len(fit_ids), p3.WIDTH).copy()
    ev = p3.bf16_u16_to_f32(u16[[pos[int(r)] for r in eval_ids.tolist()]]).reshape(len(eval_ids), p3.WIDTH).copy()
    proj, hs, _, _ = p3.load_projections()
    counts_lookup = meta["counts"]
    domain_counts = counts_lookup["domains"]
    cal_counts = {}
    for d in traces.values():
        p3.add_counts(cal_counts, d["calibration"]["row_ids"], d["calibration"]["counts"])

    rng = np.random.default_rng(p3.SEED + 91)
    random_ids = np.sort(rng.choice(p3.TOTAL_ROWS, size=4096, replace=False).astype(np.int64))
    reader = GGUFReader(PLE)
    tensor = reader.tensors[0]
    raw = np.asarray(tensor.data[random_ids])
    random_rows = f32_from_u16(raw.view("<u2").reshape(len(random_ids), p3.WIDTH)).copy()

    energies = {
        "fit": head_energy(fit_rows, fit_ids, hs),
        "eval": head_energy(ev, eval_ids, hs),
        "random": head_energy(random_rows, random_ids, hs),
    }
    max_count = max(cal_counts.values()) if cal_counts else 1
    breadth_cal = {}
    for d in traces.values():
        for row in np.unique(d["calibration"]["row_ids"]).tolist():
            breadth_cal[int(row)] = breadth_cal.get(int(row), 0) + 1

    def features(ids: np.ndarray, energy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        epct = percentile_scores(energy, energies["random"])
        count = np.array([cal_counts.get(int(r), 0) for r in ids.tolist()], dtype=np.float32)
        freq = np.log1p(count) / np.log1p(max_count)
        breadth = np.array([breadth_cal.get(int(r), 0) for r in ids.tolist()], dtype=np.float32) / max(len(traces), 1)
        return epct, freq, breadth

    feats = {k: features(ids, energies[k]) for k, ids in (("fit", fit_ids), ("eval", eval_ids), ("random", random_ids))}

    def structural_score(k: str) -> np.ndarray:
        return feats[k][0]

    def combined_score(k: str) -> np.ndarray:
        epct, freq, breadth = feats[k]
        return 0.50 * epct + 0.35 * freq + 0.15 * breadth

    state = {
        "importance_meta": {
            "hs": np.stack(hs).astype(np.float32),
            "cal_counts": {int(k): int(v) for k, v in cal_counts.items()},
            "breadth_cal": {int(k): int(v) for k, v in breadth_cal.items()},
            "max_count": int(max_count),
            "energy_reference": energies["random"].astype(np.float32),
            "weights": {"energy": 0.50, "frequency": 0.35, "domain_breadth": 0.15},
            "breadth_domains": int(len(traces)),
        }
    }
    records = []

    def add(name: str, family: str, mask: np.ndarray, target_fraction: float, score_kind: str) -> None:
        recon = np.zeros_like(ev)
        recon[mask] = ev[mask]
        est_rows = int(round(target_fraction * p3.TOTAL_ROWS))
        total_bytes, access = retained_exact_bytes(est_rows)
        bpr = total_bytes / p3.TOTAL_ROWS
        rec = p3.evaluate_method(name, family, ev, recon, eval_ids, counts_lookup, domain_counts, proj, hs, bpr, 0, 0.0, access, f"target retained fraction {target_fraction:.2f}; sample eval retained {mask.mean():.4f}; selection uses {score_kind}")
        rec["total_bytes"] = float(total_bytes)
        rec["total_gib"] = float(total_bytes / 1024**3)
        rec["compression_vs_bf16"] = float((p3.TOTAL_ROWS * 256.0) / total_bytes)
        rec["target_retained_fraction"] = float(target_fraction)
        rec["eval_sample_retained_fraction"] = float(mask.mean())
        records.append(rec)

    eval_ids_list = [int(r) for r in eval_ids.tolist()]
    for family, scorer in (("structural-importance retention", structural_score), ("combined-importance retention", combined_score)):
        tag = "structural" if family.startswith("structural") else "combined"
        random_scores = scorer("random")
        fit_scores = scorer("fit")
        eval_scores = scorer("eval")
        for frac in FRACTIONS:
            # Thresholds are estimated from uniform random table rows, not heldout rows.
            threshold = float(np.quantile(random_scores, 1.0 - frac))
            mask = eval_scores >= threshold
            name = f"retain{int(frac * 100)}pct_{tag}_exact"
            add(name, family, mask, frac, tag)
            state[name] = {
                "threshold": threshold,
                "mode": tag,
            }
            print(json.dumps({"name": name, "threshold": threshold, "eval_retained": float(mask.mean()), "random_retained": float((random_scores >= threshold).mean())}))

    out = outdir / "ple_importance_retention_results.csv"
    fieldnames = sorted({k for r in records for k in r})
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        w.writerows(records)
    state_path = outdir / "ple_importance_retention_state.pkl"
    with state_path.open("wb") as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
    meta_out = {
        "random_reference_rows": int(len(random_ids)),
        "target_fractions": list(FRACTIONS),
        "formula": "combined=0.50*energy_percentile+0.35*log_frequency_scaled+0.15*domain_breadth; structural=energy_percentile",
        "fit_rows": int(len(fit_ids)),
        "eval_rows": int(len(eval_ids)),
        "breadth_domains": int(len(traces)),
        "breadth_definition": "number of calibration domains containing the row at least once",
    }
    (outdir / "importance_retention_metadata.json").write_text(json.dumps(meta_out, indent=2) + "\n")
    print(json.dumps({"records": len(records), "wall_time_s": time.time() - t0, "out": str(out), "state": str(state_path)}, indent=2))


if __name__ == "__main__":
    main()
