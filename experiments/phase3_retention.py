#!/usr/bin/env python3
"""Calibration/heldout PLE retention policies with explicit sparse storage accounting."""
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

import phase3_ple_compression as p3
from ngram_trace_analysis import ple_rows_for_tokens
from phase3_scalar_highbit import affine_quantize
from tokenizers import Tokenizer

HEADER_BYTES = 64


def trace_rows(path: Path) -> np.ndarray:
    tokenizer = Tokenizer.from_file(str(p3.CACHE / "small" / "tokenizer-compat" / "tokenizer.json"))
    text = path.read_text(encoding="utf-8")
    ids = tokenizer.encode(text[: len(text) // 2], add_special_tokens=False).ids
    rows, _ = ple_rows_for_tokens(ids)
    return np.array(sorted(set(int(r) for r in rows.reshape(-1))), dtype=np.uint32)


def sparse_exact_bytes(nrows: int) -> int:
    # BF16 payload + uint32 row id; row rank in the sorted array is the storage index.
    return HEADER_BYTES + nrows * (256 + 4)


def main() -> None:
    t0 = time.time()
    outdir = ROOT / "results" / "phase3" / "cpu2"
    traces = p3.trace_domains()
    fit_ids, eval_ids, meta = p3.choose_rows(traces, 12288, 1536)
    all_ids = np.sort(np.unique(np.concatenate([fit_ids, eval_ids])))
    u16 = p3.fetch_rows(all_ids, workers=8)
    pos = {int(r): i for i, r in enumerate(all_ids.tolist())}
    ev = p3.bf16_u16_to_f32(u16[[pos[int(r)] for r in eval_ids.tolist()]]).reshape(len(eval_ids), p3.WIDTH).copy()
    proj, hs, _, _ = p3.load_projections()
    counts_lookup = meta["counts"]
    domain_counts = counts_lookup["domains"]
    cal_counts = counts_lookup["calibration"]

    union = np.array(sorted({int(r) for d in traces.values() for r in d["calibration"]["row_ids"].tolist()}), dtype=np.uint32)
    recurrent = np.array(sorted(r for r, c in cal_counts.items() if c > 1), dtype=np.uint32)
    by_freq = sorted(((int(c), int(r)) for r, c in cal_counts.items()), reverse=True)
    ntop = max(1, int(round(0.10 * len(by_freq))))
    top10 = np.array(sorted(r for c, r in by_freq[:ntop]), dtype=np.uint32)
    domain_rows = {
        domain: np.array(sorted(int(r) for r in d["calibration"]["row_ids"].tolist()), dtype=np.uint32)
        for domain, d in traces.items()
    }
    english_path = ROOT / "data" / "phase2b" / "english_2048.txt"
    if english_path.exists():
        domain_rows["english"] = trace_rows(english_path)
        englishplus = np.array(sorted(set(union.tolist()) | set(domain_rows["english"].tolist())), dtype=np.uint32)
    else:
        englishplus = union

    state = {
        "retain_calib_union_exact": {"hot_rows": union},
        "retain_calib_recurrent_exact": {"hot_rows": recurrent},
        "retain_calib_top10_exact": {"hot_rows": top10},
    }
    for domain, rows in domain_rows.items():
        state[f"retain_{domain}_calib_exact"] = {"hot_rows": rows}
    if "english" in domain_rows:
        state["retain_englishplus_union_exact"] = {"hot_rows": englishplus}

    records = []

    def add(name: str, family: str, recon: np.ndarray, total_bytes: int, access: str, notes: str) -> None:
        bpr = total_bytes / p3.TOTAL_ROWS
        records.append(p3.evaluate_method(
            name, family, ev, recon, eval_ids, counts_lookup, domain_counts, proj, hs,
            bpr, 0, 0.0, access, notes,
        ))
        records[-1]["total_bytes"] = float(total_bytes)
        records[-1]["total_gib"] = float(total_bytes / 1024**3)
        records[-1]["compression_vs_bf16"] = float((p3.TOTAL_ROWS * 256.0) / max(total_bytes, 1))

    add("zero_ple", "zero/ablation", np.zeros_like(ev), HEADER_BYTES, "no_table", "all PLE rows replaced by zero")
    for name, rows in [
        ("retain_calib_union_exact", union),
        ("retain_calib_recurrent_exact", recurrent),
        ("retain_calib_top10_exact", top10),
    ]:
        hotset = {int(x) for x in rows.tolist()}
        mask = np.array([int(r) in hotset for r in eval_ids.tolist()], dtype=bool)
        recon = np.zeros_like(ev)
        recon[mask] = ev[mask]
        total = sparse_exact_bytes(len(rows))
        add(name, "frequency/domain retention", recon, total, "sparse_sorted_exact_rows_else_zero", f"{len(rows)} exact BF16 rows; all others zero")
    for domain, rows in domain_rows.items():
        hotset = {int(x) for x in rows.tolist()}
        mask = np.array([int(r) in hotset for r in eval_ids.tolist()], dtype=bool)
        recon = np.zeros_like(ev)
        recon[mask] = ev[mask]
        total = sparse_exact_bytes(len(rows))
        add(f"retain_{domain}_calib_exact", "domain-aware retention", recon, total, "sparse_sorted_exact_rows_else_zero", f"{len(rows)} exact BF16 rows from {domain} calibration; all others zero")
    if "english" in domain_rows:
        hotset = {int(x) for x in englishplus.tolist()}
        mask = np.array([int(r) in hotset for r in eval_ids.tolist()], dtype=bool)
        recon = np.zeros_like(ev)
        recon[mask] = ev[mask]
        add("retain_englishplus_union_exact", "domain-aware retention", recon, sparse_exact_bytes(len(englishplus)), "sparse_sorted_exact_rows_else_zero", f"{len(englishplus)} exact BF16 rows from six-domain union plus English calibration; all others zero")

    # Frequency-plus-precision tier: exact recurrent rows, scalar4 calibration singleton rows, zero unseen.
    rec4, _, _ = affine_quantize(ev, 4)
    singleton = np.array(sorted(r for r, c in cal_counts.items() if c == 1), dtype=np.uint32)
    recset = {int(x) for x in recurrent.tolist()}
    singlesset = {int(x) for x in singleton.tolist()}
    recon = np.zeros_like(ev)
    ids_list = [int(r) for r in eval_ids.tolist()]
    mask_exact = np.array([r in recset for r in ids_list], dtype=bool)
    mask_scalar = np.array([r in singlesset for r in ids_list], dtype=bool)
    recon[mask_exact] = ev[mask_exact]
    recon[mask_scalar] = rec4[mask_scalar]
    # Two sparse sorted partitions; uint32 row ids included in both.
    total = HEADER_BYTES + len(recurrent) * (256 + 4) + len(singleton) * (68 + 4)
    add("tier_recurrent_exact_calibsingle_scalar4_zero_unseen", "frequency-tiered retention", recon, total, "two_sparse_partitions_else_zero", "exact recurrent rows; scalar4 calibration singleton rows; unseen rows zero")

    state["tier_recurrent_exact_calibsingle_scalar4_zero_unseen"] = {
        "exact_rows": recurrent,
        "scalar4_rows": singleton,
    }

    out = outdir / "ple_retention_results.csv"
    fieldnames = sorted({k for r in records for k in r})
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        w.writerows(records)
    state_path = outdir / "ple_retention_state.pkl"
    with state_path.open("wb") as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
    meta_out = {
        "union_calibration_rows": int(len(union)),
        "recurrent_rows": int(len(recurrent)),
        "top10_rows": int(len(top10)),
        "domain_calibration_rows": {k: int(len(v)) for k, v in domain_rows.items()},
        "table_rows": p3.TOTAL_ROWS,
        "retained_row_fraction_union": len(union) / p3.TOTAL_ROWS,
        "retained_row_fraction_recurrent": len(recurrent) / p3.TOTAL_ROWS,
        "english_calibration_rows": int(len(domain_rows.get("english", []))),
        "englishplus_union_rows": int(len(englishplus)),
    }
    (outdir / "retention_metadata.json").write_text(json.dumps(meta_out, indent=2) + "\n")
    print(json.dumps({"records": len(records), "wall_time_s": time.time() - t0, "out": str(out), "state": str(state_path)}, indent=2))


if __name__ == "__main__":
    main()
