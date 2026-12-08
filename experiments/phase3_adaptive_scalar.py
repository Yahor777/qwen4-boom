#!/usr/bin/env python3
"""Adaptive high-bit scalar PLE quantization using calibration access frequency."""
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
from phase3_scalar_highbit import affine_quantize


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
    by_freq = sorted(((int(c), int(r)) for r, c in cal_counts.items()), reverse=True)
    recurrent = np.array(sorted(r for c, r in by_freq if c > 1), dtype=np.uint32)
    ntop = max(1, int(round(0.10 * len(by_freq))))
    top10 = np.array(sorted(r for c, r in by_freq[:ntop]), dtype=np.uint32)

    rec4, _, _ = affine_quantize(ev, 4)
    rec6, _, _ = affine_quantize(ev, 6)
    records = []
    state = {}

    def add(name: str, hot: np.ndarray, hot_recon: np.ndarray, delta_bytes: int, label: str) -> None:
        hotset = {int(x) for x in hot.tolist()}
        mask = np.array([int(r) in hotset for r in eval_ids.tolist()], dtype=bool)
        rec = rec4.copy()
        rec[mask] = hot_recon[mask]
        # Two random-access partitions: 68-byte scalar4 cold records and fixed-width hot records.
        # The sorted uint32 hot-row list doubles as the hot partition index; rank is the hot offset.
        nhot = int(len(hot))
        bpr = 68.0 + delta_bytes * nhot / p3.TOTAL_ROWS
        index_bytes = 4 * nhot
        m = p3.evaluate_method(
            name,
            "adaptive precision by calibration frequency",
            ev,
            rec,
            eval_ids,
            counts_lookup,
            domain_counts,
            proj,
            hs,
            bpr,
            index_bytes,
            0.0,
            "two_partition_sorted_hot_index_binary_search",
            f"scalar4 cold rows + {label}; {nhot} hot rows; sorted u32 row-id index included",
        )
        records.append(m)
        state[name] = {"hot_rows": hot.astype(np.uint32), "mode": label, "low_bits": 4}

    add("adaptive_scalar4_recurrent_exact", recurrent, ev, 256 - 68, "exact BF16 recurrent rows")
    add("adaptive_scalar4_recurrent_6bit", recurrent, rec6, 100 - 68, "scalar6 recurrent rows")
    add("adaptive_scalar4_top10cal_exact", top10, ev, 256 - 68, "exact BF16 top-10% calibration rows")

    out = outdir / "ple_compression_adaptive_scalar.csv"
    fieldnames = sorted({k for r in records for k in r})
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        w.writerows(records)
    state_path = outdir / "ple_adaptive_scalar_state.pkl"
    with state_path.open("wb") as f:
        pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
    hotset_recurrent = {int(x) for x in recurrent.tolist()}
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(p3.CACHE / "small" / "tokenizer-compat" / "tokenizer.json"))
    token_coverage = {}
    for domain, rel in p3.DOMAINS.items():
        text = (ROOT / rel).read_text(encoding="utf-8")
        ids = tokenizer.encode(text[len(text) // 2:], add_special_tokens=False).ids
        token_rows, _ = p3.ple_rows_for_tokens(ids)
        frac = np.mean(np.isin(token_rows, list(hotset_recurrent)), axis=1)
        token_coverage[domain] = {
            "mean_hot_fraction_among_16_rows": float(frac.mean()),
            "tokens_halfhot_fraction": float(np.mean(frac >= 0.5)),
            "tokens_allhot_fraction": float(np.mean(frac == 1.0)),
        }
    meta_out = {
        "calibration_unique_rows": len(by_freq),
        "recurrent_rows_count_gt1": int(len(recurrent)),
        "top10_calibration_rows": int(len(top10)),
        "recurrent_calibration_access_coverage": float(sum(c for c, r in by_freq if c > 1) / sum(c for c, r in by_freq)),
        "top10_calibration_access_coverage": float(sum(c for c, r in by_freq[:ntop]) / sum(c for c, r in by_freq)),
        "heldout_token_hot_coverage": token_coverage,
    }
    (outdir / "adaptive_scalar_metadata.json").write_text(json.dumps(meta_out, indent=2) + "\n")
    print(json.dumps({"records": len(records), "wall_time_s": time.time() - t0, "out": str(out), "state": str(state_path)}, indent=2))


if __name__ == "__main__":
    main()
