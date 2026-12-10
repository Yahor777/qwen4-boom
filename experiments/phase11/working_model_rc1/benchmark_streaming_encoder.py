#!/usr/bin/env python3
"""Bounded throughput/exactness benchmark for the streaming PVQ encoder."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase11_common import OUT, P10_OUT, json_dump, load_all  # noqa: E402
from ple_rc1_format import unpack_row_payload  # noqa: E402
from streaming_encoder import encode_rows_exact  # noqa: E402

VALID_ROWS = 160_003_086


def main() -> None:
    rows, _seqs, _w, _grams = load_all()
    z = np.load(P10_OUT / "METRIC_VECTOR_CODEC_STATE.npz")
    zg = np.load(OUT / "PVQ_ENCODING_GRAM_BLOCKS.npz")
    cb = np.load(OUT / "PLE_RC1_CODEBOOKS_BF16.npz")
    h = 0
    idx = np.nonzero(rows["heads"] == h)[0][:1024]
    bits = (rows["values"][idx].astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    # warmup outside measurement
    encode_rows_exact(bits[:64], h, 1, cb[f"head{h}_shape_bf16_bits"], cb[f"head{h}_scale_bf16_bits"], zg[f"head{h}_value_gram_f64"])
    times = []
    payloads = None
    for _ in range(3):
        t = time.time()
        payloads = encode_rows_exact(bits, h, 1, cb[f"head{h}_shape_bf16_bits"], cb[f"head{h}_scale_bf16_bits"], zg[f"head{h}_value_gram_f64"])
        times.append(time.time() - t)
    mismatches = 0
    for j, i in enumerate(idx):
        a, sc = unpack_row_payload(payloads[j], 1)
        mismatches += int(not np.array_equal(a, z["pvq_b8_k256_exact_fullgram_assignment"][i]) or sc != int(z["pvq_b8_k256_exact_fullgram_scale_index"][i]))
    best = min(times)
    rate = len(idx) / best
    json_dump(OUT / "STREAMING_ENCODER_BENCH.json", {
        "rows_per_batch": len(idx),
        "head": h,
        "repeat_times_s": times,
        "best_rows_per_second": rate,
        "exact_assignment_scale_mismatches": mismatches,
        "projected_full_valid_rows_seconds_at_best_rate": VALID_ROWS / rate,
        "projected_full_valid_rows_hours_at_best_rate": VALID_ROWS / rate / 3600,
        "evidence": "MEASURED on 1024 real bounded head0 rows after warmup; projection is ANALYTICAL linear extrapolation, not a full-table measurement",
    })
    print({"event": "phase11_encoder_bench", "rows_per_second": rate, "mismatches": mismatches, "hours": VALID_ROWS / rate / 3600})


if __name__ == "__main__":
    main()
