#!/usr/bin/env python3
"""Representative stratified-random-row lossless compression check.

The bounded teacher rows are frequency-selected and can overstate compressibility. This
script repeats the real block-zstd measurement on the frozen Phase6 stratified random rows
(1024 rows per head) to avoid that selection bias. It does not use validation text.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import zstandard as zstd

from phase12_common import OUT, ROOT, json_dump, write_csv
from ple_codecs import decode_rows, encode_rows
from phase12_common import rel_l2_rows
from lossless_compression_audit import entropy_bits_per_byte

sys.path.insert(0, str(ROOT / "experiments" / "phase11" / "working_model_rc1"))
sys.path.insert(0, str(ROOT / "experiments" / "phase8" / "ple_deployment"))
from runtime_reference import head_for_rows  # noqa: E402
from streaming_encoder import encode_rows_exact  # noqa: E402


def compress_ratio(payload: np.ndarray, block_size: int, level: int = 19) -> tuple[int, float, int]:
    cctx = zstd.ZstdCompressor(level=level)
    dctx = zstd.ZstdDecompressor()
    total = 0
    raw_total = 0
    mismatches = 0
    for start in range(0, len(payload), block_size):
        raw = payload[start:start + block_size].tobytes()
        comp = cctx.compress(raw)
        total += len(comp)
        raw_total += len(raw)
        mismatches += int(dctx.decompress(comp, max_output_size=len(raw)) != raw)
    return total, total / raw_total, mismatches


def main() -> None:
    z = np.load(ROOT / "data" / "phase6_random_rows.npz")
    ids = z["ids"].astype(np.int64)
    bits = z["u16"].astype(np.uint16)
    heads = head_for_rows(ids).astype(np.int8)
    order = np.lexsort((ids, heads))
    ids = ids[order]
    bits = bits[order]
    heads = heads[order]
    rows = (bits.astype(np.uint32) << 16).view(np.float32).copy()
    payloads = {}
    for codec in ["scalar_lloyd2_rms", "scalar_lloyd4_rms", "gguf_q4_0", "gguf_iq4_nl", "gguf_q8_0", "bf16_exact"]:
        payloads[codec] = encode_rows(codec, rows, heads)
    # Exact M17 encode of the stratified random rows through the production streaming-encoder kernel.
    cb = np.load(ROOT / "research" / "phase11" / "working_model_rc1" / "PLE_RC1_CODEBOOKS_BF16.npz")
    grams = np.load(ROOT / "research" / "phase11" / "working_model_rc1" / "PVQ_ENCODING_GRAM_BLOCKS.npz")
    pvq = []
    for h in range(16):
        sel = np.where(heads == h)[0]
        part = encode_rows_exact(bits[sel], h, 1, cb[f"head{h}_shape_bf16_bits"], cb[f"head{h}_scale_bf16_bits"], grams[f"head{h}_value_gram_f64"])
        for j, p in zip(sel, part):
            pvq.append((int(j), p))
    pvq.sort()
    payloads["pvq17_m17"] = np.stack([np.frombuffer(p, dtype=np.uint8) for _j, p in pvq])
    rows_out = []
    rel_stats = {}
    for codec, payload in payloads.items():
        dec = decode_rows(codec, payload, heads)
        rel = rel_l2_rows(rows, dec)
        rel_stats[codec] = {"random_row_rel_l2_mean": float(np.mean(rel)), "random_row_rel_l2_p90": float(np.percentile(rel, 90))}
    for codec, payload in payloads.items():
        for block in [64, 256]:
            compressed, ratio, mismatch = compress_ratio(payload, block)
            rows_out.append({
                "codec": codec,
                "sample_population": "phase6_stratified_random_rows_1024_per_head",
                "row_count": len(payload),
                "payload_bytes_per_row": payload.shape[1],
                "block_size_rows": block,
                "compressed_payload_bytes": compressed,
                "compression_ratio_vs_raw_payload": ratio,
                "projected_fulltable_effective_bytes_per_row": ratio * payload.shape[1],
                "payload_byte_entropy_bits_per_byte": entropy_bits_per_byte(payload.tobytes()),
                **rel_stats[codec],
                "exact_roundtrip_mismatches": mismatch,
                "evidence": "MEASURED actual zstd compressed bytes on frozen stratified random rows; archive metadata not included in this supplemental ratio; full-table size is ANALYTICAL projection",
            })
            print(json.dumps({"event": "phase12_random_lossless", "codec": codec, "block": block, "ratio": ratio}))
    write_csv(OUT / "LOSSLESS_RANDOM_ROWS.csv", rows_out)
    json_dump(OUT / "LOSSLESS_RANDOM_AUDIT.json", {"rows": len(rows_out), "selection": "frozen Phase6 stratified random rows; no validation usage"})
    print(json.dumps({"event": "phase12_random_lossless_done"}))


if __name__ == "__main__":
    main()
