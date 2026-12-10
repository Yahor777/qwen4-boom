#!/usr/bin/env python3
"""Build deterministic scalar_lloyd2_rms control test vectors for Agent1/Agent4."""
from __future__ import annotations

import json

import numpy as np

from phase12_common import RESEARCH, bf16_bits, json_dump, load_all, savez_deterministic
from ple_codecs import decode_rows, encode_rows


def main() -> None:
    rows, _seqs, _weights, _grams = load_all()
    picks = []
    for h in range(16):
        inds = np.where(rows["heads"] == h)[0]
        if len(inds) < 8:
            raise ValueError(f"head {h} has too few bounded rows")
        picks.extend(inds[:8].tolist())
    pos = np.asarray(picks, dtype=np.int64)
    payload = encode_rows("scalar_lloyd2_rms", rows["values"][pos], rows["heads"][pos], pos)
    dec = decode_rows("scalar_lloyd2_rms", payload, rows["heads"][pos])
    original_bits = bf16_bits(rows["values"][pos])
    decoded_bits = bf16_bits(dec)
    path = RESEARCH / "SCALAR2_CONTROL_TEST_VECTORS.npz"
    savez_deterministic(
        path,
        row_id=rows["ids"][pos].astype(np.uint32),
        head=rows["heads"][pos].astype(np.uint8),
        original_bf16_bits=original_bits.astype(np.uint16),
        scalar2_payload=payload.astype(np.uint8),
        decoded_bf16_bits=decoded_bits.astype(np.uint16),
    )
    spec = {
        "schema": "qwen4boom.phase12.scalar2-control-vectors.v1",
        "rows": int(len(pos)),
        "rows_per_head": 8,
        "endianness": "little-endian",
        "payload_bytes_per_row": 34,
        "scale": "first two payload bytes are BF16 bits of per-row RMS scale",
        "indices": "remaining 32 bytes are 128 little-endian bit-packed 2-bit Lloyd indices",
        "decode": "decode_rows('scalar_lloyd2_rms') in experiments/phase12/ple_quality/ple_codecs.py; decoded output is BF16-rounded",
        "selection": "first 8 bounded unique rows per head; no validation fitting",
    }
    json_dump(RESEARCH / "SCALAR2_CONTROL_SPEC.json", spec)
    print(json.dumps({"event": "phase12_scalar2_control_vectors", "rows": len(pos)}))


if __name__ == "__main__":
    main()
