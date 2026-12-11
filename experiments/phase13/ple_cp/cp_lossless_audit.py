#!/usr/bin/env python3
"""Lossless compression audit for fixed-size CP payload bitstreams."""
from __future__ import annotations

import json

import numpy as np
import zstandard as zstd

from phase13_common import OUT, json_dump, write_csv
from cp_trellis import convert_bf16_cp_payload_to_log8, cp_code_bytes


def entropy_bits_per_byte(raw: bytes) -> float:
    counts = np.bincount(np.frombuffer(raw, dtype=np.uint8), minlength=256).astype(np.float64)
    p = counts[counts > 0] / counts.sum()
    return float(-np.sum(p * np.log2(p)))


def main() -> None:
    records = []
    for bpp in (1.0, 1.5, 2.0):
        prefix = f"cp{str(bpp).replace('.', 'p')}"
        payload = convert_bf16_cp_payload_to_log8(np.load(OUT / f"{prefix}_bf16_payload.npy"), bpp)
        code_len = cp_code_bytes(bpp)
        for population, arr in [
            ("payload_with_log8_scale", payload),
            ("trellis_code_only", payload[:, :code_len]),
            ("scale_only", payload[:, code_len:]),
        ]:
            raw = arr.tobytes()
            rec = {
                "codec": f"{prefix}_log8",
                "population": population,
                "rows": len(arr),
                "raw_bytes": len(raw),
                "byte_entropy_bits_per_byte": entropy_bits_per_byte(raw),
                "evidence": "MEASURED bounded real-row payload lossless audit; zstd is a diagnostic compressor, not a deployable random-access format",
            }
            for level in (3, 19):
                comp = zstd.ZstdCompressor(level=level).compress(raw)
                rec[f"zstd{level}_bytes"] = len(comp)
                rec[f"zstd{level}_ratio_vs_raw"] = len(comp) / len(raw)
            records.append(rec)
            print(json.dumps({"event": "phase13_cp_lossless", "codec": rec["codec"], "population": population, "zstd19": rec["zstd19_ratio_vs_raw"]}, sort_keys=True))
    write_csv(OUT / "CP_LOSSLESS_AUDIT.csv", records)
    print(json.dumps({"event": "phase13_cp_lossless_complete", "rows": len(records)}, sort_keys=True))


if __name__ == "__main__":
    main()
