#!/usr/bin/env python3
"""Large-file mmap/storage lookup diagnostic for CP payload-sized random rows.

The large payload is filled by repeating the real bounded CP payload. It is not a
semantic full-table artifact and must not be used for quality; it only makes the
storage/page-cache footprint production-sized for access-latency measurement.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from phase13_common import OUT, ROOT, VALID_ROW_END, json_dump
from cp_trellis import compile_native_encoder, convert_bf16_cp_payload_to_log8, load_hyb_lut, step_bits_for_bpp


def make_large_payload(bpp: float, out_path: Path) -> dict:
    prefix = f"cp{str(bpp).replace('.', 'p')}"
    small = convert_bf16_cp_payload_to_log8(np.load(OUT / f"{prefix}_bf16_payload.npy"), bpp)
    row_bytes = small.shape[1]
    total = VALID_ROW_END * row_bytes
    block_rows = max(1, (1 << 20) // row_bytes)
    block = np.ascontiguousarray(np.resize(small.reshape(-1), block_rows * row_bytes).astype(np.uint8)).tobytes()
    t0 = time.perf_counter()
    written = 0
    with out_path.open("wb") as f:
        while written < total:
            n = min(len(block), total - written)
            f.write(block[:n])
            written += n
        f.flush()
        os.fsync(f.fileno())
    os.sync()
    return {"row_bytes": row_bytes, "rows": VALID_ROW_END, "bytes": total, "write_wall_time_s": time.perf_counter() - t0}


def main() -> None:
    centers, lut = load_hyb_lut()
    exe = compile_native_encoder(ROOT)
    rows = []
    with tempfile.TemporaryDirectory(dir=OUT) as td0:
        td = Path(td0)
        lut_path = td / "lut.f32"
        lut_path.write_bytes(np.ascontiguousarray(lut, dtype=np.float32).tobytes())
        for bpp in (1.0, 2.0):
            payload_path = td / f"large_cp{bpp}.bin"
            meta = make_large_payload(bpp, payload_path)
            out = subprocess.check_output([str(exe), "bench", str(lut_path), str(payload_path), str(meta["rows"]), str(step_bits_for_bpp(bpp)), "log8", "4096"], text=True)
            rec = json.loads(out)
            rec.update({
                "codec": f"cp{str(bpp).replace('.', 'p')}_log8_large_storage_diagnostic",
                **meta,
                "method": "MEASURED mmap random decode over production-sized sparse-table-sized payload on this Linux VM; payload content is repeated bounded rows for storage footprint only; posix_fadvise DONTNEED after fsync, not a Windows/RX570 target measurement",
            })
            rows.append(rec)
            payload_path.unlink()
    import csv
    path = OUT / "LARGE_STORAGE_LOOKUP_BENCHMARK.csv"
    keys = sorted(set().union(*(r.keys() for r in rows)))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, keys, lineterminator="\n")
        w.writeheader(); w.writerows(rows)
    print(json.dumps({"event": "phase13_large_storage_lookup", "rows": len(rows)}, sort_keys=True))


if __name__ == "__main__":
    main()
