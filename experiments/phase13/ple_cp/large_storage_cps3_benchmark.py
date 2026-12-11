#!/usr/bin/env python3
"""Production-footprint paging diagnostic for grouped CPS3 random lookup.

This is not a semantic full-table artifact: bounded encoded rows are repeated only
to reproduce approximate storage/page-cache footprint on this Linux VM.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from phase13_common import OUT, ROOT, VALID_ROW_END, load_all, write_csv
from cp_format import CPS3_STREAM_MAGIC, ENCODED_STREAM_HEADER
from cp_trellis import compile_native_encoder, load_hyb_lut
from build_cps3_artifacts import pack_contiguous


def read_transport(path: Path) -> np.ndarray:
    data = path.read_bytes()
    magic, _version, row_bytes, count, _reserved = ENCODED_STREAM_HEADER.unpack(data[:ENCODED_STREAM_HEADER.size])
    if magic != CPS3_STREAM_MAGIC or row_bytes != 17:
        raise ValueError("not a CPS3 transport stream")
    out = np.zeros((count, 17), dtype=np.uint8)
    pos = ENCODED_STREAM_HEADER.size
    for i in range(count):
        pos += 4
        out[i] = np.frombuffer(data[pos:pos + 17], dtype=np.uint8)
        pos += 17
    return out


def main() -> None:
    rows, _s, _w, _g = load_all()
    _centers, lut = load_hyb_lut()
    transport = read_transport(OUT / "cp1p0_s3_bounded.cpenc13")
    scale_table = np.load(OUT / "cp1p0_s3_scale_indices.npz")["centers_u8"].astype(np.uint8)
    block = pack_contiguous(transport)
    groups_total = (VALID_ROW_END + 7) // 8
    target_bytes = groups_total * 131
    exe = compile_native_encoder(ROOT)
    records = []
    with tempfile.TemporaryDirectory(dir=OUT) as td:
        td = Path(td)
        pp = td / "large.cps3"
        lp = td / "lut.f32"
        sp = td / "scales.u8"
        lp.write_bytes(np.ascontiguousarray(lut, dtype=np.float32).tobytes())
        sp.write_bytes(scale_table.tobytes())
        with pp.open("wb") as f:
            written = 0
            while written < target_bytes:
                chunk = block[:min(len(block), target_bytes - written)]
                f.write(chunk)
                written += len(chunk)
        for mode in ("benchs3", "benchs3mlp"):
            cmd = [str(exe), mode, str(lp), str(pp), str(VALID_ROW_END), str(sp)]
            if mode.endswith("mlp"):
                cmd += [str(OUT / "cp1p0_s3_mlp_denoiser.cpmlp13")]
            cmd += ["4096"]
            result = json.loads(subprocess.check_output(cmd, text=True))
            records.append({
                "codec": "cp1p0_s3_base" if mode == "benchs3" else "cp1p0_s3_mlp_denoiser",
                "logical_rows": VALID_ROW_END,
                "file_bytes": target_bytes,
                **result,
                "method": "MEASURED Linux VM production-footprint mmap diagnostic; payload bytes are repeated bounded rows solely for paging footprint, not semantic full-table content; cold pass after posix_fadvise DONTNEED; not Windows/RX570/100MB/s measurement; MLP head routing synthetic modulo-16",
            })
    write_csv(OUT / "LARGE_STORAGE_CPS3_LOOKUP_BENCHMARK.csv", records)
    print(json.dumps({"event": "large_cps3_benchmark", "rows": len(records)}, sort_keys=True))


if __name__ == "__main__":
    main()
