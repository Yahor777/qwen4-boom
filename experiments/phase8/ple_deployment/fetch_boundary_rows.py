#!/usr/bin/env python3
"""Fetch three boundary PLE rows by small HTTP range reads; no checkpoint download."""
from __future__ import annotations

import sys
import urllib.request
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments" / "phase5" / "ple_compensation"))
sys.path.insert(0, str(ROOT / "src"))

from phase5_common import CACHE, REPO, REVISION, ROW_BYTES, resolve_urls, row_tensor_name  # noqa: E402
from qwen4boom.hf_stream import HfStreamingCheckpoint  # noqa: E402

OUT = ROOT / "results" / "phase8" / "ple_deployment"
BOUNDARY_IDS = np.array([0, 160003085, 160003583], dtype=np.int64)


def savez_deterministic(path: Path, **arrays: np.ndarray) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for name in sorted(arrays):
            bio = BytesIO()
            np.save(bio, arrays[name], allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            zf.writestr(info, bio.getvalue(), compresslevel=6)


def main() -> None:
    ck = HfStreamingCheckpoint(REPO, revision=REVISION, cache_dir=CACHE, timeout=60)
    tensors = ck.tensors()
    names = sorted({row_tensor_name(int(r))[0] for r in BOUNDARY_IDS})
    urls = resolve_urls(ck, names)
    rows = []
    for rid0 in BOUNDARY_IDS:
        rid = int(rid0)
        name, local = row_tensor_name(rid)
        info = tensors[name]
        start = info.data_start_absolute + local * ROW_BYTES
        req = urllib.request.Request(urls[info.file], headers={"Range": f"bytes={start}-{start + ROW_BYTES - 1}"})
        data = urllib.request.urlopen(req, timeout=60).read()
        if len(data) != ROW_BYTES:
            raise RuntimeError(f"short range read row={rid}: {len(data)}")
        rows.append(np.frombuffer(data, dtype="<u2").copy())
    OUT.mkdir(parents=True, exist_ok=True)
    savez_deterministic(OUT / "BOUNDARY_ROWS.npz", row_id=BOUNDARY_IDS, row_bf16_u16=np.stack(rows))


if __name__ == "__main__":
    main()
