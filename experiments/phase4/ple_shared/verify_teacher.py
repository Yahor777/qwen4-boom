#!/usr/bin/env python3
"""Verify local BF16 PLE rows against pinned Hugging Face range reads."""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from qwen4boom.hf_stream import HfStreamingCheckpoint

REPO = "Qwen/Qwen4-35B-A3B"
REVISION = "e45bb9529f2e6c3f4c2c91984926a3e1619f296d"
CACHE = ROOT / "data" / "phase4_hf_cache"
PLE = Path("/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf")
OUT = ROOT / "results" / "phase4" / "ple_shared" / "teacher_verification.json"
SHARD_ROWS = 1_250_028
WIDTH = 128
ROW_BYTES = 256
DATA_OFFSET = 192
SEED = 20261209


def row_tensor_name(row: int) -> tuple[str, int]:
    shard = row // SHARD_ROWS
    local = row % SHARD_ROWS
    return f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{shard}.weight", local


def main() -> None:
    rng = np.random.default_rng(SEED)
    rows = np.sort(rng.choice(160_003_584, size=64, replace=False).astype(np.int64))
    local_mm = np.memmap(PLE, dtype="<u2", mode="r", offset=DATA_OFFSET, shape=(160_003_584, WIDTH))
    ck = HfStreamingCheckpoint(REPO, revision=REVISION, cache_dir=CACHE, timeout=30)
    tensors = ck.tensors()
    resolved = {}

    def fetch(row: int):
        name, local = row_tensor_name(row)
        info = tensors[name]
        fn = info.file
        if fn not in resolved:
            url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{fn}"
            rr = requests.head(url, allow_redirects=True, timeout=30)
            rr.raise_for_status()
            resolved[fn] = rr.url
        absolute = info.data_start_absolute + local * ROW_BYTES
        last = None
        for attempt in range(5):
            try:
                rr = requests.get(resolved[fn], headers={"Range": f"bytes={absolute}-{absolute + ROW_BYTES - 1}"}, timeout=30)
                rr.raise_for_status()
                if len(rr.content) != ROW_BYTES:
                    raise IOError(f"short read {len(rr.content)}")
                return row, np.frombuffer(rr.content, dtype="<u2").copy()
            except Exception as exc:
                last = exc
                time.sleep(1 + attempt)
        raise RuntimeError(f"row {row}: {last}")

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=16) as ex:
        fetched = list(ex.map(fetch, rows.tolist()))
    mismatches = []
    for row, remote in fetched:
        local = np.array(local_mm[row], dtype=np.uint16)
        if not np.array_equal(local, remote):
            mismatches.append(int(row))
    cache_bytes = sum(p.stat().st_size for p in CACHE.rglob("*") if p.is_file())
    result = {
        "evidence": "MEASURED",
        "repo": REPO,
        "revision": REVISION,
        "local_file": str(PLE),
        "local_file_size": PLE.stat().st_size,
        "sample_rows": len(rows),
        "mismatched_rows": mismatches,
        "byte_exact": not mismatches,
        "row_ids": rows.tolist(),
        "wall_time_s": time.time() - t0,
        "phase4_hf_cache_bytes": cache_bytes,
        "cache_budget_bytes": 2 * 1024**3,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, sort_keys=True))
    if mismatches:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
