#!/usr/bin/env python3
"""Fetch deterministic stratified random PLE rows through HTTP range reads, CPU-only."""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import aiohttp
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments" / "phase5" / "ple_compensation"))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))

from ngram_trace_analysis import PLE_HEAD_OFFSETS, PLE_HEAD_VOCAB_SIZES
from phase5_common import CACHE, REPO, REVISION, ROW_BYTES, row_tensor_name, resolve_urls
from qwen4boom.hf_stream import HfStreamingCheckpoint

PER_HEAD = 1024
WORKERS = 128


def random_ids(per_head: int = PER_HEAD) -> np.ndarray:
    rng = np.random.default_rng(20261210)
    ids = []
    for off, size in zip(PLE_HEAD_OFFSETS, PLE_HEAD_VOCAB_SIZES):
        ids.append(rng.choice(size, size=per_head, replace=False) + off)
    return np.concatenate(ids).astype(np.int64)


async def fetch_all(ids: np.ndarray, workers: int) -> np.ndarray:
    ck = HfStreamingCheckpoint(REPO, revision=REVISION, cache_dir=CACHE, timeout=60)
    tensors = ck.tensors()
    names = sorted({row_tensor_name(int(r))[0] for r in ids})
    urls = resolve_urls(ck, names)
    sem = asyncio.Semaphore(workers)
    connector = aiohttp.TCPConnector(limit=workers, limit_per_host=workers, keepalive_timeout=120)
    timeout = aiohttp.ClientTimeout(total=90)
    out = [None] * len(ids)
    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        async def one(pos: int, row: int):
            name, local = row_tensor_name(row)
            info = tensors[name]
            absolute = info.data_start_absolute + local * ROW_BYTES
            url = urls[info.file]
            last = None
            for attempt in range(8):
                try:
                    async with sem:
                        async with session.get(url, headers={"Range": f"bytes={absolute}-{absolute + ROW_BYTES - 1}"}) as rr:
                            if rr.status == 429:
                                last = RuntimeError("HTTP 429")
                                await asyncio.sleep(0.5 * (attempt + 1))
                                continue
                            rr.raise_for_status()
                            payload = await rr.read()
                    if len(payload) != ROW_BYTES:
                        raise IOError(f"short row {len(payload)}")
                    out[pos] = np.frombuffer(payload, dtype="<u2").copy()
                    return
                except Exception as exc:
                    last = exc
                    await asyncio.sleep(0.2 + 0.2 * attempt)
            raise RuntimeError(f"row {row} failed: {last}")
        await asyncio.gather(*[one(i, int(r)) for i, r in enumerate(ids)])
    if any(x is None for x in out):
        raise RuntimeError("missing rows after gather")
    return np.stack(out).astype(np.uint16)


def main() -> None:
    t0 = time.time()
    ids = random_ids()
    rows = asyncio.run(fetch_all(ids, WORKERS))
    np.savez(ROOT / "data" / "phase6_random_rows.npz", ids=ids, u16=rows)
    print(json.dumps({"event": "phase6_random_rows", "rows": len(ids), "wall_time_s": time.time() - t0}))


if __name__ == "__main__":
    main()
