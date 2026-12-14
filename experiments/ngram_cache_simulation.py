#!/usr/bin/env python3
"""Trace-driven cache and storage simulation for exact PLE row lookups."""

from __future__ import annotations

import argparse
import heapq
import json
from collections import Counter, OrderedDict
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from ngram_trace_analysis import ple_rows_for_tokens

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261207


def lru_hit_rate(seq: np.ndarray, capacity: int) -> float:
    cache: OrderedDict[int, None] = OrderedDict()
    hits = 0
    for x0 in seq:
        x = int(x0)
        if x in cache:
            hits += 1
            cache.move_to_end(x)
        else:
            cache[x] = None
            if len(cache) > capacity:
                cache.popitem(last=False)
    return hits / len(seq)


def lfu_hit_rate(seq: np.ndarray, capacity: int) -> float:
    freq: dict[int, int] = {}
    heap: list[tuple[int, int, int]] = []
    tick = 0
    hits = 0
    for x0 in seq:
        x = int(x0)
        tick += 1
        if x in freq:
            hits += 1
            freq[x] += 1
            heapq.heappush(heap, (freq[x], tick, x))
        else:
            if len(freq) >= capacity:
                while heap:
                    f, t, victim = heapq.heappop(heap)
                    if victim in freq and freq[victim] == f:
                        del freq[victim]
                        break
            freq[x] = 1
            heapq.heappush(heap, (1, tick, x))
    return hits / len(seq)


def oracle_hit_rate(seq: np.ndarray, capacity: int) -> float:
    # Belady MIN: evict the cached row whose next use is farthest in the future.
    values = [int(x) for x in seq]
    positions: dict[int, list[int]] = {}
    for i, x in enumerate(values):
        positions.setdefault(x, []).append(i)
    ptr = {x: 0 for x in positions}
    nextuse = {x: pos[0] for x, pos in positions.items()}
    heap: list[tuple[int, int]] = []  # max-heap by next use via negation
    cached: set[int] = set()
    hits = 0
    inf = len(values) + 1
    for i, x in enumerate(values):
        ptr[x] += 1
        plist = positions[x]
        nu = plist[ptr[x]] if ptr[x] < len(plist) else inf
        nextuse[x] = nu
        if x in cached:
            hits += 1
            heapq.heappush(heap, (-nu, x))
            continue
        if len(cached) >= capacity:
            while heap:
                negv, victim = heapq.heappop(heap)
                if victim in cached and -negv == nextuse[victim]:
                    cached.remove(victim)
                    break
        cached.add(x)
        heapq.heappush(heap, (-nu, x))
    return hits / len(values)


def frequency_preload(seq: np.ndarray, preload: set[int]) -> float:
    return float(np.mean([int(x) in preload for x in seq]))


def simulate_text(path: Path, tokenizer: Tokenizer) -> tuple[np.ndarray, np.ndarray]:
    ids = tokenizer.encode(path.read_text(encoding="utf-8"), add_special_tokens=False).ids
    return ple_rows_for_tokens(ids)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="/home/ubuntu/data/qwen_tokenizer/tokenizer-compat/tokenizer.json")
    ap.add_argument("--out", default=str(ROOT / "results" / "phase2" / "ngram_cache_simulation.json"))
    args = ap.parse_args()
    tokenizer = Tokenizer.from_file(args.tokenizer)
    rows = {}
    counts = {}
    for split in ["calibration", "validation", "heldout"]:
        r, _ = simulate_text(ROOT / "data" / "phase2" / f"{split}.txt", tokenizer)
        rows[split] = r.reshape(-1).astype(np.int64)
        counts[split] = Counter(int(x) for x in rows[split])

    row_bytes_variants = {
        "scalar2bit_padded36": 36,
        "scalar2bit_exact34": 34,
        "bf16": 256,
    }
    capacities_bytes = [16 * 2**20, 64 * 2**20, 256 * 2**20, 1024 * 2**20]
    out = {"method": "exact static PLE lookup traces; oracle is an upper bound, not an implementable policy", "splits": {}, "storage_io_model": {}}
    for split in ["validation", "heldout"]:
        seq = rows[split]
        entry = {"accesses": int(len(seq)), "policies": {}}
        for label, rb in row_bytes_variants.items():
            pol = {}
            for capb in capacities_bytes:
                cap = capb // rb
                pol[str(capb)] = {
                    "row_capacity": int(cap),
                    "lru_hit_rate": lru_hit_rate(seq, cap),
                    "lfu_hit_rate": lfu_hit_rate(seq, cap),
                    "oracle_belady_hit_rate_upper_bound": oracle_hit_rate(seq, cap),
                }
            entry["policies"][label] = pol
        # Static frequency preload fitted on calibration only.
        preload_res = {}
        for capb in capacities_bytes:
            for label, rb in [("scalar2bit_padded36", 36), ("bf16", 256)]:
                cap = capb // rb
                top = set(x for x, _ in counts["calibration"].most_common(cap))
                preload_res.setdefault(label, {})[str(capb)] = {
                    "row_capacity": int(cap),
                    "hit_rate_rows_preloaded_by_calibration_frequency": frequency_preload(seq, top),
                }
        entry["static_frequency_preload"] = preload_res
        out["splits"][split] = entry

    # Physical read amplification at row granularity. Row IDs are hash-like and approximately random,
    # so coalescing several rows in one filesystem page is rare.  Compute it exactly for validation.
    seq2 = rows["validation"].reshape(-1, 16)
    for label, rb in row_bytes_variants.items():
        pages = (seq2.astype(np.uint64) * rb) // 4096
        unique_pages_per_token = [len(set(int(v) for v in row)) for row in pages[: min(10000, len(pages))]]
        out["storage_io_model"][label] = {
            "row_bytes": rb,
            "mean_unique_4k_pages_per_token_first10k": float(np.mean(unique_pages_per_token)),
            "max_unique_4k_pages_per_token_first10k": int(max(unique_pages_per_token)),
            "logical_row_bytes_per_token": rb * 16,
            "filesystem_4k_read_amplification_bytes_per_token_estimate": float(np.mean(unique_pages_per_token)) * 4096,
            "sector_512_read_amplification_bytes_per_token_estimate": float(np.mean(unique_pages_per_token)) * 512,
        }

    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(path), "validation": out["splits"]["validation"]["policies"]["scalar2bit_padded36"]["268435456"], "io": out["storage_io_model"]["scalar2bit_padded36"]}, indent=2))


if __name__ == "__main__":
    main()
