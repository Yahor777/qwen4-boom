#!/usr/bin/env python3
"""Fractional interval LP relaxation for offline expert caching.

The LP is an optimistic relaxation, not an implementable oracle:
maximize sum_i s_i z_i subject to cache-capacity constraints at every access time.
It uses exact bytes internally and decimal 100_000_000 bytes/s for SSD rates.
"""
from __future__ import annotations

import json
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix, csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
from expert_activation_analysis import load_ids  # noqa: E402
from expert_cache_simulation import object_sizes, build_stream, simulate_lru, simulate_static_frequency  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MBPS_DECIMAL = 100_000_000


def intervals_from_stream(stream: list[tuple[int, int]], sizes: dict[tuple[int, int], int]):
    positions: dict[tuple[int, int], list[int]] = {}
    for i, x in enumerate(stream):
        positions.setdefault(x, []).append(i)
    intervals = []
    for x, pos in positions.items():
        sz = sizes[x]
        for a, b in zip(pos, pos[1:]):
            intervals.append((a, b, sz, x))
    return intervals


def fractional_lp(stream, sizes, capacity_bytes: int):
    intervals = intervals_from_stream(stream, sizes)
    ntime = len(stream)
    nvar = len(intervals)
    if nvar == 0:
        return {"lp_saved_bytes": 0.0, "intervals": 0, "status": "no repeats"}
    a = lil_matrix((ntime, nvar), dtype=np.float64)
    for j, (start, end, sz, _) in enumerate(intervals):
        rows = np.arange(start, end, dtype=np.int32)
        a[rows, j] = float(sz)
    a = csr_matrix(a)
    c = -np.array([sz for _, _, sz, _ in intervals], dtype=np.float64)
    bounds = [(0.0, 1.0)] * nvar
    st = time.time()
    res = linprog(c, A_ub=a, b_ub=np.full(ntime, float(capacity_bytes)), bounds=bounds, method="highs")
    return {
        "lp_saved_bytes": float(-res.fun) if res.success else None,
        "lp_status": res.message,
        "lp_success": bool(res.success),
        "intervals": nvar,
        "time_points": ntime,
        "nonzeros": int(a.nnz),
        "solve_time_s": time.time() - st,
        "max_endogenous_cache_bytes": float(np.max(a @ res.x)) if res.success else None,
    }


def total_bytes(stream, sizes):
    return sum(sizes[x] for x in stream)


def simulate_lfu(stream, sizes, capacity_bytes):
    # Online LFU with byte-capacity eviction; frequency ages monotonically and is not decayed.
    freq = {}
    cache = OrderedDict()
    used = 0
    hits = 0
    hit_bytes = 0
    total = 0
    for x in stream:
        sz = sizes[x]
        total += sz
        freq[x] = freq.get(x, 0) + 1
        if x in cache:
            hits += 1
            hit_bytes += sz
            continue
        if sz > capacity_bytes:
            continue
        while used + sz > capacity_bytes and cache:
            victim = min(cache, key=lambda y: (freq.get(y, 0), next(iter(cache))))
            used -= sizes[victim]
            del cache[victim]
        cache[x] = sz
        used += sz
    return {"hit_access_rate": hits / len(stream), "hit_byte_rate": hit_bytes / total}


def run(tokens: int, capacities_gib: list[float], out_path: Path):
    dump = Path("/home/ubuntu/data/qwen4_activation_dump")
    full_stream, _ = build_stream(dump)
    per_token = 40 * 8
    stream = full_stream[: tokens * per_token]
    sizes = object_sizes()
    total = total_bytes(stream, sizes)
    result = {
        "units": {"bytes_internal": True, "ssd_bytes_per_s": MBPS_DECIMAL, "gib_bytes": 2**30, "mb_decimal_bytes": 1_000_000, "mib_binary_bytes": 2**20},
        "tokens": tokens,
        "stream_accesses": len(stream),
        "total_access_bytes": total,
        "model_reading_assumption": "demand fault loads one complete expert object on miss; hits have zero additional SSD bytes; no partial object reads",
        "lp_assumptions": [
            "z in [0,1] is the fraction of a repeat interval retained",
            "first accesses are unavoidable cold misses",
            "saving at a repeat equals the complete object size",
            "fractional intervals make this an optimistic relaxation of the offline byte-caching problem",
            "bandwidth-only conversion ignores latency, IOPS, filesystem amplification, compute, prefetch and eviction writeback",
        ],
        "capacities": {},
    }
    for gib in capacities_gib:
        cap = int(gib * 2**30)
        lp = fractional_lp(stream, sizes, cap)
        if lp.get("lp_saved_bytes") is not None:
            lp_hit = lp["lp_saved_bytes"] / total
            miss_bytes = total - lp["lp_saved_bytes"]
            lp["hit_byte_rate_fractional_upper_bound"] = lp_hit
            lp["miss_bytes_per_token"] = miss_bytes / tokens
            lp["bandwidth_only_tokens_per_s_at_100MBps"] = MBPS_DECIMAL / (miss_bytes / tokens)
        result["capacities"][f"{gib}GiB"] = {
            "capacity_bytes": cap,
            "lru": simulate_lru(stream, sizes, cap),
            "lfu_online": simulate_lfu(stream, sizes, cap),
            "static_frequency_first_half": simulate_static_frequency(stream, sizes, cap),
            "fractional_lp": lp,
        }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "phase2b" / "cache_lp_32tokens.json")
    args = parser.parse_args()
    out = run(tokens=args.tokens, capacities_gib=[0.5, 1.0, 2.0, 4.0], out_path=args.out)
    print(json.dumps({"out": str(args.out), "one_gib": out["capacities"]["1.0GiB"]["fractional_lp"]}, indent=2))


if __name__ == "__main__":
    main()
