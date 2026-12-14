#!/usr/bin/env python3
"""Trace-driven routed-expert cache/storage simulation."""

from __future__ import annotations

import heapq
import json
import sys
from collections import Counter, OrderedDict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from expert_activation_analysis import load_ids  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def object_sizes() -> dict[tuple[int, int], int]:
    data = json.loads((ROOT / "results" / "phase2" / "core_gguf_tensor_sizes.json").read_text())
    per_layer = {i: 0 for i in range(40)}
    for item in data:
        name = item["name"]
        for kind in ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"]:
            if kind in name:
                layer = int(name.split(".")[1])
                
                if layer < 40:
                    per_layer[layer] += item["n_bytes"] // 256
    return {(layer, expert): per_layer[layer] for layer in range(40) for expert in range(256)}


def build_stream(dump: Path) -> tuple[list[tuple[int, int]], int]:
    layers = {}
    for layer in range(40):
        p = dump / f"blk_{layer}_ffn_down_exps_weight_ids.bin"
        if p.exists():
            layers[layer] = load_ids(p)
    n = next(iter(layers.values())).shape[0]
    stream = []
    for row in range(n):
        for layer in sorted(layers):
            for ex in layers[layer][row]:
                stream.append((layer, int(ex)))
    return stream, n


def simulate_lru(stream, sizes, capacity_bytes):
    cache = OrderedDict()
    used = 0
    hit_access = 0
    hit_bytes = 0
    total_bytes = 0
    for x in stream:
        sz = sizes[x]
        total_bytes += sz
        if x in cache:
            hit_access += 1
            hit_bytes += sz
            cache.move_to_end(x)
        else:
            cache[x] = sz
            used += sz
            while used > capacity_bytes and cache:
                _, oldsz = cache.popitem(last=False)
                used -= oldsz
    return {"hit_access_rate": hit_access / len(stream), "hit_byte_rate": hit_bytes / total_bytes}


def simulate_static_frequency(stream, sizes, capacity_bytes):
    # Fit frequencies on the first half of the bounded calibration trace; evaluate on the second.
    half = len(stream) // 2
    counts = Counter(stream[:half])
    selected = []
    used = 0
    for x, _ in counts.most_common():
        sz = sizes[x]
        if used + sz <= capacity_bytes:
            selected.append(x)
            used += sz
    selected = set(selected)
    seq = stream[half:]
    hit_access = sum(x in selected for x in seq)
    hit_bytes = sum(sizes[x] for x in seq if x in selected)
    total_bytes = sum(sizes[x] for x in seq)
    return {
        "hit_access_rate_second_half": hit_access / len(seq),
        "hit_byte_rate_second_half": hit_bytes / total_bytes,
        "preloaded_objects": len(selected),
        "preload_bytes": used,
    }


def simulate_oracle_count(stream, sizes, capacity_bytes):
    # Loose optimistic upper bound: converts capacity to an average object count and applies Belady.
    # It is not an implementable policy and ignores variable-size packing fragmentation.
    mean_size = sum(sizes.values()) / len(sizes)
    capacity = max(1, int(capacity_bytes / mean_size))
    positions = {}
    for i, x in enumerate(stream):
        positions.setdefault(x, []).append(i)
    ptr = {x: 0 for x in positions}
    nextuse = {x: pos[0] for x, pos in positions.items()}
    inf = len(stream) + 1
    heap = []
    cached = set()
    hits = 0
    hit_bytes = 0
    total_bytes = 0
    for i, x in enumerate(stream):
        sz = sizes[x]
        total_bytes += sz
        ptr[x] += 1
        plist = positions[x]
        nu = plist[ptr[x]] if ptr[x] < len(plist) else inf
        nextuse[x] = nu
        if x in cached:
            hits += 1
            hit_bytes += sz
            heapq.heappush(heap, (-nu, x))
            continue
        if len(cached) >= capacity:
            while heap:
                neg, victim = heapq.heappop(heap)
                if victim in cached and -neg == nextuse[victim]:
                    cached.remove(victim)
                    break
        cached.add(x)
        heapq.heappush(heap, (-nu, x))
    return {"hit_access_rate": hits / len(stream), "hit_byte_rate_loose_upper_bound": hit_bytes / total_bytes, "average_object_capacity": capacity}


def main() -> None:
    dump = Path("/home/ubuntu/data/qwen4_activation_dump")
    stream, tokens = build_stream(dump)
    sizes = object_sizes()
    out = {
        "method": "bounded exact routing trace, first 512 calibration tokens; objects are layer+expert including gate/up/down projections",
        "tokens": tokens,
        "stream_accesses": len(stream),
        "object_count_possible": len(sizes),
        "object_bytes_mean": sum(sizes.values()) / len(sizes),
        "object_bytes_min": min(sizes.values()),
        "object_bytes_max": max(sizes.values()),
        "total_compressed_routed_object_bytes": sum(sizes.values()),
        "capacities": {},
    }
    for gib in [0.5, 1.0, 2.0, 4.0]:
        cap = int(gib * 2**30)
        out["capacities"][f"{gib}GiB"] = {
            "lru": simulate_lru(stream, sizes, cap),
            "static_frequency_first_half": simulate_static_frequency(stream, sizes, cap),
            "oracle_loose_upper_bound": simulate_oracle_count(stream, sizes, cap),
        }
    # Same-layer adjacent-token routing overlap.
    layers = {}
    for layer in range(40):
        p = dump / f"blk_{layer}_ffn_down_exps_weight_ids.bin"
        if p.exists():
            layers[layer] = load_ids(p)
    overlap = []
    for layer, ids in layers.items():
        vals = []
        for row in range(ids.shape[0] - 1):
            a = set(map(int, ids[row]))
            b = set(map(int, ids[row + 1]))
            vals.append(len(a & b) / len(a))
        overlap.append({"layer": layer, "mean_adjacent_overlap_fraction": float(np.mean(vals))})
    out["adjacent_same_layer_overlap"] = overlap
    out["adjacent_same_layer_overlap_mean"] = float(np.mean([x["mean_adjacent_overlap_fraction"] for x in overlap]))
    path = ROOT / "results" / "phase2" / "expert_cache_simulation.json"
    path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"out": str(path), "mean_obj_mib": out["object_bytes_mean"] / 2**20, "lru1gib": out["capacities"]["1.0GiB"]["lru"], "adj": out["adjacent_same_layer_overlap_mean"]}, indent=2))


if __name__ == "__main__":
    main()
