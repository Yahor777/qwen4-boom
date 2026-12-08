#!/usr/bin/env python3
"""Layer-specific expert-count allocation from calibration routing frequency."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
FREQ = ROOT / "results/phase3/expert_validation/expert_selections_frequency.json"
OUT = ROOT / "results/phase3/expert_validation/expert_selections_layerwise_frequency.json"


def main() -> None:
    payload = json.loads(FREQ.read_text())
    stats = payload["diagnostics"]["layer_stats"]
    # Reconstruct counts approximately is impossible from top10 alone; use the ordered
    # frequency selections plus the original routing dumps through the companion script's
    # data only when available. For reproducibility this script expects count_cache
    # generated below by the small embedded parser if absent.
    cache_path = ROOT / "results/phase3/expert_validation/frequency_count_cache.npz"
    if not cache_path.exists():
        import importlib.util
        spec = importlib.util.spec_from_file_location("sf", ROOT / "experiments/phase3/expert_validation/select_frequency_experts.py")
        sf = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sf)
        meta = json.loads((ROOT / "results/parallel/agent4/routing_analysis.json").read_text())
        cal = []
        for r in meta["token_ranges"]:
            if r["split"] == "calibration":
                cal.extend(range(r["content_start"], min(r["content_end"], 7680)))
        rows = np.array(sorted(set(cal)), dtype=np.int64)
        all_counts = []
        for layer in range(40):
            chunks = [sf.load_ids(Path("/home/ubuntu/data/agent4_routing_dump") / f"blk_{layer}_ffn_gate_exps_weight_ids_chunk{ci}.bin") for ci in range(15)]
            ids = np.concatenate(chunks, axis=0)
            all_counts.append(np.bincount(ids[rows].reshape(-1), minlength=256).astype(np.int64))
        np.savez(cache_path, counts=np.stack(all_counts))
    counts = np.load(cache_path)["counts"]
    selections = {}
    diagnostics = {}
    for target_total, label in ((160 * 40, "e160_layerwise_freq"), (128 * 40, "e128_layerwise_freq")):
        allocation = np.full(40, 8, dtype=np.int32)
        orders = [sorted(range(256), key=lambda e: (-int(counts[layer, e]), e)) for layer in range(40)]
        while allocation.sum() < target_total:
            best_layer = None
            best_gain = -1.0
            for layer in range(40):
                k = int(allocation[layer])
                if k >= 256:
                    continue
                gain = float(counts[layer, orders[layer][k]]) / float(counts[layer].sum())
                if gain > best_gain:
                    best_gain = gain
                    best_layer = layer
            if best_layer is None:
                raise RuntimeError("no allocation gain available")
            allocation[best_layer] += 1
        selections[label] = {str(layer): sorted(orders[layer][: int(allocation[layer])]) for layer in range(40)}
        diagnostics[label] = {
            "total_experts": int(allocation.sum()),
            "mean_per_layer": float(allocation.mean()),
            "min_per_layer": int(allocation.min()),
            "max_per_layer": int(allocation.max()),
            "allocation": allocation.tolist(),
            "frequency_coverage_by_layer": [float(counts[layer, orders[layer][: int(allocation[layer])]].sum() / counts[layer].sum()) for layer in range(40)],
        }
    OUT.write_text(json.dumps({"method": "greedy marginal calibration-frequency coverage; minimum top8 per layer; validation domains excluded", "selections": selections, "diagnostics": diagnostics}, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"out": str(OUT), "diagnostics": diagnostics}))


if __name__ == "__main__":
    main()
