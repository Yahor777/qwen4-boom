#!/usr/bin/env python3
"""Rank-fusion expert selection from calibration frequency and PR8 output-influence proxy."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/phase3/expert_validation/expert_selections_fusion.json"


def ranks(scores: np.ndarray) -> np.ndarray:
    order = np.argsort(scores, kind="stable")
    out = np.empty_like(order, dtype=np.float64)
    out[order] = np.arange(len(scores), dtype=np.float64)
    return out / max(1, len(scores) - 1)


def main() -> None:
    counts = np.load(ROOT / "results/phase3/expert_validation/frequency_count_cache.npz")["counts"]
    influence = np.zeros((40, 256), dtype=np.float64)
    with open(ROOT / "research/phase3/cpu3/EXPERT_IMPORTANCE.csv", newline="") as f:
        for row in csv.DictReader(f):
            influence[int(row["layer"]), int(row["expert"])] = float(row["output_influence_proxy"])
    selections = {}
    diagnostics = {}
    for keep, weight_frequency in ((128, 0.75), (160, 0.75)):
        key = f"e{keep}_fusion"
        selections[key] = {}
        overlaps = []
        freq_sel = json.loads((ROOT / "results/phase3/expert_validation/expert_selections_frequency.json").read_text())["selections"][f"e{keep}"]
        pr8_sel = json.loads((ROOT / "results/phase3/expert_validation/expert_selections.json").read_text())[f"e{keep}"]
        for layer in range(40):
            # Ranks are scale-free; frequency is weighted higher because it is exact
            # calibration routing usage, while output influence is an aggregate proxy.
            score = weight_frequency * ranks(counts[layer].astype(np.float64)) + (1.0 - weight_frequency) * ranks(influence[layer])
            chosen = sorted(np.argsort(-score, kind="stable")[:keep].tolist())
            selections[key][str(layer)] = chosen
            overlaps.append({
                "frequency": len(set(chosen).intersection(map(int, freq_sel[str(layer)]))),
                "pr8": len(set(chosen).intersection(map(int, pr8_sel[str(layer)]))),
            })
        diagnostics[key] = {
            "weight_frequency": weight_frequency,
            "weight_output_influence_proxy": 1.0 - weight_frequency,
            "mean_overlap_frequency": float(np.mean([x["frequency"] for x in overlaps])),
            "mean_overlap_pr8": float(np.mean([x["pr8"] for x in overlaps])),
        }
    OUT.write_text(json.dumps({"method": "per-layer rank fusion: 0.75 calibration routing frequency + 0.25 PR8 output-influence proxy; validation excluded", "selections": selections, "diagnostics": diagnostics}, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"out": str(OUT), "diagnostics": diagnostics}))


if __name__ == "__main__":
    main()
