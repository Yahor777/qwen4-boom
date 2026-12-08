#!/usr/bin/env python3
"""Leakage-aware expert selection using public aggregate activation counts."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/phase3/expert_validation/expert_selections_public_frequency.json"


def main():
    counts = np.zeros((40, 256), dtype=np.float64)
    influence = np.zeros_like(counts)
    with open(ROOT / "research/phase3/cpu3/EXPERT_IMPORTANCE.csv", newline="") as f:
        for row in csv.DictReader(f):
            layer = int(row["layer"]); expert = int(row["expert"])
            counts[layer, expert] = float(row["count"])
            influence[layer, expert] = float(row["output_influence_proxy"])
    selections = {}
    diagnostics = {}
    freq_local = json.loads((ROOT / "results/phase3/expert_validation/expert_selections_frequency.json").read_text())["selections"]
    pr8 = json.loads((ROOT / "results/phase3/expert_validation/expert_selections.json").read_text())
    for keep in (128, 160):
        key = f"e{keep}_publicfreq"
        selections[key] = {}
        ov_l = []; ov_p = []
        for layer in range(40):
            chosen = sorted(np.argsort(-counts[layer], kind="stable")[:keep].tolist())
            selections[key][str(layer)] = chosen
            ov_l.append(len(set(chosen).intersection(map(int, freq_local[f"e{keep}"][str(layer)]))))
            ov_p.append(len(set(chosen).intersection(map(int, pr8[f"e{keep}"][str(layer)]))))
        diagnostics[key] = {
            "mean_overlap_local_frequency": float(np.mean(ov_l)),
            "mean_overlap_pr8_output_influence": float(np.mean(ov_p)),
            "min_count_selected": float(min(counts[layer, selections[key][str(layer)]].min() for layer in range(40))),
        }
    OUT.write_text(json.dumps({"method": "top-E per layer by public aggregate activation count from PR8 EXPERT_IMPORTANCE; no local validation-derived routing rows", "selections": selections, "diagnostics": diagnostics}, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"out": str(OUT), "diagnostics": diagnostics}))


if __name__ == "__main__":
    main()
