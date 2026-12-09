#!/usr/bin/env python3
"""Paired token bootstrap for test-split relative MSE improvement.

Approximation only: tokens within a sequence are autocorrelated, so these intervals
are optimistic and are not used as pre-registered decision criteria.
"""
import csv
import collections
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
IN = ROOT / "results" / "phase4" / "moe_distillation" / "layer0_distillation_screen_tokenwise.csv"
OUT = ROOT / "results" / "phase4" / "moe_distillation" / "layer0_bootstrap_test_improvement.csv"

rows = list(csv.DictReader(IN.open()))
data = collections.defaultdict(dict)
for row in rows:
    if row["split"] == "test":
        data[(row["architecture"], row["mode"])][int(row["token_index"])] = float(row["output_mse"])
random.seed(1)
out_rows = []
for arch in sorted({key[0] for key in data}):
    untrained = data[(arch, "untrained")]
    for mode in ["output", "combined", "router"]:
        trained = data[(arch, mode)]
        ids = sorted(untrained)
        n = len(ids)
        rel = (sum(untrained[i] for i in ids) - sum(trained[i] for i in ids)) / sum(untrained[i] for i in ids)
        boots = []
        for _ in range(5000):
            sample = [random.choice(ids) for _ in range(n)]
            den = sum(untrained[i] for i in sample)
            boots.append((sum(untrained[i] for i in sample) - sum(trained[i] for i in sample)) / den)
        boots.sort()
        out_rows.append({
            "architecture": arch,
            "mode": mode,
            "relative_mse_improvement": rel,
            "bootstrap_ci95_low": boots[125],
            "bootstrap_ci95_high": boots[4875],
            "note": "paired token bootstrap; optimistic because token autocorrelation is not modeled",
        })
with OUT.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(out_rows[0]))
    writer.writeheader()
    writer.writerows(out_rows)
print(OUT)
