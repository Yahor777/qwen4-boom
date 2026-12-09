#!/usr/bin/env python3
"""Aggregate repeated qmoe_kernel_benchmark CSVs cell-by-cell."""
import csv
import json
import sys
from pathlib import Path
from statistics import median

if len(sys.argv) < 4:
    raise SystemExit("usage: aggregate_kernel_benchmark_runs.py output.csv input1.csv input2.csv [input3.csv...]")

out_path = Path(sys.argv[1])
inputs = [Path(p) for p in sys.argv[2:]]
runs = [list(csv.DictReader(p.open())) for p in inputs]
fieldnames = list(runs[0][0].keys())
keys = ["kernel_id", "matrix_shape", "format", "threads", "batch_size"]
order = []
grouped = {}
for rows in runs:
    for row in rows:
        key = tuple(row[k] for k in keys)
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(row)

with out_path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    for key in order:
        rows = grouped[key]
        if len(rows) != len(runs):
            raise RuntimeError(f"missing repeated measurement for {key}")
        base = dict(rows[0])
        for col in ["physical_bytes", "nonzero_count", "iterations", "logical_bytes_read"]:
            vals = {r[col] for r in rows}
            if len(vals) != 1:
                raise RuntimeError(f"inconsistent {col} for {key}: {sorted(vals)}")
        base["median_ns"] = str(int(median(int(r["median_ns"]) for r in rows)))
        base["p95_ns"] = str(max(int(r["p95_ns"]) for r in rows))
        base["peak_rss_bytes"] = str(max(int(r["peak_rss_bytes"]) for r in rows))
        base["numerical_error"] = format(max(float(r["numerical_error"]) for r in rows), ".6g")
        writer.writerow(base)

meta_in = inputs[0].with_suffix(inputs[0].suffix + ".meta.json")
if meta_in.exists():
    meta = json.loads(meta_in.read_text())
    meta["aggregation"] = {
        "method": "median of per-process median_ns across repeated benchmark executions; max observed p95_ns, peak_rss_bytes, and numerical_error",
        "input_csv_count": len(inputs),
        "iterations_field": "iterations within each individual benchmark process, not total repetitions",
    }
    Path(str(out_path) + ".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
