#!/usr/bin/env python3
import argparse
import collections
import json
import statistics


def parse_trace(path, batch, scans):
    rows = []
    with open(path, errors="ignore") as f:
        for line in f:
            if not line.startswith("EXPERTIDS"):
                continue
            parts = line.split()
            rows.append((parts[1], int(parts[3]), [int(x) for x in parts[4:12]]))

    layers = sorted({row[0] for row in rows}, key=lambda x: int(x.rsplit("-", 1)[1]))
    n_layers = len(layers)
    prefill_rows = 768 * n_layers
    decode = rows[prefill_rows:]
    expected = scans * batch * n_layers
    if len(decode) != expected:
        raise ValueError(f"decode row count {len(decode)} != expected {expected}")

    groups = []
    idx = 0
    for scan in range(scans):
        for layer in layers:
            chunk = decode[idx:idx + batch]
            idx += batch
            if len(chunk) != batch or any(row[0] != layer for row in chunk):
                raise ValueError(f"non-contiguous group scan={scan} layer={layer}")
            expert_sets = [set(row[2]) for row in chunk]
            union = set().union(*expert_sets)
            pairs = [len(expert_sets[i] & expert_sets[j]) for i in range(batch) for j in range(i + 1, batch)]
            groups.append({"layer": layer, "scan": scan, "union": len(union), "pairs": pairs})

    pair_values = [pair for group in groups for pair in group["pairs"]]
    per_scan = []
    for scan in range(scans):
        scan_groups = [group for group in groups if group["scan"] == scan]
        per_scan.append({
            "scan": scan,
            "union_mean": statistics.mean(group["union"] for group in scan_groups),
            "unique_ratio": statistics.mean(group["union"] / (8 * batch) for group in scan_groups),
            "pair_intersection_mean": statistics.mean(pair for group in scan_groups for pair in group["pairs"]),
        })

    return {
        "batch": batch,
        "layers": n_layers,
        "decode_rows": len(decode),
        "union_mean": statistics.mean(group["union"] for group in groups),
        "union_min": min(group["union"] for group in groups),
        "union_max": max(group["union"] for group in groups),
        "unique_ratio_mean": statistics.mean(group["union"] / (8 * batch) for group in groups),
        "pair_intersection_mean": statistics.mean(pair_values),
        "pair_intersection_min": min(pair_values),
        "pair_intersection_max": max(pair_values),
        "pair_hist": {str(k): v for k, v in sorted(collections.Counter(pair_values).items())},
        "per_scan": per_scan,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--scans", type=int, default=8)
    args = ap.parse_args()
    print(json.dumps(parse_trace(args.trace, args.batch, args.scans), indent=2))


if __name__ == "__main__":
    main()
