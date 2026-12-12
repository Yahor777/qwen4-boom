#!/usr/bin/env python3
"""Parse routed-expert counts from a llama.cpp GGUF imatrix file."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/ubuntu/repos/llama.cpp/gguf-py")
from gguf import GGUFReader

ROOT = Path(__file__).resolve().parents[1]
path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/home/ubuntu/data/qwen4_imatrix_calibration.gguf")
out_path = ROOT / "results" / "phase2" / "imatrix_routing_summary.json"
r = GGUFReader(str(path))
tensors = {t.name: t for t in r.tensors}
out = {"source": str(path), "scope": "2048 calibration tokens, 8 routed experts per token", "layers": {}}
for layer in range(40):
    entry = {}
    counts = {}
    for kind in ["down", "gate", "up"]:
        t = tensors.get(f"blk.{layer}.ffn_{kind}_exps.weight.counts")
        if t is None:
            continue
        c = np.asarray(t.data[:, 0], dtype=np.float64)
        counts[kind] = c
    if not counts:
        continue
    c = counts.get("down", next(iter(counts.values())))
    total = c.sum()
    p = c / total
    nz = p[p > 0]
    order = np.argsort(c)[::-1]
    entry = {
        "total routed slots": int(total),
        "normalized_entropy": float(-np.sum(nz * np.log(nz)) / np.log(len(c))),
        "unused_experts": int(np.sum(c == 0)),
        "min_count": int(c.min()),
        "max_count": int(c.max()),
        "count_p50": float(np.percentile(c, 50)),
        "count_p90": float(np.percentile(c, 90)),
        "top_coverage": {str(k): float(c[order[:k]].sum() / total) for k in [8, 16, 32, 64, 128]},
        "counts": c.astype(int).tolist(),
    }
    for other in ["gate", "up"]:
        if other in counts:
            entry[f"counts_identical_to_{other}"] = bool(np.array_equal(c, counts[other]))
            denom = np.linalg.norm(c) * np.linalg.norm(counts[other]) + 1e-20
            entry[f"count_cosine_to_{other}"] = float(np.dot(c, counts[other]) / denom)
    out["layers"][str(layer)] = entry
out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
print(json.dumps({"out": str(out_path), "layers": len(out["layers"]), "layer0": {k: v for k, v in out["layers"].get("0", {}).items() if k != "counts"}}, indent=2))
