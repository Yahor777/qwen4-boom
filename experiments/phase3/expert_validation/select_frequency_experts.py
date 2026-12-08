#!/usr/bin/env python3
"""Select retained experts from real per-token baseline routing traces.

Only calibration-labelled rows of the diverse routing corpus are used. Heldout rows
and all validation files are excluded. Selection is per-layer top-E routing frequency;
ties are deterministic by expert id. This is a calibration method, not evidence that
frequency alone is sufficient for quality.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DUMP = Path("/home/ubuntu/data/agent4_routing_dump")
ANALYSIS = ROOT / "results/parallel/agent4/routing_analysis.json"
OUT = ROOT / "results/phase3/expert_validation/expert_selections_frequency.json"
OLD = ROOT / "results/phase3/expert_validation/expert_selections.json"


def load_ids(path: Path) -> np.ndarray:
    lines = path.with_suffix(".csv").read_text().splitlines()
    ne0, ne1, nb0, nb1 = map(int, lines[1].split(","))
    raw = np.fromfile(path, dtype=np.uint8)
    out = np.empty((ne1, ne0), dtype=np.int32)
    for row in range(ne1):
        for idx in range(ne0):
            out[row, idx] = np.frombuffer(raw[row * nb1 + idx * nb0:row * nb1 + idx * nb0 + 4], dtype=np.int32)[0]
    return out


def main() -> None:
    meta = json.loads(ANALYSIS.read_text())
    cal = []
    for r in meta["token_ranges"]:
        if r["split"] == "calibration":
            cal.extend(range(r["content_start"], min(r["content_end"], 7680)))
    rows = np.array(sorted(set(cal)), dtype=np.int64)
    if len(rows) < 5000:
        raise ValueError(f"too few calibration rows {len(rows)}")
    stats = {}
    selections = {"e128": {}, "e160": {}}
    for layer in range(40):
        chunks = []
        for ci in range(15):
            p = DUMP / f"blk_{layer}_ffn_gate_exps_weight_ids_chunk{ci}.bin"
            if p.exists():
                chunks.append(load_ids(p))
        if not chunks:
            raise FileNotFoundError(f"missing layer {layer} routing dump")
        ids = np.concatenate(chunks, axis=0)
        counts = np.bincount(ids[rows].reshape(-1), minlength=256).astype(np.int64)
        order = sorted(range(256), key=lambda e: (-int(counts[e]), e))
        stats[str(layer)] = {"calibration_rows": int(len(rows)), "top8_frequency_coverage": float(counts[order[:8]].sum() / counts.sum()), "nonzero_experts": int((counts > 0).sum()), "top10": [{"expert": int(e), "count": int(counts[e])} for e in order[:10]]}
        for keep in (128, 160):
            selections[f"e{keep}"][str(layer)] = sorted(order[:keep])
    old = json.loads(OLD.read_text())
    overlaps = {}
    for mode in ("e128", "e160"):
        vals = []
        for layer in range(40):
            vals.append(len(set(selections[mode][str(layer)]).intersection(old[mode][str(layer)])))
        overlaps[mode] = {"mean_overlap_with_pr8": float(np.mean(vals)), "min": int(min(vals)), "max": int(max(vals))}
    payload = {"method": "per-layer top-E frequency in real baseline diverse-corpus calibration routing rows", "calibration_rows": int(len(rows)), "selections": selections, "diagnostics": {"overlap_with_pr8": overlaps, "layer_stats": stats}}
    OUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"out": str(OUT), "calibration_rows": len(rows), "overlap": overlaps}))


if __name__ == "__main__":
    main()
