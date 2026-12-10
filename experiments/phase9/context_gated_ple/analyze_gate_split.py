#!/usr/bin/env python3
"""Split-aware gate predictability metrics for calibration/validation teacher chunks."""
from __future__ import annotations

import sys
import time
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_representation import write_csv  # noqa: E402
from phase9_common import HC, OUT, decomposed_ple_forward, load_teacher, load_weights, pearson_np, quantized_embedding, row_stats, spearman_np  # noqa: E402

REPRESENTATIONS = ["scalar1", "scalar2", "mixed7_random", "mixed7_combined", "mixed10_random", "mixed10_combined"]


def main() -> None:
    t0 = time.time()
    torch.set_grad_enabled(False)
    _z, seqs = load_teacher()
    w = load_weights()
    stats = row_stats()
    rows = []
    for rep in REPRESENTATIONS:
        acc = {"calibration": [[], [], []], "validation": [[], [], []], "all": [[], [], []]}
        for s in seqs:
            hidden = torch.from_numpy(s["hidden"])
            exact = decomposed_ple_forward(torch.from_numpy(s["embedding"]), hidden, w)
            q = decomposed_ple_forward(torch.from_numpy(quantized_embedding(s, rep, stats)), hidden, w)
            eg = exact["gate_pre"].reshape(-1).numpy()
            qg = q["gate_pre"].reshape(-1).numpy()
            idx = np.array([stats["pos"][int(r)] for r in s["rows"].reshape(-1)], dtype=np.int64)
            cnt = np.repeat(stats["counts"][idx].reshape(256, 16).mean(axis=1), HC)
            for split in (s["split"], "all"):
                acc[split][0].append(eg); acc[split][1].append(qg); acc[split][2].append(cnt)
        for split, parts in acc.items():
            eg = np.concatenate(parts[0]); qg = np.concatenate(parts[1]); cnt = np.concatenate(parts[2])
            k = max(1, int(round(0.1 * len(eg))))
            top_e = set(np.argsort(-np.abs(eg))[:k].tolist())
            top_q = set(np.argsort(-np.abs(qg))[:k].tolist())
            rows.append({
                "representation": rep,
                "split": split,
                "gate_values": len(eg),
                "gate_pre_pearson": pearson_np(eg, qg),
                "gate_pre_spearman": spearman_np(eg, qg),
                "gate_top10_abs_overlap": len(top_e & top_q) / k,
                "mean_abs_gate_exact": float(np.mean(np.abs(eg))),
                "mean_abs_gate_quant": float(np.mean(np.abs(qg))),
                "count_spearman_with_exact_abs_gate": spearman_np(cnt, np.abs(eg)),
                "count_spearman_with_quant_abs_gate": spearman_np(cnt, np.abs(qg)),
                "evidence": "MEASURED bounded teacher chunks; validation rows are diagnostics only",
            })
    # Preserve sequence/bootstrap/temporal rows produced by run_component_ablations.py and append
    # these explicitly split-aware gate-value rows.
    import csv
    path = OUT / "GATE_PREDICTABILITY.csv"
    existing = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as f:
            existing = list(csv.DictReader(f))
    existing = [r for r in existing if "split" not in r or not r.get("split")]
    write_csv(path, existing + rows)
    print(json.dumps({"event": "phase9_gate_split", "rows": len(rows), "wall_time_s": time.time() - t0}))


if __name__ == "__main__":
    main()
