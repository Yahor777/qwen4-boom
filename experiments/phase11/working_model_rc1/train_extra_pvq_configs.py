#!/usr/bin/env python3
"""Train calibration-only higher/lower-rate PVQ modes needed for adaptive RC1 layouts."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "experiments" / "phase10" / "value_metric_ple"))
from phase11_common import OUT, collect_teacher_rows, gram_blocks, json_dump, savez_deterministic, write_csv  # noqa: E402
from explore_metric_vector_codebooks import evaluate_config  # noqa: E402

CONFIGS = [
    {"name": "pvq_b4_k256_exact_fullgram", "block": 4, "k": 256, "exact": True},
    {"name": "pvq_b8_k16_exact_fullgram", "block": 8, "k": 16, "exact": True},
]


def main() -> None:
    t0 = time.time()
    rows = collect_teacher_rows()
    grams = gram_blocks()
    savez_deterministic(
        OUT / "PVQ_ENCODING_GRAM_BLOCKS.npz",
        **{f"head{h}_value_gram_f64": grams["value"][h].astype(np.float64) for h in range(16)},
    )
    all_rows = []
    artifacts = {}
    for cfg in CONFIGS:
        st = time.time()
        r, art = evaluate_config(rows, grams, cfg)
        all_rows.extend(r)
        artifacts[cfg["name"]] = art
        print({"event": "phase11_extra_pvq_config", "name": cfg["name"], "wall_time_s": time.time() - st}, flush=True)
    write_csv(OUT / "EXTRA_PVQ_METRICS.csv", all_rows)
    savez_deterministic(
        OUT / "EXTRA_PVQ_CODEC_STATE.npz",
        row_id=rows["ids"],
        head=rows["heads"],
        **{f"{name}_scale_index": art["scale_index"] for name, art in artifacts.items()},
        **{f"{name}_scale_codebooks": np.stack(art["scale_codebooks"]).astype(np.float32) for name, art in artifacts.items()},
        **{f"{name}_shape_codebooks": np.stack(art["shape_codebooks"]).astype(np.float32) for name, art in artifacts.items()},
        **{f"{name}_assignment": art["assignment"] for name, art in artifacts.items()},
    )
    json_dump(OUT / "EXTRA_PVQ_AUDIT.json", {
        "configs": CONFIGS,
        "metadata_bytes": {name: art["metadata"] for name, art in artifacts.items()},
        "validation_policy": "codebooks/scales fitted only on calibration rows; validation rows encoded only from their own original values",
        "wall_time_s": time.time() - t0,
    })
    print({"event": "phase11_extra_pvq", "rows": len(all_rows), "wall_time_s": time.time() - t0})


if __name__ == "__main__":
    main()
