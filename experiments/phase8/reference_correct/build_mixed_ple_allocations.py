#!/usr/bin/env python3
"""Build frozen mixed-rate PLE allocation tables for rows encountered in the Phase 8 corpus."""

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, "/home/ubuntu/repos/llama.cpp/gguf-py")

from ngram_trace_analysis import PLE_HEAD_OFFSETS, PLE_HEAD_VOCAB_SIZES

DATA = Path("/home/ubuntu/data/phase8_reference")
SRC = DATA / "selector_src"
OUT = ROOT / "results/phase8/reference_correct"
PLE = Path("/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf")
ROW_DUMP = DATA / "mixed_ple/reference/ple_rows.csv"
PR24_COMMIT = "3b33ae56a1b7bf3fc8c47458c8be08515c690797"
SELECTOR_FILES = {
    "ROW_STATS.npz": "63442639900c6b212aa00cf59f8244ae8c1ea034e636795dd022180a0fb7b74c",
    "GRAM_BLOCKS.npz": "9fa0108f0c49eec91fad09b78f84713a19bb431bfc22dc4a7e2bb3b092e3394d",
    "ALLOCATION_TRACE.csv": "6e63bd1ed2d65087f955837fc598538b2598c488713b4835dddff187505036a6",
}

CENTERS = {
    1: np.array([-0.8020263314247131, 0.7969827055931091], dtype=np.float32),
    2: np.array([-1.5098345279693604, -0.4535883367061615, 0.4509848952293396, 1.4992868900299072], dtype=np.float32),
}
THRESHOLDS = {7: 1.7982016801834106, 10: 1.7186084985733032, 42: 1.4141610860824585}
PHYSICAL = {
    0: (2901315056, 0.0),
    7: (3080519072, 0.07),
    10: (3157320784, 0.10),
    42: (3976539136, 0.42),
    100: (5461372400, 1.0),
}


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def bf16_round_np(x):
    arr = np.ascontiguousarray(x, dtype=np.float32)
    bits = arr.view(np.uint32)
    rounding_bias = ((bits >> 16) & 1) + 0x7FFF
    return (((bits + rounding_bias) >> 16).astype(np.uint32) << 16).view(np.float32)


def bf16_row(raw):
    u16 = np.frombuffer(raw, dtype="<u2").copy()
    return (u16.astype(np.uint32) << 16).view(np.float32)


def scalar_quant(x, bits):
    ss = 0.0
    for v in x:
        ss += float(v) * float(v)
    scale = np.float32(np.sqrt(ss / 128.0) + np.float32(1e-20))
    scale = bf16_round_np(np.array([scale], dtype=np.float32))[0]
    centers = CENTERS[bits]
    boundaries = (centers[:-1] + centers[1:]) / 2
    idx = np.searchsorted(boundaries, x / scale, side="right")
    return bf16_round_np(centers[idx].astype(np.float32) * scale).astype(np.float32), np.float32(scale), idx.astype(np.uint8)


def splitmix64(x):
    z = x.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return z.astype(np.float64) / float(1 << 64)


def head_for(row_id):
    starts = np.array(PLE_HEAD_OFFSETS, dtype=np.int64)
    ends = starts + np.array(PLE_HEAD_VOCAB_SIZES, dtype=np.int64)
    hits = np.nonzero((row_id >= starts) & (row_id < ends))[0]
    if len(hits) != 1:
        raise RuntimeError(f"row id outside PLE head ranges: {row_id}")
    return int(hits[0])


def ensure_selector_sources():
    missing = [name for name, expected in SELECTOR_FILES.items() if not (SRC / name).exists() or sha256_file(SRC / name) != expected]
    if not missing:
        return
    SRC.mkdir(parents=True, exist_ok=True)
    if subprocess.run(["git", "cat-file", "-e", PR24_COMMIT], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode != 0:
        subprocess.run(["git", "fetch", "origin", PR24_COMMIT], cwd=ROOT, check=True)
    for name in missing:
        expected = SELECTOR_FILES[name]
        result = subprocess.run(
            ["git", "show", f"{PR24_COMMIT}:results/phase7/ple_variable_rate/{name}"],
            cwd=ROOT,
            check=True,
            stdout=subprocess.PIPE,
        )
        path = SRC / name
        path.write_bytes(result.stdout)
        actual = sha256_file(path)
        if actual != expected:
            path.unlink(missing_ok=True)
            raise RuntimeError(f"selector artifact hash mismatch for {name}: got {actual}, expected {expected}")


def main():
    if not ROW_DUMP.exists():
        raise RuntimeError(f"missing row dump {ROW_DUMP}; run reference capture first")
    ensure_selector_sources()
    row_ids = set()
    with ROW_DUMP.open() as f:
        for row in csv.DictReader(f):
            row_ids.add(int(row["row_id"]))
    row_ids = np.array(sorted(row_ids), dtype=np.int64)
    if not len(row_ids):
        raise RuntimeError("empty row dump")

    sys.path.insert(0, "/home/ubuntu/repos/llama.cpp/gguf-py")
    from gguf import GGUFReader
    reader = GGUFReader(str(PLE))
    tensor = next(t for t in reader.tensors if t.name == "per_layer_token_embd.weight")
    raw_table = tensor.data

    stats = np.load(SRC / "ROW_STATS.npz")
    count_map = {int(r): int(c) for r, c in zip(stats["row_id"], stats["calibration_count"])}
    gram = np.load(SRC / "GRAM_BLOCKS.npz")["within_head_blocks"].astype(np.float32)

    rows = np.empty((len(row_ids), 128), dtype=np.float32)
    heads = np.zeros(len(row_ids), dtype=np.int8)
    counts = np.zeros(len(row_ids), dtype=np.int32)
    sensitivity = np.zeros(len(row_ids), dtype=np.float32)
    scalar1_err = np.zeros(len(row_ids), dtype=np.float32)
    scalar2_err = np.zeros(len(row_ids), dtype=np.float32)
    for i, rid in enumerate(row_ids):
        x = bf16_row(raw_table[int(rid)].tobytes() if hasattr(raw_table[int(rid)], "tobytes") else raw_table[int(rid)]).astype(np.float32)
        h = head_for(int(rid))
        q1, _s1, _i1 = scalar_quant(x, 1)
        q2, _s2, _i2 = scalar_quant(x, 2)
        e1 = (q1 - x).astype(np.float64)
        e2 = (q2 - x).astype(np.float64)
        norm2 = float(np.sum(x.astype(np.float64) ** 2)) + 1e-30
        g = gram[h].astype(np.float64)
        sensitivity[i] = float(np.sum((e1 @ g) * e1) / norm2)
        scalar1_err[i] = float(np.sqrt(np.sum(e1 * e1) / norm2))
        scalar2_err[i] = float(np.sqrt(np.sum(e2 * e2) / norm2))
        rows[i] = x
        heads[i] = h
        counts[i] = count_map.get(int(rid), 0)

    score = (1.0 + np.log1p(counts)) * sensitivity
    tables = {}
    for frac, threshold in THRESHOLDS.items():
        tables[f"combined{frac}"] = (score >= threshold).astype(np.uint8) + 1
    for frac in THRESHOLDS:
        tables[f"random{frac}"] = (splitmix64(row_ids) < frac / 100.0).astype(np.uint8) + 1

    DATA.mkdir(parents=True, exist_ok=True)
    table_meta = {}
    for name, bits in tables.items():
        path = DATA / f"ple_alloc_{name}.csv"
        with path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["row_id", "bits"])
            for rid, bit in zip(row_ids, bits):
                w.writerow([int(rid), int(bit)])
        table_meta[name] = {
            "path": str(path),
            "sha256": sha256_file(path),
            "rows": int(len(row_ids)),
            "scalar2_rows_encountered": int(np.sum(bits == 2)),
            "scalar2_fraction_encountered_rows": float(np.mean(bits == 2)),
        }

    sample_path = DATA / "ple_quant_reference_sample.npz"
    sample_indices = np.linspace(0, len(row_ids) - 1, min(256, len(row_ids))).astype(int)
    sample_rows = []
    sample_q1 = []
    sample_q2 = []
    for i in sample_indices:
        x = rows[i]
        q1, _s1, _idx1 = scalar_quant(x, 1)
        q2, _s2, _idx2 = scalar_quant(x, 2)
        sample_rows.append(x); sample_q1.append(q1); sample_q2.append(q2)
    np.savez_compressed(sample_path, row_id=row_ids[sample_indices], head=heads[sample_indices], input=np.stack(sample_rows), scalar1=np.stack(sample_q1), scalar2=np.stack(sample_q2))

    audit = {
        "selector_source": {
            "pr24_commit": "3b33ae56a1b7bf3fc8c47458c8be08515c690797",
            "row_stats_sha256": sha256_file(SRC / "ROW_STATS.npz"),
            "gram_blocks_sha256": sha256_file(SRC / "GRAM_BLOCKS.npz"),
            "allocation_trace_sha256": sha256_file(SRC / "ALLOCATION_TRACE.csv"),
        },
        "row_dump": {"path": str(ROW_DUMP), "sha256": sha256_file(ROW_DUMP), "unique_rows": int(len(row_ids))},
        "thresholds": THRESHOLDS,
        "physical_bytes_nominal": {str(k): v[0] for k, v in PHYSICAL.items()},
        "tables": table_meta,
        "counts": {"rows_with_calibration_count": int(np.sum(counts > 0)), "rows_unseen_in_calibration": int(np.sum(counts == 0))},
        "score_summary": {"mean": float(score.mean()), "p90": float(np.quantile(score, 0.9)), "max": float(score.max())},
        "local_row_error_summary": {
            "scalar1_mean": float(scalar1_err.mean()), "scalar1_p90": float(np.quantile(scalar1_err, 0.9)),
            "scalar2_mean": float(scalar2_err.mean()), "scalar2_p90": float(np.quantile(scalar2_err, 0.9)),
        },
        "python_reference_sample": {"path": str(sample_path), "sha256": sha256_file(sample_path)},
        "validation_usage": "row values are encoding inputs; row frequency counts and thresholds are frozen calibration-only artifacts; no validation/test frequency, logits, or quality result used",
    }
    allocation_meta = {
        "format": "phase8-mixed-allocation-v1",
        "row_dump_sha256": audit["row_dump"]["sha256"],
        "row_dump_path": str(ROW_DUMP),
        "tables": {name: meta["sha256"] for name, meta in table_meta.items()},
    }
    (DATA / "ple_alloc_meta.json").write_text(json.dumps(allocation_meta, indent=2) + "\n")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "MIXED_PLE_ALLOCATION_AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps({"unique_rows": len(row_ids), "tables": {k: v["scalar2_fraction_encountered_rows"] for k, v in table_meta.items()}, "counts": audit["counts"]}))


if __name__ == "__main__":
    main()
