import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parent.parent
spec = importlib.util.spec_from_file_location("compressed_retrieval_experiment", ROOT / "runtime/boom_final/tools/compressed_retrieval_experiment.py")
mod = importlib.util.module_from_spec(spec)
sys.modules["compressed_retrieval_experiment"] = mod
spec.loader.exec_module(mod)


def dense_attention(keys, values, query):
    scale = 1.0/np.sqrt(float(keys.shape[1]))
    logits = keys.astype(np.float32) @ query.astype(np.float32)*scale
    weights = np.exp(logits - np.max(logits))
    weights /= np.sum(weights)
    return weights @ values.astype(np.float64)


def test_streaming_attention_matches_dense_control_and_all_block_selection_is_exact():
    rng = np.random.default_rng(123)
    keys = rng.standard_normal((37, 8), dtype=np.float32)
    values = rng.standard_normal((37, 8), dtype=np.float32)
    query = rng.standard_normal(8, dtype=np.float32)
    query /= np.linalg.norm(query)
    dense = dense_attention(keys, values, query)
    full, st = mod.streaming_attention(keys, values, query, 7)
    assert np.max(np.abs(full - dense)) < 2e-9
    assert np.isfinite(st["denominator"])
    positions = list(range(0, 37, 7))
    selected, _ = mod.streaming_attention(keys, values, query, 7, positions)
    assert np.array_equal(selected, full)


def test_streaming_attention_rejects_empty_or_malformed_inputs():
    keys = np.zeros((4, 2), dtype=np.float32)
    values = np.zeros((4, 2), dtype=np.float32)
    query = np.ones(2, dtype=np.float32)
    with pytest.raises(ValueError):
        mod.streaming_attention(keys, values, query, 4, [])
    with pytest.raises(ValueError):
        mod.streaming_attention(keys, values, query, 0)


def test_dataset_index_contains_needle_in_block_representatives(tmp_path):
    queries = mod.write_dataset(tmp_path, 128, 16, 32, 17)
    keys = np.memmap(tmp_path/"keys.f16", dtype=np.float16, mode="r", shape=(128, 16))
    rep = np.memmap(tmp_path/"topnorm_keys.f16", dtype=np.float16, mode="r", shape=(4, 4, 16))
    rep_pos = np.memmap(tmp_path/"topnorm_positions.i32", dtype=np.int32, mode="r", shape=(4, 4))
    cent = np.memmap(tmp_path/"centroids.f32", dtype=np.float32, mode="r", shape=(4, 16))
    for q in queries:
        pos = q["position"]
        block = pos//32
        assert pos in set(int(x) for x in rep_pos[block])
        assert np.max(np.abs(np.asarray(keys[pos], dtype=np.float32) - np.asarray(cent[block], dtype=np.float32))) > 0.0


def test_parent_experiment_uses_matching_dataset_and_mass_is_bounded(tmp_path):
    import subprocess
    out = tmp_path/"run"
    proc = subprocess.run([
        sys.executable, str(ROOT/"runtime/boom_final/tools/compressed_retrieval_experiment.py"),
        "--output-dir", str(out), "--lengths", "256", "--seeds", "17", "--dim", "8",
        "--block-size", "32", "--top-blocks", "2", "--tail-blocks", "1", "--jobs", "4", "--clean",
    ], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    import json
    doc = json.loads((out/"compressed_retrieval_experiment.json").read_text())
    assert not doc["errors"]
    assert doc["comparisons"]
    assert all(row["exact_softmax_mass_captured"] <= 1.0 + 1e-12 for row in doc["comparisons"])
    assert all(row["logical_read_bytes"] > 0 for row in doc["comparisons"])
