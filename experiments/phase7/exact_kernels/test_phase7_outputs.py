#!/usr/bin/env python3
import csv, json, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUT = ROOT / "results/phase7/exact_kernels"


def test_kernel_csv_schema_and_numerics():
    rows = list(csv.DictReader((OUT / "KERNEL_BENCHMARK.csv").open()))
    assert len(rows) >= 128
    required = {"kernel_id","matrix_shape","format","physical_bytes","nonzero_count","threads","batch_size","iterations","median_ns","p95_ns","peak_rss_bytes","logical_bytes_read","numerical_error"}
    assert required <= set(rows[0])
    assert {r["matrix_shape"] for r in rows} == {"512x2048"}
    assert {int(r["threads"]) for r in rows} == {1,2,4,6}
    assert {int(r["batch_size"]) for r in rows} == {1,2,4,8}
    assert all(float(r["numerical_error"]) < 5e-7 for r in rows)
    qmoe = [r for r in rows if r["kernel_id"] == "qmoe_rowdecode_avx2_warm" and r["threads"] == "6"]
    dense = [r for r in rows if r["kernel_id"] == "qmoe_dense_dequant_matvec_warm" and r["threads"] == "6"]
    assert len(qmoe) == len(dense) == 4
    assert all(int(q["median_ns"]) < int(d["median_ns"]) for q, d in zip(qmoe, dense))


def test_fused_indexer_reference_passes():
    subprocess.run(["python3", str(HERE / "test_fused_f16_indexer.py")], check=True, cwd=ROOT)
    data = json.loads((OUT / "FUSED_INDEXER_TESTS.json").read_text())
    assert data["pass"] is True
    assert data["finite_f16_to_f32_to_f16_bitwise_roundtrip"] is True
    assert len(data["cases"]) == 7


def test_cache_and_runtime_schemas():
    cache = list(csv.DictReader((ROOT / "research/phase7/exact_kernels/CACHE_BUDGET.csv").open()))
    assert {"context","cache_type","main_bytes","mtp_bytes","state_bytes","metadata_bytes","host_bytes","gpu_bytes","disk_bytes"} <= set(cache[0])
    assert len(cache) == 18
    runtime = json.loads((ROOT / "research/phase7/exact_kernels/RUNTIME_COMPONENTS.json").read_text())
    assert "evidence_labels" in runtime and "execution_components" in runtime
    assert runtime["execution_components"]
