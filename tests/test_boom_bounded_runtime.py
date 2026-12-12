"""Synthetic bounded-runtime and compact-QSA control tests. No model weights."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parent.parent


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


bwp = load_mod("bounded_weight_provider", ROOT / "runtime/boom_final/tools/bounded_weight_provider.py")
qsa = load_mod("qsa_compact_indexer_model", ROOT / "runtime/boom_final/tools/qsa_compact_indexer_model.py")


def deterministic_bytes(path: Path, size: int) -> bytes:
    # Position-dependent byte sequence; detects repeated chunks and shifted offsets.
    out = bytearray()
    pos = 0
    while pos < size:
        block = bytearray(min(4096, size - pos))
        for i in range(len(block)):
            x = (pos + i) & 0xffffffff
            x ^= x >> 16
            block[i] = (x * 2654435761) & 0xff
        out += block
        pos += len(block)
    path.write_bytes(out)
    return bytes(out)


def test_bounded_weight_provider_roundtrip_and_caps(tmp_path):
    path = tmp_path / "synthetic.ggufslice"
    expected = deterministic_bytes(path, 3 * 1024 * 1024 + 117)
    with bwp.BoundedWeightProvider(path, stage_bytes=256 * 1024, direct=True, fail_closed=False) as provider:
        if not provider.has_direct_io:
            pytest.skip("O_DIRECT/NO_BUFFERING unavailable on this test filesystem")
        assert provider.stats.stage_allocated_peak_bytes == 256 * 1024
        for off, n in [
            (0, 1),
            (1, 31),
            (4095, 4099),
            (123457, 300_001),
            (len(expected) - 31, 31),
        ]:
            got = provider.read_at(off, n)
            assert got == expected[off:off + n]
        st = provider.stats_dict()
        assert st["stage_allocations"] == 1
        assert st["stage_allocated_peak_bytes"] <= 256 * 1024
        assert st["direct_read_bytes"] >= st["logical_read_bytes"]
        assert st["buffered_read_bytes"] == 0
        assert st["alignment_padding_bytes"] > 0
        assert st["system_read_request_bytes"] >= st["system_read_returned_bytes"]


def test_bounded_weight_provider_error_paths(tmp_path):
    path = tmp_path / "small.bin"
    path.write_bytes(b"abc")
    with bwp.BoundedWeightProvider(path, stage_bytes=8192, direct=False) as provider:
        assert provider.read_at(0, 3) == b"abc"
        with pytest.raises(bwp.BoundedIOError):
            provider.read_at(2, 2)
        with pytest.raises(bwp.BoundedIOError):
            provider.read_at(-1, 1)
        with pytest.raises(bwp.BoundedIOError):
            provider.read_at(0, -1)


def test_bounded_double_buffer_prefetch_exact_and_capped(tmp_path):
    path = tmp_path / "prefetch.bin"
    expected = deterministic_bytes(path, 2 * 1024 * 1024 + 11)
    slices = [(0, 100_000), (4093, 200_000), (900_001, 300_000), (len(expected) - 4097, 4097)]
    reader = bwp.BoundedDoubleBufferReader(path, stage_bytes=512 * 1024, max_slice_bytes=300_000, direct=True)
    try:
        got = list(reader.read_slices(slices))
        assert [(o, n) for o, n, _ in got] == [(o, n) for o, n in slices]
        for (off, n, data) in got:
            assert data == expected[off:off + n]
        st = reader.stats_dict()
        assert st["prefetch_queue_capacity"] == 2
        assert st["prefetch_queued_peak"] <= 2
        assert st["prefetch_max_completed_buffer_bytes"] == 600_000
        assert st["stage_allocated_peak_bytes"] == 512 * 1024
    finally:
        reader.close()


def test_bounded_weight_provider_benchmark_schema(tmp_path):
    path = tmp_path / "bench.bin"
    deterministic_bytes(path, 1024 * 1024)
    result = bwp.benchmark_file(path, stage_bytes=256 * 1024, slice_bytes=64 * 1024, direct=True)
    assert result["logical_read_bytes"] == 1024 * 1024
    assert result["stats"]["stage_allocated_peak_bytes"] <= 256 * 1024
    assert result["logical_mib_per_second"] > 0
    json.dumps(result)


def test_resource_guard_smoke_and_stop(tmp_path):
    script = ROOT / "runtime/boom_final/tools/windows_resource_guard.py"
    ok_dir = tmp_path / "ok"
    cp = subprocess.run(
        [sys.executable, str(script), "--output-dir", str(ok_dir), "--label", "ok", "--estimated-rss-bytes", "100000000", "--", sys.executable, "-c", "print('ok')"],
        text=True, capture_output=True, timeout=20,
    )
    assert cp.returncode == 0, cp.stderr + cp.stdout
    ok = json.loads((ok_dir / "ok_guard.json").read_text())
    assert ok["status"] == "PASS_PROCESS_EXITED"
    assert "physical SSD sectors" in " ".join(ok["unsupported_or_unenforceable_limits"])

    stop_dir = tmp_path / "stop"
    cp = subprocess.run(
        [sys.executable, str(script), "--output-dir", str(stop_dir), "--label", "stop", "--estimated-rss-bytes", "10000000", "--max-rss-bytes", "30000000", "--sample-ms", "20", "--", sys.executable, "-c", "import time; x=bytearray(100*1024*1024); time.sleep(2)"],
        text=True, capture_output=True, timeout=20,
    )
    assert cp.returncode == 1
    stop = json.loads((stop_dir / "stop_guard.json").read_text())
    assert stop["status"] == "STOPPED_BY_GUARD"
    assert stop["stop_reason"] in {"rss_exceeded", "wall_limit_exceeded"}


def test_qsa_compact_indexer_byte_formula():
    for t in [1, 3, 4, 5, 127, 128, 131072, 1048576]:
        legacy = qsa.legacy_indexer_bytes(t)
        compact = qsa.compact_indexer_bytes(t)
        assert legacy == 5120 * t
        assert compact == 2560 * (t + (t + 3) // 4)
        assert compact <= legacy
        if t >= 4:
            assert compact < legacy
    # Asymptotic indexer-only saving is 37.5%; non-multiple sizes are slightly less.
    t = 1_048_576
    saving = 1 - qsa.compact_indexer_bytes(t) / qsa.legacy_indexer_bytes(t)
    assert saving == pytest.approx(0.375)
    assert qsa.legacy_indexer_bytes(131072) == 671_088_640
    assert qsa.compact_indexer_bytes(131072) == 419_430_400


def test_qsa_compact_mapping_pooling_rollback_shift_bitexact():
    rng = np.random.default_rng(123)
    raw = rng.normal(size=(19, 128)).astype(np.float32)
    compact_raw, pooled = qsa.build_compact_reference(raw, 4)
    assert np.array_equal(compact_raw, raw)
    assert pooled.shape == (4, 128)
    for p in range(4):
        np.testing.assert_array_equal(pooled[p], raw[p * 4:(p + 1) * 4].mean(axis=0, dtype=np.float32))

    raw9, pooled9 = qsa.rollback_tokens(compact_raw, pooled, 9, 4)
    assert raw9.shape == (9, 128)
    assert pooled9.shape == (2, 128)
    assert np.array_equal(pooled9, pooled[:2])

    positions = np.arange(19, dtype=np.int32)
    shifted_raw, shifted_pooled = qsa.shift_positions(compact_raw, positions, 17, 4)
    assert np.array_equal(shifted_raw, compact_raw)
    assert np.array_equal(shifted_pooled, pooled)

    offsets = qsa.compact_offsets(19, 4)
    assert offsets["raw_rows"] == 19
    assert offsets["pooled_rows"] == 5
    assert offsets["total_bytes_per_layer"] == 24 * 256


def test_resource_guard_system_memory_preflight_blocks(tmp_path):
    script = ROOT / "runtime/boom_final/tools/windows_resource_guard.py"
    outdir = tmp_path / "memblock"
    cp = subprocess.run(
        [sys.executable, str(script), "--output-dir", str(outdir), "--label", "memblock", "--estimated-rss-bytes", "1", "--min-system-available-bytes", str(1 << 60), "--", sys.executable, "-c", "print('should_not_run')"],
        text=True, capture_output=True, timeout=20,
    )
    assert cp.returncode == 2
    doc = json.loads((outdir / "memblock_guard.json").read_text())
    assert doc["status"] == "BLOCKED_PREFLIGHT_SYSTEM_MEMORY"


def test_resource_guard_disk_free_preflight_blocks(tmp_path):
    script = ROOT / "runtime/boom_final/tools/windows_resource_guard.py"
    outdir = tmp_path / "diskblock"
    cp = subprocess.run(
        [sys.executable, str(script), "--output-dir", str(outdir), "--label", "diskblock", "--estimated-rss-bytes", "1", "--min-disk-free-bytes", str(1 << 60), "--", sys.executable, "-c", "print('should_not_run')"],
        text=True, capture_output=True, timeout=20,
    )
    assert cp.returncode == 2
    doc = json.loads((outdir / "diskblock_guard.json").read_text())
    assert doc["status"] == "BLOCKED_PREFLIGHT_DISK_FREE"
