"""Resident streaming, compact-QSA slots, lazy PLERC1 and synthetic control tests."""
import importlib.util
import json
import struct
import subprocess
import sys
import threading
import time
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


bwp = load_mod("resident_bwp", ROOT / "runtime/boom_final/tools/bounded_weight_provider.py")
ggufra = load_mod("gguf_random_access", ROOT / "runtime/boom_final/tools/gguf_random_access.py")
rsc = load_mod("resident_slot_cache", ROOT / "runtime/boom_final/tools/resident_slot_cache.py")
qslots = load_mod("qsa_compact_slots", ROOT / "runtime/boom_final/tools/qsa_compact_slots.py")
plelazy = load_mod("ple_lazy_index", ROOT / "runtime/boom_final/tools/ple_lazy_index.py")
proto = load_mod("streamed_inference_prototype", ROOT / "runtime/boom_final/tools/streamed_inference_prototype.py")

from runtime.rc1.compact_codecs.ple_rc1_format import decode_row, lookup_payload, read_sparse_container, write_sparse_container
from runtime.rc1.compact_codecs.ple_rc1_format import pack_row_payload, read_direct_container, lookup_direct_payload, decode_row_direct
from runtime.rc1.compact_codecs.ple_direct_builder import build_direct_container, write_encoded_stream
from runtime.rc1.compact_codecs.ple_constants import ple_rows_for_tokens


def write_string(buf, s):
    raw = s.encode()
    buf += struct.pack("<Q", len(raw)) + raw
    return buf


def write_test_gguf(path: Path) -> dict:
    """Write a tiny syntactically valid GGUF with qwen4exp-like tensor names."""
    rng = np.random.default_rng(99)
    tensors = {
        "token_embd.weight": ((256, 128), rng.normal(0, 0.01, (128, 256)).astype("<f4")),
        "output.weight": ((256, 128), rng.normal(0, 0.01, (128, 256)).astype("<f4")),
        "blk.0.ffn_gate_up_exps.weight": ((256, 768, 2), rng.normal(0, 0.01, (2, 768, 256)).astype("<f4")),
    }
    alignment = 32
    meta = bytearray()
    meta += struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), 2)
    meta = write_string(meta, "general.architecture")
    meta += struct.pack("<I", 8)
    meta = write_string(meta, "qwen4exp")
    meta = write_string(meta, "general.alignment")
    meta += struct.pack("<II", 4, alignment)

    offset = 0
    entries = []
    payloads = bytearray()
    for name, (dims, arr) in tensors.items():
        raw = arr.tobytes(order="C")
        entries.append((name, dims, 0, offset))
        payloads += raw
        pad = (-len(raw)) % alignment
        payloads += b"\0" * pad
        offset += len(raw) + pad
    for name, dims, type_id, rel in entries:
        meta = write_string(meta, name)
        meta += struct.pack("<I", len(dims))
        for d in dims:
            meta += struct.pack("<Q", d)
        meta += struct.pack("<IQ", type_id, rel)
    pad = (-len(meta)) % alignment
    meta += b"\0" * pad
    path.write_bytes(bytes(meta) + bytes(payloads))
    return {"tensors": tensors, "alignment": alignment}


def make_sparse_ple(path: Path):
    rng = np.random.default_rng(7)
    nb, k, block = 16, 256, 8
    shape = [rng.integers(0, 128, (nb, k, block), dtype=np.uint16) for _ in range(16)]
    scale = [np.full(256, 0x3f80, dtype=np.uint16) for _ in range(16)]
    rows, _ = ple_rows_for_tokens([1, 2, 3])
    rows = np.unique(rows.astype(np.uint32))
    payloads = [pack_row_payload(np.zeros(nb, dtype=np.uint8), 0, 1) for _ in rows]
    write_sparse_container(path, rows, payloads, [1] * 16, shape, scale, {})
    return rows


def test_gguf_random_access_expert_exact_no_full_tensor(tmp_path):
    path = tmp_path / "tiny-qwen4exp.gguf"
    written = write_test_gguf(path)
    with ggufra.GGUFRandomAccess(path, direct=False, stage_bytes=8192) as g:
        info = g.tensor("blk.0.ffn_gate_up_exps.weight")
        assert info.expert_count == 2
        assert info.expert_bytes == 768 * 256 * 4
        slot = bytearray(info.expert_bytes)
        n = g.read_expert_into(info.name, 1, slot)
        assert n == info.expert_bytes
        expected = written["tensors"][info.name][1][1].tobytes(order="C")
        assert bytes(slot) == expected
        assert g.metadata_bytes_read < path.stat().st_size // 10


def test_slot_cache_eviction_backpressure_and_failure_injection():
    cache = rsc.PackedSlotCache(slot_bytes=8, slot_count=1)
    loaded = []

    def loader_factory(key):
        def load(slot, length):
            loaded.append(key)
            slot[:length] = bytes([key]) * length
        return load

    with cache.lease(1, 8, loader_factory(1)) as lease:
        assert bytes(lease.view) == b"\x01" * 8
    with cache.lease(2, 8, loader_factory(2)) as lease:
        assert bytes(lease.view) == b"\x02" * 8
    assert cache.stats.evictions == 1

    with cache.lease(3, 8, loader_factory(3)) as first:
        started = threading.Event()
        done = []
        def waiter():
            started.set()
            with cache.lease(4, 8, loader_factory(4)) as second:
                done.append(bytes(second.view))
        t = threading.Thread(target=waiter)
        t.start()
        assert started.wait(2)
        time.sleep(0.05)
        assert not done  # only pinned slot exists: bounded backpressure, no growth
        first.release()
        t.join(2)
        assert done == [b"\x04" * 8]

    def bad(slot, length):
        raise OSError("injected disk failure")
    with pytest.raises(OSError):
        cache.lease(5, 8, bad)
    assert cache.stats.failures == 1
    with cache.lease(5, 8, loader_factory(5)) as lease:
        assert bytes(lease.view) == b"\x05" * 8


def test_lazy_plerc1_sparse_exact_and_malformed(tmp_path):
    path = tmp_path / "test.plerc1"
    rows = make_sparse_ple(path)
    container = read_sparse_container(path)
    with plelazy.LazyPLERC1Reader(path, direct=False, stage_bytes=8192) as lazy:
        assert lazy.stats_dict()["index_reader_resident_bound_bytes"] > 0
        for rid in [int(x) for x in rows[:4]]:
            assert lazy.lookup_payload(rid) == lookup_payload(container, rid)
            np.testing.assert_array_equal(lazy.decode_row(rid), decode_row(container, rid))
    bad = tmp_path / "bad.plerc1"
    raw = bytearray(path.read_bytes())
    raw[8:12] = struct.pack("<I", 99)
    bad.write_bytes(raw)
    with pytest.raises(plelazy.PLELazyIndexError):
        plelazy.LazyPLERC1Reader(bad, direct=False)


def test_lazy_plerc1_direct_sparse_file_exact_and_truncated_malformed(tmp_path):
    # The production direct layout is logically full-sized even when this diagnostic
    # input is incomplete. The filesystem stores it sparsely; only row 0 is written.
    enc = tmp_path / "rows.plenc1"
    direct_path = tmp_path / "direct.plerc1"
    rng = np.random.default_rng(19)
    nb, k, block = 16, 256, 8
    shape = [rng.integers(0, 128, (nb, k, block), dtype=np.uint16) for _ in range(16)]
    scale = [np.full(256, 0x3f80, dtype=np.uint16) for _ in range(16)]
    payload = pack_row_payload(np.zeros(nb, dtype=np.uint8), 0, 1)
    write_encoded_stream(enc, np.array([0], dtype=np.uint32), [payload])
    build_direct_container(enc, direct_path, [1] * 16, shape, scale, {}, require_complete=False)
    logical_size = direct_path.stat().st_size
    disk_bytes = direct_path.stat().st_blocks * 512
    assert logical_size > 2 * 1024**3
    assert disk_bytes < 64 * 1024**2
    container = read_direct_container(direct_path)
    try:
        with plelazy.LazyPLERC1Reader(direct_path, direct=False, stage_bytes=8192) as lazy:
            assert lazy.format == "PLE_RC1_DIRECT"
            assert lazy.lookup_payload(0) == lookup_direct_payload(container, 0)
            np.testing.assert_array_equal(lazy.decode_row(0), decode_row_direct(container, 0))
    finally:
        container["raw"].close()
        container["file"].close()

    sparse = tmp_path / "truncated.plerc1"
    make_sparse_ple(sparse)
    raw = sparse.read_bytes()
    sparse.write_bytes(raw[:-8])
    with pytest.raises(Exception):
        with plelazy.LazyPLERC1Reader(sparse, direct=False, stage_bytes=8192) as lazy:
            lazy.lookup_payload(0)


def test_qsa_compact_slots_mapping_pooling_rollback_shift():
    slots = qslots.CompactQSAIndexSlots(tokens=19, layers=1, kpool=4)
    assert slots.allocated_bytes == slots.expected_bytes() == 24 * 256
    rng = np.random.default_rng(11)
    keys = rng.normal(size=(19, 128)).astype(np.float16)
    for key in keys:
        slots.append_key_f16(0, key)
    for i in [0, 7, 18]:
        np.testing.assert_array_equal(slots.read_key_f16(0, i), keys[i])
    raw_before, pooled_before = slots.snapshot_bytes(0)
    for p in range(4):
        expected = keys[p * 4:(p + 1) * 4].astype(np.float32).mean(axis=0, dtype=np.float32).astype(np.float16)
        np.testing.assert_array_equal(slots.read_pool_f16(0, p), expected)
    with pytest.raises(qslots.QSACompactError):
        slots.read_pool_f16(0, 4)  # incomplete tail is invalid
    slots.rollback(0, 9)
    assert slots.complete_pools[0] == 2
    with pytest.raises(qslots.QSACompactError):
        slots.read_pool_f16(0, 2)
    raw_after, _ = slots.snapshot_bytes(0)
    assert raw_after == raw_before  # rollback changes logical length, not stable prefix bytes
    assert pooled_before != slots.snapshot_bytes(0)[1]  # invalid pooled slots are explicitly cleared
    positions = np.arange(9, dtype=np.int32)
    assert np.array_equal(slots.shift_positions(positions, 17), positions + 17)


def test_streaming_failure_injection_at_per_token_expert_read(tmp_path):
    gguf_path = tmp_path / "tiny-qwen4exp.gguf"
    write_test_gguf(gguf_path)
    ple_path = tmp_path / "context.plerc1"
    proto.build_context_sparse_ple(ple_path, seed=5)

    with ggufra.GGUFRandomAccess(gguf_path, direct=False, stage_bytes=8192) as probe:
        info = probe.tensor("blk.0.ffn_gate_up_exps.weight")
        expert_start = probe.absolute_offset(info, 0, 0)
        expert_end = expert_start + info.nbytes

    class FailExpertRange:
        def __init__(self, inner):
            self.inner = inner
            self.size = inner.size
            self.alignment = inner.alignment
            self.stage_bytes = inner.stage_bytes
            self.seen_streaming_failure = False
        def _check(self, offset, length):
            if offset < expert_end and offset + length > expert_start:
                self.seen_streaming_failure = True
                raise bwp.BoundedIOError("injected per-token expert streaming failure")
        def read_at(self, offset, length):
            self._check(offset, length)
            return self.inner.read_at(offset, length)
        def read_at_into(self, offset, length, dst, dst_offset=0):
            self._check(offset, length)
            return self.inner.read_at_into(offset, length, dst, dst_offset)
        def stats_dict(self):
            return self.inner.stats_dict()
        def close(self):
            return self.inner.close()

    with bwp.BoundedWeightProvider(gguf_path, direct=False, stage_bytes=8192) as base:
        proxy = FailExpertRange(base)
        with ggufra.GGUFRandomAccess(gguf_path, provider=proxy) as gguf:
            info = gguf.tensor("blk.0.ffn_gate_up_exps.weight")
            output_info = gguf.tensor("output.weight")
            output = np.frombuffer(gguf.read_tensor_slice("output.weight", 0, output_info.nbytes), dtype="<f4").reshape(output_info.dims[1], output_info.dims[0]).copy()
            with plelazy.LazyPLERC1Reader(ple_path, direct=False, stage_bytes=8192) as ple:
                cache = rsc.PackedSlotCache(slot_bytes=info.expert_bytes, slot_count=1)
                with pytest.raises(bwp.BoundedIOError, match="injected per-token expert streaming failure"):
                    proto.forward_pass(
                        [1, 2],
                        gguf=gguf,
                        ple=ple,
                        expert_cache=cache,
                        output_matrix=output,
                        tensor_name=info.name,
                        expert_count=info.expert_count,
                    )
                assert proxy.seen_streaming_failure is True
                assert cache.stats.failures >= 1
                assert cache.stats.loaded_bytes == 0


def test_streamed_inference_prototype_cli_exact_control(tmp_path):
    gguf = tmp_path / "tiny-qwen4exp.gguf"
    write_test_gguf(gguf)
    out = tmp_path / "result.json"
    cp = subprocess.run(
        [
            sys.executable,
            str(ROOT / "runtime/boom_final/tools/streamed_inference_prototype.py"),
            "--gguf", str(gguf),
            "--work-dir", str(tmp_path / "work"),
            "--output", str(out),
            "--steps", "3",
            "--stage-bytes", "8192",
            "--buffered",
        ],
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert cp.returncode == 0, cp.stderr + cp.stdout
    result = json.loads(out.read_text())
    assert result["status"].startswith("PASS")
    assert result["control"]["exact_token_sequence"] is True
    assert result["control"]["exact_final_logits_bitwise"] is True
    assert result["failure_injection"]["status"] == "PASS_FAIL_CLOSED"
    assert result["gguf"]["provider"]["stage_allocated_peak_bytes"] == 8192
    assert result["resident_bound_bytes_prototype_controlled_allocations"] > 0


def test_windows_synthetic_validation_nonwindows_fail_closed(tmp_path):
    if sys.platform == "win32":
        pytest.skip("Linux fail-closed boundary test only")
    cp = subprocess.run(
        [sys.executable, str(ROOT / "runtime/boom_final/tools/windows_synthetic_guard_validation.py"), "--output-dir", str(tmp_path)],
        text=True,
        capture_output=True,
        timeout=10,
    )
    assert cp.returncode != 0
    assert "BLOCKED_NOT_WINDOWS" in cp.stderr

def test_windows_job_unavailable_fails_closed_before_child_launch(tmp_path):
    if sys.platform == "win32":
        pytest.skip("fail-closed unavailability control is for non-Windows hosts")
    marker = tmp_path / "child-started"
    outdir = tmp_path / "guard"
    cmd = [
        sys.executable, str(ROOT / "runtime/boom_final/tools/windows_resource_guard.py"),
        "--output-dir", str(outdir), "--label", "jobblocked",
        "--estimated-rss-bytes", str(16 * 1024 * 1024),
        "--use-windows-job", "--windows-job-memory-bytes", str(64 * 1024 * 1024),
        "--", sys.executable, "-c", f"open({str(marker)!r}, 'w').write('bad')",
    ]
    cp = subprocess.run(cmd, text=True, capture_output=True)
    assert cp.returncode == 2
    doc = json.loads((outdir / "jobblocked_guard.json").read_text())
    assert doc["status"] == "BLOCKED_WINDOWS_JOB_UNAVAILABLE"
    assert not marker.exists()



def test_qsa_compact_slots_corruption_overflow_and_budget_injection():
    slots = qslots.CompactQSAIndexSlots(tokens=8, layers=1, kpool=4, integrity=True)
    key = np.arange(128, dtype=np.float16)
    for _ in range(8):
        slots.append_key_f16(0, key)
    assert slots.verify_integrity() is True
    assert slots.metadata_bytes() == (8 + 2) * 4
    assert slots.total_allocated_bytes() == slots.allocated_bytes + slots.metadata_bytes()

    slots.raw[0][0] ^= 1
    with pytest.raises(qslots.QSACompactCorruptionError, match="raw slot corruption"):
        slots.verify_integrity()

    slots = qslots.CompactQSAIndexSlots(tokens=8, layers=1, kpool=4, integrity=True)
    for _ in range(4):
        slots.append_key_f16(0, key)
    assert slots.verify_integrity() is True
    slots.pooled[0][0] ^= 1
    with pytest.raises(qslots.QSACompactCorruptionError, match="pooled slot corruption"):
        slots.verify_integrity()

    exact_budget = qslots.CompactQSAIndexSlots(tokens=8, layers=1, kpool=4, integrity=True).total_allocated_bytes()
    with pytest.raises(qslots.QSACompactError, match="exceeds"):
        qslots.CompactQSAIndexSlots(tokens=8, layers=1, kpool=4, integrity=True, max_bytes=exact_budget - 1)
    qslots.CompactQSAIndexSlots(tokens=8, layers=1, kpool=4, integrity=True, max_bytes=exact_budget)

    full = qslots.CompactQSAIndexSlots(tokens=1, layers=1, kpool=4)
    full.append_key_f16(0, key)
    with pytest.raises(qslots.QSACompactError, match="arena exhausted"):
        full.append_key_f16(0, key)
    with pytest.raises(qslots.QSACompactError):
        qslots.CompactQSAIndexSlots(tokens=-1)


def test_qsa_compact_slots_rollback_reappend_bitexact_with_integrity():
    slots = qslots.CompactQSAIndexSlots(tokens=8, layers=1, kpool=4, integrity=True)
    rng = np.random.default_rng(17)
    keys = rng.normal(size=(8, 128)).astype(np.float16)
    for key in keys:
        slots.append_key_f16(0, key)
    assert slots.verify_integrity() is True
    slots.rollback(0, 5)
    assert slots.complete_pools[0] == 1
    for key in keys[5:]:
        slots.append_key_f16(0, key)
    assert slots.complete_pools[0] == 2
    assert slots.verify_integrity() is True
    for i in range(8):
        np.testing.assert_array_equal(slots.read_key_f16(0, i), keys[i])
    for pool in range(2):
        expected = keys[pool * 4:(pool + 1) * 4].astype(np.float32).mean(axis=0, dtype=np.float32).astype(np.float16)
        np.testing.assert_array_equal(slots.read_pool_f16(0, pool), expected)


def test_qsa_compact_layout_measurement_artifact_small(tmp_path):
    script = ROOT / "runtime/boom_final/tools/measure_qsa_compact_layout.py"
    out = tmp_path / "qsa_measure.json"
    cp = subprocess.run(
        [sys.executable, str(script), "--output", str(out), "--tokens", "1024", "--layers", "2"],
        text=True, capture_output=True, timeout=30,
    )
    assert cp.returncode == 0, cp.stderr
    doc = json.loads(out.read_text())
    comp = doc["measured_memory_comparison"]
    assert doc["status"] == "PASS_CPU_LAYOUT_CONTROL_NOT_RUNTIME_INTEGRATION"
    assert comp["compact_analytical_data_bytes"] == 256 * (1024 + 256) * 2
    assert comp["legacy_analytical_data_bytes"] == 2 * 256 * 1024 * 2
    assert comp["compact_rss_delta_bytes"] > 0
    assert comp["legacy_rss_delta_bytes"] > 0
    assert comp["logical_data_saving_bytes"] == comp["legacy_analytical_data_bytes"] - comp["compact_analytical_data_bytes"]
    refs = doc["context_totals"]["128Ki"]
    assert refs["owner_q4_layout_warning_total_bytes"] == 7200 * 131072
    assert refs["tensor_bf16_kv_plus_single_row_indexer_upper_reference_bytes"] == 23040 * 131072
    assert refs["indexer_current_double_width_bytes"] - refs["indexer_compact_distinct_slots_bytes"] == refs["indexer_saving_bytes"]
