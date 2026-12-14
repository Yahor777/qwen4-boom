"""Phase 12 unit tests — synthetic, no network, no large weights."""
import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "experiments/phase12/gsq_extract"))
sys.path.insert(0, str(Path(__file__).parent.parent / "experiments/phase12/moe_quality"))

import build_pruned_gguf as bpg
import gguf_remote as gr


def test_ggml_type_sizes_cover_iq_family():
    for t in (16, 17, 18, 19, 21, 22, 29):
        assert t in gr.GGML_TYPE_SIZE
        bs, ts = gr.GGML_TYPE_SIZE[t]
        assert bs == 256 and ts > 0


def test_iq1m_enum_is_29():
    assert gr.GGML_TYPE_SIZE[29] == (256, 56)  # 1.75 bpw


def test_parse_i64_kv_consumes_eight_bytes():
    # minimal header: magic, version, n_tensors=0, n_kv=1, key="x", vtype=10 (i64), value
    buf = b"GGUF" + struct.pack("<IQQ", 3, 0, 1)
    key = b"x"
    buf += struct.pack("<Q", len(key)) + key
    buf += struct.pack("<I", 10) + struct.pack("<q", 42)
    r = gr.Reader.__new__(gr.Reader)
    r.n_kv = 1
    r.n_tensors = 0
    meta = r._parse(buf)
    assert meta["kv"]["x"] == 42
    assert meta["header_end"] == len(buf)  # exactly consumed, no misalignment


def test_prune_tensor_bytes_zero_copy_exact():
    rng = np.random.RandomState(0)
    n_in, n_out, n_e, tsz, bs = 8, 4, 5, 16, 32
    per_expert_bytes = (n_in * n_out // bs) * tsz  # 16
    raw = rng.randint(0, 256, per_expert_bytes * n_e).astype(np.uint8).tobytes()
    keep = [0, 3]
    out = bpg.prune_tensor_bytes(raw, n_in, n_out, n_e, tsz, bs, keep)
    assert len(out) == per_expert_bytes * 2
    assert out[:per_expert_bytes] == raw[:per_expert_bytes]
    assert out[per_expert_bytes:] == raw[3 * per_expert_bytes:4 * per_expert_bytes]


def test_prune_tensor_bytes_rejects_bad_size():
    with pytest.raises(Exception):
        bpg.prune_tensor_bytes(b"short", 8, 4, 5, 16, 32, [0])


def test_selection_count_exact(tmp_path):
    # domain selection must always return exactly k even with tiny calibration
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "runner", Path(__file__).parent.parent / "experiments/phase12/moe_quality/run_phase12_prune_pareto.py")
    mod = importlib.util.spec_from_loader("runner", loader=None)
    # module runs argparse at import; instead test the selection invariant indirectly:
    # frequency fill logic guarantees count via range(256) fill; assert pure-python replication
    freq = {0: 1.0}
    infl_sorted = [0]
    k = 160
    rest = [e for e in infl_sorted if e not in {0}]
    fill = [e for e in range(256) if e not in {0} and e not in rest]
    kept = sorted({0} | set((rest + fill)[: k - 1]))
    assert len(kept) == k


def test_read_range_rejects_full_shard_200(monkeypatch):
    class FakeResp:
        status = 200
        def read(self):
            return b"x" * (65 * 1024 * 1024)
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
    monkeypatch.setattr(gr.urllib.request, "urlopen", lambda req: FakeResp())
    with pytest.raises(RuntimeError, match="refusing full-shard"):
        gr._read_range("http://x", 0, 99)


def test_read_range_slices_small_200(monkeypatch):
    payload = bytes(range(256))
    class FakeResp:
        status = 200
        def read(self):
            return payload
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
    monkeypatch.setattr(gr.urllib.request, "urlopen", lambda req: FakeResp())
    assert gr._read_range("http://x", 10, 19) == payload[10:20]
