from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(ROOT / "experiments" / "phase13" / "ple_cp"))

from cp_format import build_direct_container, decode_sparse_rows, write_encoded_stream, write_sparse_container  # noqa: E402
from cp_trellis import decode_cp_payload, decode_cp_rows_native, encode_cp_rows_native, expand_hyb_lut, pack_states, unpack_states_batch  # noqa: E402
from mlp_decoder_format import ORDER, PARAM_BYTES, read_mlp_raw, write_mlp_raw  # noqa: E402
from streaming_cp_encoder import encode_stream  # noqa: E402
from phase13_common import WIDTH, bf16_bits  # noqa: E402


def test_pack_unpack_states_roundtrip():
    rng = np.random.default_rng(13)
    # Build a tail-biting-valid path: the seven missing final two-bit transitions
    # are exactly the first fourteen stream bits recovered by wraparound decode.
    step_bits = 2
    mask = (1 << 16) - 1
    states = np.zeros(64, dtype=np.uint16)
    states[0] = rng.integers(0, 1 << 16, dtype=np.uint16)
    trans = rng.integers(0, 1 << step_bits, size=56, dtype=np.uint16)
    for i in range(1, 57):
        states[i] = ((states[i - 1] << step_bits) & mask) | trans[i - 1]
    initial_bits = format(int(states[0]), "016b")
    for j in range(7):
        tr = int(initial_bits[2 * j:2 * j + 2], 2)
        states[57 + j] = ((states[56 + j] << step_bits) & mask) | tr
    packed = pack_states(states, step_bits)
    unpacked = unpack_states_batch(packed[None, :], 1.0)[0]
    np.testing.assert_array_equal(unpacked, states)


def test_native_encode_decode_matches_python_reference():
    from cp_trellis import encode_states_python

    rng = np.random.default_rng(17)
    rows = rng.standard_normal((2, 128), dtype=np.float32)
    centers = rng.standard_normal((512, 2), dtype=np.float32)
    lut = expand_hyb_lut(centers)
    payload, _elapsed = encode_cp_rows_native(rows, lut, 1.0, "log8", ROOT, threads=1)
    native = decode_cp_rows_native(payload, lut, 1.0, "log8", ROOT)
    states, _shape, alpha = encode_states_python(rows[0], lut, 2)
    py = decode_cp_payload(payload[:1], lut, 1.0, "log8")[0]
    np.testing.assert_allclose(native[0], py, rtol=0, atol=0)
    assert payload.shape == (2, 17)
    assert np.isfinite(alpha)


def test_sparse_container_roundtrip(tmp_path):
    rng = np.random.default_rng(19)
    centers = rng.standard_normal((512, 2), dtype=np.float32)
    lut = expand_hyb_lut(centers)
    row_ids = np.array([0, 10000019, 20001098], dtype=np.uint32)
    payload = rng.integers(0, 256, size=(3, 17), dtype=np.uint8)
    path = tmp_path / "bounded.plecp13"
    write_sparse_container(path, row_ids, payload, 1.0, "log8", centers, {"test": "synthetic"})
    from cp_format import read_sparse_container

    container = read_sparse_container(path)
    got = decode_sparse_rows(container, row_ids)
    want = decode_cp_payload(payload, lut, 1.0, "log8")
    np.testing.assert_allclose(got, want, rtol=0, atol=0)
    with pytest.raises(KeyError):
        decode_sparse_rows(container, np.array([1], dtype=np.uint32))


def test_mlp_raw_roundtrip(tmp_path):
    rng = np.random.default_rng(23)
    arrays = {
        "head__weight": rng.standard_normal((16, 8), dtype=np.float32),
        "net__0__weight": rng.standard_normal((128, 136), dtype=np.float32),
        "net__0__bias": rng.standard_normal((128,), dtype=np.float32),
        "net__2__weight": rng.standard_normal((128, 128), dtype=np.float32),
        "net__2__bias": rng.standard_normal((128,), dtype=np.float32),
    }
    npz = tmp_path / "mlp.npz"
    raw = tmp_path / "mlp.cpmlp13"
    np.savez(npz, **arrays)
    info = write_mlp_raw(npz, raw)
    assert info["size_bytes"] == raw.stat().st_size
    got = read_mlp_raw(raw)
    assert sorted(got) == sorted(ORDER)
    for key in ORDER:
        np.testing.assert_array_equal(got[key], arrays[key])
    assert sum(x.size for x in arrays.values()) * 4 == PARAM_BYTES


def test_direct_builder_rejects_duplicates(tmp_path):
    rng = np.random.default_rng(29)
    centers = rng.standard_normal((512, 2), dtype=np.float32)
    stream = tmp_path / "rows.cpenc13"
    payload = rng.integers(0, 256, size=(2, 17), dtype=np.uint8)
    write_encoded_stream(stream, np.array([0, 0], dtype=np.uint32), payload)
    out = tmp_path / "direct.bin"
    out.write_bytes(b"previous-good-artifact")
    with pytest.raises(ValueError, match="duplicate"):
        build_direct_container(stream, out, 1.0, "log8", centers, {}, require_complete=False)
    assert out.read_bytes() == b"previous-good-artifact"


def test_streaming_encoder_chunked_output(tmp_path):
    rng = np.random.default_rng(31)
    rows = rng.standard_normal((8, 128), dtype=np.float32)
    raw = tmp_path / "rows.bf16"
    raw.write_bytes(bf16_bits(rows).astype("<u2").tobytes())
    stream = tmp_path / "rows.cpenc13"
    info = encode_stream(raw, stream, 1.0, "log8", chunk_rows=3, max_rows=8, allow_partial_raw=True, threads=1)
    assert info["rows_written"] == 8
    data = stream.read_bytes()
    assert len(data) == info["output_bytes"]
    # Fixed header is 24 bytes; each record is row_id plus17 payload bytes.
    assert (len(data) - 24) == 8 * (4 + 17)


def test_cps3_group_and_layout_roundtrip():
    from cps3_format import cps3_direct_layout, decode_group_row, encode_group, pack_scale_indices3, unpack_scale_indices3

    rng = np.random.default_rng(37)
    indices = rng.integers(0, 8, size=8, dtype=np.uint8)
    packed = pack_scale_indices3(indices)
    np.testing.assert_array_equal(unpack_scale_indices3(packed), indices)

    centers = rng.standard_normal((512, 2), dtype=np.float32)
    lut = expand_hyb_lut(centers)
    scale_table = np.array([29, 32, 33, 34, 35, 36, 39, 44], dtype=np.uint8)
    transport = rng.integers(0, 256, size=(8, 17), dtype=np.uint8)
    transport[:, 16] %= 8
    group = encode_group(transport[:, :16], transport[:, 16])
    assert len(group) == 131
    for j in range(8):
        got = decode_group_row(group, j, scale_table, lut)
        effective = transport[j:j + 1].copy()
        effective[:, 16] = scale_table[transport[j, 16]]
        want = decode_cp_payload(effective, lut, 1.0, "log8")[0]
        np.testing.assert_array_equal(got, want)

    layout = cps3_direct_layout(136720)
    assert layout["total_bytes"] == 2620235776
    assert abs(layout["payload_bytes_per_row_effective"] - 16.375236162632515) < 1e-12


def test_cps3_direct_builder_row_placement(tmp_path):
    from cps3_format import build_cps3_direct_container, read_cps3_row_record

    rng = np.random.default_rng(41)
    centers = rng.standard_normal((512, 2), dtype=np.float32)
    scale_table = np.array([29, 32, 33, 34, 35, 36, 39, 44], dtype=np.uint8)
    stream = tmp_path / "rows.cpenc13"
    transport = rng.integers(0, 256, size=(2, 17), dtype=np.uint8)
    transport[:, 16] %= 8
    from cp_format import CPS3_STREAM_MAGIC
    write_encoded_stream(stream, np.array([0, 1], dtype=np.uint32), transport, CPS3_STREAM_MAGIC)
    out = tmp_path / "direct.bin"
    manifest = build_cps3_direct_container(stream, out, centers, scale_table, {}, require_complete=False)
    payload_base = 4096 + int(manifest["layout"]["metadata_len"])
    with out.open("rb") as f:
        f.seek(payload_base)
        payload = f.read(131)
    for i, local in enumerate((0, 1)):
        code, idx = read_cps3_row_record(payload, 0, local, manifest["layout"])
        assert code == transport[i, :16].tobytes()
        assert idx == int(transport[i, 16])


def test_cp13_direct_builder_row_placement(tmp_path):
    rng = np.random.default_rng(43)
    centers = rng.standard_normal((512, 2), dtype=np.float32)
    stream = tmp_path / "rows.cpenc13"
    payload = rng.integers(0, 256, size=(2, 17), dtype=np.uint8)
    row_ids = np.array([0, 10000019], dtype=np.uint32)
    write_encoded_stream(stream, row_ids, payload)
    out = tmp_path / "direct.bin"
    manifest = build_direct_container(stream, out, 1.0, "log8", centers, {}, require_complete=False)
    layout = manifest["layout"]
    payload_base = 4096 + int(layout["metadata_len"])
    with out.open("rb") as f:
        for i, rid in enumerate(row_ids):
            head = 0 if i == 0 else 1
            pos = payload_base + int(layout["payload_offsets"][head])
            f.seek(pos)
            assert f.read(17) == payload[i].tobytes()


def test_streaming_encoder_scale3_transport(tmp_path):
    from cp_format import CPS3_STREAM_MAGIC, ENCODED_STREAM_HEADER

    rng = np.random.default_rng(47)
    rows = rng.standard_normal((4, 128), dtype=np.float32)
    raw = tmp_path / "rows.bf16"
    raw.write_bytes(bf16_bits(rows).astype("<u2").tobytes())
    stream = tmp_path / "rows.cps3e13"
    table = np.array([29, 32, 33, 34, 35, 36, 39, 44], dtype=np.uint8)
    info = encode_stream(raw, stream, 1.0, "log8", chunk_rows=2, max_rows=4, allow_partial_raw=True, threads=1, scale3_table=table)
    assert info["rows_written"] == 4
    data = stream.read_bytes()
    magic, _version, row_bytes, count, _reserved = ENCODED_STREAM_HEADER.unpack(data[:ENCODED_STREAM_HEADER.size])
    assert magic == CPS3_STREAM_MAGIC
    assert row_bytes == 17 and count == 4
    indices = [data[ENCODED_STREAM_HEADER.size + i * 21 + 4 + 16] for i in range(4)]
    assert all(0 <= int(x) < 8 for x in indices)

    # Regression: CPS3 streaming must use the same BF16-scale -> log8 conversion
    # as the offline reference artifacts, not direct quantization of unrounded alpha.
    from cp_trellis import convert_bf16_cp_payload_to_log8, encode_cp_rows_native, expand_hyb_lut
    centers = np.load(ROOT / "research" / "phase13" / "ple_cp" / "cp_hyb_codebook.npz")["centers_f32"]
    bf16_payload, _ = encode_cp_rows_native(rows, expand_hyb_lut(centers), 1.0, "bf16", ROOT, threads=1)
    reference = convert_bf16_cp_payload_to_log8(bf16_payload, 1.0)
    q = reference[:, -1].astype(np.int64)
    want_indices = np.argmin(np.abs(q[:, None] - table.astype(np.int64)[None, :]), axis=1)
    np.testing.assert_array_equal(np.array(indices, dtype=np.int64), want_indices)



def test_cps3_direct_builder_rejection_preserves_output(tmp_path):
    from cp_format import CPS3_STREAM_MAGIC
    from cps3_format import build_cps3_direct_container

    rng = np.random.default_rng(53)
    centers = rng.standard_normal((512, 2), dtype=np.float32)
    scale_table = np.array([29, 32, 33, 34, 35, 36, 39, 44], dtype=np.uint8)
    stream = tmp_path / "rows.cps3e13"
    transport = rng.integers(0, 256, size=(2, 17), dtype=np.uint8)
    transport[:, 16] %= 8
    write_encoded_stream(stream, np.array([0, 0], dtype=np.uint32), transport, CPS3_STREAM_MAGIC)
    out = tmp_path / "direct.bin"
    out.write_bytes(b"previous-good-cps3-artifact")
    with pytest.raises(ValueError, match="duplicate"):
        build_cps3_direct_container(stream, out, centers, scale_table, {}, require_complete=False)
    assert out.read_bytes() == b"previous-good-cps3-artifact"



def test_streaming_encoder_input_offset_matches_unpadded_rows(tmp_path):
    rng = np.random.default_rng(19)
    rows = rng.standard_normal((4, WIDTH), dtype=np.float32)
    raw = tmp_path / "rows.offset"
    raw.write_bytes(b"x" * 192 + bf16_bits(rows).astype("<u2").tobytes())
    out_offset = tmp_path / "offset.bin"
    encode_stream(raw, out_offset, 1.0, "log8", chunk_rows=2, max_rows=4, allow_partial_raw=True, threads=1, input_offset=192)

    raw2 = tmp_path / "rows.raw"
    raw2.write_bytes(bf16_bits(rows).astype("<u2").tobytes())
    out_plain = tmp_path / "plain.bin"
    encode_stream(raw2, out_plain, 1.0, "log8", chunk_rows=2, max_rows=4, allow_partial_raw=True, threads=1)
    assert out_offset.read_bytes() == out_plain.read_bytes()



def test_streaming_encoder_checkpoint_resume_reuses_completed_chunks(tmp_path, monkeypatch):
    import streaming_cp_encoder as sce

    rng = np.random.default_rng(23)
    rows = rng.standard_normal((4, WIDTH), dtype=np.float32)
    raw = tmp_path / "rows.raw"
    raw.write_bytes(bf16_bits(rows).astype("<u2").tobytes())
    ck = tmp_path / "ck"
    out = tmp_path / "resume.bin"

    real_encode = sce.encode_cp_rows_native
    calls = {"n": 0}

    def fail_second(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("simulated interruption")
        return real_encode(*args, **kwargs)

    monkeypatch.setattr(sce, "encode_cp_rows_native", fail_second)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        encode_stream(raw, out, 1.0, "log8", chunk_rows=2, max_rows=4, allow_partial_raw=True, threads=1, checkpoint_dir=ck)
    assert list(ck.glob("*.chunk*.bin"))

    original_raw = raw.read_bytes()
    mutated = bytearray(original_raw)
    mutated[-1] ^= 1
    raw.write_bytes(bytes(mutated))
    monkeypatch.setattr(sce, "encode_cp_rows_native", real_encode)
    with pytest.raises(ValueError, match="checkpoint parameters"):
        encode_stream(raw, out, 1.0, "log8", chunk_rows=2, max_rows=4, allow_partial_raw=True, threads=1, checkpoint_dir=ck)
    raw.write_bytes(original_raw)

    result = encode_stream(raw, out, 1.0, "log8", chunk_rows=2, max_rows=4, allow_partial_raw=True, threads=1, checkpoint_dir=ck)
    assert result["checkpoint_chunks_reused"] == 1

    plain = tmp_path / "plain.bin"
    encode_stream(raw, plain, 1.0, "log8", chunk_rows=2, max_rows=4, allow_partial_raw=True, threads=1)
    assert out.read_bytes() == plain.read_bytes()


def test_streaming_encoder_torch_backend_matches_native_small(tmp_path):
    pytest.importorskip("torch")
    rng = np.random.default_rng(29)
    rows = rng.standard_normal((6, WIDTH), dtype=np.float32)
    raw = tmp_path / "rows.raw"
    raw.write_bytes(bf16_bits(rows).astype("<u2").tobytes())
    native = tmp_path / "native.bin"
    torch_out = tmp_path / "torch.bin"
    encode_stream(raw, native, 1.0, "log8", chunk_rows=3, max_rows=6, allow_partial_raw=True, threads=1)
    encode_stream(raw, torch_out, 1.0, "log8", chunk_rows=3, max_rows=6, allow_partial_raw=True, threads=1, backend="torch", device="cpu", torch_batch_rows=2)
    assert torch_out.read_bytes() == native.read_bytes()


def test_torch_encoder_matches_python_reference_all_supported_rates():
    pytest.importorskip("torch")
    from cp_trellis import encode_cp_rows_python, load_hyb_lut
    from torch_cp_encoder import encode_cp_rows_torch

    _centers, lut = load_hyb_lut()
    rng = np.random.default_rng(31)
    rows = rng.standard_normal((2, WIDTH), dtype=np.float32)
    for bits in (1.0, 1.5, 2.0):
        ref = encode_cp_rows_python(rows, lut, bits, "bf16")
        got, _elapsed = encode_cp_rows_torch(rows, lut, bits, "bf16", device="cpu", batch_rows=2)
        assert np.array_equal(got, ref)


def test_streaming_encoder_rejects_overlapping_output_writer(tmp_path, monkeypatch):
    import threading
    import streaming_cp_encoder as sce

    rng = np.random.default_rng(37)
    rows = rng.standard_normal((2, WIDTH), dtype=np.float32)
    raw = tmp_path / "rows.raw"
    raw.write_bytes(bf16_bits(rows).astype("<u2").tobytes())
    out = tmp_path / "shared.bin"

    real_encode = sce.encode_cp_rows_native
    entered = threading.Event()
    release = threading.Event()

    def blocking_encode(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return real_encode(*args, **kwargs)

    monkeypatch.setattr(sce, "encode_cp_rows_native", blocking_encode)
    errors = []

    def first_encode():
        try:
            encode_stream(raw, out, 1.0, "log8", chunk_rows=2, max_rows=2, allow_partial_raw=True, threads=1)
        except Exception as exc:  # pragma: no cover - reported by assertion below
            errors.append(exc)

    thread = threading.Thread(target=first_encode)
    thread.start()
    assert entered.wait(5)
    with pytest.raises(RuntimeError, match="another encoder"):
        encode_stream(raw, out, 1.0, "log8", chunk_rows=2, max_rows=2, allow_partial_raw=True, threads=1)
    release.set()
    thread.join(5)
    assert not thread.is_alive()
    assert not errors
    assert out.exists()


def test_torch_encoder_rejects_nonpositive_batch_rows():
    pytest.importorskip("torch")
    from cp_trellis import load_hyb_lut
    from torch_cp_encoder import encode_cp_rows_torch

    _centers, lut = load_hyb_lut()
    rows = np.zeros((1, WIDTH), dtype=np.float32)
    for batch_rows in (0, -1):
        with pytest.raises(ValueError, match="batch_rows"):
            encode_cp_rows_torch(rows, lut, 1.0, "bf16", device="cpu", batch_rows=batch_rows)


def test_exception_memory_roundtrip_and_lookup(tmp_path):
    from exception_memory_format import decode_exception_rows, exc_layout, read_exception_container, write_exception_container
    from phase13_common import bf16_from_bits

    rng = np.random.default_rng(59)
    rows = bf16_from_bits(rng.integers(0, 65536, size=(5, WIDTH), dtype=np.uint32).astype(np.uint16))
    row_ids = np.array([3, 17, 1000, 50001, 100000], dtype=np.uint32)
    path = tmp_path / "exceptions.pleexc13"
    info = write_exception_container(path, row_ids, rows, {"test": "synthetic"})
    assert info["size_bytes"] == exc_layout(5)["total_bytes"] == path.stat().st_size
    container = read_exception_container(path)
    got, hit = decode_exception_rows(container, row_ids)
    assert np.all(hit)
    np.testing.assert_array_equal(got.view(np.uint32), rows.view(np.uint32))
    miss, hit2 = decode_exception_rows(container, np.array([4], dtype=np.uint32))
    assert not hit2[0]
    assert np.all(miss == 0)


def test_exception_memory_rejects_unsorted_or_nonexact_rows(tmp_path):
    from exception_memory_format import write_exception_container
    from phase13_common import bf16_from_bits

    rows = bf16_from_bits(np.zeros((2, WIDTH), dtype=np.uint16))
    with pytest.raises(ValueError, match="strictly increasing"):
        write_exception_container(tmp_path / "bad.pleexc13", np.array([2, 2], dtype=np.uint32), rows, {})
    bad = rows.copy()
    bad[0, 0] = np.float32(1.1)
    with pytest.raises(ValueError, match="exact BF16"):
        write_exception_container(tmp_path / "bad2.pleexc13", np.array([1, 2], dtype=np.uint32), bad, {})


def test_native_exception_decode_matches_python(tmp_path):
    import subprocess
    from cp_trellis import compile_native_encoder
    from exception_memory_format import read_exception_container, write_exception_container
    from phase13_common import bf16_from_bits

    rng = np.random.default_rng(61)
    rows = bf16_from_bits(rng.integers(0, 65536, size=(4, WIDTH), dtype=np.uint32).astype(np.uint16))
    row_ids = np.array([5, 20, 300, 4000], dtype=np.uint32)
    exc = tmp_path / "exceptions.pleexc13"
    write_exception_container(exc, row_ids, rows, {"test": "synthetic"})
    query = tmp_path / "query.bin"
    out = tmp_path / "out.f32"
    hits = tmp_path / "hits.u8"
    query.write_bytes(row_ids.astype("<u4").tobytes())
    exe = compile_native_encoder(ROOT)
    subprocess.run([exe, "decodeexc", str(exc), str(query), str(out), str(hits)], check=True)
    got = np.fromfile(out, dtype=np.float32).reshape(4, WIDTH)
    np.testing.assert_array_equal(got.view(np.uint32), rows.view(np.uint32))
    np.testing.assert_array_equal(np.fromfile(hits, dtype=np.uint8), np.ones(4, dtype=np.uint8))
    container = read_exception_container(exc)
    assert container["manifest"]["test"] == "synthetic"
