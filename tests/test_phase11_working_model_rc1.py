from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "research" / "phase11" / "working_model_rc1"


def test_phase11_required_deliverables_exist():
    for name in [
        "PLE_CANDIDATE.json",
        "PLE_RC1_BOUNDED_SPARSE.bin",
        "PLE_RC1_TEST_VECTORS.npz",
        "PLE_RC1_CODEBOOKS_BF16.npz",
        "PLE_PARETO.csv",
        "HEAD_CAUSAL.csv",
        "PHYSICAL_BYTE_LEDGER.json",
        "FORMAT_SPEC.md",
        "HANDOFF.md",
        "DECISION.md",
        "REPRODUCE.md",
        "SOURCE_HASHES.json",
        "PVQ_ENCODING_GRAM_BLOCKS.npz",
        "STREAMING_ENCODER_BENCH.json",
    ]:
        assert (RESEARCH / name).exists(), name


def test_phase11_index_and_payload_roundtrip():
    import sys

    sys.path.insert(0, str(ROOT / "experiments" / "phase11" / "working_model_rc1"))
    from ple_rc1_format import bf16_bits, pack_indices, pack_row_payload, unpack_indices, unpack_row_payload

    assert int(bf16_bits(np.array([1.005], dtype=np.float32))[0]) == 0x3F81
    rng = np.random.default_rng(11)
    for bits, count in [(8, 16), (6, 16), (4, 32)]:
        a = rng.integers(0, 2**bits, size=count, dtype=np.uint8)
        assert np.array_equal(unpack_indices(pack_indices(a, bits), count, bits), a)
    for cfg, count, size in [(1, 16, 17), (2, 32, 33), (3, 16, 13), (4, 16, 9), (5, 32, 17)]:
        a = rng.integers(0, 16, size=count, dtype=np.uint8)
        payload = pack_row_payload(a, 7, cfg)
        got, scale = unpack_row_payload(payload, cfg)
        assert len(payload) == size
        assert scale == 7
        assert np.array_equal(got, a)


def test_phase11_sparse_rejects_duplicate_rows(tmp_path):
    import sys

    sys.path.insert(0, str(ROOT / "experiments" / "phase11" / "working_model_rc1"))
    from ple_rc1_format import bf16_bits, pack_row_payload, write_sparse_container

    shape = [bf16_bits(np.zeros((16, 256, 8), dtype=np.float32)) for _ in range(16)]
    scale = [bf16_bits(np.ones(256, dtype=np.float32)) for _ in range(16)]
    payload = pack_row_payload(np.zeros(16, dtype=np.uint8), 0, 1)
    with pytest.raises(ValueError, match="duplicate row id"):
        write_sparse_container(tmp_path / "dup.bin", np.array([1, 1], dtype=np.uint32), [payload, payload], [1] * 16, shape, scale, {})


def test_phase11_direct_streaming_builder_smoke(tmp_path):
    import sys

    sys.path.insert(0, str(ROOT / "experiments" / "phase11" / "working_model_rc1"))
    from ple_rc1_format import bf16_bits, decode_ple_rows, decode_row_direct, pack_row_payload, read_direct_container
    from streaming_builder import build_direct_container, direct_layout, write_encoded_stream

    shape = []
    scale = []
    for h in range(16):
        rng = np.random.default_rng(100 + h)
        shape.append(bf16_bits(rng.normal(size=(16, 256, 8)).astype(np.float32)))
        scale.append(bf16_bits(rng.uniform(0.5, 2.0, size=256).astype(np.float32)))
    rid = 12345
    payload = pack_row_payload(np.arange(16, dtype=np.uint8), 3, 1)
    inp = tmp_path / "rows.plenc1"
    out = tmp_path / "direct.bin"
    write_encoded_stream(inp, np.array([rid], dtype=np.uint32), [payload])
    with pytest.raises(ValueError, match="input and output paths must differ"):
        build_direct_container(inp, inp, [1] * 16, shape, scale, {}, require_complete=False)
    manifest = build_direct_container(inp, out, [1] * 16, shape, scale, {}, require_complete=False)
    assert manifest["file_size"] == 2721198080
    assert out.stat().st_size == manifest["file_size"]
    container = read_direct_container(out)
    decoded = decode_row_direct(container, rid)
    assert decoded.shape == (128,)
    assert np.isfinite(decoded).all()
    batch = decode_ple_rows(container, [rid])
    assert np.array_equal(batch[0], decoded)
    container["raw"].close()
    container["file"].close()


def test_phase11_test_vectors_match_sparse_container():
    import sys

    sys.path.insert(0, str(ROOT / "experiments" / "phase11" / "working_model_rc1"))
    from ple_rc1_format import bf16_bits, decode_ple_rows, decode_row, read_sparse_container

    container = read_sparse_container(RESEARCH / "PLE_RC1_BOUNDED_SPARSE.bin")
    vectors = np.load(RESEARCH / "PLE_RC1_TEST_VECTORS.npz")
    assert len(vectors["row_id"]) == 128
    for i in range(0, 128, 17):
        decoded = decode_row(container, int(vectors["row_id"][i]))
        assert np.array_equal(bf16_bits(decoded), vectors["decoded_bf16_bits"][i])
        assert np.array_equal(decode_ple_rows(container, [int(vectors["row_id"][i])])[0], decoded)


def test_phase11_agent1_contract_pvq_conformance_vectors():
    import sys

    sys.path.insert(0, str(ROOT / "experiments" / "phase11" / "working_model_rc1"))
    from ple_rc1_format import bf16_bits, decode_ple_rows, read_sparse_container

    vectors = np.load(ROOT / "research" / "phase10" / "value_metric_ple" / "EXACT_CODEC_TEST_VECTORS.npz")
    container = read_sparse_container(RESEARCH / "PLE_RC1_BOUNDED_SPARSE.bin")
    decoded = decode_ple_rows(container, vectors["row_id"].astype(int))
    got_bits = (np.ascontiguousarray(decoded, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)
    assert np.array_equal(got_bits, vectors["pvq_b8_k256_decoded_bf16_bits"])


def test_phase11_streaming_encoder_to_direct_builder_pipeline(tmp_path):
    import sys

    sys.path.insert(0, str(ROOT / "experiments" / "phase11" / "working_model_rc1"))
    from ple_rc1_format import bf16_bits, decode_row_direct, read_direct_container
    from streaming_builder import build_direct_container
    from streaming_encoder import encode_stream, load_encoding_inputs

    rng = np.random.default_rng(5)
    values = rng.normal(size=(8, 128)).astype(np.float32)
    (tmp_path / "raw.bin").write_bytes(bf16_bits(values).astype("<u2").tobytes())
    cfg = RESEARCH / "PLE_CANDIDATE.json"
    head_config_ids, shape_bits, scale_bits, grams = load_encoding_inputs(cfg, Path("unused"))
    enc = tmp_path / "encoded.plenc1"
    out = tmp_path / "direct.bin"
    with pytest.raises(ValueError, match="input and output paths must differ"):
        encode_stream(tmp_path / "raw.bin", tmp_path / "raw.bin", head_config_ids, shape_bits, scale_bits, grams, chunk_rows=4, max_rows=8, allow_partial_raw=True)
    result = encode_stream(tmp_path / "raw.bin", enc, head_config_ids, shape_bits, scale_bits, grams, chunk_rows=4, max_rows=8, allow_partial_raw=True)
    manifest = build_direct_container(enc, out, head_config_ids, shape_bits, scale_bits, {}, require_complete=False)
    assert result["rows_written"] == 8
    assert manifest["rows_written"] == 8
    container = read_direct_container(out)
    decoded = decode_row_direct(container, 0)
    assert decoded.shape == (128,)
    assert np.isfinite(decoded).all()
    container["raw"].close()
    container["file"].close()


def test_phase11_candidate_and_ledger_do_not_claim_quality_or_full_file():
    import json

    candidate = json.loads((RESEARCH / "PLE_CANDIDATE.json").read_text())
    ledger = json.loads((RESEARCH / "PHYSICAL_BYTE_LEDGER.json").read_text())
    assert candidate["status"] == "ENGINEERING_FORMAT_GO__QUALITY_NO_GO"
    assert candidate["quality_approved"] is False
    assert candidate["production_inference_ready"] is False
    assert ledger["direct_layouts"]["uniform_pvq17"]["total_bytes_exact_logical_direct_layout"] == 2721198080
    assert ledger["direct_layouts"]["uniform_pvq17"]["file_exists_on_this_vm"] is False
    assert ledger["complete_model_projection_with_rc1_contract_components"]["uniform_pvq17_direct"]["quality_status"] == "NOT_QUALITY_APPROVED"
    assert ledger["rc1_contract_reference"]["sha256"] == "8ab3c1b9bc5f29bc48f61fad5be006ae4c32053325d6447bd1037701fff9fec5"


def test_phase11_adapter_is_small_positive_but_unapproved():
    import csv

    rows = list(csv.DictReader((RESEARCH / "ADAPTER_RESULTS.csv").open()))
    hit = [r for r in rows if r["candidate"] == "uniform_pvq17" and r["adapter"] == "e16" and r["split"] == "validation" and r["domain"] == "all" and r["stratum"] == "all"]
    assert len(hit) == 1
    assert 0.0 < float(hit[0]["relative_reduction"]) < 0.05


def test_phase11_decision_documents_no_go_and_rc1_contract():
    text = (RESEARCH / "DECISION.md").read_text(encoding="utf-8")
    assert "QUALITY NO-GO" in text
    assert "INCONCLUSIVE/BLOCKED" in text
    assert "RC1_CONTRACT" in text
    assert "uniform PVQ17" in text
