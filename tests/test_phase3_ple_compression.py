import numpy as np

from experiments.phase3_ple_compression import (
    ROW_BYTES,
    SHARD_ROWS,
    TOTAL_ROWS,
    WIDTH,
    PQ,
    encode_rvq,
    entropy_block_bytes,
    head_of_rows,
    pack_fixed_bits_le,
    row_tensor_name,
    unpack_fixed_bits_le,
)


def test_phase3_shard_mapping_boundaries():
    name, local = row_tensor_name(0)
    assert name.endswith("shard_0.weight")
    assert local == 0
    name, local = row_tensor_name(SHARD_ROWS)
    assert name.endswith("shard_1.weight")
    assert local == 0
    assert 128 * SHARD_ROWS == TOTAL_ROWS


def test_phase3_head_mapping_and_padding():
    heads = head_of_rows(np.array([0, 10_000_018, 10_000_019, 160_003_085], dtype=np.int64))
    assert heads.tolist() == [0, 0, 1, 15]
    # The final physical allocation has 498 padded rows beyond the logical heads.
    assert TOTAL_ROWS - 160_003_086 == 498


def test_phase3_pq_roundtrip_shape():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(32, WIDTH)).astype(np.float32)
    pq = PQ(8, 4).fit(x, 1)
    idx = pq.encode(x)
    rec = pq.decode(idx)
    assert idx.shape == (32, 16)
    assert rec.shape == x.shape
    assert pq.codebook_bytes == 16 * 4 * 8 * 2


def test_phase3_high_cardinality_rvq_index_dtype():
    rng = np.random.default_rng(11)
    x = rng.normal(size=(4, WIDTH)).astype(np.float32)
    centers = [rng.normal(size=(1024, WIDTH)).astype(np.float32)]
    idx, rec = encode_rvq(x, centers)
    assert idx.dtype == np.uint16
    assert idx.shape == (4, 1)
    assert rec.shape == x.shape


def test_phase3_pq10_bitpack_roundtrip():
    rng = np.random.default_rng(13)
    idx = rng.integers(0, 1024, size=32, dtype=np.uint32)
    packed = pack_fixed_bits_le(idx, 10)
    assert len(packed) == 40
    assert unpack_fixed_bits_le(packed, 32, 10).tolist() == idx.tolist()


def test_phase3_entropy_block_accounting():
    data = bytes(range(16)) * 64
    per_row, ratio = entropy_block_bytes(data, 64, 16, 16, level=1)
    assert per_row > 0
    assert 0 < ratio <= 1.0
    assert ROW_BYTES == WIDTH * 2


def test_phase3_scalar_affine_row4_storage_and_range():
    from experiments.phase3_scalar_highbit import affine_quantize

    rng = np.random.default_rng(17)
    x = rng.normal(size=(8, WIDTH)).astype(np.float32)
    rec, bpr, cb = affine_quantize(x, 4)
    assert bpr == 68.0
    assert cb == 0
    assert rec.shape == x.shape
    assert np.max(np.abs(rec - x)) < np.max(np.abs(x)) * 0.2


def test_phase3_random_retention_is_deterministic_and_uniform():
    from experiments.phase3_random_retention import keep_mask

    ids = np.arange(100, dtype=np.int64)
    for pct in (50, 25, 10, 1):
        mask = keep_mask(ids, pct)
        assert abs(int(mask.sum()) - pct) <= 2
        assert np.array_equal(mask, keep_mask(ids, pct))


def test_phase3_retained_exact_storage_selects_cheaper_layout():
    from experiments.phase3_importance_retention import retained_exact_bytes

    sparse_one_pct, sparse_access = retained_exact_bytes(int(0.01 * TOTAL_ROWS))
    bitmap_half, bitmap_access = retained_exact_bytes(int(0.50 * TOTAL_ROWS))
    assert sparse_access.startswith("sparse_sorted")
    assert bitmap_access.startswith("bitmap_plus")
    assert sparse_one_pct < int(0.01 * TOTAL_ROWS) * 300
    assert bitmap_half < int(0.50 * TOTAL_ROWS) * 260 + 25_000_000


def test_phase3_compositional_context_eos_cutoff():
    from experiments.ngram_trace_analysis import PLE_EOS_TOKEN_ID
    from experiments.phase3_compositional import contexts_for_tokens

    contexts = contexts_for_tokens([10, 11, PLE_EOS_TOKEN_ID, 12])
    assert contexts[0] == (10, PLE_EOS_TOKEN_ID, PLE_EOS_TOKEN_ID)
    assert contexts[1] == (11, 10, PLE_EOS_TOKEN_ID)
    assert contexts[3] == (12, PLE_EOS_TOKEN_ID, PLE_EOS_TOKEN_ID)


def test_phase3_endtoend_rows_reset_at_probe_chunk_boundary():
    import experiments.phase3_endtoend_eval as endtoend
    from experiments.ngram_trace_analysis import ple_rows_for_tokens

    tokens = list(range(1, 513))
    continuous = np.unique(ple_rows_for_tokens(tokens)[0].reshape(-1))
    chunked = np.unique(endtoend.ple_rows_for_chunked_probe(tokens).reshape(-1))
    assert len(np.setdiff1d(chunked, continuous)) == 24
    assert len(np.setdiff1d(continuous, chunked)) == 24


def test_phase3_endtoend_evaluates_both_probe_chunks(monkeypatch, tmp_path):
    import experiments.phase3_endtoend_eval as endtoend

    captured = {}

    class Proc:
        returncode = 0
        stdout = ""
        stderr = ""

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        return Proc()

    monkeypatch.setattr(endtoend.subprocess, "run", fake_run)
    endtoend.run_llama(tmp_path / "probe.txt", tmp_path / "out.json", None, False)
    assert captured["cmd"][captured["cmd"].index("--chunks") + 1] == "2"


def test_phase3_retention_english_trace_is_reproducible():
    from pathlib import Path

    from experiments.phase3_retention import trace_rows

    path = Path("data/phase2b/english_2048.txt")
    if path.exists():
        assert len(trace_rows(path)) == 10128


def test_phase3_endtoend_artifacts_use_two_chunks_and_restore_rows():
    import json
    from pathlib import Path

    files = sorted(Path("results/phase3/cpu2/endtoend").glob("*.json"))
    assert len(files) >= 100
    for path in files:
        rec = json.loads(path.read_text())
        cmd = rec.get("cmd", [])
        assert "--chunks" in cmd, path
        assert cmd[cmd.index("--chunks") + 1] == "2", path
        assert rec.get("returncode") == 0, path
        if rec.get("method") != "bf16_exact":
            assert rec.get("mean_kld") is not None, path
            assert rec.get("restored_exact_original_rows") is True, path


def test_phase3_endtoend_artifacts_cover_chunked_runtime_rows():
    import json
    from pathlib import Path

    from tokenizers import Tokenizer

    import experiments.phase3_endtoend_eval as endtoend

    tokenizer_path = Path("data/phase3_hf_cache/small/tokenizer-compat/tokenizer.json")
    if not tokenizer_path.exists():
        return
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    for path in sorted(Path("results/phase3/cpu2/endtoend").glob("*.json")):
        rec = json.loads(path.read_text())
        text = Path(rec.get("text", ""))
        if rec.get("method") == "bf16_exact" or not text.exists():
            continue
        tokens = tokenizer.encode(text.read_text(encoding="utf-8"), add_special_tokens=False).ids
        expected = len(set(int(x) for x in endtoend.ple_rows_for_chunked_probe(tokens).reshape(-1)))
        assert rec.get("unique_rows_replaced") == expected, path
