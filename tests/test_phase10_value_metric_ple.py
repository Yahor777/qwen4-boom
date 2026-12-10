from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "research" / "phase10" / "value_metric_ple"


def test_phase10_required_deliverables_exist():
    for name in [
        "PLAN.md",
        "BINARY_METRIC_OPTIMIZATION.csv",
        "SCALE_CODEBOOK_OPTIMA.csv",
        "METRIC_VECTOR_CODEBOOKS.csv",
        "CROSS_HEAD_ERROR_DECOMPOSITION.csv",
        "VALUE_FUNCTIONAL_PARETO.csv",
        "PHYSICAL_LAYOUT.json",
        "EXACT_CODEC_TEST_VECTORS",
        "EXACT_CODEC_TEST_VECTORS.npz",
        "AGENT4_HANDOFF.md",
        "DECISION.md",
        "REPRODUCE.md",
    ]:
        assert (RESEARCH / name).exists(), name


def test_phase10_physical_layout_exact_arithmetic():
    import json

    layout = json.loads((RESEARCH / "PHYSICAL_LAYOUT.json").read_text())
    n = 160_003_584
    assert layout["binary_sign_scale_layout"]["total_bytes"] == 17 * n + 8256
    assert layout["pvq_b8_k256_layout"]["total_bytes"] == 17 * n + 1_056_832
    assert layout["pvq_b8_k256_layout"]["total_decimal_gb"] < 2.9


def test_phase10_sign_packing_roundtrip():
    import sys

    sys.path.insert(0, str(ROOT / "experiments" / "phase10" / "value_metric_ple"))
    from phase10_common import pack_signs, unpack_signs

    rng = np.random.default_rng(0)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(17, 128))
    assert np.array_equal(unpack_signs(pack_signs(signs)), signs)
    packed = pack_signs(signs)
    for i in range(128):
        expected = 1 if signs[0, i] > 0 else 0
        assert ((int(packed[0, i // 8]) >> (i % 8)) & 1) == expected


def test_phase10_binary_coordinate_delta_matches_bruteforce():
    rng = np.random.default_rng(1)
    width = 128
    a_psd = rng.normal(size=(width, width))
    g = a_psd.T @ a_psd + np.eye(width) * 0.1
    x = rng.normal(size=width)
    s = rng.choice(np.array([-1.0, 1.0]), size=width)
    scale = 0.37
    q = scale * s
    r = q - x
    i = 19
    d = -2.0 * scale * s[i]
    before = float((q - x) @ g @ (q - x))
    predicted = 2.0 * d * float((g @ r)[i]) + d * d * float(g[i, i])
    q2 = q.copy()
    q2[i] += d
    after = float((q2 - x) @ g @ (q2 - x))
    assert abs((after - before) - predicted) < 1e-10


def test_phase10_exact_vector_pvq_decode_roundtrip():
    import sys

    sys.path.insert(0, str(ROOT / "experiments" / "phase5" / "ple_compensation"))
    from phase5_common import bf16_round_np

    vz = np.load(RESEARCH / "EXACT_CODEC_TEST_VECTORS.npz")
    shape_cbs = (vz["pvq_b8_k256_shape_codebooks_bf16_bits"].astype(np.uint32) << 16).view(np.float32)
    scale_cbs = (vz["pvq_b8_k256_scale_codebooks_bf16_bits"].astype(np.uint32) << 16).view(np.float32)
    for row in range(8):
        h = int(vz["head"][row])
        shape = np.concatenate([
            shape_cbs[h, b, int(vz["pvq_b8_k256_block_indices"][row, b]), :] for b in range(16)
        ])
        scale = scale_cbs[h, int(vz["pvq_b8_k256_scale_index"][row])]
        got = bf16_round_np(scale * shape)
        got_bits = (got.view(np.uint32) >> 16).astype(np.uint16)
        assert np.array_equal(got_bits, vz["pvq_b8_k256_decoded_bf16_bits"][row])


def test_phase10_decision_has_failed_gate_and_no_quality_claim():
    text = (RESEARCH / "DECISION.md").read_text(encoding="utf-8")
    assert "NO-GO" in text
    assert "INCONCLUSIVE/BLOCKED" in text
    assert "20%" in text
    assert "NOT MEASURED" in text
    assert "quality GO" in text


def test_phase10_pvq_scale_search_uses_bf16_decoded_objective():
    import sys

    sys.path.insert(0, str(ROOT / "experiments" / "phase10" / "value_metric_ple"))
    from explore_metric_vector_codebooks import exact_scale_index

    rng = np.random.default_rng(3)
    shape = rng.normal(size=(1, 128)).astype(np.float32)
    x = (1.2 * shape + 0.03 * rng.normal(size=(1, 128))).astype(np.float64)
    cb = np.array([1.1988347, 1.1990346], dtype=np.float32)
    idx, _scale = exact_scale_index(x, shape, np.eye(128), cb)
    # Unrounded errors favor index0, but deployed BF16-rounded products favor index1.
    assert int(idx[0]) == 1
