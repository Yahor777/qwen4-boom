from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def test_phase9_required_deliverables_exist():
    research = ROOT / "research" / "phase9" / "context_gated_ple"
    for name in [
        "PLAN.md",
        "PLE_OPERATOR_STRUCTURE.json",
        "KEY_VALUE_GATE_ABLATIONS.csv",
        "GATE_PREDICTABILITY.csv",
        "OPERATOR_SPECTRA.npz",
        "FUNCTIONAL_RATE_DISTORTION.csv",
        "SCALE_METADATA_PARETO.csv",
        "PHYSICAL_LAYOUT.json",
        "DEPLOYABLE_DECODER_SPEC.md",
        "AGENT4_HANDOFF.md",
        "DECISION.md",
        "REPRODUCE.md",
    ]:
        assert (research / name).exists(), name


def test_phase9_compact_layout_exact_arithmetic():
    n = 160_003_584
    n2 = int(round(n * 0.06))
    total = 64 + 8192 + 20_000_448 + 1_250_032 + 17 * n + 16 * n2
    assert total == 2_894_923_104
    assert total < 2_900_000_000


def test_phase9_nested_scalar_bitplanes_share_sign():
    import sys
    sys.path.insert(0, str(ROOT / "experiments" / "phase9" / "context_gated_ple"))
    from evaluate_compact_scale_mixed import quantize_nested_bits_with_scales

    rng = np.random.default_rng(0)
    x = rng.normal(size=(8, 128)).astype(np.float32)
    scales = np.ones_like(x)
    q1 = quantize_nested_bits_with_scales(x, scales, 1)
    q2 = quantize_nested_bits_with_scales(x, scales, 2)
    assert np.all(np.sign(q1 + 1e-30) == np.sign(q2 + 1e-30))


def test_phase9_spearman_uses_average_tie_ranks():
    import sys
    sys.path.insert(0, str(ROOT / "experiments" / "phase9" / "context_gated_ple"))
    from phase9_common import average_ranks_np, spearman_np

    assert np.allclose(average_ranks_np([1, 1, 2, 3, 3, 3]), [1.5, 1.5, 3.0, 5.0, 5.0, 5.0])
    assert spearman_np([1, 1, 2], [3, 3, 4]) == spearman_np([1, 2, 1], [3, 4, 3])


def test_phase9_crosshead_matrix_is_normalized():
    import sys
    sys.path.insert(0, str(ROOT / "experiments" / "phase9" / "context_gated_ple"))
    from analyze_operator_structure import crosshead_matrix

    rng = np.random.default_rng(0)
    a = rng.normal(size=(32, 16 * 128)).astype(np.float32)
    m = crosshead_matrix(a)
    assert np.allclose(np.diag(m), 1.0, atol=2e-5)
    assert np.all(m >= 0.0) and np.all(m <= 1.0 + 2e-5)


def test_phase9_decision_has_no_end_to_end_claim():
    text = (ROOT / "research" / "phase9" / "context_gated_ple" / "DECISION.md").read_text(encoding="utf-8")
    assert "INCONCLUSIVE/BLOCKED" in text
    assert "NOT MEASURED" in text
    assert "downstream KLD/PPL of compact mixed6" in text
