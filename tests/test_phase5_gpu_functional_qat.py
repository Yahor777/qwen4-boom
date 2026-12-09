import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "phase5" / "gpu_functional_qat"
EXP = ROOT / "experiments" / "phase5" / "gpu_functional_qat"
sys.path.insert(0, str(EXP))


def test_corpus_splits_and_leakage_audit():
    manifest = json.loads((RESULTS / "CORPUS_MANIFEST.json").read_text())
    assert manifest["positional_overlap_count"] == 0
    assert manifest["source_slice_overlap_count"] == 0
    assert "60% calibration" in manifest["split_policy"] and "20% validation" in manifest["split_policy"]
    audit = json.loads((RESULTS / "DATA_AUDIT.json").read_text())
    assert audit["activation_rows"] == 14336
    assert audit["activation_x_bytes"] == 14336 * 2048 * 4
    assert audit["positional_overlap_count"] == 0
    assert audit["source_slice_overlap_count"] == 0
    assert audit["splits"]["calibration_tokens"] == 8601
    assert audit["splits"]["validation_tokens"] == 2877
    assert audit["splits"]["test_tokens_reserved"] == 2621
    assert audit["router_reconstruction"]["top1_overlap"] == pytest.approx(1.0)
    assert audit["router_reconstruction"]["top8_mean_overlap"] == pytest.approx(1.0)


def test_correct_qmoe_storage_gate_and_full_256_rows():
    rows = list(csv.DictReader(open(RESULTS / "QUANTIZATION_RESULTS.csv")))
    assert len(rows) == 256
    bits = np.array([float(r["physical_bits_per_param"]) for r in rows])
    assert bits.mean() <= 1.12
    assert bits.max() <= 1.12
    phys = json.loads((RESULTS / "PHYSICAL_STORAGE.json").read_text())
    assert phys["mean_bits_per_original_expert_param"] == pytest.approx(bits.mean())
    assert phys["mean_bits_per_original_expert_param"] <= 1.12
    assert phys["mean_payload_bits_per_param"] < 1.0


def test_baseline_quality_gates_fail_as_recorded():
    raw = json.loads((RESULTS / "qmoe_baseline_raw.json").read_text())
    joint = raw["mixture"]
    assert joint["mean"] > 0.05
    assert joint["p90"] > 0.10
    assert joint["mean"] == pytest.approx(1.0572831630706787)
    assert joint["p90"] == pytest.approx(1.2881522178649902)
    support = raw["support_statuses"]
    assert support["sufficient_ge32"] + support["low_confidence_8_31"] + support["blocked_lt8"] == 256
    assert support["blocked_lt8"] > 0
    for stats in raw["mixture"]["domains"].values():
        assert stats["mean"] > 0.05
        assert stats["p90"] > 0.10


def test_functional_qat_is_byte_consistent_and_insufficient():
    rows = list(csv.DictReader(open(RESULTS / "FUNCTIONAL_QAT_RESULTS.csv")))
    assert len(rows) == 16
    arms = {r["arm"] for r in rows}
    assert arms == {
        "endpoint_qat_s200_b128",
        "endpoint_qat_s1000_b512",
        "assignment_ste_lambda10",
        "assignment_ste_lambda100",
    }
    baseline = {int(r["expert"]): float(r["physical_bits"]) for r in csv.DictReader(open(RESULTS / "QUANTIZATION_RESULTS.csv"))}
    for row in rows:
        assert abs(float(row["physical_bits"]) - baseline[int(row["expert"])]) <= 64
        assert float(row["trained_expert_output_error_mean"]) < float(row["untrained_expert_output_error_mean"])
        assert float(row["trained_subset_joint_error_mean"]) > 0.05
        assert float(row["trained_subset_joint_error_p90"]) > 0.10
    for arm in arms:
        rs = [r for r in rows if r["arm"] == arm]
        assert len(rs) == 4
        assert len({r["untrained_subset_joint_error_mean"] for r in rs}) == 1
        assert len({r["trained_subset_joint_error_mean"] for r in rs}) == 1
    best = min(float(r["trained_subset_joint_error_mean"]) for r in rows)
    assert best > 0.35


def test_qmoe_dictionary_codec_roundtrip(tmp_path):
    pytest.importorskip("numpy")
    try:
        import qmoe_codec
    except Exception as exc:
        pytest.skip(f"codec import unavailable: {exc}")
    sequences, trie = qmoe_codec.build_dictionary()
    rng = np.random.default_rng(20261209)
    probs = rng.random((3, 128))
    codes = np.where(probs < 0.885, 0, np.where(probs < 0.9425, 1, 2)).astype(np.uint8)
    payload, lens = qmoe_codec.encode_matrix(codes, trie)
    pos = 0
    for r, ln in enumerate(lens):
        vals = qmoe_codec.decode_sequence_indexes(payload[pos:pos + ln], sequences, codes.shape[1])
        assert np.array_equal(vals, codes[r])
        pos += int(ln)
    assert pos == len(payload)
    accounting = qmoe_codec.physical_bits(len(payload), codes.shape[0], codes.shape[1])
    assert accounting["payload_bits"] == 16 * len(payload)
    assert accounting["total_bits"] > accounting["payload_bits"]


def test_decision_declares_no_go_and_required_limitations():
    text = (ROOT / "research" / "phase5" / "gpu_functional_qat" / "DECISION.md").read_text()
    assert "**NO-GO" in text
    assert "isolated-layer research screen" in text
    assert "Tesla T4" in text
    assert "не запускать полную компрессию" in text.lower()
    assert "SURROGATE" in text


def test_reproduction_outputs_do_not_clobber_consolidated_qat_comparison():
    endpoint_source = (EXP / "run_functional_qat.py").read_text()
    assert 'OUT / "ENDPOINT_QAT_RESULTS.csv"' in endpoint_source
    assert 'OUT / "FUNCTIONAL_QAT_RESULTS.csv"' not in endpoint_source
    consolidation = (EXP / "consolidate_qat_results.py").read_text()
    assert 'OUT / "FUNCTIONAL_QAT_RESULTS.csv"' in consolidation


def test_capture_and_hessian_cache_are_input_validated():
    capture = (EXP / "capture_activations.sh").read_text()
    assert "capture_meta.json" in capture
    assert "corpus_sha256" in capture
    baseline = (EXP / "run_qmoe_baseline.py").read_text()
    assert "PHASE5_CORPUS_MANIFEST" in baseline
    assert "input_fingerprint" in baseline
    assert "hessian_cache_matches" in baseline
    assert "capture/manifest corpus mismatch" in baseline
    for name in ["run_functional_qat.py", "run_ste_qat.py"]:
        source = (EXP / name).read_text()
        assert "load_manifest_and_validate_capture" in source
        assert "hessian_cache_matches" in source
