import csv
import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "phase6" / "downstream_aware"
EXP = ROOT / "experiments" / "phase6" / "downstream_aware"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rows():
    return list(csv.DictReader(open(OUT / "DOWNSTREAM_SENSITIVITY.csv")))


def test_phase6_corpus_hash_and_independent_split_manifest():
    manifest = json.loads((OUT / "TEST_CORPUS_MANIFEST.json").read_text())
    corpus = OUT / "phase6_test_corpus.txt"
    assert sha256_file(corpus) == manifest["corpus_sha256"]
    assert manifest["corpus_sha256"] == "42885551a27d598ef42b6f5791c3e180d7ae2d2a66847ad3db82eec32142891d"
    assert "final-20% reserved test slices" in manifest["split_policy"]
    assert len(manifest["token_ranges"]) == 7
    assert manifest["processed_positions_if_final_partial_discarded"] == 2560


def test_downstream_csv_scope_and_required_domains():
    rs = rows()
    assert len(rs) == 120
    assert {int(float(r["layer"])) for r in rs} == {10, 39}
    domains = {r["domain"] for r in rs if r["domain"] != "ALL"}
    assert domains == {"english", "russian", "python_code", "math", "json_tool", "javascript", "polish"}
    assert all(int(float(r["n_tokens"])) > 0 for r in rs)
    assert {r["kind"] for r in rs} >= {"zero", "random", "self", "roll"}


def test_zero_control_and_baseline_discrepancy():
    q = json.loads((OUT / "LOGITS_QUALITY.json").read_text())
    z = q["zero_control"]
    assert abs(z["mean_kld"]) <= 1e-6
    assert abs(z["mean_delta_nll"]) <= 1e-6
    assert z["top1_agreement"] == pytest.approx(1.0)
    assert z["hidden_l11_mean_rel_l2"] == pytest.approx(0.0)
    assert z["hidden_l20_mean_rel_l2"] == pytest.approx(0.0)
    assert z["hidden_l30_mean_rel_l2"] == pytest.approx(0.0)
    b = q["baseline_discrepancy"]
    assert abs(b["mean_kld"]) <= 1e-6
    assert b["top1_agreement"] == pytest.approx(1.0)
    assert b["mean_abs_kld"] < 2e-5


def test_direction_gate_and_predictor_conclusion_are_consistent():
    q = json.loads((OUT / "LOGITS_QUALITY.json").read_text())
    assert q["direction_impact_eps010"]["max_min_ratio_across_layers"] < 2.0
    assert q["direction_impact_eps010"]["experiment2_gate_ratio_ge2"] is False
    per_layer = q["per_layer_predictor"]
    assert per_layer["10"]["pearson_local_rel_l2_vs_mean_kld"] == pytest.approx(0.7532855784992596)
    assert per_layer["39"]["direction_max_min_ratio_eps010"] == pytest.approx(1.5303750882273348)
    assert q["coverage_gate_min5"] is True
    assert q["domain_coverage_count"] == 7


def test_measured_hidden_propagation_rows_exist_for_layer10_eps010():
    rs = [r for r in rows() if r["layer"] == "10" and r["domain"] == "ALL" and abs(float(r["eps"]) - 0.10) < 1e-9]
    assert rs
    for row in rs:
        if row["kind"] in {"random", "self", "roll"}:
            assert float(row["hidden_l11_mean_rel_l2"]) > 0
            assert float(row["hidden_l20_mean_rel_l2"]) > float(row["hidden_l11_mean_rel_l2"])
            assert float(row["hidden_l30_mean_rel_l2"]) > float(row["hidden_l20_mean_rel_l2"])


def test_ple_blocked_and_decision_limitations():
    ple = list(csv.DictReader(open(OUT / "PLE_VALIDATION.csv")))
    assert any(r["candidate"] == "scalar1_plus_embed_lowrank16_row" and r["status"] == "blocked" for r in ple)
    text = (ROOT / "research" / "phase6" / "downstream_aware" / "DECISION.md").read_text()
    assert "BLOCKED" in text
    assert "не integrated codec validation" in text
    assert "не autoregressive generation test" in text
    assert "Tesla T4" in text and "RX570" in text
    assert "NO-GO as standalone predictor" in text


def test_reproducible_runtime_patch_and_audit_hashes():
    patch = EXP / "llama_cpp_phase6_research.patch"
    assert patch.exists() and patch.stat().st_size > 10000
    assert (OUT / "RAW_RUNS.tar.gz").exists() and (OUT / "RAW_RUNS.tar.gz").stat().st_size > 100000
    assert sha256_file(patch) == "6ad019030eb92c4d5cb14b726519efbe79332ae02861d7f816babfa7296d9205"
    env = json.loads((OUT / "GPU_ENVIRONMENT.json").read_text())
    assert env["llama_cpp"]["head"] == "8b8662c3707ca0b23bfb8ff69096d34e089e8b3d"
    assert env["llama_cpp"]["dirty_diff_sha256"] == "6ad019030eb92c4d5cb14b726519efbe79332ae02861d7f816babfa7296d9205"
    assert env["artifacts"]["core_gguf"]["sha256"] == "6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033"
    assert env["artifacts"]["ple_gguf"]["sha256"] == "7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49"


def test_analysis_magnitude_response_preserves_layers_and_duplicate_seeds():
    q = json.loads((OUT / "LOGITS_QUALITY.json").read_text())
    curves = q["magnitude_response_by_layer_kind"]
    assert set(curves) == {"10", "39"}
    random10 = curves["10"]["random"]
    assert len([x for x in random10 if x["eps"] == pytest.approx(0.10)]) == 2
    assert curves["10"]["random"][-1]["mean_kld"] != curves["39"]["random"][-1]["mean_kld"]


def test_harness_regression_controls_for_repeatability_and_budget():
    source = (EXP / "run_downstream.py").read_text()
    assert "output.unlink(missing_ok=True)" in source
    assert 'ref_l{layer}_c{chunks}.kld' in source
    assert "csv_path.unlink(missing_ok=True)" in source
    assert "timeout=min(420, remaining)" in source


def test_hidden_probe_metrics_are_domain_specific():
    rs = rows()
    subset = [r for r in rs if r["layer"] == "10" and r["kind"] == "self" and abs(float(r["eps"]) - 0.10) < 1e-9]
    english = [r for r in subset if r["domain"] == "english"][0]
    json_tool = [r for r in subset if r["domain"] == "json_tool"][0]
    assert english["hidden_l20_mean_rel_l2"] != json_tool["hidden_l20_mean_rel_l2"]
    assert int(english["n_tokens"]) == 163
    assert int(json_tool["n_tokens"]) == 255


def test_baseline_discrepancy_consistent_between_quality_and_audit():
    quality = json.loads((OUT / "LOGITS_QUALITY.json").read_text())["baseline_discrepancy"]
    audit = json.loads((OUT / "DATA_AUDIT.json").read_text())["baseline_discrepancy"]
    assert audit == quality


def test_reference_capture_is_atomic():
    source = (EXP / "run_downstream.py").read_text()
    assert 'ref.with_name(ref.name + ".tmp")' in source
    assert "os.replace(ref_tmp, ref)" in source
    assert "ref_tmp.unlink(missing_ok=True)" in source
