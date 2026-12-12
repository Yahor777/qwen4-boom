import csv
import json
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/phase13/quality"
RESEARCH = ROOT / "research/phase13/quality"


def rows(name):
    with (OUT / name).open() as f:
        return list(csv.DictReader(f))


def summary(codec):
    x = json.loads((OUT / "PLE_DOWNSTREAM_SUMMARY.json").read_text())["codecs"]
    return x[codec]


def test_exact_identity_control_passes_before_codec_evidence():
    exact = summary("bf16_exact")
    assert abs(exact["mean_domain_kld"]) < 1e-5
    assert exact["top1"] == 1.0


def test_quality_size_cliff_is_measured_not_inferred():
    pareto = rows("QUALITY_SIZE_SPEED_PARETO.csv")
    by = {r["candidate"]: r for r in pareto}
    iq4 = by["gguf_iq4_nl"]
    scalar4 = by["scalar_lloyd4_rms"]
    pvq = by["pvq17_m17"]
    assert iq4["quality_screen_controlled"] == "PASS"
    assert float(iq4["ple_table_decimal_bytes"]) > 10_000_000_000
    assert scalar4["quality_screen_controlled"] == "FAIL"
    assert float(scalar4["mean_domain_kld"]) > 0.03
    assert float(scalar4["worst_domain_mean_kld"]) > 0.05
    assert pvq["quality_screen_controlled"] == "FAIL"
    assert float(pvq["mean_domain_kld"]) > 0.3


def test_paired_uncertainty_is_present_and_not_overclaimed():
    x = json.loads((OUT / "PAIRED_UNCERTAINTY.json").read_text())
    assert x["gguf_iq4_nl"]["ci95_low"] > 0.0
    assert x["gguf_iq4_nl"]["ci95_high"] > 0.03
    assert x["pvq17_m17"]["observed_mean_domain_difference"] > 0.3


def test_external_format_loader_stride_regression_is_in_patch():
    patch = (ROOT / "experiments/phase13/quality/llama_cpp_phase13_research.patch").read_text()
    assert "cache.values.data() + (size_t)i * width" in patch
    assert "(char *)(cache.values.data() + (size_t)i * width)" in patch
    assert "width * sizeof(float)" in patch


def test_generation_is_strict_full_coverage_and_checked():
    x = json.loads((OUT / "GENERATION_SCREEN.json").read_text())
    assert x["records"]
    assert all(r["converged_full_coverage"] for r in x["records"])
    add = {(r["codec"], r["task"]): r for r in x["records"]}
    assert add[("bf16_exact", "python_add")]["checks"]["unit_test_pass"] is True
    assert add[("gguf_iq4_nl", "python_add")]["checks"]["unit_test_pass"] is True
    assert add[("bf16_exact", "arith_json")]["checks"]["answer_correct"] is True


def test_release_decision_forbids_release_and_preserves_boundaries():
    text = (RESEARCH / "RELEASE_DECISION.md").read_text()
    assert "RELEASE_NO_GO" in text
    assert "11,520,258,048" in text
    assert "controlled surrogate не является parity evidence" in text
    assert "Tesla T4 diagnostic" in (RESEARCH / "REPRODUCE.md").read_text()


def test_accounting_and_recovery_negative_curve():
    acc = json.loads((RESEARCH / "GPU_ACCOUNTING.json").read_text())["actual_execution_accounting"]
    assert acc["total_gpu_wall_s"] > 0
    assert acc["peak_vram_mib_observed"] < 15360
    rec = rows("RECOVERY_LEARNING_CURVE.csv")
    assert rec
    assert all(float(r["val"]) > float(r["baseline_val"]) for r in rec)


def test_data_manifest_and_replacement_header_shape_when_cache_available():
    manifest = json.loads((RESEARCH / "DATA_MANIFEST.json").read_text())
    assert manifest["files"]["corpus"]["sha256"] == "d5f4acccc6cc9716c32de92d5e4263d50c2c84f610f44eca9849f007886d1d88"
    cache = Path("/home/ubuntu/data/phase13_quality/replacements/bf16_exact.plexr1")
    if cache.exists():
        raw = cache.read_bytes()[:24]
        magic, version, width, count = struct.unpack("<8sIIQ", raw)
        assert magic == b"PLEXR1\0\0"
        assert version == 1
        assert width == 128
        assert count > 45108


def test_consecutive_capture_layers_9_12_and_no_compensation_overclaim():
    x = json.loads((OUT / "CONSECUTIVE_CAPTURES_9_12.json").read_text())
    assert x["layers"] == [9, 10, 11, 12]
    comp = {(r["codec"], r["layer"]): r["sampled_relative_l2_vs_exact"] for r in x["comparison"]}
    assert comp[("gguf_iq4_nl", 12)] > comp[("gguf_iq4_nl", 9)]
    assert comp[("pvq17_m17", 9)] > 0.4
    assert comp[("pvq17_m17", 12)] > 0.4



def test_review_regressions_runtime_reasoning_clipping_and_safe_code_check():
    src = (ROOT / "experiments/phase13/quality/run_ple_downstream.py").read_text()
    assert '"runtime_files": runtime_fingerprint()' in src
    assert "libllama-perplexity-impl.so" in src
    exact = summary("bf16_exact")
    assert exact["ppl_ratio_pooled"] == 1.0
    gen = (ROOT / "experiments/phase13/quality/run_generation_screen.py").read_text()
    assert "exec(code" not in gen
    assert "safe AST interpretation" in gen
    screen = json.loads((OUT / "GENERATION_SCREEN.json").read_text())
    assert screen["scoring_correction"].startswith("reasoning stripped")
    arith = next(r for r in screen["records"] if r["codec"] == "bf16_exact" and r["task"] == "arith_json")
    assert arith["response"].strip().startswith("{")



def test_review_round2_regressions():
    gen_src = (ROOT / "experiments/phase13/quality/run_generation_screen.py").read_text()
    assert "OUT / Path(r[\"log\"]).name" in gen_src
    assert "fn.args.kwonlyargs" in gen_src
    downstream_src = (ROOT / "experiments/phase13/quality/run_ple_downstream.py").read_text()
    assert "validate_metrics_only_run(codec)" in downstream_src
    assert "stale fingerprint; rerun without --metrics-only" in downstream_src
    import sys
    sys.path.insert(0, str(ROOT / "experiments/phase13/quality"))
    import run_generation_screen as gen
    assert gen.safe_add_unit_test("def add(a,b):\n    return a+b")
    assert not gen.safe_add_unit_test("def add(a,b,*,c):\n    return a+b")
    assert not gen.safe_add_unit_test("def add(a,b,*rest):\n    return a+b")

