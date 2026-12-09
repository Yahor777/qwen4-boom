import csv
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/phase8/reference_correct"


def rows(name):
    with (OUT / name).open() as f:
        return list(csv.DictReader(f))


def all_row(data, cand):
    return next(r for r in data if r["candidate_id"] == cand and r["domain"] == "ALL")


def test_required_artifacts_exist():
    required = [
        "REFERENCE_CORRECTNESS.json",
        "EXPERT_REPLACEMENT.csv",
        "MIXED_PLE_VALIDATION.csv",
        "TOKENWISE_LOGITS_QUALITY.csv",
        "ROUTER_CHANGES.npz",
        "RESIDUAL_MANIFEST.json",
        "DATA_AUDIT.json",
        "GPU_ENVIRONMENT.json",
    ]
    for name in required:
        assert (OUT / name).exists(), name
    assert (ROOT / "research/phase8/reference_correct/REPRODUCE.md").exists()
    assert (ROOT / "research/phase8/reference_correct/DECISION.md").exists()


def test_reference_correct_controls_pass():
    data = rows("EXPERT_REPLACEMENT.csv")
    for cand in ("zero_control", "native_iq3_replacement"):
        row = all_row(data, cand)
        assert float(row["mean_kl"]) <= 1e-4
        assert float(row["top1"]) >= 0.999
        assert float(row["hidden_l11_mean_rel_l2"]) == 0.0
        assert float(row["hidden_l20_mean_rel_l2"]) == 0.0
        assert float(row["hidden_l30_mean_rel_l2"]) == 0.0


def test_reference_correct_ordering_and_identity():
    manifest = json.loads((OUT / "RESIDUAL_MANIFEST.json").read_text())
    assert "raw parallel-microbatch order" in manifest["position_alignment"]["raw_order_correction"]
    assert manifest["position_alignment"]["native_positions"] == 2560
    assert manifest["position_alignment"]["unique_positions"] == 2560
    assert manifest["offline_iq3_vs_captured_native"]["mean_relative_l2"] < 0.02
    assert manifest["methods"]["native_iq3_replacement"]["mean_relative_l2_to_native_iq3"] == 0.0


def test_expert_replacement_expected_order():
    data = rows("EXPERT_REPLACEMENT.csv")
    qmoe = float(all_row(data, "actual_qmoe_replacement")["mean_kl"])
    int4 = float(all_row(data, "direct_int4_replacement")["mean_kl"])
    bf16 = float(all_row(data, "bf16_expert_replacement")["mean_kl"])
    assert qmoe > int4 > bf16 > 0.001


def test_mixed_ple_control_and_gate_failure():
    data = rows("MIXED_PLE_VALIDATION.csv")
    control = all_row(data, "exact_bf16_control")
    assert float(control["mean_kl"]) <= 1e-4
    assert float(control["top1"]) == 1.0
    for cand in ("combined7", "combined10", "combined42"):
        ds = [float(r["mean_kl"]) for r in data if r["candidate_id"] == cand and r["domain"] != "ALL"]
        assert len(ds) == 7
        assert sum(ds) / len(ds) > 0.03
        assert max(ds) > 0.05


def test_balanced_domain_sample_counts():
    data = rows("MIXED_PLE_VALIDATION.csv")
    counts = [int(r["sample_count"]) for r in data if r["candidate_id"] == "combined10" and r["domain"] != "ALL"]
    assert counts == [255] * 7


def test_runtime_equivalence_exact_on_sample():
    eq = json.loads((OUT / "MIXED_PLE_RUNTIME_EQUIVALENCE.json").read_text())
    assert eq["sample_rows"] == 512
    assert eq["exact_row_fraction"] == 1.0
    assert eq["mismatched_scalar_positions"] == 0


def test_router_npz_shape_and_reconstruction():
    z = np.load(OUT / "ROUTER_CHANGES.npz")
    n = 3584
    assert z["position_ids"].shape == (n,)
    assert z["baseline_top8"].shape == (n, 8)
    assert z["perturbed_top8"].shape == (n, 8)
    assert z["routing_weights"].shape == (n, 8)
    summary = json.loads((OUT / "ROUTER_CHANGE_SUMMARY.json").read_text())
    assert summary["router_reconstruction_baseline"]["top1_agreement"] == 1.0
    assert summary["router_reconstruction_perturbed"]["top1_agreement"] == 1.0


def test_independent_corpus_zero_overlap():
    audit = json.loads((OUT / "DATA_AUDIT.json").read_text())
    assert audit["independence_checks"]["all_domains_roundtrip_exact"] is True
    assert audit["independence_checks"]["max_exact_32token_shingle_overlap_with_prior"] == 0
    assert audit["phase8_independent_corpus"]["corpus_tokens_no_special"] == 3584


def test_gpu_budget_and_hardware_boundary():
    env = json.loads((OUT / "GPU_ENVIRONMENT.json").read_text())
    runs = json.loads((OUT / "MIXED_PLE_RUNS.json").read_text())
    assert env["gpu_wall_accounting_s"]["conservative_total"] < 900.0
    assert "not RX570" in env["hardware_boundary"]
    assert runs["reference_generation_peak_vram_mib"] == env["peak_vram_mib"]["mixed_reference"]
    assert runs["reference_generation_peak_vram_mib"] is not None


def test_no_large_tensors_committed():
    for path in (ROOT / "results/phase8").rglob("*"):
        if path.is_file():
            assert path.stat().st_size < 10 * 1024 * 1024, path


def load_script(name):
    path = ROOT / "experiments/phase8/reference_correct" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_mixed_reference_meta_depends_on_corpus_hash(monkeypatch):
    module = load_script("run_mixed_ple_validation.py")
    state = {"digest": "a"}
    monkeypatch.setattr(module, "file_sha256", lambda _path: state["digest"])
    first = module.reference_meta(7)
    state["digest"] = "b"
    second = module.reference_meta(7)
    assert first["corpus_sha256"] == "a"
    assert second["corpus_sha256"] == "b"
    assert first != second


def test_consolidated_control_audit_includes_hidden_and_all_pass():
    correctness = json.loads((OUT / "REFERENCE_CORRECTNESS.json").read_text())
    controls = correctness["controls"]
    assert "all_pass" in controls
    assert controls["all_pass"] is True
    data = rows("EXPERT_REPLACEMENT.csv")
    for cand in ("zero_control", "native_iq3_replacement"):
        row = all_row(data, cand)
        assert all(float(row[f"hidden_l{layer}_mean_rel_l2"]) == 0.0 for layer in (11, 20, 30))


def test_allocation_fingerprint_tracks_row_dump(tmp_path, monkeypatch):
    module = load_script("run_mixed_ple_validation.py")
    monkeypatch.setattr(module, "DATA", tmp_path)
    row_dump = tmp_path / "ple_rows.csv"
    alloc = tmp_path / "ple_alloc_combined7.csv"
    row_dump.write_text("row\n")
    alloc.write_text("row_id,bits\n")
    digests = {row_dump: "row-a", alloc: "alloc-a"}
    monkeypatch.setattr(module, "file_sha256", lambda path: digests[Path(path)])
    (tmp_path / "ple_alloc_meta.json").write_text(json.dumps({
        "format": "phase8-mixed-allocation-v1",
        "row_dump_sha256": "row-a",
        "tables": {"combined7": "alloc-a"},
    }))
    arms = [("combined7", "mixed_combined7", alloc)]
    assert module.allocations_current(row_dump, arms) is True
    digests[row_dump] = "row-b"
    assert module.allocations_current(row_dump, arms) is False
