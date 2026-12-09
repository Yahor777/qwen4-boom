#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "phase4" / "ple_shared"


def test_plan_gates_predeclared() -> None:
    text = (ROOT / "research" / "phase4" / "ple_shared" / "PLAN.md").read_text(encoding="utf-8")
    assert "Gate S1" in text
    assert "Gate E1" in text
    assert "validation frequency-weighted mean relative L2 `<= 0.33`" in text
    assert "max per-domain mean KLD `<= 0.05`" in text
    assert "GPU не используется" in text


def test_teacher_verification_and_cache_budget() -> None:
    x = json.loads((RES / "teacher_verification.json").read_text())
    assert x["byte_exact"] is True
    assert x["sample_rows"] == 64
    assert x["phase4_hf_cache_bytes"] < x["cache_budget_bytes"]


def test_dataset_leakage_audit() -> None:
    x = json.loads((RES / "dataset_manifest.json").read_text())
    assert x["overlap"]["union"]["validation_seen_fraction"] < 0.20
    for domain, dm in x["domains"].items():
        assert not any(dm["exact_text_overlap"].values()), domain
        assert dm["validation_probe"]["tokenizer_roundtrip_exact"] is True
        assert dm["splits"]["calibration"]["unique_rows"] > 0
        assert dm["splits"]["validation"]["unique_rows"] > 0


def test_scalar_baselines_match_phase3_reference_regions() -> None:
    rows = {r["method"]: r for r in csv.DictReader((RES / "SCALAR_BASELINE_RESULTS.csv").open())}
    assert float(rows["scalar_affine_row4_reference"]["validation_weighted_mean"]) < 0.10
    assert float(rows["scalar1_rms_reference"]["validation_nonzero_weighted_mean"]) > 0.55
    assert float(rows["scalar2_rms_reference"]["validation_nonzero_weighted_mean"]) > 0.30
    assert int(rows["scalar_affine_row4_reference"]["physical_ple_bytes"]) == 10880243776
    assert int(rows["scalar1_rms_reference"]["physical_ple_bytes"]) == 2880064640
    assert int(rows["scalar2_rms_reference"]["physical_ple_bytes"]) == 5440121984


def test_additive_roundtrip_size_and_decode_gate_measurements() -> None:
    details = json.loads((RES / "additive_details.json").read_text())
    expected = {
        "additive_m16_k512": (18.0, 2882161728),
        "additive_m16_k1024": (20.0, 3204266048),
        "additive_m8_k1024": (10.0, 1602133056),
        "additive_m8_k256": (8.0, 1280553024),
    }
    for name, (bpr, total) in expected.items():
        cfg = details["configs"][name]
        assert cfg["physical"]["index_bytes_per_row"] == bpr
        assert cfg["physical"]["physical_ple_bytes"] == total
        assert cfg["roundtrip_exact"] is True
        assert cfg["decode_benchmark"]["rows_per_s"] > 50_000
        assert cfg["validation"]["overall"]["weighted_mean"] > 0.33


def test_multihash_collision_evidence() -> None:
    strict = json.loads((RES / "multihash_details.json").read_text())
    assert len(strict["configs"]) == 9
    for cfg in strict["configs"].values():
        assert cfg["train_calibration_error"]["weighted_mean"] < 0.01
        assert cfg["validation"]["unseen_in_calibration"]["mean"] > 1.0
        assert cfg["validation"]["overall"]["weighted_mean"] > 0.33
    scaled = json.loads((RES / "multihash_details_collision_scaled.json").read_text())
    assert len(scaled["configs"]) == 9
    for cfg in scaled["configs"].values():
        assert cfg["physical"]["scaled_collision_model"] is True
        assert cfg["validation"]["overall"]["weighted_mean"] > 0.95
        assert cfg["collision"]["validation_rows_with_zero_trained_hits_fraction"] == 0.0


def test_corrective_byte_accounting_and_failure() -> None:
    z4 = json.loads((RES / "corrective_details_m8_k256_z4_seed20261209.json").read_text())
    cfg = z4["configs"]["corrective_additive_m8_k256_z4"]
    assert cfg["physical"]["physical_ple_bytes"] == 2560847616
    assert cfg["physical"]["coefficient_bytes_total"] == 1280028672
    assert cfg["validation"]["overall"]["weighted_mean"] > 0.80


def test_endtoend_measurements_restored_and_cover_domains() -> None:
    path = RES / "ENDTOEND_RESULTS.csv"
    assert path.exists()
    rows = list(csv.DictReader(path.open()))
    domains = {r["domain"] for r in rows}
    assert domains == {"english", "russian", "polish", "math", "python", "javascript", "json_tool"}
    for method in ["scalar1_rms", "additive_m16_k512", "multihash_strict_calibration_b1000m_h8"]:
        mrows = [r for r in rows if r["method"] == method]
        assert len(mrows) == 7
        assert all(r["restored_exact_original_rows"] == "True" for r in mrows)
        assert all(float(r["mean_kld"]) >= 0 for r in mrows)


def test_endtoend_suite_reruns_candidates_after_regenerating_baseline(tmp_path, monkeypatch) -> None:
    sys.path.insert(0, str(ROOT / "experiments" / "phase4" / "ple_shared"))
    import run_endtoend_suite as suite

    probe = tmp_path / "probe"
    logits = probe / "logits"
    out = tmp_path / "out"
    probe.mkdir()
    out.mkdir()
    (tmp_path / "results" / "phase4" / "ple_shared").mkdir(parents=True)
    (probe / "english_validation512.txt").write_text("hello world", encoding="utf-8")
    (out / "english_scalar1_rms.json").write_text(json.dumps({"returncode": 0, "ppl": 1.0, "mean_kld": 0.0, "method": "scalar1_rms"}), encoding="utf-8")
    monkeypatch.setattr(suite, "ROOT", tmp_path)
    monkeypatch.setattr(suite, "PROBE_DIR", probe)
    monkeypatch.setattr(suite, "LOGIT_DIR", logits)
    monkeypatch.setattr(suite, "OUT", out)
    monkeypatch.setattr(suite, "DOMAINS", ["english"])
    monkeypatch.setattr(suite, "METHODS", ["scalar1_rms"])
    calls = []

    def fake_run(cmd):
        calls.append(cmd)
        if "--write-base" in cmd:
            logits.mkdir(parents=True, exist_ok=True)
            (logits / "english_base.bin").write_bytes(b"base")

    monkeypatch.setattr(suite, "run", fake_run)
    suite.main()
    assert len(calls) == 2
    assert "--write-base" in calls[0]
    assert calls[1][calls[1].index("--method") + 1] == "scalar1_rms"


def test_patch_lock_excludes_overlapping_benchmarks(tmp_path) -> None:
    sys.path.insert(0, str(ROOT / "experiments" / "phase4" / "ple_shared"))
    import run_endtoend

    lock = tmp_path / "patch.lock"
    fd = run_endtoend.acquire_patch_lock(lock)
    try:
        try:
            run_endtoend.acquire_patch_lock(lock)
        except SystemExit:
            pass
        else:
            raise AssertionError("overlapping patch benchmark lock was acquired")
    finally:
        os.close(fd)


def test_no_large_files_tracked() -> None:
    out = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True)
    too_large = []
    for rel in out.splitlines():
        p = ROOT / rel
        if p.is_file() and p.stat().st_size > 10 * 1024 * 1024:
            too_large.append((rel, p.stat().st_size))
    assert too_large == []
