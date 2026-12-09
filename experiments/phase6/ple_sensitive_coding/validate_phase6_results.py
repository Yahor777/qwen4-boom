#!/usr/bin/env python3
"""Structural validation for Phase 6 artifacts."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase6_common import RESULTS

REQUIRED = [
    ROOT / "research" / "phase6" / "ple_sensitive_coding" / "PLAN.md",
    ROOT / "research" / "phase6" / "ple_sensitive_coding" / "PLE_TRANSFORM_CODEC.md",
    ROOT / "research" / "phase6" / "ple_sensitive_coding" / "DECISION.md",
    ROOT / "research" / "phase6" / "ple_sensitive_coding" / "GPU_VALIDATION_SPEC.md",
    RESULTS / "SENSITIVITY_PARETO.csv",
    RESULTS / "DOMAIN_RESULTS.csv",
    RESULTS / "POSITION_RESULTS.csv",
    RESULTS / "PHYSICAL_ACCOUNTING.json",
    RESULTS / "SENSITIVITY_ANALYSIS.json",
    RESULTS / "FUNCTIONAL_JACOBIAN_PROBE.json",
    RESULTS / "ORACLE_CURVES.csv",
    RESULTS / "TRAINING_AUDIT.json",
    RESULTS / "PHASE5_FROZEN_ADAPTERS_BF16.npz",
    RESULTS / "PHASE5_ADAPTER_EXPORT_AUDIT.json",
    RESULTS / "TRANSFORM_CODEC_PARAMS.npz",
]


def add(results, name, ok, detail=""):
    results["checks"].append({"name": name, "passed": bool(ok), "detail": detail})
    results["passed" if ok else "failed"] += 1


def main() -> None:
    results = {"passed": 0, "failed": 0, "checks": []}
    missing = [str(p) for p in REQUIRED if not p.exists()]
    add(results, "required_files", not missing, ",".join(missing))
    if missing:
        print(json.dumps(results, indent=2))
        raise SystemExit(1)
    pareto = list(csv.DictReader((RESULTS / "SENSITIVITY_PARETO.csv").open(newline="", encoding="utf-8")))
    domain = list(csv.DictReader((RESULTS / "DOMAIN_RESULTS.csv").open(newline="", encoding="utf-8")))
    positions = list(csv.DictReader((RESULTS / "POSITION_RESULTS.csv").open(newline="", encoding="utf-8")))
    methods = {r["method"] for r in pareto}
    expected_methods = {"scalar1", "original_centered_uniform", "random_orth_uniform", "pca_uniform", "sensitivity_uniform", "original_centered_mixed", "random_orth_mixed", "pca_mixed", "sensitivity_mixed", "scalar1_plus_rank16_rowfrozen", "sensitivity_mixed_plus_rank16_row", "scalar1_plus_sensitive_rank1perhead", "sensitivity_mixed_plus_sensitive_rank1perhead"}
    add(results, "method_grid", methods == expected_methods, f"{len(methods)} methods")
    add(results, "domain_grid", len(domain) == len(expected_methods) * 2 * 7 * 7, str(len(domain)))
    add(results, "position_grid", len(positions) == len(expected_methods) * 1792, str(len(positions)))
    add(results, "physical_budget", all(r["fits_2p9gb"] == "True" for r in pareto), "all candidates fit")
    add(results, "row_payload", all(abs(float(r["bytes_per_row_effective"]) - 18.0) < 0.01 for r in pareto), "approximately 18 bytes/row incl metadata")
    phys = json.loads((RESULTS / "PHYSICAL_ACCOUNTING.json").read_text())
    add(results, "physical_accounting_random_access", "row_id*18" in phys.get("random_access", ""), phys.get("random_access", "")[:80])
    audit = json.loads((RESULTS / "TRAINING_AUDIT.json").read_text())
    add(results, "validation_not_used", audit.get("validation_used_for_fitting") is False, str(audit.get("validation_used_for_fitting")))
    add(results, "pinned_inputs_hashed", bool(audit.get("pinned_revision")) and bool(audit.get("teacher_archive_sha256")) and bool(audit.get("random_rows_artifact_sha256")), str(audit.get("pinned_revision", ""))[:12])
    cr = audit.get("codec_random_rows", {})
    add(results, "random_overlap_measured", "validation_union_overlap_count" in cr and "validation_union_overlap_fraction_of_random_sample" in cr, str(cr.get("validation_union_overlap_count")))
    add(results, "input_error_reported", all("validation_input_mean" in r and r["validation_input_mean"] not in ("", "nan") for r in pareto), "validation input mean present")
    jac = json.loads((RESULTS / "FUNCTIONAL_JACOBIAN_PROBE.json").read_text())
    add(results, "functional_jacobian_probe", len(jac.get("records", [])) == 72 and "pooled" in jac.get("correlations", {}), str(len(jac.get("records", []))))
    add(results, "codec_roundtrip_documented", "codec_diagnostics" in audit and len(audit["codec_diagnostics"]) == 8, "eight transform codecs")
    sst = audit.get("sensitive_subspace_adapter_training", {})
    add(results, "sensitive_correction_training_audit", set(sst) == {"scalar1", "sensitivity_mixed"} and all("final_loss" in x for x in sst.values()), str(sorted(sst)))
    export_audit = json.loads((RESULTS / "PHASE5_ADAPTER_EXPORT_AUDIT.json").read_text())
    adapter_path = RESULTS / "PHASE5_FROZEN_ADAPTERS_BF16.npz"
    adapter_sha = hashlib.sha256(adapter_path.read_bytes()).hexdigest()
    add(results, "adapter_export_hashes", export_audit.get("artifact_sha256") == adapter_sha and "embed_lowrank16_row" in export_audit.get("methods", {}), adapter_sha[:16])
    az = np.load(adapter_path)
    add(results, "adapter_exact_bf16_bits", all(az[k].dtype == np.uint16 for k in az.files), f"{len(az.files)} exported arrays")
    z = np.load(RESULTS / "TRANSFORM_CODEC_PARAMS.npz")
    ok_alloc = True
    for name in expected_methods:
        if "mixed" not in name and not name.endswith("uniform"):
            continue
        key = f"{name}/h0/allocation"
        if key in z:
            ok_alloc = ok_alloc and int(z[key].astype(int).sum()) == 128
    add(results, "allocations_128_bits", ok_alloc, "head0 allocation sum")
    out = RESULTS / "AUDIT.json"
    out.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    print(json.dumps(results))
    if results["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
