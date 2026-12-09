#!/usr/bin/env python3
"""Independent structural audit for Phase 5 PLE compensation artifacts."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "results" / "phase5" / "ple_compensation"
TOTAL_ROWS = 160_003_584
DOMAINS = {"english", "russian", "polish", "math", "python", "javascript", "json_tool"}
METHODS = {"none", "proj_full_ls", "embed_lowrank16_row", "embed_lowrank16_out", "lora4_affine"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def add(results: list[dict], name: str, ok: bool, detail: str) -> None:
    results.append({"check": name, "pass": bool(ok), "detail": detail})


def main() -> None:
    results = []
    required = [
        RESULTS / "DOMAIN_RESULTS.csv",
        RESULTS / "POSITION_RESULTS.csv",
        RESULTS / "COMPENSATION_PARETO.csv",
        RESULTS / "TRAINING_AUDIT.json",
        RESULTS / "SENSITIVITY_ANALYSIS.json",
        RESULTS / "PAIRED_VALIDATION_EFFECTS.csv",
        RESULTS / "MINIMAL_SCALING_CONTROLS.csv",
        RESULTS / "TEACHER_EXTRACTION_MANIFEST.json",
    ]
    add(results, "required_result_files_exist", all(p.exists() for p in required), ", ".join(p.name for p in required if not p.exists()))
    if not all(p.exists() for p in required):
        out = {"passed": 0, "failed": 1, "checks": results}
        (RESULTS / "AUDIT.json").write_text(json.dumps(out, indent=2) + "\n")
        raise SystemExit(1)

    domain_rows = read_csv(RESULTS / "DOMAIN_RESULTS.csv")
    pos_rows = read_csv(RESULTS / "POSITION_RESULTS.csv")
    pareto_rows = read_csv(RESULTS / "COMPENSATION_PARETO.csv")
    audit = json.loads((RESULTS / "TRAINING_AUDIT.json").read_text())
    extraction = json.loads((RESULTS / "TEACHER_EXTRACTION_MANIFEST.json").read_text())

    combos = {(r["bits"], r["method"], r["split"], r["domain"], r["stratum"], r["metric"]) for r in domain_rows}
    expected_strata = {"all", "all_seen_union", "any_unseen_union", "majority_unseen_union", "mostly_unseen_75pct", "all_unseen_union", "any_validation_singleton", "any_probe_singleton"}
    expected_metrics = {"embedding", "key_projection", "value_projection", "ple_output"}
    complete = True
    for bits in ("1", "2"):
        for method in METHODS:
            for split in ("calibration", "validation"):
                for domain in DOMAINS:
                    for stratum in expected_strata:
                        for metric in expected_metrics:
                            if (bits, method, split, domain, stratum, metric) not in combos:
                                complete = False
    add(results, "domain_results_complete_grid", complete, f"{len(combos)} combinations")

    for r in domain_rows:
        bits = int(r["bits"])
        base = int(r["base_ple_bytes"])
        expected = TOTAL_ROWS * (2 + bits * 128 // 8) + 64
        if base != expected or int(r["total_bytes"]) != base + int(r["compensation_bytes"]):
            add(results, "physical_byte_accounting_consistent", False, f"bad row {r}")
            break
    else:
        add(results, "physical_byte_accounting_consistent", True, "base=rows*(scale+codes)+64; total=base+evaluated compensation")

    add(results, "validation_not_used_for_training", audit.get("validation_used_for_training_or_selection") is False, str(audit.get("validation_used_for_training_or_selection")))
    fixed = audit.get("fixed_protocol", {})
    add(results, "fixed_training_protocol_recorded", fixed.get("epochs") == 150 and fixed.get("lr") == 0.01 and fixed.get("weight_decay") == 1e-4, json.dumps(fixed, sort_keys=True))
    add(results, "teacher_manifest_full_bounded_grid", extraction.get("positions") == 3584 and extraction.get("sequences") == 14 and extraction.get("seq_len") == 256, json.dumps({k: extraction.get(k) for k in ("positions", "sequences", "seq_len")}))

    pos_combos = {(r["bits"], r["method"], r["split"], r["domain"]) for r in pos_rows}
    expected_pos = len({"1", "2"}) * len(METHODS) * 2 * len(DOMAINS)
    add(results, "position_results_complete_grid", len(pos_combos) == expected_pos and len(pos_rows) == expected_pos * 256, f"{len(pos_rows)} rows, {len(pos_combos)} combos")

    pareto_combos = {(r["bits"], r["method"]) for r in pareto_rows}
    add(results, "pareto_complete", len(pareto_combos) == 2 * len(METHODS), f"{len(pareto_rows)} rows")
    sens = json.loads((RESULTS / "SENSITIVITY_ANALYSIS.json").read_text())
    add(results, "sensitivity_analysis_present", "gram" in sens and set(sens.get("bits", {})) == {"1", "2"}, "gram and scalar1/2 alignment")
    if (RESULTS / "MINIMAL_SCALING_CONTROLS.csv").exists():
        controls = list(csv.DictReader((RESULTS / "MINIMAL_SCALING_CONTROLS.csv").open(newline="", encoding="utf-8")))
        keys = {(r["bits"], r["method"], r["split"], r["domain"]) for r in controls}
        add(results, "minimal_scaling_controls_complete", len(controls) == 112 and len(keys) == 112, f"{len(controls)} rows")

    failures = [x for x in results if not x["pass"]]
    out = {
        "passed": len(results) - len(failures),
        "failed": len(failures),
        "checks": results,
    }
    (RESULTS / "AUDIT.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
