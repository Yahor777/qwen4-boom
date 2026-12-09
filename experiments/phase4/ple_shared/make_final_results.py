#!/usr/bin/env python3
"""Consolidate Phase 4 shared-PLE measurements and evaluate predeclared gates."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "results" / "phase4" / "ple_shared"
sys.path.insert(0, str(ROOT / "experiments" / "phase4" / "ple_shared"))
from ple_common import json_dump


def read_csv(path: Path) -> list[dict]:
    return list(csv.DictReader(path.open()))


def f(x):
    try:
        return float(x)
    except Exception:
        return None


def main() -> None:
    out = {"evidence_policy": "MEASURED where directly measured; full-table artifact sizes PROJECTED unless a full artifact was serialized; end-to-end is controlled surrogate runtime, SURROGATE relative to full BF16 model"}
    out["teacher"] = json.loads((RES / "teacher_verification.json").read_text())
    out["dataset"] = json.loads((RES / "dataset_manifest.json").read_text())["overlap"]

    if (RES / "SCALAR_BASELINE_RESULTS.csv").exists():
        out["scalar_baselines"] = read_csv(RES / "SCALAR_BASELINE_RESULTS.csv")

    additive = json.loads((RES / "additive_details.json").read_text())["configs"]
    out["additive"] = {}
    for name, cfg in additive.items():
        out["additive"][name] = {
            "physical": cfg["physical"],
            "validation": cfg["validation"],
            "decode_rows_per_s": cfg["decode_benchmark"]["rows_per_s"],
            "roundtrip_exact": cfg["roundtrip_exact"],
            "gate_s1_pass": cfg["validation"]["overall"]["weighted_mean"] <= 0.33 and cfg["validation"]["overall"]["p90"] <= 0.45 and cfg["validation"]["unseen_in_calibration"]["mean"] <= 0.50,
        }

    z4 = json.loads((RES / "corrective_details_m8_k256_z4_seed20261209.json").read_text())["configs"]["corrective_additive_m8_k256_z4"]
    z12 = json.loads((RES / "corrective_details_m8_k256.json").read_text())["configs"]
    corrective = dict(z12)
    corrective["corrective_additive_m8_k256_z4"] = z4
    out["corrective"] = {}
    for name, cfg in corrective.items():
        out["corrective"][name] = {
            "physical": cfg["physical"],
            "validation": cfg["validation"],
            "correction_rows_per_s": cfg["decode_benchmark"]["correction_rows_per_s"],
            "train_calibration_error": cfg["train_calibration_error"],
        }

    strict = json.loads((RES / "multihash_details.json").read_text())["configs"]
    scaled = json.loads((RES / "multihash_details_collision_scaled.json").read_text())["configs"]
    out["multihash_strict"] = {}
    for name, cfg in strict.items():
        out["multihash_strict"][name] = {
            "budget_request_bytes": cfg["budget_request_bytes"],
            "hashes": cfg["hashes"],
            "physical": cfg["physical"],
            "validation": cfg["validation"],
            "collision": cfg["collision"],
            "train_calibration_error": cfg["train_calibration_error"],
        }
    out["multihash_collision_scaled"] = {}
    for name, cfg in scaled.items():
        out["multihash_collision_scaled"][name] = {
            "budget_request_bytes": cfg["budget_request_bytes"],
            "hashes": cfg["hashes"],
            "physical": cfg["physical"],
            "validation": cfg["validation"],
            "collision": cfg["collision"],
            "train_calibration_error": cfg["train_calibration_error"],
        }
    if (RES / "multihash_runtime_benchmark.json").exists():
        out["multihash_runtime"] = json.loads((RES / "multihash_runtime_benchmark.json").read_text())
    if (RES / "multihash_physical_artifact.json").exists():
        out["multihash_physical_artifact"] = json.loads((RES / "multihash_physical_artifact.json").read_text())
    if (RES / "environment.json").exists():
        out["environment"] = json.loads((RES / "environment.json").read_text())
    if (RES / "controlled_runtime_benchmark.json").exists():
        out["controlled_runtime_benchmark"] = json.loads((RES / "controlled_runtime_benchmark.json").read_text())
    if (RES / "cache_budget.json").exists():
        out["cache_budget"] = json.loads((RES / "cache_budget.json").read_text())

    e2e_rows = read_csv(RES / "ENDTOEND_RESULTS.csv")
    methods = sorted({r["method"] for r in e2e_rows})
    e2e = {}
    for method in methods:
        rows = [r for r in e2e_rows if r["method"] == method]
        klds = [f(r["mean_kld"]) for r in rows if r.get("mean_kld")]
        ppls = [f(r["ppl"]) for r in rows if r.get("ppl")]
        topp = [f(r["same_top_p_pct"]) for r in rows if r.get("same_top_p_pct")]
        rss = [f(r["child_peak_rss_bytes"]) for r in rows if r.get("child_peak_rss_bytes")]
        walls = [f(r["wall_time_s"]) for r in rows if r.get("wall_time_s")]
        e2e[method] = {
            "domains": {r["domain"]: {k: f(r.get(k)) for k in ["ppl", "delta_nll_mean", "mean_kld", "median_kld", "p90_kld", "max_kld", "rms_delta_p_pct", "same_top_p_pct"]} for r in rows},
            "mean_domain_kld": sum(klds) / len(klds) if klds else None,
            "max_domain_kld": max(klds) if klds else None,
            "mean_ppl": sum(ppls) / len(ppls) if ppls else None,
            "min_same_top_p_pct": min(topp) if topp else None,
            "max_child_peak_rss_bytes": max(rss) if rss else None,
            "mean_wall_time_s": sum(walls) / len(walls) if walls else None,
            "peak_vram_bytes_cpu_only": 0,
            "n_domains": len(rows),
        }
    out["endtoend"] = e2e

    # Predeclared gate evaluation. E2 comparison uses scalar1_rms at matched probes.
    gates = {"s1_any_pass": any(v["gate_s1_pass"] for v in out["additive"].values()), "e1_pass": False, "e2_limited_positive": False}
    if "additive_m16_k512" in e2e and "scalar1_rms" in e2e:
        a = e2e["additive_m16_k512"]
        s = e2e["scalar1_rms"]
        gates["additive_m16_k512_vs_scalar1"] = {
            "mean_kld_ratio": a["mean_domain_kld"] / s["mean_domain_kld"],
            "additive_mean_kld": a["mean_domain_kld"],
            "scalar1_mean_kld": s["mean_domain_kld"],
            "additive_max_kld": a["max_domain_kld"],
            "scalar1_max_kld": s["max_domain_kld"],
            "same_top_p_delta_points": a["min_same_top_p_pct"] - s["min_same_top_p_pct"],
        }
        gates["e2_limited_positive"] = a["mean_domain_kld"] <= 0.5 * s["mean_domain_kld"] and a["max_domain_kld"] <= s["max_domain_kld"] and (a["min_same_top_p_pct"] - s["min_same_top_p_pct"]) >= -2.0
    if "additive_m16_k512" in e2e:
        a = e2e["additive_m16_k512"]
        gates["e1_pass"] = a["max_domain_kld"] <= 0.05 and a["mean_domain_kld"] <= 0.03 and a["min_same_top_p_pct"] >= 92.0
    gates["decision"] = "NO_GO"
    gates["reason"] = "no candidate passed reconstruction Gate S1; additive end-to-end did not meet strong E1 or scalar1-comparative E2; multi-hash shows catastrophic collision/unseen-row error"
    out["gates"] = gates
    json_dump(RES / "FINAL_RESULTS.json", out)
    print(json.dumps({"written": str(RES / "FINAL_RESULTS.json"), "decision": gates["decision"], "e2": gates.get("additive_m16_k512_vs_scalar1")}, sort_keys=True))


if __name__ == "__main__":
    main()
