#!/usr/bin/env python3
"""Byte-matched toy mixed-precision allocation over the bounded measured expert sample.

Allocation may use calibration error/importance only. Validation rows are reserved
for reporting, so this does not tune precision assignments on validation data.
"""
from __future__ import annotations

import csv
import argparse
import itertools
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results" / "phase4" / "expert_qat"

CHOICES = [
    ("nonuniform", 2, 128),
    ("affine", 3, 128),
    ("affine", 4, 128),
]
# Phase 3 surrogate error ratios q2:q3:q4 = 0.348:0.223:0.104, normalized to q2.
SENSITIVITY_ERROR = {2: 1.0, 3: 0.223 / 0.348, 4: 0.104 / 0.348}


def f(x):
    return float(x)


def load_rows() -> list[dict]:
    rows = list(csv.DictReader((OUT / "LOCAL_QAT_SCREEN.csv").open()))
    wanted = [r for r in rows if (r["kind"], int(r["bits"]), int(r["group"])) in CHOICES]
    if not wanted:
        raise FileNotFoundError("run_local_qat_screen output is missing")
    return wanted


def load_importance(path: Path) -> dict[tuple[int, int], float]:
    weights = {}
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            weights[(int(row["layer"]), int(row["expert"]))] = float(row["output_influence_proxy"])
    return weights


def exhaustive(items: list[dict], budget: int, error_field: str, allowed_bits: set[int]) -> dict:
    best = None
    for combo in itertools.product(range(len(CHOICES)), repeat=len(items)):
        if any(CHOICES[c][1] not in allowed_bits for c in combo):
            continue
        cost = sum(items[i]["choices"][CHOICES[c]]["bytes"] for i, c in enumerate(combo))
        if cost > budget:
            continue
        err = sum(items[i]["weight"] * items[i]["choices"][CHOICES[c]][error_field] for i, c in enumerate(combo))
        if best is None or err < best["objective"]:
            best = {"objective": err, "bytes": cost, "combo": combo}
    if best is None:
        raise ValueError("no feasible allocation")
    return best


def evaluate(items: list[dict], combo: list[int], error_field: str) -> dict:
    num = sum(item["weight"] * item["choices"][CHOICES[c]][error_field] for item, c in zip(items, combo))
    den = sum(item["weight"] for item in items)
    raw = sum(item["choices"][CHOICES[c]][error_field] for item, c in zip(items, combo)) / len(items)
    return {
        "weighted_validation_sq_err": num / den,
        "unweighted_validation_sq_err": raw,
        "bytes": sum(item["choices"][CHOICES[c]]["bytes"] for item, c in zip(items, combo)),
        "assignments": [
            {"layer": item["layer"], "expert": item["expert"], "kind": CHOICES[c][0], "bits": CHOICES[c][1], "group": CHOICES[c][2]}
            for item, c in zip(items, combo)
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--importance-csv", default=str(OUT / "phase3_EXPERT_IMPORTANCE.reference.csv"))
    args = ap.parse_args()
    rows = load_rows()
    importance = load_importance(Path(args.importance_csv))
    grouped = {}
    for row in rows:
        key = (int(row["layer"]), int(row["expert"]))
        grouped.setdefault(key, {})[(row["kind"], int(row["bits"]), int(row["group"]))] = {
            "bytes": int(float(row["physical_bytes_two_matrices"])),
            "ptq_calibration": f(row["ptq_calibration.relative_squared_error"]),
            "qat_calibration": f(row["qat_calibration.relative_squared_error"]),
            "ptq_validation": f(row["ptq_validation.relative_squared_error"]),
            "qat_validation": f(row["qat_validation.relative_squared_error"]),
        }
    items = []
    for (layer, expert), choices in sorted(grouped.items()):
        if len(choices) != len(CHOICES):
            continue
        items.append({"layer": layer, "expert": expert, "weight": importance.get((layer, expert), 1.0), "choices": choices})
    if len(items) < 2:
        raise ValueError("not enough complete experts")

    idx_q2 = CHOICES.index(("nonuniform", 2, 128))
    idx_q3 = CHOICES.index(("affine", 3, 128))
    idx_q4 = CHOICES.index(("affine", 4, 128))
    uniform_q3_bytes = sum(item["choices"][CHOICES[idx_q3]]["bytes"] for item in items)
    scenarios = {}
    for weight_mode in ("global_output_influence", "layer_relative"):
        mode_items = [dict(item, choices=dict(item["choices"])) for item in items]
        if weight_mode == "layer_relative":
            layer_max = {}
            for item in mode_items:
                layer_max[item["layer"]] = max(layer_max.get(item["layer"], 0.0), item["weight"])
            for item in mode_items:
                item["weight"] = item["weight"] / max(layer_max[item["layer"]], 1e-30)
        for training_mode, cal_field, val_field in (("ptq", "ptq_calibration", "ptq_validation"), ("qat", "qat_calibration", "qat_validation")):
            base = {}
            for name, idx in (("uniform_q2", idx_q2), ("uniform_q3", idx_q3), ("uniform_q4", idx_q4)):
                base[name] = evaluate(mode_items, [idx] * len(mode_items), val_field)
                base[name]["selection_rule"] = "uniform reference"
            # Quality-aware calibration allocation: exhaustive exact optimization on
            # calibration error under the uniform-Q3 byte budget. Validation is not used.
            for name, allowed in (("mixed_q2_q3_calibrated", {2, 3}), ("mixed_q2_q3_q4_calibrated", {2, 3, 4})):
                opt = exhaustive(mode_items, uniform_q3_bytes, cal_field, allowed)
                base[name] = evaluate(mode_items, opt["combo"], val_field)
                base[name]["selection_rule"] = "minimize weighted calibration squared error under uniform-Q3 bytes"
                base[name]["calibration_objective"] = opt["objective"]
            # Sensitivity-only allocation: exhaustive with fixed Phase 3 error ratios,
            # independent of this sample's validation/calibration quality outcomes.
            for item in mode_items:
                for choice_key, choice in item["choices"].items():
                    choice["sensitivity_surrogate"] = SENSITIVITY_ERROR[choice_key[1]]
            for name, allowed in (("mixed_q2_q3_sensitivity", {2, 3}), ("mixed_q2_q3_q4_sensitivity", {2, 3, 4})):
                opt = exhaustive(mode_items, uniform_q3_bytes, "sensitivity_surrogate", allowed)
                base[name] = evaluate(mode_items, opt["combo"], val_field)
                base[name]["selection_rule"] = "minimize output-influence-weighted Phase3 fixed error surrogate under uniform-Q3 bytes"
                base[name]["calibration_objective"] = opt["objective"]
            scenarios[f"{training_mode}_{weight_mode}"] = base

    payload = {
        "sample_scope": "one max-count expert from each of layers 0/10/20/39; toy allocation screen, not a layer/router model",
        "budget_bytes_four_sample_experts": uniform_q3_bytes,
        "choices": [{"kind": k, "bits": b, "group": g} for k, b, g in CHOICES],
        "experts": [{"layer": x["layer"], "expert": x["expert"], "output_influence": x["weight"]} for x in items],
        "scenarios": scenarios,
        "evidence_type": "SURROGATE",
        "evidence_note": "measured local surrogate allocations; validation not used for assignment selection",
    }
    out = OUT / "mixed_allocation_screen.json"
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"out": str(out), "experts": len(items)}))


if __name__ == "__main__":
    main()
