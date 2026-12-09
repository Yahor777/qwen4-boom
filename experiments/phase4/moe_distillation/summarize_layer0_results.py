#!/usr/bin/env python3
"""Create aggregate and per-domain CSV summaries from raw layer0 screen JSON."""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
IN = ROOT / "results" / "phase4" / "moe_distillation" / "layer0_distillation_screen.json"
OUT_AGG = ROOT / "results" / "phase4" / "moe_distillation" / "layer0_aggregate_summary.csv"
OUT_DOMAIN = ROOT / "results" / "phase4" / "moe_distillation" / "layer0_domain_summary.csv"


def metric_rows(data):
    for row in data["results"]:
        untrained = {"validation": row["untrained_validation"], "test": row["untrained_test"]}
        for split in ["validation", "test"]:
            yield row, "untrained", split, untrained[split], 0.0
        for mode, trained in sorted(row["trained"].items()):
            for split in ["validation", "test"]:
                yield row, mode, split, trained[split], trained[f"{split}_mse_improvement_vs_untrained"]


def main() -> None:
    data = json.loads(IN.read_text())
    fields = [
        "architecture",
        "mode",
        "split",
        "output_mse_mean",
        "output_mse_over_zero_baseline",
        "mse_improvement_vs_untrained",
        "router_kl_mean",
        "effective_experts_mean",
        "teacher_survivor_mass_mean",
        "teacher_top8_survivor_weight_mean",
        "top8_overlap_mean",
        "teacher_mass_captured_by_student_top8_mean",
        "usage_active_experts",
        "usage_max_share",
    ]
    with OUT_AGG.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row, mode, split, metrics, improvement in metric_rows(data):
            writer.writerow({
                "architecture": row["architecture"],
                "mode": mode,
                "split": split,
                **{field: metrics.get(field, "") for field in fields if field not in {"architecture", "mode", "split", "mse_improvement_vs_untrained"}},
                "mse_improvement_vs_untrained": improvement,
            })
    domain_fields = ["architecture", "mode", "split", "domain", "output_mse_mean", "mse_improvement_vs_untrained", "router_kl_mean", "teacher_survivor_mass_mean", "teacher_top8_survivor_weight_mean", "top8_overlap_mean"]
    with OUT_DOMAIN.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=domain_fields)
        writer.writeheader()
        for row, mode, split, metrics, _improvement in metric_rows(data):
            base = row["untrained_test" if split == "test" else "untrained_validation"]
            for domain, dm in metrics["domains"].items():
                um = base["domains"][domain]["output_mse_mean"]
                writer.writerow({
                    "architecture": row["architecture"],
                    "mode": mode,
                    "split": split,
                    "domain": domain,
                    "output_mse_mean": dm["output_mse_mean"],
                    "mse_improvement_vs_untrained": 1.0 - dm["output_mse_mean"] / max(um, 1e-30),
                    "router_kl_mean": dm["router_kl_mean"],
                    "teacher_survivor_mass_mean": dm["teacher_survivor_mass_mean"],
                    "teacher_top8_survivor_weight_mean": dm.get("teacher_top8_survivor_weight_mean", ""),
                    "top8_overlap_mean": dm.get("top8_overlap_mean", ""),
                })
    print(json.dumps({"aggregate": str(OUT_AGG), "domain": str(OUT_DOMAIN)}))


if __name__ == "__main__":
    main()
