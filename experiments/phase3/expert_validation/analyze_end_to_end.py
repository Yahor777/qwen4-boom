#!/usr/bin/env python3
"""Analyze end-to-end expert-validation measurements and write GPU_RESULTS.csv."""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/phase3/expert_validation"
RAW = OUT / "end_to_end_raw.json"
DUMPS = Path("/home/ubuntu/data/phase3_expert_validation/routing_dumps")


def load_ids(path: Path) -> np.ndarray:
    lines = path.with_suffix(".csv").read_text().splitlines()
    ne0, ne1, nb0, nb1 = map(int, lines[1].split(","))
    raw = np.fromfile(path, dtype=np.uint8)
    out = np.empty((ne1, ne0), dtype=np.int32)
    for row in range(ne1):
        base = row * nb1
        for idx in range(ne0):
            out[row, idx] = np.frombuffer(raw[base + idx * nb0:base + idx * nb0 + 4], dtype=np.int32)[0]
    return out


def load_layer(config: str, layer: int) -> np.ndarray:
    chunks = sorted((DUMPS / config).glob(f"blk_{layer}_ffn_gate_exps_weight_ids_chunk*.bin"), key=lambda p: int(p.stem.rsplit("chunk", 1)[1]))
    if not chunks:
        raise FileNotFoundError(f"no routing chunks for {config} layer {layer}")
    return np.concatenate([load_ids(p) for p in chunks], axis=0)


def routing_metrics() -> list[dict]:
    rows = []
    for layer in (10, 39):
        try:
            base = load_layer("baseline", layer)
        except FileNotFoundError:
            continue
        for cand in ("e160", "e128"):
            try:
                cur = load_layer(cand, layer)
            except FileNotFoundError:
                continue
            n = min(len(base), len(cur))
            b = base[:n]
            c = cur[:n]
            inter = np.array([len(set(b[i]).intersection(set(c[i]))) for i in range(n)], dtype=np.float32)
            rows.append({
                "layer": layer,
                "config": cand,
                "rows": n,
                "top1_agreement": float(np.mean(b[:, 0] == c[:, 0])),
                "mean_top8_set_intersection": float(inter.mean()),
                "p10_top8_set_intersection": float(np.quantile(inter, 0.10)),
                "p50_top8_set_intersection": float(np.quantile(inter, 0.50)),
                "p90_top8_set_intersection": float(np.quantile(inter, 0.90)),
                "exact_ordered_top8_agreement": float(np.mean(np.all(b == c, axis=1))),
                "exact_set_top8_agreement": float(np.mean(inter == 8)),
            })
    return rows


def summarize() -> dict:
    raw = json.loads(RAW.read_text())
    ppl = defaultdict(dict)
    for r in raw["ppl"]:
        ppl[r["config"]][r["domain"]] = r
    domains = sorted({r["domain"] for r in raw["ppl"]})
    summary = {"domains": domains, "configs": {}, "routing": routing_metrics(), "restore_verify": raw.get("restore_verify")}
    for cfg in sorted(ppl):
        vals = [ppl[cfg][d]["ppl"] for d in domains if d in ppl[cfg]]
        spass = [ppl[cfg][d]["seconds_per_pass"] for d in domains if d in ppl[cfg] and ppl[cfg][d]["seconds_per_pass"]]
        rss = [ppl[cfg][d]["process_rss_max_bytes"] for d in domains if d in ppl[cfg]]
        gpu = [ppl[cfg][d]["gpu_memory_max_bytes"] for d in domains if d in ppl[cfg]]
        summary["configs"][cfg] = {
            "macro_ppl": float(np.mean(vals)) if vals else None,
            "geomean_ppl": float(math.exp(np.mean([math.log(x) for x in vals]))) if vals else None,
            "max_ppl": max(vals) if vals else None,
            "mean_seconds_per_pass": float(np.mean(spass)) if spass else None,
            "mean_prompt_positions_per_s": float(np.mean([4 * 512 / x for x in spass])) if spass else None,
            "max_process_rss_bytes": max(rss) if rss else None,
            "max_gpu_memory_bytes": max(gpu) if gpu else None,
            "domain_ppl": {d: ppl[cfg][d]["ppl"] for d in domains if d in ppl[cfg]},
        }
    kl = defaultdict(dict)
    for r in raw["kl"]:
        if r["config"] != "baseline":
            kl[r["config"]][r["domain"]] = r
    for cfg, bydom in kl.items():
        summary["configs"].setdefault(cfg, {})["kl_macro"] = {
            "mean_kld": float(np.mean([r["kld_mean"] for r in bydom.values()])),
            "max_domain_kld_mean": max(r["kld_mean"] for r in bydom.values()),
            "mean_same_top_p_percent": float(np.mean([r["same_top_p_percent"] for r in bydom.values()])),
            "min_same_top_p_percent": min(r["same_top_p_percent"] for r in bydom.values()),
            "mean_rms_delta_p_percent": float(np.mean([r["rms_delta_p_percent"] for r in bydom.values()])),
            "domain": {d: {"kld_mean": r["kld_mean"], "kld_p99": r["kld_p99"], "same_top_p_percent": r["same_top_p_percent"], "rms_delta_p_percent": r["rms_delta_p_percent"], "ppl_ratio": r["ppl_ratio"]} for d, r in sorted(bydom.items())},
        }
    summary["bench"] = raw.get("bench", [])
    summary["routing_runs"] = raw.get("routing", [])
    return summary


def write_csv(summary: dict) -> None:
    rows = []
    for cfg, cs in sorted(summary["configs"].items()):
        for domain, pplv in sorted(cs.get("domain_ppl", {}).items()):
            rows.append({"section": "ppl", "config": cfg, "domain": domain, "metric": "ppl", "value": pplv, "unit": "ppl"})
        for key in ("macro_ppl", "geomean_ppl", "max_ppl", "mean_prompt_positions_per_s"):
            if cs.get(key) is not None:
                rows.append({"section": "summary", "config": cfg, "domain": "macro", "metric": key, "value": cs[key], "unit": ""})
        if cs.get("kl_macro"):
            for domain, vals in cs["kl_macro"]["domain"].items():
                for k, v in vals.items():
                    rows.append({"section": "kl", "config": cfg, "domain": domain, "metric": k, "value": v, "unit": ""})
    for r in summary["routing"]:
        for k in ("top1_agreement", "mean_top8_set_intersection", "p10_top8_set_intersection", "exact_set_top8_agreement"):
            rows.append({"section": "router", "config": r["config"], "domain": f"layer{r['layer']}", "metric": k, "value": r[k], "unit": ""})
    path = ROOT / "results/phase3/expert_validation/GPU_RESULTS.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["section", "config", "domain", "metric", "value", "unit"])
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    summary = summarize()
    (OUT / "analysis_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    write_csv(summary)
    print(json.dumps({"out": str(OUT / "analysis_summary.json"), "configs": summary["configs"], "routing": summary["routing"]}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
