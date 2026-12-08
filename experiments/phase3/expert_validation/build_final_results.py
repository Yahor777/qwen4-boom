#!/usr/bin/env python3
"""Build consolidated GPU_RESULTS.csv from measured end-to-end artifacts."""
from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/phase3/expert_validation"
CORE_BYTES = 15537914144
COMPACT_E128_BYTES = 9213952288
COMPACT_E160_BYTES = 10794942752
HEADER_BYTES = 11006752
PLE_BF16_BYTES = 40960917696
PLE_VQ4D_PROJECTED_GB = 2.560057

METHODS = {
    "baseline": "original E256 mixed IQ2/IQ3 GGUF",
    "e128_pr8": "physical E128, PR8 output-influence proxy selection",
    "e160_pr8": "physical E160, PR8 output-influence proxy selection",
    "e128_freq": "physical E128, local diverse-corpus frequency selection",
    "e128_publicfreq": "physical E128, public aggregate activation-frequency selection",
}
LEAKAGE = {
    "baseline": "not_applicable",
    "e128_pr8": "no_known_validation_overlap_public_aggregate_imatrix",
    "e160_pr8": "no_known_validation_overlap_public_aggregate_imatrix",
    "e128_freq": "LEAKAGE_DETECTED_exact_validation_chunks_in_local_calibration_for_python_math_json_russian",
    "e128_publicfreq": "no_known_validation_overlap_public_aggregate_imatrix",
}
BYTES = {"baseline": CORE_BYTES, "e128_pr8": COMPACT_E128_BYTES, "e128_freq": COMPACT_E128_BYTES, "e128_publicfreq": COMPACT_E128_BYTES, "e160_pr8": COMPACT_E160_BYTES}


def read_text(path: Path) -> str:
    return path.read_text(errors="replace")


def bench_speeds() -> dict:
    path = OUT / "benchmark_summary.json"
    if path.exists():
        raw = json.loads(path.read_text())
        return {key: {"pp32": value["pp32_tokens_per_s"], "tg32": value["tg32_tokens_per_s"]} for key, value in raw.items()}
    return {}


def main() -> None:
    rows = []
    base_raw = json.loads((OUT / "end_to_end_raw.json").read_text())
    benches = bench_speeds()

    def add_rows(config: str, ppl_rows: list[dict], kl_rows: list[dict], source: str):
        kl_map = {r["domain"]: r for r in kl_rows if "kld_mean" in r}
        base_ppl = {r["domain"]: r["ppl"] for r in base_raw["ppl"] if r["config"] == "baseline"}
        for r in sorted(ppl_rows, key=lambda x: x["domain"]):
            domain = r["domain"]
            kl = kl_map.get(domain, {})
            size = BYTES[config]
            bench_key = "baseline" if config == "baseline" else ("e160" if config.startswith("e160") else "e128")
            row = {
                "config": config,
                "selection_method": METHODS[config],
                "domain": domain,
                "nll": math.log(float(r["ppl"])),
                "perplexity": r["ppl"],
                "perplexity_ratio_vs_baseline": float(r["ppl"]) / base_ppl[domain],
                "logits_kld_mean": kl.get("kld_mean", 0.0 if config == "baseline" else ""),
                "logits_kld_p99": kl.get("kld_p99", 0.0 if config == "baseline" else ""),
                "logits_kld_max": kl.get("kld_max", 0.0 if config == "baseline" else ""),
                "same_top_p_percent": kl.get("same_top_p_percent", 100.0 if config == "baseline" else ""),
                "prompt_seconds_per_pass_ctx512": r.get("seconds_per_pass"),
                "bench_pp32_tokens_per_s": benches.get(bench_key, {}).get("pp32", ""),
                "bench_tg32_tokens_per_s": benches.get(bench_key, {}).get("tg32", ""),
                "peak_vram_gib_measured": float(r.get("gpu_memory_max_bytes", 0)) / (1024**3),
                "process_rss_gb_measured": float(r.get("process_rss_max_bytes", 0)) / 1e9,
                "serialized_core_bytes": size,
                "serialized_core_decimal_gb": size / 1e9,
                "gguf_header_metadata_bytes": HEADER_BYTES,
                "extra_external_tables_bytes": 0,
                "mtp_included": True,
                "core_plus_bf16_ple_decimal_gb": (size + PLE_BF16_BYTES) / 1e9,
                "core_plus_projected_vq4d_ple_decimal_gb": size / 1e9 + PLE_VQ4D_PROJECTED_GB,
                "validation_leakage_status": LEAKAGE[config],
                "evidence_scope": source,
            }
            rows.append(row)

    base_ppl = [r for r in base_raw["ppl"] if r["config"] == "baseline"]
    base_kl = [r for r in base_raw["kl"] if r["config"] == "baseline"]
    add_rows("baseline", base_ppl, base_kl, "end-to-end original GGUF, T4 hybrid CPU-offload")
    for path in sorted(OUT.glob("physical_*_raw.json")):
        data = json.loads(path.read_text())
        config = data["mode"]
        if config not in METHODS:
            continue
        add_rows(config, data["ppl"], data["kl"], "end-to-end physically compacted GGUF, T4 hybrid CPU-offload")

    out = OUT / "GPU_RESULTS.csv"
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)
    print(json.dumps({"out": str(out), "rows": len(rows)}))


if __name__ == "__main__":
    main()
