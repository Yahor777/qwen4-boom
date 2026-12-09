#!/usr/bin/env python3
"""Sequential controlled end-to-end suite for selected Phase 4 candidates."""
from __future__ import annotations

import csv
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "experiments" / "phase4" / "ple_shared" / "run_endtoend.py"
PROBE_DIR = ROOT / "data" / "phase4" / "ple_shared"
LOGIT_DIR = PROBE_DIR / "logits"
OUT = ROOT / "results" / "phase4" / "ple_shared" / "endtoend"
DOMAINS = ["english", "russian", "polish", "math", "python", "javascript", "json_tool"]
METHODS = ["scalar1_rms", "scalar2_rms", "scalar_affine_row4", "additive_m16_k512", "multihash_strict_calibration_b1000m_h8"]


def valid_json(path: Path, need_kl: bool) -> bool:
    if not path.exists():
        return False
    try:
        x = json.loads(path.read_text())
    except Exception:
        return False
    if x.get("returncode") != 0 or x.get("ppl") is None:
        return False
    if need_kl and x.get("mean_kld") is None:
        return False
    return True


def run(cmd: list[str]) -> None:
    print(json.dumps({"run": cmd[2:], "time": time.time()}), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    LOGIT_DIR.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    regenerated_domains = set()
    for domain in DOMAINS:
        text = PROBE_DIR / f"{domain}_validation512.txt"
        base = LOGIT_DIR / f"{domain}_base.bin"
        out = OUT / f"{domain}_bf16_exact.json"
        if not valid_json(out, False) or not base.exists():
            run([sys.executable, str(SCRIPT), "--method", "bf16_exact", "--text", str(text), "--tag", domain, "--base-file", str(base), "--write-base"])
            regenerated_domains.add(domain)
    for method in METHODS:
        for domain in DOMAINS:
            text = PROBE_DIR / f"{domain}_validation512.txt"
            base = LOGIT_DIR / f"{domain}_base.bin"
            out = OUT / f"{domain}_{method}.json"
            if domain not in regenerated_domains and valid_json(out, True):
                continue
            run([sys.executable, str(SCRIPT), "--method", method, "--text", str(text), "--tag", domain, "--base-file", str(base), "--kl"])
    rows = []
    for path in sorted(OUT.glob("*.json")):
        x = json.loads(path.read_text())
        if x.get("returncode") != 0:
            continue
        domain = next((d for d in sorted(DOMAINS, key=len, reverse=True) if path.name.startswith(d + "_")), path.name.split("_", 1)[0])
        row = {"domain": domain, "method": x.get("method"), "file": path.name}
        for key in ["ppl", "delta_nll_mean", "mean_kld", "median_kld", "p90_kld", "max_kld", "rms_delta_p_pct", "same_top_p_pct", "wall_time_s", "child_peak_rss_bytes", "weight_relative_mean_replaced_rows", "unique_rows_replaced", "restored_exact_original_rows"]:
            if key in x:
                row[key] = x[key]
        rows.append(row)
    keys = sorted({k for row in rows for k in row})
    csv_path = ROOT / "results" / "phase4" / "ple_shared" / "ENDTOEND_RESULTS.csv"
    with csv_path.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)
    print(json.dumps({"finished": True, "rows": len(rows), "csv": str(csv_path)}), flush=True)


if __name__ == "__main__":
    main()
