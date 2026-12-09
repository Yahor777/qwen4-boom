#!/usr/bin/env python3
"""Extract relevant prior end-to-end PLE baselines from the read-only Phase 3 branch."""
from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results" / "phase4" / "ple_hybrid"
BRANCH = "origin/devin/phase3-cpu-ple"
DOMAINS = ["english", "multilingual_russian", "multilingual_polish", "math", "code_python", "code_javascript", "structured_json"]
METHODS = ["bf16_exact", "scalar_affine_row4", "adaptive_scalar4_recurrent_exact"]
BYTES = {"bf16_exact": 256.0, "scalar_affine_row4": 68.0, "adaptive_scalar4_recurrent_exact": 68.010941}
FIELDS = ["ppl", "delta_nll_mean", "same_top_p_pct", "mean_kld", "median_kld", "p90_kld", "max_kld"]


def gitshow(path: str) -> str:
    return subprocess.check_output(["git", "show", f"{BRANCH}:{path}"], cwd=ROOT, text=True)


def main() -> None:
    rows = []
    for method in METHODS:
        for domain in DOMAINS:
            path = f"results/phase3/cpu2/endtoend/{domain}_{method}.json"
            exists = subprocess.run(["git", "cat-file", "-e", f"{BRANCH}:{path}"], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
            if not exists:
                continue
            d = json.loads(gitshow(path))
            row = {
                "source_branch": BRANCH,
                "method": method,
                "domain": domain,
                "bytes_per_row": BYTES[method],
                "evidence_type": "MEASURED",
                "teacher_scope": "IQ3 core + exact/replaced PLE side file; not BF16 complete-model proof",
            }
            for f in FIELDS:
                row[f] = d.get(f, "")
            row["wall_time_s"] = d.get("wall_time_s", "")
            rows.append(row)

    # Corrected math-corpus Scalar1/Scalar2 Phase 2C controls are in the ancestor
    # branch.  Their PPL/KLD extraction is kept separate because they use 1024
    # tokens rather than the 512-token Phase 3 probe.
    import math
    import statistics
    for method, bpr, prefix in (("scalar_lloyd_1bit_rms", 18.0, "scalar1"), ("scalar_lloyd_2bit_rms", 34.0, "scalar2")):
        run = json.loads((ROOT / "results" / "phase2c" / f"run_{prefix}_kl.json").read_text())
        tail = run["log_tail"]
        import re
        m = re.search(r"Mean PPL\(Q\)\s*:\s*([0-9.]+)", tail)
        b = re.search(r"Mean PPL\(base\)\s*:\s*([0-9.]+)", tail)
        dn = re.search(r"Mean ln\(PPL\(Q\)/PPL\(base\)\)\s*:\s*([-0-9.]+)", tail)
        klrows = list(csv.DictReader((ROOT / "results" / "phase2c" / f"kld_{prefix}_kl.csv").open()))
        kls = [float(r["kld"]) for r in klrows]
        rows.append({
            "source_branch": "devin/phase2c-sensitivity-codec",
            "method": method,
            "domain": "math_corrected_probe_1024tokens",
            "bytes_per_row": bpr,
            "evidence_type": "MEASURED",
            "teacher_scope": "IQ3 core + exact/replaced PLE side file; not BF16 complete-model proof",
            "ppl": m.group(1) if m else "",
            "delta_nll_mean": dn.group(1) if dn else "",  # actually mean ln(PPL(Q)/PPL(base))
            "same_top_p_pct": "",
            "mean_kld": statistics.mean(kls),
            "median_kld": statistics.median(kls),
            "p90_kld": sorted(kls)[math.ceil(0.9 * len(kls)) - 1],
            "max_kld": max(kls),
            "wall_time_s": run.get("wall_time_s", ""),
            "ppl_base": b.group(1) if b else "",
        })

    fieldnames = ["source_branch", "method", "domain", "bytes_per_row", "evidence_type", "teacher_scope", "ppl", "ppl_base", "delta_nll_mean", "same_top_p_pct", "mean_kld", "median_kld", "p90_kld", "max_kld", "wall_time_s"]
    expected_rows = 21  # 7 BF16 + 7 scalar4 + 5 available adaptive scalar4 + 2 Phase2C controls
    if len(rows) != expected_rows:
        raise RuntimeError(
            f"incomplete baseline extraction: expected {expected_rows} rows, got {len(rows)}; "
            f"check that read-only branch {BRANCH} is available"
        )

    with (OUT / "PHASE3_E2E_BASELINE_COMPARISON.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fieldnames})
    print(f"wrote {len(rows)} rows")


if __name__ == "__main__":
    main()
