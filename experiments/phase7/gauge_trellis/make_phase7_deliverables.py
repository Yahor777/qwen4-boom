#!/usr/bin/env python3
"""Generate Phase 7 physical-layout summary from measured CSV rows."""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/phase7/gauge_trellis"




def verified_upstream(rows, audit):
    uses_trellis = any(r["method"].startswith("trellis") for r in rows)
    if not uses_trellis:
        return None
    recorded = audit.get("lookatmyquant_path")
    if not recorded:
        raise RuntimeError("trellis results require DATA_AUDIT lookatmyquant_path from the measurement run")
    root = Path(recorded)
    table = root / "cache/codes/trellis_L12_k1_T256_s0_ema.pt"
    if not (root / "opgraph/codes.py").exists() or not table.exists():
        raise RuntimeError("trellis results require the pinned LookAtMyQuant checkout and cached table")
    commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    digest = hashlib.sha256(table.read_bytes()).hexdigest()
    expected_commit = "2d6dfc6528898fd09ed922d2edaad30aa6333cf4"
    expected_digest = "cc851ed258c7a7a82ff28b00bacba0c93469608904ded3670815fa04ec08cde7"
    if commit != expected_commit or digest != expected_digest:
        raise RuntimeError(f"LookAtMyQuant provenance mismatch: commit {commit}, table sha256 {digest}")
    return {
        "path": str(root),
        "commit": commit,
        "trellis_table": "cache/codes/trellis_L12_k1_T256_s0_ema.pt",
        "trellis_table_sha256": digest,
        "trellis_table_file_bytes": table.stat().st_size,
        "configuration": "RowTrellisCode(L=12,k=1,T=256,width=16,look=8), input-only RHT incoherence, FP16 row scales, calibration-covariance block LDLQ",
    }

def canonicalize_rate_csv():
    """Combine paired validation/test joint rows and keep projection weight error out of functional columns."""
    path = OUT / "RATE_DISTORTION.csv"
    rows = list(csv.DictReader(path.open()))
    if rows and "weight_relative_error" in rows[0]:
        return
    base_fields = ["layer", "expert", "projection", "method", "bytes", "original_parameters", "bpw", "validation_error", "test_error", "p90", "sample_count"]
    fields = base_fields + ["test_p90", "test_sample_count", "weight_relative_error"]
    grouped = {}
    order = []
    for r in rows:
        key = tuple(r[k] for k in ("layer", "expert", "projection", "method", "bytes", "original_parameters", "bpw"))
        if key not in grouped:
            grouped[key] = {k: r[k] for k in base_fields}
            grouped[key].update({"test_p90": "", "test_sample_count": "", "weight_relative_error": ""})
            order.append(key)
        out = grouped[key]
        if r["projection"] == "joint":
            if r["validation_error"]:
                out["validation_error"] = r["validation_error"]; out["p90"] = r["p90"]; out["sample_count"] = r["sample_count"]
            if r["test_error"]:
                out["test_error"] = r["test_error"]; out["test_p90"] = r["p90"]; out["test_sample_count"] = r["sample_count"]
        else:
            out["weight_relative_error"] = r["validation_error"] or r["test_error"]
            out["validation_error"] = ""; out["test_error"] = ""; out["p90"] = ""; out["sample_count"] = ""
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fields, lineterminator="\n"); w.writeheader(); w.writerows([grouped[k] for k in order])

def main():
    canonicalize_rate_csv()
    rows = list(csv.DictReader((OUT / "RATE_DISTORTION.csv").open()))
    methods = defaultdict(lambda: {"bytes": [], "bpw": [], "experts": set(), "layers": set()})
    for r in rows:
        if r["projection"] != "joint":
            continue
        m = methods[r["method"]]
        m["bytes"].append(float(r["bytes"])); m["bpw"].append(float(r["bpw"]))
        m["experts"].add((int(r["layer"]), int(r["expert"]))); m["layers"].add(int(r["layer"]))
    measured = {}
    for name, x in sorted(methods.items()):
        measured[name] = {
            "min_bytes": int(min(x["bytes"])), "max_bytes": int(max(x["bytes"])),
            "mean_bpw": sum(x["bpw"]) / len(x["bpw"]), "row_count": len(x["bytes"]),
            "layers": sorted(x["layers"]), "expert_count": len(x["experts"]),
        }
    # Normalize channel correlation artifact: rows are global Pearson pairs from DATA_AUDIT.
    audit_path = OUT / "DATA_AUDIT.json"
    if audit_path.exists():
        audit = json.loads(audit_path.read_text())
        corr = audit.get("channel_pearson_correlations", {})
        provenance = verified_upstream(rows, audit)
        if provenance is not None:
            audit["upstream_lookatmyquant"] = provenance
        else:
            audit.pop("upstream_lookatmyquant", None)
        audit["sensitivity_definition"] = "calibration-only intermediate-channel proxy: routed-weighted squared h energy times down-column squared weight mass; not a full Jacobian/Hessian"
        audit["measured_runtime_seconds"] = audit.get("wall_time_s", audit.get("measured_runtime_seconds"))
        audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
        if corr:
            summary_src = OUT / "CHANNEL_CORRELATIONS.csv"
            with summary_src.open("w", newline="") as f:
                w = csv.writer(f, lineterminator="\n"); w.writerow(["metric_a", "metric_b", "pearson"])
                for a, row in sorted(corr.items()):
                    for b, v in sorted(row.items()):
                        w.writerow([a, b, v])

    layout = {
        "units": "decimal bytes and bits per original BF16 parameter",
        "original_expert_parameters": 3145728,
        "layouts": {
            "scalar_row_group_affine": {
                "payload": "row-local groups of 256 input positions, affine integer codes bitpacked at 1 or 2 bits per weight",
                "scale_min": "one BF16 scale and one BF16 zero/min per group, 32 bits total per group",
                "widthmap": "1 bit per output row for mixed q1/q2 controls; zero for uniform controls",
                "padding": "each projection payload independently rounded up to a whole byte",
                "dense_reconstruction_at_inference": False,
            },
            "qmoe1_entropy_control": {
                "implementation": "Phase 6 scalar affine symbols with context-separated Huffman block accounting",
                "included": ["entropy payload", "Huffman metadata", "group scales/mins", "header", "padding"],
                "widthmap": "zero because the control uses uniform 1-bit groups",
                "dense_reconstruction_at_inference": False,
            },
            "trellis1_upstream_ldlq": {
                "implementation": "LookAtMyQuant opgraph RowTrellisCode L=12 k=1 T=256 width=16 look=8 with input-only randomized Hadamard incoherence, calibration covariance LDLQ, and FP16 per-row scales",
                "state_overhead": "fixed-start row trellis: k bits per entry, no per-row start-state payload in upstream rate accounting",
                "scale_overhead": "FP16 row scales represented inside upstream Net.rate_bits accounting and rounded before evaluation",
                "transform_overhead": "randomized Hadamard input transforms are represented by saved seeds (one shared 64-bit seed for gate/up, one for down); each projection also carries a fixed 32-byte container header",
                "table_overhead": "4096-entry FP64 trellis table is format constant; excluded from per-expert bits; raw payload 32,768 bytes, pinned serialized artifact 34,542 bytes",
                "shared_table_bytes": 34542,
                "shared_table_raw_payload_bytes": 32768,
                "dense_reconstruction_at_inference": False,
                "evaluation_note": "dense matrices reconstructed only to evaluate heldout functional error; candidate representation is states/scales/rotations",
            },
        },
        "measured_joint_layouts": measured,
    }
    (OUT / "PHYSICAL_LAYOUT.json").write_text(json.dumps(layout, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
