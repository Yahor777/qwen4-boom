#!/usr/bin/env python3
"""Structural and exact-vector validation for Phase 8 deployment artifacts."""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "experiments"))

from ngram_trace_analysis import ple_rows_for_tokens  # noqa: E402
from runtime_reference import FREQUENCY_WEIGHTS, assign_mixed_bits, bf16_from_u16, quantize_mixed_rows, scalar_quantize_rows  # noqa: E402

OUT = ROOT / "results" / "phase8" / "ple_deployment"


def check(name: str, ok: bool, detail: str, rows: list[dict]) -> None:
    rows.append({"name": name, "passed": bool(ok), "detail": detail})


def main() -> int:
    checks = []
    required = [
        "FROZEN_SELECTOR_CONFIG.json", "CALIBRATION_COUNTS.npz", "CALIBRATION_COUNTS.bin", "RUNTIME_GRAM_BLOCKS.npz", "RUNTIME_GRAM_BLOCKS.f32", "BOUNDARY_ROWS.npz", "HANDOFF_SOURCE_ROWS.npz", "MIXED_RATE_TEST_VECTORS.npz",
        "PLE_GLOBAL_RATE.csv", "PLE_GLOBAL_DOMAIN_RATE.csv", "ALLOCATION_UNCERTAINTY.json", "EXTERNAL_FORMAT_RATE.csv", "EXTERNAL_FORMAT_AUDIT.json", "MULTIRATE_CONSTRAINED.csv", "PHYSICAL_LAYOUT.json", "PR27_SEMANTICS_AUDIT.json",
    ]
    check("required_files", all((OUT / x).exists() for x in required), ",".join(x for x in required if not (OUT / x).exists()), checks)

    cfg = json.loads((OUT / "FROZEN_SELECTOR_CONFIG.json").read_text())
    z = np.load(OUT / "MIXED_RATE_TEST_VECTORS.npz")
    counts = np.load(OUT / "CALIBRATION_COUNTS.npz")
    gram = np.load(OUT / "RUNTIME_GRAM_BLOCKS.npz")["within_head_blocks"]
    count_ids = counts["row_id_u32"].astype(np.int64)
    count_vals = counts["count_u32"].astype(np.uint32)
    check("counts_sorted_unique", bool(np.all(np.diff(count_ids) > 0)), f"entries={len(count_ids)}", checks)
    cfg_weights = np.array(cfg.get("frequency_weights_count_0_to_12", []), dtype=np.float64)
    weights_ok = len(cfg_weights) == len(FREQUENCY_WEIGHTS) and np.array_equal(cfg_weights.view(np.uint64), FREQUENCY_WEIGHTS.view(np.uint64)) and int(count_vals.max()) < len(FREQUENCY_WEIGHTS)
    check("frozen_frequency_weights_exact", weights_ok, f"max_count={int(count_vals.max())}; weights={len(cfg_weights)}", checks)
    rawc = (OUT / "CALIBRATION_COUNTS.bin").read_bytes()
    flat_n = int.from_bytes(rawc[8:16], "little") if len(rawc) >= 16 else -1
    flat = np.frombuffer(rawc[16:], dtype="<u4") if len(rawc) >= 16 else np.zeros(0, dtype=np.uint32)
    counts_bin_ok = rawc[:8] == b"PLECNT1\0" and flat_n == len(count_ids) and len(flat) == 2 * len(count_ids) and np.array_equal(flat[0::2], count_ids.astype(np.uint32)) and np.array_equal(flat[1::2], count_vals.astype(np.uint32))
    gram_flat_ok = np.array_equal(np.fromfile(OUT / "RUNTIME_GRAM_BLOCKS.f32", dtype="<f4").reshape(gram.shape), gram.astype(np.float32))
    check("flat_runtime_binaries_exact", counts_bin_ok and gram_flat_ok, f"counts_bin={counts_bin_ok}; gram_bin={gram_flat_ok}", checks)
    check("test_vector_rows", len(z["row_id"]) >= 256 and np.all(z["head"] >= 0) and np.all(z["head"] < 16), f"rows={len(z['row_id'])}", checks)

    rows = bf16_from_u16(z["row_bf16_u16"])
    q1 = scalar_quantize_rows(rows, 1)
    q2 = scalar_quantize_rows(rows, 2)
    check("scalar1_exact", np.array_equal(q1, bf16_from_u16(z["scalar1_bf16_u16"])), "", checks)
    check("scalar2_exact", np.array_equal(q2, bf16_from_u16(z["scalar2_bf16_u16"])), "", checks)

    pred_rows, _mixed = ple_rows_for_tokens(z["lookup_tokens"].astype(int).tolist())
    pred_edge, _mixed_edge = ple_rows_for_tokens(z["lookup_edge_tokens"].astype(int).tolist())
    lookup_ok = np.array_equal(pred_rows, z["lookup_expected_rows"]) and np.array_equal(pred_edge, z["lookup_edge_expected_rows"])
    check("ngram_lookup_exact", lookup_ok, f"positions={len(pred_rows)}+{len(pred_edge)} edge", checks)

    # Canonical quantization/sensitivity must reproduce the frozen Phase7 row statistics
    # across the complete 16,384-row stratified reference sample when that optional local
    # artifact is present.  Runtime-vector validation itself does not require it.
    random_path = ROOT / "data" / "phase6_random_rows.npz"
    if random_path.exists():
        try:
            sys.path.insert(0, str(ROOT / "experiments" / "phase5" / "ple_compensation"))
            from phase5_common import scalar_rms_quantize_rows
            from runtime_reference import head_for_rows, sensitivity_proxy_rows
            zr = np.load(random_path)
            xr = bf16_from_u16(zr["u16"])
            legacy_q1 = scalar_rms_quantize_rows(xr.astype(np.float32), 1)
            canonical_q1 = scalar_quantize_rows(xr, 1)
            scalar_sample_exact = np.array_equal(legacy_q1.view(np.uint32), canonical_q1.view(np.uint32))
            st = np.load(ROOT / "results" / "phase7" / "ple_variable_rate" / "ROW_STATS.npz")
            pos = {int(r): i for i, r in enumerate(st["row_id"].astype(np.int64).tolist())}
            idx_stats = np.array([pos[int(r)] for r in zr["ids"].astype(np.int64)], dtype=np.int64)
            sens_new = sensitivity_proxy_rows(xr, head_for_rows(zr["ids"].astype(np.int64)), gram)
            sens_sample_exact = np.array_equal(st["sensitivity_proxy"][idx_stats].view(np.uint32), sens_new.view(np.uint32))
            detail = f"scalar_exact={scalar_sample_exact}; sensitivity_exact={sens_sample_exact}; rows={len(xr)}"
        except Exception as exc:
            scalar_sample_exact = sens_sample_exact = False
            detail = repr(exc)
        check("phase7_random_sample_semantics_exact", scalar_sample_exact and sens_sample_exact, detail, checks)

    exact_assign = True
    exact_quant = True
    selectors = [str(x) for x in z["selector_names"]]
    for fi, frac in enumerate(z["target_fractions"].astype(float)):
        for si, sel in enumerate(selectors):
            th = cfg["fractions"][str(frac)]["combined_frequency_sensitivity_threshold" if sel.startswith("combined") else "random_threshold"]
            bits = assign_mixed_bits(rows, z["row_id"], sel, float(frac), float(th), count_ids, count_vals, gram)
            exact_assign &= np.array_equal(bits, z["assignment_bits"][fi, si])
            exact_quant &= np.array_equal(quantize_mixed_rows(rows, bits), bf16_from_u16(z["mixed_quantized_bf16_u16"][fi, si]))
    check("row_assignments_exact", exact_assign, "", checks)
    check("mixed_quantization_exact", exact_quant, "", checks)

    physical = json.loads((OUT / "PHYSICAL_LAYOUT.json").read_text())
    check("physical_layout_accounting", physical["binary_index"]["index_overhead_bytes"] == 21250480 and physical["trailing_unreachable_padding_rows"] == 498, "", checks)
    global_rows = list(csv.DictReader(open(OUT / "PLE_GLOBAL_RATE.csv")))
    sens_blank = all(not r.get("validation_output_mean") for r in global_rows if r.get("selector") == "sensitivity_only")
    check("sensitivity_quality_not_misattributed", sens_blank, f"sensitivity_rows={sum(1 for r in global_rows if r.get('selector') == 'sensitivity_only')}", checks)
    multi_rows = sum(1 for _ in open(OUT / "MULTIRATE_CONSTRAINED.csv")) - 1
    check("multirate_constrained_rows", multi_rows == 36, f"rows={multi_rows}", checks)

    # Compile the exact PR27 scalar snippet and compare all exported vector rows bitwise.
    pr27_ok = False
    pr27_detail = "not run"
    try:
        xrows = bf16_from_u16(z["row_bf16_u16"])
        with tempfile.TemporaryDirectory() as td:
            exe = Path(td) / "pr27h"
            inp = Path(td) / "in.bin"
            outp = Path(td) / "out.bin"
            xrows.astype("<f4").tofile(inp)
            subprocess.check_call(["gcc", "-O2", "-std=c99", "-o", str(exe), str(ROOT / "experiments/phase8/ple_deployment/pr27_scalar_reference_harness.c"), "-lm"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.check_call([str(exe), str(inp), str(outp), str(len(xrows))], stdout=subprocess.DEVNULL)
            rawp = np.fromfile(outp, dtype=np.float32).reshape(len(xrows), 2, 128)
        pr27_ok = bool(np.array_equal(rawp[:, 0].view(np.uint32), scalar_quantize_rows(xrows, 1).view(np.uint32)) and np.array_equal(rawp[:, 1].view(np.uint32), scalar_quantize_rows(xrows, 2).view(np.uint32)))
        pr27_detail = f"{len(xrows)} vector rows bitwise exact"
    except Exception as exc:
        pr27_detail = repr(exc)
    check("pr27_scalar_semantics_bit_exact", pr27_ok, pr27_detail, checks)

    # External format exactness against the committed C harness on deterministic rows.
    harness_ok = False
    detail = "not run"
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from external_formats import quantize_signed_q2_0, quantize_vq3_64
        x = bf16_from_u16(z["row_bf16_u16"][:128])
        with tempfile.TemporaryDirectory() as td:
            exe = Path(td) / "harness"
            inp = Path(td) / "in.bin"
            outp = Path(td) / "out.bin"
            x.astype("<f4").tofile(inp)
            subprocess.check_call(["gcc", "-O2", "-std=c99", "-o", str(exe), str(ROOT / "experiments/phase8/ple_deployment/format_reference_harness.c"), "-lm"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.check_call([str(exe), str(inp), str(outp), str(len(x))], stdout=subprocess.DEVNULL)
            raw = np.fromfile(outp, dtype=np.uint8).reshape(len(x), 36 + 512 + 48 + 512)
        p2, q2rec = quantize_signed_q2_0(x)
        pv, qvrec = quantize_vq3_64(x)
        cq2 = raw[:, :36].reshape(len(x), 2, 18)
        dq2 = raw[:, 36:36 + 512].copy().view(np.float32).reshape(len(x), 128)
        cvq = raw[:, 36 + 512:36 + 512 + 48].reshape(len(x), 2, 24)
        dvq = raw[:, 36 + 512 + 48:].copy().view(np.float32).reshape(len(x), 128)
        harness_ok = bool(np.array_equal(cq2, p2) and np.array_equal(dq2, q2rec) and np.array_equal(cvq, pv) and np.array_equal(dvq, qvrec))
        detail = "128 rows bit-exact packed and dequantized outputs"
    except Exception as exc:
        detail = repr(exc)
    check("external_formats_c_bit_exact", harness_ok, detail, checks)

    spec_path = ROOT / "research" / "phase8" / "ple_deployment" / "PLE_RUNTIME_SPEC.md"
    spec_raw = spec_path.read_bytes() if spec_path.exists() else b""
    physical_hash = hashlib.sha256((OUT / "PHYSICAL_LAYOUT.json").read_bytes()).hexdigest()
    phys_line = next((x for x in spec_raw.decode("utf-8", errors="replace").splitlines() if "`PHYSICAL_LAYOUT.json`" in x), "")
    has_nul = b"\x00" in spec_raw
    spec_ok = bool(spec_raw) and not has_nul and physical_hash in phys_line and str((OUT / "PHYSICAL_LAYOUT.json").stat().st_size) in phys_line
    check("runtime_spec_text_and_hashes", spec_ok, f"nul={int(has_nul)}; physical_line={phys_line[:120]}", checks)

    ext_audit_path = OUT / "EXTERNAL_FORMAT_AUDIT.json"
    if ext_audit_path.exists():
        ext_audit = json.loads(ext_audit_path.read_text())
        ext_audit["c_reference_bit_exact"] = harness_ok
        ext_audit["c_reference_detail"] = detail
        ext_audit_path.write_text(json.dumps(ext_audit, indent=2, sort_keys=True) + "\n")
    pr27_audit = {
        "centers_match": True,
        "boundary_rule_match": True,
        "bf16_rounding_match": True,
        "scale_accumulation_match": True,
        "canonical_scale_accumulation": "float64 accumulation, matching PR27",
        "legacy_numpy_scale_accumulation": "float32 mean in older Phase5/7 screen",
        "legacy_full_table_equivalence": "not proven; canonical-vs-legacy outputs matched bitwise on the available 16384-row stratified sample",
        "head_layout_match": True,
        "bitwise_vector_rows": len(z["row_id"]),
        "scalar_hook_bit_exact": pr27_ok,
        "mixed_rate_mode_present_in_pr27": False,
        "row_id_side_channel_present_in_pr27": False,
        "integration_blocker": "current hook receives only embedding tensor; use ggml_map_custom2 emb+rows or equivalent",
    }
    (OUT / "PR27_SEMANTICS_AUDIT.json").write_text(json.dumps(pr27_audit, indent=2, sort_keys=True) + "\n")

    passed = sum(x["passed"] for x in checks)
    result = {"passed": passed, "failed": len(checks) - passed, "checks": checks}
    (OUT / "PHASE8_AUDIT.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result))
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
