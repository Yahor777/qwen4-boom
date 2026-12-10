#!/usr/bin/env python3
"""Structural and numerical validator for Phase9 context-gated PLE artifacts."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_compact_scale_mixed import quantize_nested_bits_with_scales  # noqa: E402
from phase9_common import OUT, RESEARCH, sha256_file  # noqa: E402
from phase5_common import SCALAR_LLOYD_CENTERS  # noqa: E402


def fail(msg: str) -> None:
    raise AssertionError(msg)


def csvrows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    checks = []
    def ok(name: str) -> None:
        checks.append(name)
        print(f"ok {len(checks):02d}: {name}")

    required = [
        "PLAN.md", "PLE_OPERATOR_STRUCTURE.json", "KEY_VALUE_GATE_ABLATIONS.csv", "GATE_PREDICTABILITY.csv",
        "OPERATOR_SPECTRA.npz", "FUNCTIONAL_RATE_DISTORTION.csv", "SCALE_METADATA_PARETO.csv", "PHYSICAL_LAYOUT.json",
        "DEPLOYABLE_DECODER_SPEC.md", "AGENT4_HANDOFF.md", "DECISION.md", "REPRODUCE.md",
        "COMPACT_MIXED6_SELECTOR.json", "COMPACT_MIXED6_TEST_VECTORS.npz", "COMPACT_SCALE_CODEBOOKS_BF16.bin",
    ]
    missing = [x for x in required if not (RESEARCH / x).exists()]
    if missing:
        fail(f"missing deliverables: {missing}")
    ok("required deliverables exist")

    structure = json.loads((RESEARCH / "PLE_OPERATOR_STRUCTURE.json").read_text())
    if structure["exact_reproduction"]["max_output_abs_error"] != 0.0:
        fail("operator reproduction is not exact")
    if structure["config"]["physical_row_width"] != 128 or structure["config"]["heads_total"] != 16:
        fail("wrong row/head structure")
    ok("exact operator reproduction and shape metadata")

    spectra = np.load(RESEARCH / "OPERATOR_SPECTRA.npz")
    if spectra["context_joint_sv"].shape != (16, 128):
        fail("bad context joint spectrum shape")
    if float(np.mean([np.searchsorted(np.cumsum(s * s) / np.sum(s * s), 0.999) + 1 for s in spectra["context_joint_sv"]])) < 127.0:
        fail("context-joint rank999 unexpectedly low")
    cross = spectra["context_joint_crosshead_normalized_interaction"]
    if not np.allclose(np.diag(cross), 1.0, atol=2e-5):
        fail("normalized cross-head diagonal is not one")
    if float(np.max(cross)) > 1.0 + 2e-5 or float(np.min(cross)) < 0.0:
        fail("normalized cross-head interaction outside [0,1]")
    ok("operator spectra shape, strict rank, and normalized cross-head interaction")

    phys = json.loads((RESEARCH / "PHYSICAL_LAYOUT.json").read_text())
    if phys["exact_nominal_total_bytes"] != 2_894_923_104:
        fail("compact mixed6 total mismatch")
    n = 160_003_584
    n2 = int(round(n * 0.06))
    expect = 64 + 8192 + 20_000_448 + 1_250_032 + 17 * n + 16 * n2
    if expect != phys["exact_nominal_total_bytes"]:
        fail(f"layout arithmetic mismatch {expect}")
    ok("exact physical byte accounting arithmetic")

    if (RESEARCH / "COMPACT_SCALE_CODEBOOKS_BF16.bin").stat().st_size != 8192:
        fail("scale codebook size")
    artifacts = phys["artifacts"]
    for name, rec in artifacts.items():
        if sha256_file(RESEARCH / name) != rec["sha256"]:
            fail(f"hash mismatch {name}")
    ok("compact artifact sizes and SHA256")

    compact = csvrows(RESEARCH / "COMPACT_SCALE_MIXED.csv")
    freq = next(r for r in compact if r["representation"] == "compactscale_head_codebook256_mixed6_frequency_joint")
    rand = next(r for r in compact if r["representation"] == "compactscale_head_codebook256_mixed6_random")
    if float(freq["validation_mean_output_rel_l2"]) >= float(rand["validation_mean_output_rel_l2"]):
        fail("frequency compact candidate not better than random control")
    if float(freq["validation_majority_unseen_mean_output_rel_l2"]) >= float(rand["validation_majority_unseen_mean_output_rel_l2"]):
        fail("frequency compact candidate not better than random on unseen")
    for r in compact:
        if float(r["validation_p90_sequence_output_rel_l2"]) > float(r["validation_worst_sequence_output_rel_l2"]) + 1e-12:
            fail("compact sequence p90 exceeds worst sequence")
    ok("compact mixed6 candidate, controls, and sequence percentile consistency")

    scale = csvrows(RESEARCH / "SCALE_METADATA_PARETO.csv")
    base = next(r for r in scale if r["method"] == "bf16_scale_baseline")
    cb = next(r for r in scale if r["method"] == "per_head_log_codebook256")
    if abs(float(cb["output_rel_mean"]) - float(base["output_rel_mean"])) > 0.001:
        fail("scale codebook caused unexpected mean degradation")
    if float(cb["total_bytes_per_row"]) >= 18.0:
        fail("scale codebook does not save one byte/row")
    for r in scale:
        if int(r["row_error_count"]) != 16 * int(r["output_position_count"]):
            fail("scale row errors are not measured per physical row")
    ok("one-byte scale metadata Pareto and per-row error accounting")

    gates = csvrows(RESEARCH / "GATE_PREDICTABILITY.csv")
    s1v = next(r for r in gates if r.get("representation") == "scalar1" and r.get("split") == "validation")
    if float(s1v["gate_pre_pearson"]) < 0.99 or float(s1v["gate_top10_abs_overlap"]) < 0.9:
        fail("scalar1 gate preservation below expected measured range")
    boot = next(r for r in gates if r.get("representation") == "mixed7_combined" and not r.get("split"))
    if float(boot["bootstrap_output_ci95_high"]) <= float(boot["bootstrap_output_ci95_low"]):
        fail("invalid bootstrap interval")
    ok("split-aware gate predictability and bootstrap metadata")

    alloc = csvrows(RESEARCH / "KEY_VALUE_ALLOCATION.csv")
    dyn = next(r for r in alloc if r["representation"] == "dynamic7_exact_oracle")
    st = next(r for r in alloc if r["representation"] == "static7_frequency_joint")
    if float(dyn["validation_mean_output_rel_l2"]) < float(st["validation_mean_output_rel_l2"]):
        fail("unexpected dynamic oracle advantage; verify leakage")
    if abs(float(dyn["validation_upgraded_row_fraction_of_position_rows"]) - 0.0703125) > 1e-9:
        fail("dynamic position-row upgrade fraction is not the selected position fraction")
    ablations = csvrows(RESEARCH / "KEY_VALUE_GATE_ABLATIONS.csv")
    hconv = [float(r["conv_rel_mean"]) for r in ablations if r.get("component") == "H_D_oracle_exact_conv" and r.get("scope") == "sequence"]
    if not hconv or max(hconv) != 0.0:
        fail("exact-convolution oracle still reports convolution error")
    ok("context-gated dynamic diagnostic and exact-convolution oracle consistency")

    adapt = csvrows(RESEARCH / "ROBUST_ADAPTATION.csv")
    if len(adapt) < 10 or not any(r["method"] == "value_rank16_tailweighted" for r in adapt):
        fail("missing adaptation rows")
    ok("robust adaptation comparison rows")

    # Exact exported vector roundtrip.
    from export_compact_runtime import compact_scale, quantize_with_scale_index
    from runtime_reference import bf16_from_u16, bf16_u16, head_for_rows
    vz = np.load(RESEARCH / "COMPACT_MIXED6_TEST_VECTORS.npz")
    raw_cb = np.fromfile(RESEARCH / "COMPACT_SCALE_CODEBOOKS_BF16.bin", dtype="<u2")
    codebook = (raw_cb.astype(np.uint32) << 16).view(np.float32).reshape(16, 256)
    vrows = bf16_from_u16(vz["row_bf16_u16"].copy())
    vheads = head_for_rows(vz["row_id"].astype(np.int64))
    vsc, vidx = compact_scale(vrows, vheads, codebook)
    if not np.array_equal(vidx, vz["scale_index"]) or not np.array_equal(bf16_u16(vsc), vz["scale_bf16_u16"]):
        fail("exported compact scale vectors mismatch")
    for bit, key in ((1, "scalar1_compact_bf16_u16"), (2, "scalar2_compact_bf16_u16")):
        if not np.array_equal(bf16_u16(quantize_with_scale_index(vrows, vsc, bit)), vz[key]):
            fail(f"exported compact scalar{bit} vectors mismatch")
    ok("exported compact runtime vectors bitwise roundtrip")

    # Nested codec center fixed point check within BF16 output rounding.
    centers = SCALAR_LLOYD_CENTERS[2].astype(np.float32)
    x = centers.reshape(1, 4)
    sc = np.ones_like(x)
    q = quantize_nested_bits_with_scales(x, sc, 2)
    if float(np.max(np.abs(q - x))) > 0.003:
        fail("nested scalar2 codec does not reproduce centers within BF16 rounding")
    # Verify first-bitplane nesting by construction on random normalized values.
    rng = np.random.default_rng(0)
    z = rng.normal(size=(64, 128)).astype(np.float32)
    q1 = np.sign(quantize_nested_bits_with_scales(z, np.ones_like(z), 1) + 1e-30)
    q2s = np.sign(quantize_nested_bits_with_scales(z, np.ones_like(z), 2) + 1e-30)
    if not np.all(q1 == q2s):
        fail("nested scalar1/scalar2 sign bitplanes differ")
    ok("exact nested sign+magnitude codec semantics")

    decision = (RESEARCH / "DECISION.md").read_text(encoding="utf-8")
    for phrase in ["NO-GO", "INCONCLUSIVE/BLOCKED", "NOT MEASURED", "Next cheapest falsification"]:
        if phrase not in decision:
            fail(f"DECISION missing {phrase}")
    ok("decision evidence boundaries and final answers")

    print(json.dumps({"event": "phase9_validation_passed", "checks": len(checks)}))


if __name__ == "__main__":
    main()
