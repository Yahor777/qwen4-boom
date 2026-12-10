#!/usr/bin/env python3
"""Structural and numerical validator for Phase10 direct value-metric coding artifacts."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
RESEARCH = ROOT / "research" / "phase10" / "value_metric_ple"
GENERATED = ROOT / "results" / "phase10" / "value_metric_ple"
DATA_ROOT = RESEARCH
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "experiments" / "phase5" / "ple_compensation"))

from phase5_common import bf16_round_np  # noqa: E402
from phase10_common import unpack_signs  # noqa: E402


def fail(msg: str) -> None:
    raise AssertionError(msg)


def csvrows(name: str) -> list[dict]:
    with (DATA_ROOT / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def weighted(rows: list[dict], variant: str, split: str, field: str) -> float:
    num = 0.0
    den = 0.0
    for r in rows:
        if r["variant"] == variant and r["split"] == split:
            n = float(r["rows"])
            num += n * float(r[field])
            den += n
    if den == 0:
        fail(f"missing weighted rows {variant}/{split}")
    return num / den


def bf16_from_bits(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)


def metric_output(rows: list[dict], variant: str, metric: str = "output_rel", split: str = "validation", domain: str = "all", stratum: str = "all") -> dict:
    out = [r for r in rows if r["variant"] == variant and r["metric"] == metric and r["split"] == split and r["domain"] == domain and r["stratum"] == stratum]
    if len(out) != 1:
        fail(f"missing functional row {variant}/{metric}/{split}/{domain}/{stratum}")
    return out[0]


def main() -> None:
    checks = []
    def ok(name: str) -> None:
        checks.append(name)
        print(f"ok {len(checks):02d}: {name}")

    global DATA_ROOT
    generated_required = [
        "BINARY_METRIC_OPTIMIZATION.csv", "SCALE_CODEBOOK_OPTIMA.csv",
        "METRIC_VECTOR_CODEBOOKS.csv", "CROSS_HEAD_ERROR_DECOMPOSITION.csv",
        "CROSS_HEAD_COORDINATION_ORACLE.csv", "VECTOR_CONVERGENCE_DIAGNOSTIC.csv", "VALUE_FUNCTIONAL_PARETO.csv",
        "PHYSICAL_LAYOUT.json", "EXACT_CODEC_TEST_VECTORS.npz", "EXACT_CODEC_TEST_VECTORS.sha256.json",
        "BINARY_OPTIMIZATION_AUDIT.json", "METRIC_VECTOR_AUDIT.json", "JOINT_DISCRETE_ROW_METRICS.csv",
    ]
    # In a reproduction run the validator must validate newly generated outputs, not only the
    # committed research copies.  A partial results tree is an error; a clean committed checkout
    # without results validates the committed artifacts.
    if GENERATED.exists():
        missing_generated = [x for x in generated_required if not (GENERATED / x).exists()]
        if missing_generated:
            fail(f"incomplete regenerated results; missing: {missing_generated}")
        DATA_ROOT = GENERATED
    research_required = [
        "PLAN.md", "AGENT4_HANDOFF.md", "DECISION.md", "REPRODUCE.md",
        "EXACT_CODEC_TEST_VECTORS", "EXACT_CODEC_TEST_VECTORS.npz",
    ]
    missing = [x for x in research_required if not (RESEARCH / x).exists()]
    missing += [x for x in generated_required if not (DATA_ROOT / x).exists()]
    if missing:
        fail(f"missing deliverables: {missing}")
    ok(f"required deliverables exist (data source: {'regenerated results' if DATA_ROOT == GENERATED else 'committed research'})")

    layout = json.loads((DATA_ROOT / "PHYSICAL_LAYOUT.json").read_text())
    n = 160_003_584
    if layout["total_rows"] != n or layout["payload_bytes_per_row"] != 17:
        fail("layout row/payload constants mismatch")
    if layout["binary_sign_scale_layout"]["total_bytes"] != 17 * n + 8256:
        fail("binary physical byte arithmetic mismatch")
    if layout["pvq_b8_k256_layout"]["total_bytes"] != 17 * n + 1_056_832:
        fail("pvq physical byte arithmetic mismatch")
    if layout["pvq_b8_k256_layout"]["total_decimal_gb"] >= 2.9:
        fail("pvq layout exceeds provisional decimal-GB budget")
    ok("exact physical byte accounting")

    audit = json.loads((DATA_ROOT / "BINARY_OPTIMIZATION_AUDIT.json").read_text())
    if audit["duplicate_value_mismatches"] != 0:
        fail("duplicate row mismatch")
    if max(x["max_abs_error"] for x in audit["coordinate_update_bruteforce"]) > 1e-12:
        fail("coordinate update brute-force abs error too large")
    if "local" not in audit["optimality_warning"]:
        fail("missing local-optimality warning")
    ok("binary coordinate update brute-force audit")

    binary = csvrows("BINARY_METRIC_OPTIMIZATION.csv")
    b2u = weighted(binary, "B2_euclidean_sign_scale_index", "validation_unseen_in_calibration", "value_rel_l2_mean")
    eu = weighted(binary, "E_value_metric_cd_signs_metric_scale_index", "validation_unseen_in_calibration", "value_rel_l2_mean")
    bin_red = 1.0 - eu / b2u
    if not (0.015 < bin_red < 0.04):
        fail(f"unexpected binary unseen reduction {bin_red}")
    if bin_red >= 0.20:
        fail("binary gate unexpectedly passed; investigate leakage or stale artifact")
    ok("binary equal-byte small-gain/failed-gate comparison")

    vector = csvrows("METRIC_VECTOR_CODEBOOKS.csv")
    vu = weighted(vector, "pvq_b8_k256_exact_fullgram", "validation_unseen_in_calibration", "value_rel_l2_mean")
    va = weighted(vector, "pvq_b8_k256_exact_fullgram", "all_unique", "value_rel_l2_mean")
    vred_u = 1.0 - vu / b2u
    if not (0.03 < vred_u < 0.10):
        fail(f"unexpected pvq unseen row reduction {vred_u}")
    if va >= vu:
        fail("pvq all-unique error not lower than unseen; check calibration-coverage diagnostic")
    meta = next(float(r["shared_metadata_bytes"]) for r in vector if r["variant"] == "pvq_b8_k256_exact_fullgram")
    if meta != 1_056_832.0:
        fail("pvq shared metadata mismatch")
    ok("vector codebook equal-byte/generalization accounting")

    pareto = csvrows("VALUE_FUNCTIONAL_PARETO.csv")
    b2out = float(metric_output(pareto, "B2_euclidean_sign_scale_index")["mean"])
    vout = float(metric_output(pareto, "V_pvq_b8_k256_exact_fullgram_scale_index")["mean"])
    fout = float(metric_output(pareto, "F_selected_discrete")["mean"])
    eout = float(metric_output(pareto, "E_value_metric_cd_signs_metric_scale_index")["mean"])
    vred = 1.0 - vout / b2out
    if not (0.09 < vred < 0.20):
        fail(f"unexpected pvq output reduction {vred}")
    if not (0.0 < 1.0 - fout / b2out < 0.10):
        fail("unexpected joint discrete output effect")
    if eout <= b2out:
        fail("pure binary metric output no longer worsens; investigate changed artifact")
    ok("functional Pareto failed-20-percent-gate comparisons")

    unseen_b2 = float(metric_output(pareto, "B2_euclidean_sign_scale_index", stratum="majority_unseen")["mean"])
    unseen_v = float(metric_output(pareto, "V_pvq_b8_k256_exact_fullgram_scale_index", stratum="majority_unseen")["mean"])
    if not (0.04 < 1.0 - unseen_v / unseen_b2 < 0.15):
        fail("unexpected pvq majority-unseen output effect")
    worst = {}
    for r in pareto:
        if r["metric"] == "output_rel" and r["split"] == "validation" and r["stratum"] == "all" and r["domain"] != "all":
            worst.setdefault(r["variant"], []).append(float(r["mean"]))
    if max(worst["V_pvq_b8_k256_exact_fullgram_scale_index"]) >= max(worst["B2_euclidean_sign_scale_index"]):
        fail("pvq worst-domain mean not improved")
    ok("majority-unseen and worst-domain validation strata")

    cross = csvrows("CROSS_HEAD_ERROR_DECOMPOSITION.csv")
    eval_rows = [r for r in cross if r["variant"] == "E_value_metric_cd_signs_metric_scale_index" and r["split"] == "validation"]
    if len(eval_rows) != 1 or float(eval_rows[0]["cross_term_energy_mean"]) <= 0.0:
        fail("missing positive cross-term diagnostic")
    oracle = csvrows("CROSS_HEAD_COORDINATION_ORACLE.csv")
    if int(oracle[0]["rows_with_negative_first_flip_delta"]) != 0:
        fail("unexpected complement-oracle benefit")
    ok("cross-head decomposition and complement coordination closure")

    conv = csvrows("VECTOR_CONVERGENCE_DIAGNOSTIC.csv")
    agg = {int(r["sweep"]): r for r in conv if r["head"] == "all_weighted"}
    if len(agg) != 6:
        fail("missing six-sweep vector convergence aggregate")
    e2 = float(agg[2]["value_rel_l2_mean"])
    e6 = float(agg[6]["value_rel_l2_mean"])
    if not (0.0 < 1.0 - e6 / e2 < 0.002):
        fail("vector convergence improvement outside expected small range")
    if int(agg[6]["accepted_block_changes"]) > 100:
        fail("vector coordinate search not near fixed point by sweep six")
    ok("PVQ coordinate-search convergence diagnostic")

    scales = csvrows("SCALE_CODEBOOK_OPTIMA.csv")
    if len(scales) != 48:
        fail("unexpected scale codebook row count")
    means = [float(r["mean_scale_rel_error"]) for r in scales if r["codebook"] == "metric_fit_log256"]
    if not means or max(means) > 0.003:
        fail("metric scale mean error outside expected range")
    ok("scale codebook fitting diagnostics")

    if (DATA_ROOT / "PR34_INDEPENDENT_DIAGNOSTICS.csv").exists():
        pr34 = csvrows("PR34_INDEPENDENT_DIAGNOSTICS.csv")
        agg = [r for r in pr34 if r["domain"] == "all"]
        if len(agg) != 16:
            fail("PR34 diagnostic does not cover all heads")
        red = 1.0 - sum(float(r["metric_pvq_b8_k256_value_rel_mean"]) for r in agg) / sum(float(r["scalar1_value_rel_mean"]) for r in agg)
        if not (0.04 < red < 0.15):
            fail(f"unexpected PR34 pvq diagnostic reduction {red}")
        ok("PR34 independent reduced-precision diagnostic")
    else:
        ok("PR34 diagnostic absent in this data source (optional capture unavailable)")

    vec_path = DATA_ROOT / "EXACT_CODEC_TEST_VECTORS.npz"
    digest = hashlib.sha256(vec_path.read_bytes()).hexdigest()
    recorded = json.loads((DATA_ROOT / "EXACT_CODEC_TEST_VECTORS.sha256.json").read_text())["sha256"]
    if digest != recorded:
        fail("test vector artifact sha256 mismatch")
    vz = np.load(vec_path)
    if len(vz["row_id"]) != 128 or len(set(vz["head"].tolist())) != 16:
        fail("test vector coverage mismatch")
    ok("test-vector artifact hash and coverage")

    signs = unpack_signs(vz["binary_metric_signs_packed"])
    cb = bf16_from_bits(vz["binary_metric_scale_codebooks_bf16_bits"])
    got = np.zeros((128, 128), dtype=np.float32)
    for i, h in enumerate(vz["head"]):
        sc = cb[int(h), int(vz["binary_metric_scale_index"][i])]
        got[i] = bf16_round_np(sc * signs[i].astype(np.float32))
    got_bits = (got.view(np.uint32) >> 16).astype(np.uint16)
    if not np.array_equal(got_bits, vz["binary_metric_decoded_bf16_bits"]):
        fail("binary metric decode roundtrip mismatch")
    ok("binary metric exact decode roundtrip")

    jsigns = unpack_signs(vz["joint_lambda_0p1_signs_packed"])
    jcb = bf16_from_bits(vz["joint_lambda_0p1_scale_codebooks_bf16_bits"])
    jgot = np.zeros_like(got)
    for i, h in enumerate(vz["head"]):
        sc = jcb[int(h), int(vz["joint_lambda_0p1_scale_index"][i])]
        jgot[i] = bf16_round_np(sc * jsigns[i].astype(np.float32))
    if not np.array_equal((jgot.view(np.uint32) >> 16).astype(np.uint16), vz["joint_lambda_0p1_decoded_bf16_bits"]):
        fail("joint discrete decode roundtrip mismatch")
    ok("joint value+key exact decode roundtrip")

    vshape = bf16_from_bits(vz["pvq_b8_k256_shape_codebooks_bf16_bits"])
    vscalecb = bf16_from_bits(vz["pvq_b8_k256_scale_codebooks_bf16_bits"])
    vgot = np.zeros_like(got)
    for i, h in enumerate(vz["head"]):
        shape = np.concatenate([vshape[int(h), b, int(vz["pvq_b8_k256_block_indices"][i, b]), :] for b in range(16)])
        sc = vscalecb[int(h), int(vz["pvq_b8_k256_scale_index"][i])]
        vgot[i] = bf16_round_np(sc * shape)
    if not np.array_equal((vgot.view(np.uint32) >> 16).astype(np.uint16), vz["pvq_b8_k256_decoded_bf16_bits"]):
        fail("pvq decode roundtrip mismatch")
    ok("PVQ block8/K256 exact decode roundtrip")

    decision = (RESEARCH / "DECISION.md").read_text(encoding="utf-8")
    handoff = (RESEARCH / "AGENT4_HANDOFF.md").read_text(encoding="utf-8")
    for phrase in ["NO-GO", "INCONCLUSIVE/BLOCKED", "NOT MEASURED", "20%"]:
        if phrase not in decision:
            fail(f"DECISION missing {phrase}")
    if "quality GO request" in handoff and "not a quality GO request" not in handoff:
        fail("ambiguous Agent4 quality-GO wording")
    if "KLD/PPL не измерялись" not in decision:
        fail("missing explicit no-KLD boundary")
    ok("decision evidence boundaries and no quality-GO claim")

    print(json.dumps({"event": "phase10_validation_passed", "checks": len(checks)}))


if __name__ == "__main__":
    main()
