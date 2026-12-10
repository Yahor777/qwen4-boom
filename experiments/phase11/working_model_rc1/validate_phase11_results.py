#!/usr/bin/env python3
"""Independent structural and exact-vector validation for Phase11 deliverables."""
from __future__ import annotations

import csv
import json
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase11_common import RESEARCH, sha256_file  # noqa: E402

REQUIRED = [
    "PLE_CANDIDATE.json",
    "PLE_RC1_BOUNDED_SPARSE.bin",
    "PLE_RC1_BOUNDED_SPARSE.sha256.json",
    "PLE_RC1_TEST_VECTORS.npz",
    "PLE_RC1_CODEBOOKS_BF16.npz",
    "PLE_PARETO.csv",
    "HEAD_CAUSAL.csv",
    "PHYSICAL_BYTE_LEDGER.json",
    "FORMAT_SPEC.md",
    "HANDOFF.md",
    "DECISION.md",
    "REPRODUCE.md",
    "SOURCE_HASHES.json",
    "ADAPTER_RESULTS.csv",
    "ADAPTIVE_LAYOUTS.json",
    "FUNCTIONAL_ADAPTER_BF16.npz",
    "PVQ_ENCODING_GRAM_BLOCKS.npz",
    "STREAMING_ENCODER_BENCH.json",
    "HEAD_CAUSAL_SUMMARY.json",
    "RC1_CONTRACT_STATUS.json",
]


def bf16_from_bits(x: np.ndarray) -> np.ndarray:
    return (np.asarray(x, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def bf16_round(x: np.ndarray) -> np.ndarray:
    x = np.ascontiguousarray(x, dtype=np.float32)
    bits = x.view(np.uint32)
    rounding_bias = ((bits >> 16) & 1) + 0x7FFF
    return (((bits + rounding_bias) >> 16).astype(np.uint32) << 16).view(np.float32)


def unpack_bits_independent(raw: bytes, count: int, bits: int) -> np.ndarray:
    out = np.zeros(count, dtype=np.uint8)
    for pos in range(count):
        val = 0
        bitpos = pos * bits
        for bit in range(bits):
            val |= ((raw[(bitpos + bit) // 8] >> ((bitpos + bit) % 8)) & 1) << bit
        out[pos] = val
    return out


def independent_decode_sparse_row(blob: bytes, manifest: dict, row_id: int) -> np.ndarray:
    count = int(manifest["row_count"])
    directory_offset = int(manifest["directory_offset"])
    payload_offset = int(manifest["payload_offset"])
    ids = []
    entries = []
    for i in range(count):
        rid, off, ln = struct.unpack_from("<IQBxxx", blob, directory_offset + i * 16)
        ids.append(rid); entries.append((off, ln))
    try:
        pos = ids.index(row_id)
    except ValueError as exc:
        raise KeyError(row_id) from exc
    h = int(np.searchsorted(np.array(manifest["head_offsets"], dtype=np.int64), row_id, side="right") - 1)
    cfg_id = int(manifest["head_config_ids"][h])
    cfg = manifest["configs"][str(cfg_id)]
    off, ln = entries[pos]
    payload = blob[payload_offset + off:payload_offset + off + ln]
    if len(payload) != int(cfg["payload"]):
        raise AssertionError("payload length mismatch")
    nb = 128 // int(cfg["block"])
    assignment = unpack_bits_independent(payload[:-1], nb, int(cfg["index_bits"])) if int(cfg["index_bits"]) != 8 else np.frombuffer(payload[:-1], dtype=np.uint8).copy()
    scale_idx = payload[-1]
    meta_start = 4096 + int(manifest["metadata_offsets"][h])
    scale_bits = np.frombuffer(blob[meta_start:meta_start + 512], dtype="<u2")
    shape_count = nb * int(cfg["k"]) * int(cfg["block"])
    shape_bits = np.frombuffer(blob[meta_start + 512:meta_start + 512 + shape_count * 2], dtype="<u2").reshape(nb, int(cfg["k"]), int(cfg["block"]))
    shape = np.zeros(128, dtype=np.float32)
    for b in range(nb):
        sl = slice(b * int(cfg["block"]), (b + 1) * int(cfg["block"]))
        shape[sl] = bf16_from_bits(shape_bits[b, assignment[b]])
    scale = float(bf16_from_bits(np.array([scale_bits[scale_idx]], dtype=np.uint16))[0])
    return bf16_round(np.float32(scale) * shape.astype(np.float32))


def main() -> None:
    checks = []
    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, bool(ok), detail))
        if not ok:
            raise AssertionError(f"{name}: {detail}")

    for name in REQUIRED:
        check(f"required:{name}", (RESEARCH / name).exists())

    source_hashes = json.loads((RESEARCH / "SOURCE_HASHES.json").read_text())
    for name, sha in source_hashes["artifacts"].items():
        check(f"artifact_sha256:{name}", sha256_file(RESEARCH / name) == sha)

    blob = (RESEARCH / "PLE_RC1_BOUNDED_SPARSE.bin").read_bytes()
    magic, version, header_bytes, valid_end, metadata_offset, directory_offset, payload_offset, file_size, manifest_len = struct.unpack_from("<8sIIQQQQQQ", blob, 0)
    check("sparse_header", magic == b"PLERC1\0\0" and version == 1 and header_bytes == 4096 and file_size == len(blob) and valid_end == 160003086)
    manifest = json.loads(blob[128:128 + manifest_len].decode("ascii"))
    check("sparse_manifest", manifest["format"] == "PLE_RC1_SPARSE_BOUNDED" and manifest["row_count"] == 43024)
    audit = json.loads((RESEARCH / "PLE_RC1_PACK_AUDIT.json").read_text())
    check("pack_decode_mismatches_zero", audit["container_decode_mismatches"] == 0)
    check("pack_selected_candidate", audit["selected_candidate"] == "uniform_pvq17")

    vectors = np.load(RESEARCH / "PLE_RC1_TEST_VECTORS.npz")
    check("test_vector_count", len(vectors["row_id"]) == 128)
    mismatches = 0
    for i, rid in enumerate(vectors["row_id"].astype(int)):
        got = independent_decode_sparse_row(blob, manifest, rid)
        got_bits = (got.view(np.uint32) >> 16).astype(np.uint16)
        mismatches += int(not np.array_equal(got_bits, vectors["decoded_bf16_bits"][i]))
    check("independent_test_vector_decode", mismatches == 0, f"mismatches={mismatches}")

    contract_vectors_path = ROOT / "research" / "phase10" / "value_metric_ple" / "EXACT_CODEC_TEST_VECTORS.npz"
    check("agent1_contract_conformance_vectors_sha256", sha256_file(contract_vectors_path) == "9260006903893493838c909a8c158b1deb279170d6cbc1992572c35fab590088")
    contract_vectors = np.load(contract_vectors_path)
    contract_mismatches = 0
    for i, rid in enumerate(contract_vectors["row_id"].astype(int)):
        got = independent_decode_sparse_row(blob, manifest, rid)
        got_bits = (got.view(np.uint32) >> 16).astype(np.uint16)
        contract_mismatches += int(not np.array_equal(got_bits, contract_vectors["pvq_b8_k256_decoded_bf16_bits"][i]))
    check("agent1_contract_pvq_conformance", contract_mismatches == 0, f"mismatches={contract_mismatches}")

    ledger = json.loads((RESEARCH / "PHYSICAL_BYTE_LEDGER.json").read_text())
    check("ledger_uniform_exact_bytes", ledger["direct_layouts"]["uniform_pvq17"]["total_bytes_exact_logical_direct_layout"] == 2721198080)
    check("ledger_sparse_bytes_exact", ledger["bounded_sparse_packed_artifact"]["bytes"] == (RESEARCH / "PLE_RC1_BOUNDED_SPARSE.bin").stat().st_size)
    check("ledger_global_fits_but_not_quality", ledger["complete_model_projection_with_rc1_contract_components"]["uniform_pvq17_direct"]["fits_decimal_10gb"] is True and ledger["complete_model_projection_with_rc1_contract_components"]["uniform_pvq17_direct"]["quality_status"] == "NOT_QUALITY_APPROVED")
    check("rc1_contract_pinned", ledger["rc1_contract_reference"]["sha256"] == "8ab3c1b9bc5f29bc48f61fad5be006ae4c32053325d6447bd1037701fff9fec5")

    candidate = json.loads((RESEARCH / "PLE_CANDIDATE.json").read_text())
    check("candidate_status_no_quality_go", candidate["status"] == "ENGINEERING_FORMAT_GO__QUALITY_NO_GO" and candidate["quality_approved"] is False and candidate["production_inference_ready"] is False)
    check("candidate_metrics", abs(candidate["validation_output"]["mean"] - 0.37395291275294895) < 1e-12 and abs(candidate["validation_majority_unseen_output"]["mean"] - 0.39828688821192254) < 1e-12)

    pareto = list(csv.DictReader((RESEARCH / "PLE_PARETO.csv").open()))
    def row(cand):
        hits = [r for r in pareto if r["candidate"] == cand and r["split"] == "validation" and r["domain"] == "all" and r["stratum"] == "all" and r["metric"] == "output_rel"]
        assert len(hits) == 1
        return float(hits[0]["mean"])
    uniform_rows = [r for r in pareto if r["candidate"] == "uniform_pvq17" and r["split"] == "validation" and r["domain"] == "all" and r["stratum"] == "all" and r["metric"] == "output_rel"]
    check("pareto_exact_direct_bytes", len(uniform_rows) == 1 and int(uniform_rows[0]["total_bytes"]) == 2721198080 and int(uniform_rows[0]["nominal_total_bytes_unaligned"]) == 2721109294)
    check("pareto_ordering", row("uniform_pvq17") < row("causal_eq17") < row("reverse_causal_eq17"))
    check("pareto_small13_causal_gain", row("causal_small13_p8") < row("uniform_pvq13") < row("reverse_causal_small13"))
    check("pareto_h33_still_nonexact", row("diagnostic_uniform_h33_overbudget") > 0.20)

    adaptive = json.loads((RESEARCH / "ADAPTIVE_LAYOUTS.json").read_text())
    layout_reconciles = all(
        int(lay["header_bytes"]) + int(lay["metadata_bytes_including_alignment"]) + int(lay["payload_bytes_including_alignment"]) == int(lay["total_bytes"])
        for lay in adaptive["layouts"].values()
    )
    check("adaptive_layout_totals_reconcile", layout_reconciles)

    causal_summary = json.loads((RESEARCH / "HEAD_CAUSAL_SUMMARY.json").read_text())
    check("causal_summary_deterministic", "wall_time_s" not in causal_summary)
    causal = list(csv.DictReader((RESEARCH / "HEAD_CAUSAL.csv").open()))
    types = {r["subject_type"] for r in causal}
    check("causal_coverage", {"component", "group_mean", "group_zero", "head_mean", "head_zero", "pair_zero_interaction"}.issubset(types))
    check("causal_pair_count", sum(1 for r in causal if r["subject_type"] == "pair_zero_interaction" and r["split"] == "validation" and r["domain"] == "all" and r["stratum"] == "all") == 120)

    adapters = list(csv.DictReader((RESEARCH / "ADAPTER_RESULTS.csv").open()))
    a = [r for r in adapters if r["candidate"] == "uniform_pvq17" and r["adapter"] == "e16" and r["split"] == "validation" and r["domain"] == "all" and r["stratum"] == "all"]
    anl = [r for r in adapters if r["candidate"] == "uniform_pvq17" and r["adapter"] == "e16_h8_xcur_nl" and r["split"] == "validation" and r["domain"] == "all" and r["stratum"] == "all"]
    check("adapter_linear_small_positive_but_insufficient", len(a) == 1 and 0.0 < float(a[0]["relative_reduction"]) < 0.05)
    check("adapter_nonlinear_overfits_negative", len(anl) == 1 and float(anl[0]["corrected_output_mean"]) > float(anl[0]["base_output_mean"]))

    bench = json.loads((RESEARCH / "STREAMING_ENCODER_BENCH.json").read_text())
    check("streaming_encoder_exact_bench", bench["exact_assignment_scale_mismatches"] == 0 and bench["best_rows_per_second"] > 1000)

    decision = (RESEARCH / "DECISION.md").read_text(encoding="utf-8")
    for phrase in ["QUALITY NO-GO", "INCONCLUSIVE/BLOCKED", "NOT_QUALITY_APPROVED", "не существует"]:
        check(f"decision_phrase:{phrase}", phrase in decision)

    print(json.dumps({"event": "phase11_validation_passed", "checks": len(checks)}, sort_keys=True))


if __name__ == "__main__":
    main()
