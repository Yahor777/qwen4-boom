#!/usr/bin/env python3
"""Export compact deterministic runtime handoff artifacts for GPU mixed-rate evaluation."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
import zipfile
from io import BytesIO
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "experiments" / "phase6" / "ple_sensitive_coding"))
sys.path.insert(0, str(ROOT / "experiments"))

from ngram_trace_analysis import PLE_HEAD_OFFSETS, PLE_HEAD_VOCAB_SIZES, PLE_MULTIPLIERS, PLE_EOS_TOKEN_ID, ple_rows_for_tokens  # noqa: E402
from runtime_reference import (  # noqa: E402
    HEADS,
    TOTAL_ROWS,
    VALID_ROW_END,
    WIDTH,
    assign_mixed_bits,
    bf16_from_u16,
    bf16_u16,
    combined_score,
    counts_for_rows,
    head_for_rows,
    quantize_mixed_rows,
    scalar_quantize_rows,
    scalar_scale,
    sensitivity_proxy_rows,
    splitmix64_raw,
)

OUT = ROOT / "results" / "phase8" / "ple_deployment"
P7 = ROOT / "results" / "phase7" / "ple_variable_rate"
TARGET_FRACTIONS = [0.07, 0.10, 0.20, 0.42]
SELECTORS = ["combined_frequency_sensitivity", "random"]



def savez_deterministic(path: Path, **arrays: np.ndarray) -> None:
    """Write an deterministic-order compressed npz with fixed ZIP metadata."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for name in sorted(arrays):
            bio = BytesIO()
            np.save(bio, arrays[name], allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            zf.writestr(info, bio.getvalue(), compresslevel=6)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_thresholds() -> dict[tuple[str, float], float]:
    out = {}
    with (P7 / "ALLOCATION_TRACE.csv").open() as f:
        for row in csv.DictReader(f):
            try:
                frac = float(row["target_fraction"])
            except ValueError:
                continue
            if row["selector"] in SELECTORS and frac in TARGET_FRACTIONS:
                out[(row["selector"], frac)] = float(row["threshold"])
    missing = [(s, f) for s in SELECTORS for f in TARGET_FRACTIONS if (s, f) not in out]
    if missing:
        raise RuntimeError(f"missing thresholds: {missing}")
    return out


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    stats = np.load(P7 / "ROW_STATS.npz")
    gram7 = np.load(P7 / "GRAM_BLOCKS.npz")
    gram = gram7["within_head_blocks"].astype(np.float32)
    thresholds = load_thresholds()

    # Sparse count table.  Row ids fit uint32; absent rows have count zero.
    stat_ids = stats["row_id"].astype(np.int64)
    stat_counts = stats["calibration_count"].astype(np.uint32)
    observed = stat_counts > 0
    count_ids32 = stat_ids[observed].astype(np.uint32)
    counts32 = stat_counts[observed].astype(np.uint32)
    order = np.argsort(count_ids32)
    count_ids32 = count_ids32[order]
    counts32 = counts32[order]
    counts_path = OUT / "CALIBRATION_COUNTS.npz"
    savez_deterministic(counts_path, row_id_u32=count_ids32, count_u32=counts32)
    # Flat little-endian binary for direct C++ runtime loading:
    # magic PLECNT1\0, uint64 entry_count, then row_id_u32,count_u32 pairs.
    with (OUT / "CALIBRATION_COUNTS.bin").open("wb") as f:
        f.write(b"PLECNT1\0")
        f.write(len(count_ids32).to_bytes(8, "little"))
        interleaved = np.empty(len(count_ids32) * 2, dtype="<u4")
        interleaved[0::2] = count_ids32.astype("<u4")
        interleaved[1::2] = counts32.astype("<u4")
        f.write(interleaved.tobytes(order="C"))
    count_ids64 = count_ids32.astype(np.int64)

    savez_deterministic(OUT / "RUNTIME_GRAM_BLOCKS.npz", within_head_blocks=gram)
    gram.astype("<f4").tofile(OUT / "RUNTIME_GRAM_BLOCKS.f32")

    # Row-level vectors are regenerated from a compact committed source artifact.  The
    # artifact preserves exact BF16 bits for 16 stratified random rows/head, top
    # calibration-frequency rows, validation-only rows, addressed boundary rows, and the
    # trailing physical padding row.  The large teacher cache is not needed here.
    source_path = OUT / "HANDOFF_SOURCE_ROWS.npz"
    if not source_path.exists():
        raise RuntimeError("missing compact HANDOFF_SOURCE_ROWS.npz; run export_handoff_source.py once from the Phase8 source workspace")
    sz = np.load(source_path)
    ids = sz["row_id"].astype(np.int64)
    u16 = sz["row_bf16_u16"].astype(np.uint16)
    padding_ids = sz["padding_row_id"].astype(np.int64)
    padding_u16 = sz["padding_row_bf16_u16"].astype(np.uint16)
    rows = bf16_from_u16(u16)
    heads = head_for_rows(ids)
    row_counts = counts_for_rows(ids, count_ids64, counts32)
    sens = sensitivity_proxy_rows(rows, heads, gram)
    cscore = combined_score(rows, ids, count_ids64, counts32, gram)
    q1 = scalar_quantize_rows(rows, 1)
    q2 = scalar_quantize_rows(rows, 2)

    assign = np.zeros((len(TARGET_FRACTIONS), len(SELECTORS), len(ids)), dtype=np.uint8)
    quants = np.zeros((len(TARGET_FRACTIONS), len(SELECTORS), len(ids), WIDTH), dtype=np.uint16)
    for fi, frac in enumerate(TARGET_FRACTIONS):
        for si, sel in enumerate(SELECTORS):
            bits = assign_mixed_bits(rows, ids, sel, frac, thresholds[(sel, frac)], count_ids64, counts32, gram)
            assign[fi, si] = bits
            quants[fi, si] = bf16_u16(quantize_mixed_rows(rows, bits))

    # Token-level vectors include exact n-gram row lookup inputs and concatenated outputs.
    nseq = 2
    token_ids = sz["lookup_tokens"].astype(np.int64)
    token_rows = sz["lookup_expected_rows"].astype(np.int64)
    token_row_ids = sz["token_row_ids"].astype(np.int64)
    token_emb = bf16_from_u16(sz["token_input_bf16_u16"].astype(np.uint16)).astype(np.float32)
    token_assign = np.zeros((len(TARGET_FRACTIONS), len(SELECTORS), nseq, HEADS), dtype=np.uint8)
    token_quant = np.zeros((len(TARGET_FRACTIONS), len(SELECTORS), nseq, HEADS, WIDTH), dtype=np.uint16)
    for fi, frac in enumerate(TARGET_FRACTIONS):
        for si, sel in enumerate(SELECTORS):
            for t in range(nseq):
                rr = token_emb[t]
                ids_t = token_row_ids[t]
                bits = assign_mixed_bits(rr, ids_t, sel, frac, thresholds[(sel, frac)], count_ids64, counts32, gram)
                token_assign[fi, si, t] = bits
                token_quant[fi, si, t] = bf16_u16(quantize_mixed_rows(rr, bits))

    edge_tokens = np.array([11, 97, PLE_EOS_TOKEN_ID, 523, 998, PLE_EOS_TOKEN_ID, PLE_EOS_TOKEN_ID, 42, 271, 867, 5309, 211388, 12, 6069, PLE_EOS_TOKEN_ID, 77], dtype=np.int64)
    edge_rows, _edge_mixed = ple_rows_for_tokens(edge_tokens.tolist())

    vec_path = OUT / "MIXED_RATE_TEST_VECTORS.npz"
    savez_deterministic(
        vec_path,
        row_id=ids,
        head=heads,
        row_bf16_u16=u16,
        calibration_count=row_counts.astype(np.uint32),
        splitmix64_raw=splitmix64_raw(ids),
        sensitivity_proxy=sens,
        combined_score=cscore.astype(np.float64),
        scalar1_scale_bf16_u16=bf16_u16(scalar_scale(rows).reshape(-1, 1)).reshape(-1),
        scalar2_scale_bf16_u16=bf16_u16(scalar_scale(rows).reshape(-1, 1)).reshape(-1),
        scalar1_bf16_u16=bf16_u16(q1),
        scalar2_bf16_u16=bf16_u16(q2),
        target_fractions=np.array(TARGET_FRACTIONS, dtype=np.float64),
        selector_names=np.array(SELECTORS),
        assignment_bits=assign,
        mixed_quantized_bf16_u16=quants,
        padding_row_id=padding_ids,
        padding_row_bf16_u16=padding_u16,
        lookup_tokens=token_ids,
        lookup_expected_rows=token_rows,
        lookup_edge_tokens=edge_tokens,
        lookup_edge_expected_rows=edge_rows.astype(np.int64),
        token_row_ids=token_row_ids,
        token_input_bf16_u16=bf16_u16(token_emb),
        token_assignment_bits=token_assign,
        token_mixed_quantized_bf16_u16=token_quant,
    )

    config = {
        "format_version": 1,
        "source_phase7_commit": "3b33ae56a1b7bf3fc8c47458c8be08515c690797",
        "model_revision": "e45bb9529f2e6c3f4c2c91984926a3e1619f296d",
        "total_rows": TOTAL_ROWS,
        "valid_row_end": VALID_ROW_END,
        "trailing_unaddressed_rows": TOTAL_ROWS - VALID_ROW_END,
        "width": WIDTH,
        "heads": HEADS,
        "head_offsets": PLE_HEAD_OFFSETS,
        "head_vocab_sizes": PLE_HEAD_VOCAB_SIZES,
        "ple_ngram": {"multipliers": PLE_MULTIPLIERS, "eos_token_id": PLE_EOS_TOKEN_ID, "bigram_heads": [0, 7], "trigram_heads": [8, 15]},
        "scalar_centers": {str(k): [float(x) for x in v] for k, v in __import__("runtime_reference").SCALAR_CENTERS.items()},
        "bf16_rounding": "round-to-nearest-even high 16 bits of IEEE754 float32",
        "scale_rule": "float64 products x_j*x_j accumulated left-to-right for j=0..127, divide by 128, sqrt, cast to float32, +1e-20, then BF16 round",
        "selection_rule": "bits=2 iff score >= threshold; combined score=frequency_weight[count]*float32(gram_weighted_scalar1_error/row_energy), with frozen count weights and deterministic pairwise binary-tree Gram sums; random control uses splitmix64_uniform(row_id)<fraction",
        "tie_rule": "score >= threshold; offline exact quota uses deterministic row-id tie-break",
        "frequency_weights_count_0_to_12": [float(x) for x in __import__("runtime_reference").FREQUENCY_WEIGHTS],
        "frequency_weight_hexfloat_count_0_to_12": [float(x).hex() for x in __import__("runtime_reference").FREQUENCY_WEIGHTS],
        "validation_usage": "not used for counts, score fitting, or thresholds",
        "fractions": {
            str(f): {
                "combined_frequency_sensitivity_threshold": thresholds[("combined_frequency_sensitivity", f)],
                "random_threshold": thresholds[("random", f)],
                "nominal_scalar2_rows": int(round(TOTAL_ROWS * f)),
            }
            for f in TARGET_FRACTIONS
        },
        "artifacts": {},
    }
    cfg_path = OUT / "FROZEN_SELECTOR_CONFIG.json"
    # Write once, hash compact inputs, then write final self-consistent artifact hashes.
    cfg_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    config["artifacts"] = {
        "calibration_counts": {"path": "results/phase8/ple_deployment/CALIBRATION_COUNTS.npz", "sha256": sha256_file(counts_path), "entries": int(len(count_ids32))},
        "runtime_gram_blocks": {"path": "results/phase8/ple_deployment/RUNTIME_GRAM_BLOCKS.npz", "sha256": sha256_file(OUT / "RUNTIME_GRAM_BLOCKS.npz")},
        "calibration_counts_flat_binary": {"path": "results/phase8/ple_deployment/CALIBRATION_COUNTS.bin", "sha256": sha256_file(OUT / "CALIBRATION_COUNTS.bin"), "format": "magic PLECNT1\0, uint64 count, row_id_u32/count_u32 pairs little-endian"},
        "runtime_gram_flat_f32": {"path": "results/phase8/ple_deployment/RUNTIME_GRAM_BLOCKS.f32", "sha256": sha256_file(OUT / "RUNTIME_GRAM_BLOCKS.f32"), "format": "row-major float32[16][128][128] little-endian"},
        "mixed_rate_test_vectors": {"path": "results/phase8/ple_deployment/MIXED_RATE_TEST_VECTORS.npz", "sha256": sha256_file(vec_path), "rows": int(len(ids)), "lookup_positions": int(len(token_ids)), "lookup_edge_positions": int(len(edge_tokens))},
    }
    cfg_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"event": "phase8_runtime_handoff", "rows": len(ids), "counts": len(count_ids32), "wall_time_s": time.time() - t0, "test_vectors_sha256": sha256_file(vec_path), "config_sha256": sha256_file(cfg_path)}))


if __name__ == "__main__":
    main()
