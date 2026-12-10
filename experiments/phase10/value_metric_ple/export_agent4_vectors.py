#!/usr/bin/env python3
"""Export compact exact codec test vectors and physical layout for Agent4."""
from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "experiments" / "phase9" / "context_gated_ple"))
sys.path.insert(0, str(ROOT / "experiments" / "phase5" / "ple_compensation"))

from phase9_common import HEADS, WIDTH  # noqa: E402
from phase10_common import OUT, collect_teacher_rows, gram_blocks, json_dump, unpack_signs  # noqa: E402
from evaluate_functional import decode_vector_variant  # noqa: E402
from phase5_common import bf16_round_np  # noqa: E402


def bf16_bits(x: np.ndarray) -> np.ndarray:
    y = bf16_round_np(x.astype(np.float32)).astype(np.float32)
    return (y.view(np.uint32) >> 16).astype(np.uint16)


def main() -> None:
    t0 = time.time()
    rows = collect_teacher_rows()
    ids = rows["ids"]
    heads = rows["heads"]
    z = np.load(OUT / "BINARY_CODES.npz")
    zj = np.load(OUT / "JOINT_DISCRETE_CODES.npz")
    zv = np.load(OUT / "METRIC_VECTOR_CODEC_STATE.npz")

    # Deterministic coverage: first 4 calibration-observed and first 4 validation-unseen rows per head.
    sample = []
    stratum = []
    for h in range(HEADS):
        hm = np.nonzero(heads == h)[0]
        cal = hm[rows["cal_counts"][hm] > 0]
        unseen = hm[(rows["val_counts"][hm] > 0) & (rows["cal_counts"][hm] == 0)]
        sample.extend(cal[:4].tolist()); stratum.extend(["calibration"] * min(4, len(cal)))
        sample.extend(unseen[:4].tolist()); stratum.extend(["validation_unseen"] * min(4, len(unseen)))
    sample = np.asarray(sample, dtype=np.int64)
    stratum = np.asarray(stratum)

    # Decode reference rows exactly as documented.  E/F use sign payload plus one-byte scale index;
    # V uses sixteen uint8 block indices plus one-byte scale index.
    e_scale = np.zeros(len(ids), dtype=np.float32)
    cb_metric = np.load(OUT / "METRIC_SCALE_CODEBOOKS.npz")["metric"]
    for h in range(HEADS):
        m = heads == h
        e_scale[m] = cb_metric[h][z["metric_discrete_scale_index"][m]]
    e_q = bf16_round_np(e_scale[:, None].astype(np.float32) * unpack_signs(z["metric_discrete_signs_packed"]).astype(np.float32))
    f_q = zj["joint_lambda_0p1_decoded_f32"].astype(np.float32)
    v_q = decode_vector_variant(rows, "pvq_b8_k256_exact_fullgram").astype(np.float32)

    grams = gram_blocks()

    # Concatenated token-level vectors validate token-major/head-minor assembly.  They are codec
    # vectors only; hidden/query/convolution runtime state remains the responsibility of the harness.
    val_seq = next(s for s in rows["sequences"] if s["split"] == "validation")
    token_positions = np.array([0, 17], dtype=np.uint32)
    token_row_ids = val_seq["rows"][token_positions].astype(np.uint32)
    token_orig = np.zeros((len(token_positions), HEADS * WIDTH), dtype=np.float32)
    token_e = np.zeros_like(token_orig)
    token_f = np.zeros_like(token_orig)
    token_v = np.zeros_like(token_orig)
    for ti, t in enumerate(token_positions):
        row_pos = np.array([rows["pos"][int(r)] for r in val_seq["rows"][int(t)]], dtype=np.int64)
        token_orig[ti] = rows["values"][row_pos].reshape(-1).astype(np.float32)
        token_e[ti] = e_q[row_pos].reshape(-1)
        token_f[ti] = f_q[row_pos].reshape(-1)
        token_v[ti] = v_q[row_pos].reshape(-1)

    out = OUT / "EXACT_CODEC_TEST_VECTORS.npz"
    np.savez_compressed(
        out,
        format_version=np.array([2], dtype=np.uint32),
        token_validation_sequence_index=np.array([val_seq["index"]], dtype=np.uint32),
        token_positions=token_positions,
        token_row_ids=token_row_ids,
        token_original_embedding_bf16_bits=bf16_bits(token_orig),
        token_binary_metric_embedding_bf16_bits=bf16_bits(token_e),
        token_joint_lambda_0p1_embedding_bf16_bits=bf16_bits(token_f),
        token_pvq_b8_k256_embedding_bf16_bits=bf16_bits(token_v),
        sample_position_in_unique_table=sample.astype(np.uint32),
        sample_stratum=stratum,
        row_id=ids[sample].astype(np.uint32),
        head=heads[sample].astype(np.uint8),
        original_bf16_bits=bf16_bits(rows["values"][sample]),
        binary_metric_signs_packed=z["metric_discrete_signs_packed"][sample].astype(np.uint8),
        binary_metric_scale_index=z["metric_discrete_scale_index"][sample].astype(np.uint8),
        binary_metric_decoded_bf16_bits=bf16_bits(e_q[sample]),
        joint_lambda_0p1_signs_packed=z["joint_lambda_0p1_signs_packed"][sample].astype(np.uint8),
        joint_lambda_0p1_scale_index=zj["joint_lambda_0p1_discrete_scale_index"][sample].astype(np.uint8),
        joint_lambda_0p1_decoded_bf16_bits=bf16_bits(f_q[sample]),
        pvq_b8_k256_block_indices=zv["pvq_b8_k256_exact_fullgram_assignment"][sample].astype(np.uint8),
        pvq_b8_k256_scale_index=zv["pvq_b8_k256_exact_fullgram_scale_index"][sample].astype(np.uint8),
        pvq_b8_k256_decoded_bf16_bits=bf16_bits(v_q[sample]),
        binary_metric_scale_codebooks_bf16_bits=bf16_bits(cb_metric),
        joint_lambda_0p1_scale_codebooks_bf16_bits=bf16_bits(zj["joint_lambda_0p1_scale_codebooks"]),
        pvq_b8_k256_scale_codebooks_bf16_bits=bf16_bits(zv["pvq_b8_k256_exact_fullgram_scale_codebooks"]),
        pvq_b8_k256_shape_codebooks_bf16_bits=bf16_bits(zv["pvq_b8_k256_exact_fullgram_shape_codebooks"]),
        value_gram_blocks_f32=np.stack(grams["value"]).astype(np.float32),
        key_gram_blocks_f32=np.stack(grams["key"]).astype(np.float32),
    )

    payload = 160_003_584 * 17
    binary_meta = HEADS * 256 * 2 + 64
    pvq_meta = HEADS * 16 * 256 * 8 * 2 + HEADS * 256 * 2 + 64
    layout = {
        "format_version": 1,
        "total_rows": 160_003_584,
        "valid_addressed_row_end_exclusive": 160_003_086,
        "trailing_unaddressed_rows": 498,
        "heads_per_token": 16,
        "row_width": 128,
        "row_order": "token-major then head 0..15; heads 0..7 bigram, heads 8..15 trigram; same hashing/layout as Phase8 PLE_RUNTIME_SPEC.md",
        "payload_bytes_per_row": 17,
        "binary_sign_scale_layout": {
            "bytes_0_to_15": "packed sign bits; unpack bit b of byte j corresponds to coordinate b+8*j, bit=1 means +1 and bit=0 means -1",
            "byte_16": "uint8 scale index into the per-head BF16 scale codebook",
            "decode": "q_bf16 = BF16_ROUND(scale_codebook[head][scale_index] * sign)",
            "shared_metadata_bytes": binary_meta,
            "total_bytes": payload + binary_meta,
            "total_decimal_gb": (payload + binary_meta) / 1e9,
        },
        "pvq_b8_k256_layout": {
            "bytes_0_to_15": "uint8 codeword indices for sixteen consecutive width-8 blocks",
            "byte_16": "uint8 scale index into the per-head BF16 scale codebook",
            "decode": "concatenate BF16 shape codebook entries selected by block indices, then q_bf16 = BF16_ROUND(scale * shape)",
            "shared_shape_codebook_bytes": HEADS * 16 * 256 * 8 * 2,
            "shared_scale_codebook_bytes": HEADS * 256 * 2,
            "header_bytes": 64,
            "shared_metadata_bytes": pvq_meta,
            "total_bytes": payload + pvq_meta,
            "total_decimal_gb": (payload + pvq_meta) / 1e9,
        },
        "bf16_rounding": "IEEE754 float32 round-to-nearest-even truncation to high 16 bits",
        "validation_policy": "validation/test rows never fit codebooks, scales, selectors or thresholds; every row is encoded from its own original value",
        "diagnostic_status": "local codec/runtime vectors only; no downstream KLD/PPL claim",
    }
    json_dump(OUT / "PHYSICAL_LAYOUT.json", layout)
    sha = hashlib.sha256(out.read_bytes()).hexdigest()
    json_dump(OUT / "EXACT_CODEC_TEST_VECTORS.sha256.json", {"file": out.name, "bytes": out.stat().st_size, "sha256": sha})
    print({"event": "phase10_agent4_vectors", "samples": len(sample), "bytes": out.stat().st_size, "sha256": sha, "wall_time_s": time.time() - t0})


if __name__ == "__main__":
    main()
