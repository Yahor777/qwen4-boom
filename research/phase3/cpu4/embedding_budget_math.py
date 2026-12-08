#!/usr/bin/env python3
"""Independent byte-budget arithmetic for Qwen4 PLE embedding-compression candidates.

All projected literature adaptations are arithmetic scenarios, not quality evidence.
"""

import json
import math
from pathlib import Path

N_ROWS = 160_003_584
DIM = 128
BF16_ROW_BYTES = DIM * 2
TARGET_BYTES = 10_000_000_000
NONEXPERT_EXCL_MTP = 2_931_159_552
CURRENT_EXPERTS = 12_108_955_648
PERFECT_1BIT_EXPERTS = 32_212_254_720 // 8
PLE_BUDGET_BYTES = TARGET_BYTES - NONEXPERT_EXCL_MTP - PERFECT_1BIT_EXPERTS
PLE_BUDGET_ROW_BYTES = PLE_BUDGET_BYTES / N_ROWS
PLE_BUDGET_BITS_PER_DIM = PLE_BUDGET_ROW_BYTES * 8 / DIM


def total(row_bytes):
    return row_bytes * N_ROWS


def carvq_group_rvq_bits_per_dim(layers, kappa, subdim, group_rows, precision=16):
    # Paper formula: indices L*kappa/h plus one h*2^kappa centroid table per group of g rows.
    # Derived per original embedding dimension; codebook cost is independent of h after derivation.
    return layers * (kappa / subdim + (2**kappa) * precision / group_rows)


def dccl_row_bytes(n_codebooks, centroids, precision=16):
    index_bits = n_codebooks * math.log2(centroids)
    codebook_bits = n_codebooks * centroids * DIM * precision
    return (index_bits + codebook_bits / N_ROWS) / 8


def fpsce_row_bytes(exact_fraction, neighbors, weight_bits=16):
    exact_rows = int(N_ROWS * exact_fraction)
    id_bits = math.ceil(math.log2(exact_rows))
    sparse_payload_bits = neighbors * (id_bits + weight_bits)
    type_bits = 1
    return exact_fraction * BF16_ROW_BYTES + (1 - exact_fraction) * sparse_payload_bits / 8 + type_bits / 8


def leaf_shared_table(total_bytes, hashes_per_row=10):
    rows = total_bytes / BF16_ROW_BYTES
    collision_ratio = N_ROWS / rows
    logical_index_bytes = hashes_per_row * math.ceil(math.log2(rows)) / 8
    return {
        "shared_rows": rows,
        "collision_ratio": collision_ratio,
        "row_bytes_for_tables": total_bytes / N_ROWS,
        "fixed_hash_index_bytes_per_row": logical_index_bytes,
    }


scenarios = {}

for name, row_bytes, evidence in [
    ("bf16_exact", 256.0, "exact baseline"),
    ("scalar2_lloyd_measured", 34.0, "measured Qwen4 PPL +1.21%"),
    ("scalar1_lloyd_measured", 18.0, "measured Qwen4 PPL +3.64%"),
    ("vq4d4_project_screen", 16.0, "project screen only; no end-to-end validation"),
]:
    scenarios[name] = {
        "row_bytes": row_bytes,
        "bits_per_dim": row_bytes * 8 / DIM,
        "total_bytes": total(row_bytes),
        "compression_vs_bf16": BF16_ROW_BYTES / row_bytes,
        "fits_19_014B_per_row": row_bytes <= PLE_BUDGET_ROW_BYTES,
        "evidence": evidence,
    }

carvq2_bpd = 1.655  # measured Table 1/2 average including corrective adaptor on LLM hidden dimensions
carvq1_noca_bpd = carvq_group_rvq_bits_per_dim(1, 4, 8, 1024)


def carvq_ca_params(vocab_rows, latent_m, hidden=(384, 512), out_dim=DIM):
    # CARVQ Section 4.1: mV per-token coefficients + two ReLU layers + final linear map.
    m1, m2, m3 = latent_m, hidden[0], hidden[1]
    return (
        latent_m * vocab_rows
        + m1 * m2
        + m2 * m3
        + m2
        + m3
        + m3 * out_dim
        + out_dim
    )


def carvq_ca_bits_per_dim(vocab_rows, latent_m, precision=16, out_dim=DIM):
    return precision * carvq_ca_params(vocab_rows, latent_m, out_dim=out_dim) / (out_dim * vocab_rows)


carvq_ca_bpd_d128 = carvq_ca_bits_per_dim(N_ROWS, 16)
carvq_ca_m4_bpd = carvq_ca_bits_per_dim(N_ROWS, 4)
carvq_ca_m2_bpd = carvq_ca_bits_per_dim(N_ROWS, 2)
for name, bpd, evidence in [
    ("carvq2_llm_measured_geometry_projection", carvq2_bpd, "measured on LLM embeddings, but not d=128 PLE"),
    ("carvq1_group_rvq_no_ca_projection", carvq1_noca_bpd, "formula-only projection; no quality measurement"),
    ("carvq_corrective_adaptor_m16_d128_projection", carvq_ca_bpd_d128, "exact parameter-count arithmetic; CA alone exceeds target"),
    ("carvq_corrective_adaptor_m4_d128_projection", carvq_ca_m4_bpd, "untested reduced-width arithmetic projection"),
    ("carvq_corrective_adaptor_m2_d128_projection", carvq_ca_m2_bpd, "untested reduced-width arithmetic projection"),
]:
    rb = bpd * DIM / 8
    scenarios[name] = {
        "row_bytes": rb,
        "bits_per_dim": bpd,
        "total_bytes": total(rb),
        "compression_vs_bf16": BF16_ROW_BYTES / rb,
        "fits_19_014B_per_row": rb <= PLE_BUDGET_ROW_BYTES,
        "evidence": evidence,
    }

for m, k in [(16, 512), (16, 1024), (8, 1024), (8, 256)]:
    rb = dccl_row_bytes(m, k)
    scenarios[f"dccl_m{m}_k{k}_projection"] = {
        "row_bytes": rb,
        "bits_per_dim": rb * 8 / DIM,
        "total_bytes": total(rb),
        "compression_vs_bf16": BF16_ROW_BYTES / rb,
        "fits_19_014B_per_row": rb <= PLE_BUDGET_ROW_BYTES,
        "evidence": "literature validates compositional coding on other embeddings; this exact PLE geometry is untested",
    }

for f, k in [(0.01, 1), (0.01, 2), (0.01, 3), (0.001, 2)]:
    rb = fpsce_row_bytes(f, k)
    scenarios[f"fpsce_exact{int(f*1000)/10}pct_k{k}_projection"] = {
        "row_bytes": rb,
        "bits_per_dim": rb * 8 / DIM,
        "total_bytes": total(rb),
        "compression_vs_bf16": BF16_ROW_BYTES / rb,
        "fits_19_014B_per_row": rb <= PLE_BUDGET_ROW_BYTES,
        "evidence": "aggressive extrapolation beyond published DistilBERT settings",
    }

for bpd in [1.0, 1.125, 1.28]:
    rb = bpd * DIM / 8
    scenarios[f"generic_{bpd:g}bit_per_dim_reference"] = {
        "row_bytes": rb,
        "bits_per_dim": bpd,
        "total_bytes": total(rb),
        "compression_vs_bf16": BF16_ROW_BYTES / rb,
        "fits_19_014B_per_row": rb <= PLE_BUDGET_ROW_BYTES,
        "evidence": "reference bitrate only; no method-specific quality claim",
    }

leaf = leaf_shared_table(2_500_000_000, 10)

result = {
    "constants": {
        "n_rows": N_ROWS,
        "dim": DIM,
        "bf16_row_bytes": BF16_ROW_BYTES,
        "bf16_total_bytes": total(BF16_ROW_BYTES),
        "target_bytes": TARGET_BYTES,
        "nonexpert_excl_mtp_bytes": NONEXPERT_EXCL_MTP,
        "current_compressed_experts_bytes": CURRENT_EXPERTS,
        "perfect_1bit_experts_bytes": PERFECT_1BIT_EXPERTS,
        "strict_ple_budget_with_perfect_1bit_experts_bytes": PLE_BUDGET_BYTES,
        "strict_ple_budget_row_bytes": PLE_BUDGET_ROW_BYTES,
        "strict_ple_budget_bits_per_dim": PLE_BUDGET_BITS_PER_DIM,
        "current_experts_plus_nonexpert_bytes": CURRENT_EXPERTS + NONEXPERT_EXCL_MTP,
    },
    "leaf_2_5gb_shared_table_projection": leaf,
    "scenarios": scenarios,
}

out = Path(__file__).with_name("embedding_budget_math.json")
out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
print(json.dumps(result["constants"], indent=2, sort_keys=True))
print(f"wrote {out}")
