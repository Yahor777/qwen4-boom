#!/usr/bin/env python3
"""Verify exact Qwen4 PLE operator structure and measure operator spectra."""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from phase9_common import (  # noqa: E402
    HC,
    HEADS,
    HIDDEN,
    OUT,
    WIDTH,
    decomposed_ple_forward,
    json_dump,
    load_teacher,
    load_weights,
    sha256_file,
)


def singular_stats(a: np.ndarray) -> tuple[np.ndarray, dict]:
    sv = np.linalg.svd(a.astype(np.float64), compute_uv=False)
    e = sv * sv
    total = float(e.sum()) + 1e-30
    cum = np.cumsum(e) / total
    ranks = {str(t): int(np.searchsorted(cum, t, side="left") + 1) for t in (0.90, 0.95, 0.99, 0.999)}
    return sv.astype(np.float32), {
        "rank90": ranks["0.9"],
        "rank95": ranks["0.95"],
        "rank99": ranks["0.99"],
        "rank999": ranks["0.999"],
        "effective_rank_participation": float((e.sum() ** 2) / (np.sum(e * e) + 1e-30)),
        "top1_energy_fraction": float(e[0] / total),
    }


def crosshead_matrix(a: np.ndarray) -> np.ndarray:
    """Normalized bilinear cross-head interaction ||B_i^T B_j||_F.

    Diagonal entries are approximately one. Off-diagonal entries measure how strongly
    perturbations in two different input heads can interfere in the shared output space.
    """
    out = np.zeros((HEADS, HEADS), dtype=np.float64)
    blocks = [a[:, h * WIDTH:(h + 1) * WIDTH].astype(np.float64) for h in range(HEADS)]
    grams = [b.T @ b for b in blocks]
    gram_norms = [np.sqrt(np.sum(g * g)) for g in grams]
    for i in range(HEADS):
        for j in range(HEADS):
            cross = blocks[i].T @ blocks[j]
            out[i, j] = np.sqrt(np.sum(cross * cross)) / math.sqrt(gram_norms[i] * gram_norms[j] + 1e-30)
    return out.astype(np.float32)


def main() -> None:
    t0 = time.time()
    torch.set_grad_enabled(False)
    OUT.mkdir(parents=True, exist_ok=True)
    _z, seqs = load_teacher()
    w = load_weights()

    repro = []
    cal_gate_rows = []
    cal_query_rows = []
    cal_value_gate_rows = []
    for s in seqs:
        emb = torch.from_numpy(s["embedding"])
        hidden = torch.from_numpy(s["hidden"])
        d = decomposed_ple_forward(emb, hidden, w)
        rec = {
            "sequence": s["index"],
            "domain": s["domain"],
            "split": s["split"],
            "key_max_abs_error": float((d["key"] - torch.from_numpy(s["key"])).abs().max()),
            "value_max_abs_error": float((d["value"] - torch.from_numpy(s["value"])).abs().max()),
            "output_max_abs_error": float((d["out"] - torch.from_numpy(s["out"])).abs().max()),
        }
        repro.append(rec)
        if s["split"] == "calibration":
            # First-order context sensitivity of each key output row.  For gate preactivation
            # z=sign(r)*sqrt(|r|), dz/dr=0.5/sqrt(|r|); sigmoid derivative is included.
            qn = d["query_normed"].reshape(-1, HC * HIDDEN)
            gate = d["gate"].reshape(-1, HC, 1)
            raw_pre = d["gate_dot"].reshape(-1, HC, 1)
            deriv = (gate * (1.0 - gate)) * (0.5 / torch.sqrt(raw_pre.abs() + 1e-6)) / float(np.sqrt(HIDDEN))
            sens = (qn.reshape(-1, HC, HIDDEN).abs() * deriv).reshape(-1, HC * HIDDEN)
            cal_gate_rows.append(sens)
            cal_query_rows.append(qn.abs() / float(np.sqrt(HIDDEN)))
            # Every value output channel is broadcast through all four hyper-connection gates;
            # use the per-position RMS amplification across those streams.
            gate_amp = gate.squeeze(-1).pow(2).mean(dim=1).sqrt()
            cal_value_gate_rows.append(gate_amp[:, None].expand(-1, HIDDEN))

    key_w = w["key_proj"].float().numpy()
    value_w = w["value_proj"].float().numpy()
    joint_w = np.concatenate([key_w, value_w], axis=0)

    key_ctx_w = torch.cat(cal_gate_rows, dim=0).pow(2).mean(dim=0).sqrt().numpy().astype(np.float32)
    query_row_w = torch.cat(cal_query_rows, dim=0).pow(2).mean(dim=0).sqrt().numpy().astype(np.float32)
    value_ctx_w = torch.cat(cal_value_gate_rows, dim=0).pow(2).mean(dim=0).sqrt().numpy().astype(np.float32)

    key_weighted = key_ctx_w[:, None] * key_w
    value_weighted = value_ctx_w[:, None] * value_w
    joint_weighted = np.concatenate([key_weighted, value_weighted], axis=0)

    spectra = {
        "key_sv": [],
        "value_sv": [],
        "joint_sv": [],
        "context_key_sv": [],
        "context_value_sv": [],
        "context_joint_sv": [],
        "key_rank_summary": [],
        "value_rank_summary": [],
        "joint_rank_summary": [],
        "context_key_rank_summary": [],
        "context_value_rank_summary": [],
        "context_joint_rank_summary": [],
    }
    for h in range(HEADS):
        sl = slice(h * WIDTH, (h + 1) * WIDTH)
        for name, mat in [
            ("key", key_w[:, sl]),
            ("value", value_w[:, sl]),
            ("joint", joint_w[:, sl]),
            ("context_key", key_weighted[:, sl]),
            ("context_value", value_weighted[:, sl]),
            ("context_joint", joint_weighted[:, sl]),
        ]:
            sv, st = singular_stats(mat)
            spectra[f"{name}_sv"].append(sv)
            spectra[f"{name}_rank_summary"].append(st)

    cross = {
        "key_crosshead_normalized_interaction": crosshead_matrix(key_w),
        "value_crosshead_normalized_interaction": crosshead_matrix(value_w),
        "joint_crosshead_normalized_interaction": crosshead_matrix(joint_w),
        "context_joint_crosshead_normalized_interaction": crosshead_matrix(joint_weighted),
    }
    arrays = {
        "key_sv": np.stack(spectra["key_sv"]),
        "value_sv": np.stack(spectra["value_sv"]),
        "joint_sv": np.stack(spectra["joint_sv"]),
        "context_key_sv": np.stack(spectra["context_key_sv"]),
        "context_value_sv": np.stack(spectra["context_value_sv"]),
        "context_joint_sv": np.stack(spectra["context_joint_sv"]),
        "key_context_row_weights": key_ctx_w.astype(np.float32),
        "query_context_row_weights": query_row_w.astype(np.float32),
        "value_context_row_weights": value_ctx_w.astype(np.float32),
        **cross,
    }
    np.savez_compressed(OUT / "OPERATOR_SPECTRA.npz", **arrays)

    def mean_rank(which: str, field: str) -> float:
        return float(np.mean([x[field] for x in spectra[f"{which}_rank_summary"]]))

    def max_rank(which: str, field: str) -> int:
        return int(max(x[field] for x in spectra[f"{which}_rank_summary"]))

    cross_summary = {}
    for name, mat in cross.items():
        m = mat.astype(np.float64)
        offdiag = m[~np.eye(HEADS, dtype=bool)]
        cross_summary[name] = {
            "mean_offdiag_normalized_interaction": float(np.mean(offdiag)),
            "p90_offdiag_normalized_interaction": float(np.percentile(offdiag, 90)),
            "max_offdiag_normalized_interaction": float(np.max(offdiag)),
            "mean_diag_normalized_interaction": float(np.mean(np.diag(m))),
        }

    structure = {
        "evidence_class": "MEASURED exact local operator reproduction on real checkpoint tensors/rows; downstream end-to-end quality not measured here",
        "source_references": {
            "hf_modeling": "huggingface/transformers main src/transformers/models/qwen4_exp/modeling_qwen4_exp.py, Qwen4ExpTextPLELayer",
            "llama_cpp_reference": "ggml-org/llama.cpp 017c3a785bf2118947b3593f5f7696d4225f0306 src/models/qwen4exp.cpp build_inp_ple/build_ple",
            "local_exact_reference": "experiments/phase5/ple_compensation/phase5_common.py::ple_forward",
        },
        "operator": {
            "input": "16 width-128 rows concatenated as emb[seq,2048]; 8 bigram heads then 8 trigram heads",
            "key": "key[seq,8192] = emb @ key_proj.T, key_proj shape [8192,2048]",
            "value": "value[seq,2048] = emb @ value_proj.T, value_proj shape [2048,2048]",
            "rms_norm": "group RMS over each hidden_size=2048 stream, eps=1e-6, output multiplied by (1+weight) as in HF zero-centered RMSNorm weights",
            "gate": "per hyper-connection stream dot(key_normed,query_normed)/sqrt(2048), then sign(x)*sqrt(max(abs(x),1e-6)), then sigmoid",
            "gated_value": "sigmoid(gate)[seq,4,1] * value[seq,1,2048], flattened to [seq,8192]",
            "convolution": "depthwise causal conv over 8192 channels, kernel=4, dilation=ngram_size=3, SiLU; zero/padded history at sequence start and recurrent state in chunked runtime",
            "output": "delta[seq,8192] = gated_value + conv(norm_conv(gated_value)); decoder adds this delta to the 4x2048 hyper-connected residual input",
            "layer_placement": "PLE layer id 2, injected at the start of decoder layer index 1 after complete layer0 attention+MLP; checkpoint tensors are layers.1.ple.*",
            "precision": "checkpoint tensors BF16 fetched as exact values; bounded CPU reference evaluates float32",
        },
        "config": {
            "hidden_size": HIDDEN,
            "hc_count": HC,
            "hc_hidden_size": HC * HIDDEN,
            "ple_embed_dim": HEADS * WIDTH,
            "heads_per_ngram": 8,
            "ngram_size": 3,
            "physical_row_width": WIDTH,
            "heads_total": HEADS,
            "ple_conv_kernel_size": 4,
            "ple_conv_dilation": 3,
            "rms_norm_eps": 1e-6,
            "ple_layer_ids": [2],
        },
        "weight_shapes": {k: list(v.shape) for k, v in w.items()},
        "weight_stats": {k: {"mean": float(v.float().mean()), "std": float(v.float().std()), "min": float(v.min()), "max": float(v.max())} for k, v in w.items()},
        "exact_reproduction": {
            "sequences": len(repro),
            "positions": sum(256 for _ in repro),
            "max_key_abs_error": max(r["key_max_abs_error"] for r in repro),
            "max_value_abs_error": max(r["value_max_abs_error"] for r in repro),
            "max_output_abs_error": max(r["output_max_abs_error"] for r in repro),
            "per_sequence": repro,
            "note": "Zero error is expected because the same exact local implementation generated the Phase5 artifact; this validates tensor plumbing/shapes, not downstream model quality.",
        },
        "operator_spectra_summary": {
            "mean_rank99": {k: mean_rank(k, "rank99") for k in ("key", "value", "joint", "context_key", "context_value", "context_joint")},
            "max_rank99": {k: max_rank(k, "rank99") for k in ("key", "value", "joint", "context_key", "context_value", "context_joint")},
            "mean_rank999": {k: mean_rank(k, "rank999") for k in ("key", "value", "joint", "context_key", "context_value", "context_joint")},
            "max_rank999": {k: max_rank(k, "rank999") for k in ("key", "value", "joint", "context_key", "context_value", "context_joint")},
            "mean_effective_rank": {k: float(np.mean([x["effective_rank_participation"] for x in spectra[f"{k}_rank_summary"]])) for k in ("key", "value", "joint", "context_key", "context_value", "context_joint")},
            "crosshead": cross_summary,
            "context_weighting_definition": "calibration-only first-order row scaling: key rows weighted by RMS(sigmoid'(gate)*signed-sqrt derivative*abs(normed_query)/sqrt(2048)); value rows weighted by RMS amplification across all four sigmoid gate streams before norm/conv. This is a functional approximation, not exact nonlinear Jacobian.",
        },
        "low_rank_physical_implications": {
            "input_width_per_row": WIDTH,
            "fp16_coefficient_bytes_per_row_at_rank_r": "2*r bytes plus shared basis bytes; exact basis cost depends on rank/head and is counted in PHYSICAL_LAYOUT.json when evaluated",
            "mean_rank999_context_joint": mean_rank("context_joint", "rank999"),
            "max_rank999_context_joint": max_rank("context_joint", "rank999"),
            "interpretation": "ranks near 128 mean naive independent per-head low-rank projection cannot materially reduce unquantized row payload.",
        },
        "gatereq_prior_art": {
            "paper_verified": "arXiv:2610.35985v2 exists and describes residual 1-bit ladders plus gate-dependent per-lookup read depth",
            "implementation_verified": "no official implementation/repository link found in the arXiv abstract/HTML; no code was copied",
            "relevant_claim_not_assumed": "paper claims gate error negligible and value error dominant on DeepSeek-V4.1/Qwen3.8; Phase9 tests this independently on Qwen4",
            "storage_warning": "its tiered GPU/host read memory is not serialized total-model storage; deeper bitplanes count in local model bytes here",
        },
        "wall_time_s": time.time() - t0,
    }
    json_dump(OUT / "PLE_OPERATOR_STRUCTURE.json", structure)
    print(json.dumps({"event": "phase9_operator_structure", "wall_time_s": time.time() - t0, "spectra_sha256": sha256_file(OUT / "OPERATOR_SPECTRA.npz")}))


if __name__ == "__main__":
    main()
