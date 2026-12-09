#!/usr/bin/env python3
"""CPU-only Phase 5 subset screen for functional expert factorization."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from qwen4boom.hf_stream import HfStreamingCheckpoint, tensor_bytes_to_float32  # noqa: E402
from factor_core import (  # noqa: E402
    ResCodeModel,
    SLBFModel,
    cluster_assignment_record_bytes,
    error_summary,
    exact_slot_outputs,
    fit_slbf_adapters_least_squares,
    flatten_parameters,
    init_rescode_from_residuals,
    load_layer_activation,
    make_slots,
    mixture_errors,
    quantized_state_bytes,
    restore_parameters_,
    roundtrip_bf16_state,
    train_output_loss,
    train_weight_loss,
    write_json,
)

REPO = "Qwen/Qwen4-35B-A3B"
REV = "e45bb9529f2e6c3f4c2c91984926a3e1619f296d"
SEED = 20261209
OUT = ROOT / "results/phase5/functional_expert_codes"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_bf16_subset(ck: HfStreamingCheckpoint, layer: int, selected: list[int]):
    gateup_name = f"model.language_model.layers.{layer}.mlp.experts.gate_up_proj"
    down_name = f"model.language_model.layers.{layer}.mlp.experts.down_proj"
    gate = np.empty((len(selected), 512, 2048), dtype=np.float32)
    up = np.empty_like(gate)
    down_t = np.empty_like(gate)
    byte_hashes = []
    for out_i, expert in enumerate(selected):
        gu_bytes = ck.cached_first_dim(gateup_name, expert, 1, namespace=f"phase5_l{layer}_gu")
        dn_bytes = ck.cached_first_dim(down_name, expert, 1, namespace=f"phase5_l{layer}_down")
        byte_hashes.append((expert, sha(gu_bytes), sha(dn_bytes)))
        gu = tensor_bytes_to_float32(gu_bytes, "BF16").reshape(1024, 2048)
        dn = tensor_bytes_to_float32(dn_bytes, "BF16").reshape(2048, 512)
        gate[out_i] = gu[:512]
        up[out_i] = gu[512:]
        down_t[out_i] = dn.T
    return torch.tensor(gate), torch.tensor(up), torch.tensor(down_t), byte_hashes


def filter_rows(slots: dict[str, torch.Tensor], rows: set[int]) -> dict[str, torch.Tensor]:
    mask = torch.tensor([int(t) in rows for t in slots["token"].tolist()], dtype=torch.bool)
    out = {k: v[mask] for k, v in slots.items()}
    order = torch.argsort(out["expert"], stable=True)
    return {k: v[order] for k, v in out.items()}


def evaluate_weights(x, val_slots, rec, ref):
    pred = exact_slot_outputs(x, val_slots, rec[0], rec[1], rec[2])
    active = error_summary(pred, ref)
    partial_mix = mixture_errors(pred, ref, val_slots)
    counts = {}
    for i in range(len(val_slots["token"])):
        counts[int(val_slots["token"][i])] = counts.get(int(val_slots["token"][i]), 0) + 1
    full_rows = {t for t, c in counts.items() if c == 8}
    fs = filter_rows(val_slots, full_rows)
    idx = torch.tensor([i for i, t in enumerate(val_slots["token"].tolist()) if t in full_rows], dtype=torch.long)
    full_mix = mixture_errors(pred[idx], ref[idx], fs) if len(idx) else {"rows": 0, "mean": float("nan"), "median": float("nan"), "p90": float("nan"), "max": float("nan")}
    return active, partial_mix, full_mix


def output_distances_and_clusters(x, gate, up, down_t, cal_slots, clusters: int, sample_rows: int, seed: int):
    rng = np.random.default_rng(seed)
    rows = torch.tensor(sorted(rng.choice(512, size=sample_rows, replace=False).tolist()), dtype=torch.long)
    xs = x[rows]
    ys = []
    with torch.no_grad():
        for e in range(gate.shape[0]):
            g = xs @ gate[e].T
            u = xs @ up[e].T
            h = torch.nn.functional.silu(g) * u
            ys.append((h @ down_t[e]).reshape(sample_rows, -1))
    y = torch.stack(ys)
    n = y.shape[0]
    dist = torch.zeros(n, n)
    for i in range(n):
        for j in range(i + 1, n):
            d = torch.mean((y[i] - y[j]) ** 2)
            dist[i, j] = dist[j, i] = d
    groups = [[i] for i in range(n)]
    while len(groups) > clusters:
        best = None
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                vals = [dist[a, b] for a in groups[i] for b in groups[j]]
                score = float(torch.stack(vals).mean())
                if best is None or score < best[0]:
                    best = (score, i, j)
        _, i, j = best
        groups[i].extend(groups[j])
        del groups[j]
    assignments = torch.empty(n, dtype=torch.long)
    for ci, group in enumerate(groups):
        for e in group:
            assignments[e] = ci

    # Routed saliency on calibration slots only. This is used for weighted base construction, not validation tuning.
    sal = torch.zeros(n)
    with torch.no_grad():
        ref = exact_slot_outputs(x, cal_slots, gate, up, down_t)
        vals = ref.norm(dim=1) ** 2 * cal_slots["prob"]
        sal.index_add_(0, cal_slots["expert"], vals)
    delta = float(sal[sal > 0].median() * 1e-3) if bool((sal > 0).any()) else 1e-12
    bases = []
    for weights in [gate, up, down_t]:
        cb = torch.zeros(clusters, 512, 2048)
        for ci in range(clusters):
            idx = (assignments == ci).nonzero().reshape(-1)
            alpha = sal[idx] + delta
            alpha = alpha / alpha.sum()
            cb[ci] = (weights[idx] * alpha[:, None, None]).sum(dim=0)
        bases.append(cb)
    return assignments, bases, groups, sal


def measure_candidate(name, budget, model, x, cal_slots, cal_ref, val_slots, val_ref, orig_params, train_steps, batch, lr):
    t0 = time.time()
    hist = train_output_loss(model, x, cal_slots, cal_ref, steps=train_steps, batch=batch, lr=lr, seed=SEED + 17) if train_steps else []
    compressed_params = int(model.parameter_count())
    tensors = flatten_parameters(model)
    bf16_bytes, tensors_bf16 = roundtrip_bf16_state(tensors)
    assign_bytes = cluster_assignment_record_bytes(model.n) if isinstance(model, ResCodeModel) else 0
    bf16_bytes += assign_bytes
    restore_parameters_(model, tensors_bf16)
    rec = model.reconstruct()
    active, partial_mix, full_mix = evaluate_weights(x, val_slots, rec, val_ref)
    row = {
        "method": name,
        "budget": budget,
        "compressed_parameters": compressed_params,
        "parameter_ratio": compressed_params / orig_params,
        "parameter_compression": orig_params / compressed_params,
        "physical_bytes_bf16_factors": bf16_bytes,
        "effective_bits_per_original_parameter_bf16": bf16_bytes * 8 / orig_params,
        "active_mean": active["mean"],
        "active_median": active["median"],
        "active_p90": active["p90"],
        "active_max": active["max"],
        "partial_mixture_mean": partial_mix["mean"],
        "partial_mixture_p90": partial_mix["p90"],
        "fullcovered_mixture_rows": full_mix["rows"],
        "fullcovered_mixture_mean": full_mix["mean"],
        "fullcovered_mixture_p90": full_mix["p90"],
        "train_history_tail": hist[-5:],
        "wall_time_s": time.time() - t0,
        "evidence": "SURROGATE",
    }
    quant = {}
    for bits in [8, 4]:
        qbytes, restored = quantized_state_bytes(tensors, bits)
        qbytes += assign_bytes
        restore_parameters_(model, restored)
        recq = model.reconstruct()
        aq, pmq, fmq = evaluate_weights(x, val_slots, recq, val_ref)
        quant[str(bits)] = {
            "physical_bytes": qbytes,
            "effective_bits_per_original_parameter": qbytes * 8 / orig_params,
            "active_mean": aq["mean"],
            "active_median": aq["median"],
            "active_p90": aq["p90"],
            "active_max": aq["max"],
            "partial_mixture_mean": pmq["mean"],
            "partial_mixture_p90": pmq["p90"],
            "fullcovered_mixture_mean": fmq["mean"],
            "fullcovered_mixture_p90": fmq["p90"],
            "fullcovered_mixture_rows": fmq["rows"],
        }
    row["quantized"] = quant
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--experts", type=int, default=32)
    ap.add_argument("--weight-steps", type=int, default=120)
    ap.add_argument("--output-steps", type=int, default=60)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-slbf", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.weight_steps = 20
        args.output_steps = 5
    torch.set_num_threads(8)
    torch.manual_seed(SEED)
    t_start = time.time()
    dump = ROOT / "data/phase5_activation_dump_test"
    x, ids = load_layer_activation(dump, args.layer)
    ck = HfStreamingCheckpoint(REPO, revision=REV, cache_dir=ROOT / "data/phase5_hf_cache")
    router_bytes = ck.cached_first_dim(f"model.language_model.layers.{args.layer}.mlp.gate.weight", 0, 256, namespace="phase5_router")
    router = torch.tensor(tensor_bytes_to_float32(router_bytes, "BF16").reshape(256, 2048))
    # Layer-0 expert inputs do not depend on any previous MoE routing decision.
    # Therefore use the captured surrogate hidden states, but apply the exact BF16
    # router to obtain original top-8 assignments and normalized routing weights.
    logits = x @ router.T
    logits = logits - logits.max(dim=1, keepdim=True).values
    full_probs = torch.exp(logits)
    full_probs = full_probs / full_probs.sum(dim=1, keepdim=True)
    ids = torch.topk(full_probs, 8, dim=1).indices
    probs = torch.gather(full_probs, 1, ids)
    probs = probs / probs.sum(dim=1, keepdim=True)

    cal_ids = ids[:512]
    counts = torch.bincount(cal_ids.reshape(-1), minlength=256)
    selected = torch.argsort(counts, descending=True)[: args.experts].tolist()
    selected_sorted = sorted(selected)
    # Keep model-local indices stable but fetch in original expert order.
    selected = selected_sorted
    cal_slots = make_slots(ids, probs, selected, 0, 512)
    val_slots = make_slots(ids, probs, selected, 512, len(ids))
    gate, up, down_t, weight_hashes = load_bf16_subset(ck, args.layer, selected)
    orig_params = len(selected) * 3 * 512 * 2048

    print("exact reference", flush=True)
    with torch.no_grad():
        cal_ref = exact_slot_outputs(x, cal_slots, gate, up, down_t)
        val_ref = exact_slot_outputs(x, val_slots, gate, up, down_t)
    rows = []
    rows.append({
        "method": "exact_independent_bf16",
        "budget": "1x",
        "compressed_parameters": orig_params,
        "parameter_ratio": 1.0,
        "parameter_compression": 1.0,
        "physical_bytes_bf16_factors": orig_params * 2,
        "effective_bits_per_original_parameter_bf16": 16.0,
        "active_mean": 0.0,
        "active_median": 0.0,
        "active_p90": 0.0,
        "active_max": 0.0,
        "partial_mixture_mean": 0.0,
        "partial_mixture_p90": 0.0,
        "fullcovered_mixture_rows": int(sum(np.isin(ids[512:].numpy(), np.asarray(selected)).all(1))),
        "fullcovered_mixture_mean": 0.0,
        "fullcovered_mixture_p90": 0.0,
        "quantized": {},
        "evidence": "MEASURED",
    })

    # Published-style SLBF uses data-free weight reconstruction. Functional variant then uses output-guided fine-tuning.
    slbf_configs = [] if args.skip_slbf else [
        ("slbf_weight_budget2x", "2x", 512, 16),
        ("slbf_weight_budget4x", "4x", 384, 16),
    ]
    slbf_trained = {}
    for name, budget, r, k in slbf_configs:
        print(name, flush=True)
        model = SLBFModel(len(selected), r=r, k=k, m=len(selected))
        model.init_matrix_sign([gate, up, down_t], SEED, dense_u=False)
        t0 = time.time()
        hist = train_weight_loss(model, [gate, up, down_t], steps=args.weight_steps, lr=3e-3, seed=SEED)
        cp = model.parameter_count()
        tensors = flatten_parameters(model)
        bf16_bytes, tensors_bf16 = roundtrip_bf16_state(tensors)
        restore_parameters_(model, tensors_bf16)
        rec = model.reconstruct()
        active, partial_mix, full_mix = evaluate_weights(x, val_slots, rec, val_ref)
        row = {
            "method": name,
            "budget": budget,
            "compressed_parameters": cp,
            "parameter_ratio": cp / orig_params,
            "parameter_compression": orig_params / cp,
            "physical_bytes_bf16_factors": bf16_bytes,
            "effective_bits_per_original_parameter_bf16": bf16_bytes * 8 / orig_params,
            "active_mean": active["mean"],
            "active_median": active["median"],
            "active_p90": active["p90"],
            "active_max": active["max"],
            "partial_mixture_mean": partial_mix["mean"],
            "partial_mixture_p90": partial_mix["p90"],
            "fullcovered_mixture_rows": full_mix["rows"],
            "fullcovered_mixture_mean": full_mix["mean"],
            "fullcovered_mixture_p90": full_mix["p90"],
            "weight_loss_history_tail": hist[-5:],
            "wall_time_s": time.time() - t0,
            "evidence": "SURROGATE",
        }
        rows.append(row)
        slbf_trained[name] = copy.deepcopy(model)
        ls_stats = fit_slbf_adapters_least_squares(model, [gate, up, down_t])
        ls_name = name.replace("weight", "lstsq_weight")
        tensors_ls = flatten_parameters(model)
        bf16_ls, tensors_ls_bf16 = roundtrip_bf16_state(tensors_ls)
        restore_parameters_(model, tensors_ls_bf16)
        rec_ls = model.reconstruct()
        active_ls, partial_ls, full_ls = evaluate_weights(x, val_slots, rec_ls, val_ref)
        ls_row = dict(row)
        ls_row.update({
            "method": ls_name,
            "active_mean": active_ls["mean"],
            "active_median": active_ls["median"],
            "active_p90": active_ls["p90"],
            "active_max": active_ls["max"],
            "partial_mixture_mean": partial_ls["mean"],
            "partial_mixture_p90": partial_ls["p90"],
            "fullcovered_mixture_rows": full_ls["rows"],
            "fullcovered_mixture_mean": full_ls["mean"],
            "fullcovered_mixture_p90": full_ls["p90"],
            "physical_bytes_bf16_factors": bf16_ls,
            "effective_bits_per_original_parameter_bf16": bf16_ls * 8 / orig_params,
            "closed_form_relative_frobenius": ls_stats,
        })
        rows.append(ls_row)
        print(json.dumps({"method": ls_name, "active_mean": ls_row["active_mean"], "ratio": ls_row["parameter_ratio"], "weight_ls": ls_stats}), flush=True)

    for source, budget in ([] if args.skip_slbf else [("slbf_weight_budget2x", "2x"), ("slbf_weight_budget4x", "4x")]):
        name = source.replace("weight", "functional")
        print(name, flush=True)
        rows.append(measure_candidate(name, budget, slbf_trained[source], x, cal_slots, cal_ref, val_slots, val_ref, orig_params, args.output_steps, 192, 1e-3))
        print(json.dumps({"method": name, "active_mean": rows[-1]["active_mean"]}), flush=True)

    print("clustering", flush=True)
    for cnum, rank, budget in [(8, 384, "2x"), (4, 256, "4x")]:
        assignments, bases, groups, sal = output_distances_and_clusters(x, gate, up, down_t, cal_slots, cnum, 48, SEED)
        model = ResCodeModel(len(selected), cnum, rank)
        model.set_bases(bases, assignments)
        residual_init_stats = init_rescode_from_residuals(model, [gate, up, down_t])
        name = f"rescode_functional_budget{budget}"
        print(name, flush=True)
        row = measure_candidate(name, budget, model, x, cal_slots, cal_ref, val_slots, val_ref, orig_params, args.output_steps, 192, 3e-4)
        row["cluster_sizes"] = sorted(len(g) for g in groups)
        row["residual_init_relative_frobenius"] = residual_init_stats
        rows.append(row)
        print(json.dumps({"method": name, "active_mean": row["active_mean"]}), flush=True)

    write_json(OUT / "subset_screen_raw.json", {
        "seed": SEED,
        "layer": args.layer,
        "weight_steps": args.weight_steps,
        "output_steps": args.output_steps,
        "slbf_weight_lr": 3e-3,
        "slbf_output_lr": 1e-3,
        "rescode_output_lr": 3e-4,
        "selected_experts": selected,
        "activation_source": "real routed hidden-state rows captured from local IQ3_XXS GGUF runtime with BF16 ngram table; exact BF16 router applied to those rows; BF16 expert weights; input activation distribution is SURROGATE",
        "split": "rows 0-511 calibration, rows 512-end validation; validation not used for training/clustering/quantization",
        "activation_corpus_sha256": sha((Path(__file__).with_name("mixed_activation_corpus.txt")).read_bytes()) if Path(__file__).with_name("mixed_activation_corpus.txt").exists() else None,
        "x_sha256": sha(x.numpy().astype(np.float32).tobytes()),
        "ids_sha256": sha(ids.numpy().astype(np.int32).tobytes()),
        "router_sha256": sha(router_bytes),
        "weight_hashes": weight_hashes,
        "calibration_slots": len(cal_slots["token"]),
        "validation_slots": len(val_slots["token"]),
        "row_overlap_train_validation": 0,
        "validation_use": "not used for training, clustering, initialization, quantization, or threshold tuning",
        "rows": rows,
        "wall_time_s": time.time() - t_start,
    })
    fields = sorted({k for row in rows for k in row if k not in {"quantized", "weight_loss_history_tail", "train_history_tail", "cluster_sizes"}})
    with open(OUT / "EXPERT_PARETO.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k, "") for k in fields})
    print(json.dumps({"out": str(OUT / "subset_screen_raw.json"), "rows": len(rows), "wall_time_s": time.time() - t_start}))


if __name__ == "__main__":
    main()
