#!/usr/bin/env python3
"""Permutation-aware neuron-level redundancy screen for Qwen4 routed experts.

Uses bounded HTTP range reads: complete gate/up/down matrices only for a small
stratified set of experts.  It never materializes the full checkpoint.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from qwen4boom.hf_stream import HfStreamingCheckpoint, tensor_bytes_to_float32, float32_to_bf16_bytes, sha256_hex

SEED = 20261208
REVISION = "e45bb9529f2e6c3f4c2c91984926a3e1619f296d"
REPO = "Qwen/Qwen4-35B-A3B"
HIDDEN = 2048
WIDTH = 512
BYTES_PER_NEURON = 3 * HIDDEN * 2


@dataclass
class ExpertWeights:
    layer: int
    expert: int
    selection_reason: str
    routing_count: int | None
    g: np.ndarray  # [width, hidden], first half of fused gate_up_proj
    u: np.ndarray  # [width, hidden], second half of fused gate_up_proj
    d: np.ndarray  # [width, hidden], transpose of down_proj columns
    sha256: str


def norm_rows(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-30)


def bf16_roundtrip(x: np.ndarray) -> np.ndarray:
    return tensor_bytes_to_float32(float32_to_bf16_bytes(x), "BF16").reshape(x.shape)


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def choose_experts(counts: list[int], n_select: int, seed: int) -> list[tuple[int, str, int]]:
    counts_arr = np.asarray(counts)
    order = list(np.argsort(-counts_arr, kind="stable"))
    selected: list[int] = []
    reasons: dict[int, str] = {}

    def add(idx: int, reason: str) -> None:
        idx = int(idx)
        if idx not in reasons and len(selected) < n_select:
            selected.append(idx)
            reasons[idx] = reason

    add(order[0], "top_frequency_1")
    add(order[1], "top_frequency_2")
    add(order[len(order) // 2], "median_frequency")
    nonzero = np.flatnonzero(counts_arr > 0)
    if len(nonzero):
        add(nonzero[np.argmin(counts_arr[nonzero])], "lowest_nonzero_frequency")
    zero = np.flatnonzero(counts_arr == 0)
    if len(zero):
        add(zero[0], "unused_in_calibration")
    rng = np.random.default_rng(seed)
    add(rng.integers(0, len(counts_arr)), "deterministic_random")
    for idx in np.linspace(0, len(counts_arr) - 1, len(counts_arr), dtype=int):
        add(idx, "even_id_spacing_fill")
    return [(i, reasons[i], int(counts_arr[i])) for i in selected]


def load_real_experts(args: argparse.Namespace) -> tuple[dict[tuple[int, int], ExpertWeights], dict[str, Any]]:
    ckpt = HfStreamingCheckpoint(REPO, revision=REVISION, cache_dir=args.cache_dir, timeout=90)
    routing = json.loads(Path(args.routing_summary).read_text())["layers"]
    weights: dict[tuple[int, int], ExpertWeights] = {}
    selections = {}
    total_bytes = 0
    requests = 0
    for layer in args.layers:
        chosen = choose_experts(routing[str(layer)]["counts"], args.experts_per_layer, SEED + layer)
        selections[str(layer)] = [
            {"expert": expert, "selection_reason": reason, "routing_count": count}
            for expert, reason, count in chosen
        ]
        gate_up_name = f"model.language_model.layers.{layer}.mlp.experts.gate_up_proj"
        down_name = f"model.language_model.layers.{layer}.mlp.experts.down_proj"
        gu_info = ckpt.tensors()[gate_up_name]
        down_info = ckpt.tensors()[down_name]
        for expert, reason, count in chosen:
            raw_gu = ckpt.cached_first_dim(gate_up_name, expert, 1, namespace="phase2d_experts")
            raw_down = ckpt.cached_first_dim(down_name, expert, 1, namespace="phase2d_experts")
            gu = tensor_bytes_to_float32(raw_gu, gu_info.dtype).reshape(gu_info.shape[1:])
            down = tensor_bytes_to_float32(raw_down, down_info.dtype).reshape(down_info.shape[1:])
            if gu.shape != (2 * WIDTH, HIDDEN) or down.shape != (HIDDEN, WIDTH):
                raise ValueError(f"unexpected expert shapes layer={layer}: {gu.shape}, {down.shape}")
            digest = sha256_hex(raw_gu + raw_down)
            weights[(layer, expert)] = ExpertWeights(
                layer=layer,
                expert=expert,
                selection_reason=reason,
                routing_count=count,
                g=gu[:WIDTH].copy(),
                u=gu[WIDTH:].copy(),
                d=down.T.copy(),
                sha256=digest,
            )
            total_bytes += len(raw_gu) + len(raw_down)
            requests += 2
    metadata = {
        "expert_selection": selections,
        "range_read_payload_bytes": total_bytes,
        "range_read_payload_decimal_mb": total_bytes / 1e6,
        "tensor_range_requests_upper_bound": requests,
        "checkpoint_revision": REVISION,
    }
    return weights, metadata


def split_indices(seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    perm_in = rng.permutation(HIDDEN)
    perm_out = rng.permutation(HIDDEN)
    return {
        "train_in": np.sort(perm_in[: HIDDEN // 2]),
        "heldout_in": np.sort(perm_in[HIDDEN // 2 :]),
        "train_out": np.sort(perm_out[: HIDDEN // 2]),
        "heldout_out": np.sort(perm_out[HIDDEN // 2 :]),
    }


def cosine_rows(a: np.ndarray, b: np.ndarray) -> float:
    den = np.linalg.norm(a) * np.linalg.norm(b)
    if den == 0:
        return 0.0
    return float(np.dot(a, b) / den)


def exact_signature_cosines(a: ExpertWeights, b: ExpertWeights, ia: int, ib: int, in_coords: np.ndarray, out_coords: np.ndarray) -> dict[str, float]:
    return {
        "gate": cosine_rows(a.g[ia, in_coords], b.g[ib, in_coords]),
        "up": cosine_rows(a.u[ia, in_coords], b.u[ib, in_coords]),
        "down": cosine_rows(a.d[ia, out_coords], b.d[ib, out_coords]),
    }


def signature_min_score(cosines: dict[str, float]) -> float:
    return float(min(cosines["gate"], abs(cosines["up"]), abs(cosines["down"])))


def scale_relation(a: ExpertWeights, b: ExpertWeights, ia: int, ib: int, in_coords: np.ndarray, out_coords: np.ndarray) -> dict[str, float]:
    # Scale mapping canonical/a -> member/b: u_b ~= c u_a and d_b ~= d_a / c.
    ua = a.u[ia, in_coords].astype(np.float64)
    ub = b.u[ib, in_coords].astype(np.float64)
    da = a.d[ia, out_coords].astype(np.float64)
    db = b.d[ib, out_coords].astype(np.float64)
    c = float(np.dot(ub, ua) / max(np.dot(ua, ua), 1e-30))
    rd = float(np.dot(db, da) / max(np.dot(da, da), 1e-30))
    reciprocity = c * rd
    return {
        "scale_b_from_a": c,
        "down_scale_b_from_a": rd,
        "scale_reciprocity": reciprocity,
        "scale_reciprocity_abs_error": abs(reciprocity - 1.0),
    }


def neuron_replacement_error(a: ExpertWeights, b: ExpertWeights, ia: int, ib: int, scale: float, x: np.ndarray) -> float:
    ya = (silu(x @ a.g[ia]) * (x @ (a.u[ia] * scale)))[:, None] * (a.d[ia] / scale)
    yb = (silu(x @ b.g[ib]) * (x @ b.u[ib]))[:, None] * b.d[ib]
    return float(np.linalg.norm(yb - ya) / max(np.linalg.norm(yb), 1e-30))


def analyze_units(
    weights: dict[tuple[int, int], ExpertWeights],
    projection_dim: int,
    screen_threshold: float,
    seed: int,
) -> dict[str, Any]:
    keys = sorted(weights)
    splits = split_indices(seed)
    rng = np.random.default_rng(seed + 17)
    half = HIDDEN // 2
    pg = rng.normal(size=(half, projection_dim)).astype(np.float32)
    pu = rng.normal(size=(half, projection_dim)).astype(np.float32)
    pd = rng.normal(size=(half, projection_dim)).astype(np.float32)
    probe_x = rng.normal(size=(32, HIDDEN)).astype(np.float32)
    projected: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for key in keys:
        w = weights[key]
        zg = norm_rows(w.g[:, splits["train_in"]] @ pg)
        zu = norm_rows(w.u[:, splits["train_in"]] @ pu)
        zd = norm_rows(w.d[:, splits["train_out"]] @ pd)
        projected[key] = (zg, zu, zd)

    pair_stats = []
    candidate_records = []
    for pos_a, key_a in enumerate(keys):
        for key_b in keys[pos_a + 1 :]:
            zg_a, zu_a, zd_a = projected[key_a]
            zg_b, zu_b, zd_b = projected[key_b]
            cg = zg_a @ zg_b.T
            cu = np.abs(zu_a @ zu_b.T)
            cd = np.abs(zd_a @ zd_b.T)
            screen = np.minimum(cg, np.minimum(cu, cd))
            flat_idx = int(np.argmax(screen))
            max_ia, max_ib = np.unravel_index(flat_idx, screen.shape)
            max_screen = float(screen[max_ia, max_ib])

            topk = min(8, WIDTH)
            part = np.argpartition(-screen, topk - 1, axis=1)[:, :topk]
            candidates = set()
            for ia in range(WIDTH):
                for ib in part[ia]:
                    if float(screen[ia, ib]) >= screen_threshold:
                        candidates.add((int(ia), int(ib)))
            threshold_candidate_count = len(candidates)
            candidates.add((int(max_ia), int(max_ib)))

            exact_candidates = []
            for ia, ib in sorted(candidates):
                train_cos = exact_signature_cosines(weights[key_a], weights[key_b], ia, ib, splits["train_in"], splits["train_out"])
                held_cos = exact_signature_cosines(weights[key_a], weights[key_b], ia, ib, splits["heldout_in"], splits["heldout_out"])
                scale = scale_relation(weights[key_a], weights[key_b], ia, ib, splits["train_in"], splits["train_out"])
                rec = {
                    "key_a": list(key_a),
                    "key_b": list(key_b),
                    "neuron_a": ia,
                    "neuron_b": ib,
                    "screen_score": float(screen[ia, ib]),
                    "train_cosines": train_cos,
                    "heldout_cosines": held_cos,
                    "train_min_score": signature_min_score(train_cos),
                    "heldout_min_score": signature_min_score(held_cos),
                    "scale_relation": scale,
                    "sign_consistent_reciprocal_scaling": bool(np.sign(train_cos["up"]) * np.sign(train_cos["down"]) > 0),
                }
                exact_candidates.append(rec)
                if float(screen[ia, ib]) >= screen_threshold:
                    rec["heldout_neuron_replacement_relative_error"] = neuron_replacement_error(
                        weights[key_a], weights[key_b], ia, ib, scale["scale_b_from_a"], probe_x
                    )
                    candidate_records.append(rec)
            best = max(exact_candidates, key=lambda r: r["heldout_min_score"])
            pair_stats.append({
                "key_a": list(key_a),
                "key_b": list(key_b),
                "same_layer": bool(key_a[0] == key_b[0]),
                "same_expert_id": bool(key_a[1] == key_b[1]),
                "max_screen_score": max_screen,
                "candidate_count_at_screen_threshold": threshold_candidate_count,
                "best_exact_train_min_score": best["train_min_score"],
                "best_exact_heldout_min_score": best["heldout_min_score"],
                "best_exact_cosines_heldout": best["heldout_cosines"],
                "best_scale_reciprocity_abs_error": best["scale_relation"]["scale_reciprocity_abs_error"],
            })
    return {
        "pair_stats": pair_stats,
        "candidate_records": candidate_records,
        "split_sizes": {"input_train": half, "input_heldout": half, "output_train": half, "output_heldout": half},
        "projection_dim": projection_dim,
        "screen_threshold": screen_threshold,
    }


class UnionFind:
    def __init__(self, nodes: list[tuple[int, int, int]]):
        self.parent = {x: x for x in nodes}

    def find(self, x: tuple[int, int, int]) -> tuple[int, int, int]:
        p = self.parent[x]
        if p != x:
            self.parent[x] = self.find(p)
        return self.parent[x]

    def union(self, a: tuple[int, int, int], b: tuple[int, int, int]) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def eligible_matches(records: list[dict[str, Any]], threshold: float, reciprocity_tolerance: float) -> list[dict[str, Any]]:
    out = []
    for r in records:
        if not r["sign_consistent_reciprocal_scaling"]:
            continue
        if r["train_min_score"] < threshold or r["heldout_min_score"] < threshold:
            continue
        if r["scale_relation"]["scale_reciprocity_abs_error"] > reciprocity_tolerance:
            continue
        out.append(r)
    return out


def greedy_pair_assignments(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[tuple[int, int], tuple[int, int]], list[dict[str, Any]]] = {}
    for r in records:
        grouped.setdefault((tuple(r["key_a"]), tuple(r["key_b"])), []).append(r)
    selected = []
    for group in grouped.values():
        used_a = set()
        used_b = set()
        for r in sorted(group, key=lambda x: (x["heldout_min_score"], x["train_min_score"]), reverse=True):
            if r["neuron_a"] in used_a or r["neuron_b"] in used_b:
                continue
            used_a.add(r["neuron_a"])
            used_b.add(r["neuron_b"])
            selected.append(r)
    return selected


def build_components(weights: dict[tuple[int, int], ExpertWeights], matches: list[dict[str, Any]]) -> dict[tuple[int, int, int], tuple[int, int, int]]:
    nodes = [(k[0], k[1], n) for k in sorted(weights) for n in range(WIDTH)]
    uf = UnionFind(nodes)
    for r in greedy_pair_assignments(matches):
        a = (r["key_a"][0], r["key_a"][1], r["neuron_a"])
        b = (r["key_b"][0], r["key_b"][1], r["neuron_b"])
        uf.union(a, b)
    return {node: uf.find(node) for node in nodes}


def evaluate_reconstruction(
    weights: dict[tuple[int, int], ExpertWeights],
    components: dict[tuple[int, int, int], tuple[int, int, int]],
    matches: list[dict[str, Any]],
    seed: int,
    samples: int,
) -> dict[str, Any]:
    match_scale = {}
    for r in matches:
        a = (r["key_a"][0], r["key_a"][1], r["neuron_a"])
        b = (r["key_b"][0], r["key_b"][1], r["neuron_b"])
        match_scale[(a, b)] = r["scale_relation"]["scale_b_from_a"]
    component_members: dict[tuple[int, int, int], list[tuple[int, int, int]]] = {}
    for node, root in components.items():
        component_members.setdefault(root, []).append(node)
    canonical = {root: sorted(members)[0] for root, members in component_members.items()}

    # For noncanonical nodes, use the scale from the edge that connected them when available;
    # otherwise estimate against the component canonical neuron on all coordinates.
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(samples, HIDDEN)).astype(np.float32)
    expert_metrics = []
    total_norm = 0.0
    total_err = 0.0
    total_norm_rounded = 0.0
    total_err_rounded = 0.0
    replaced = 0
    for key in sorted(weights):
        w = weights[key]
        gr = w.g.copy()
        ur = w.u.copy()
        dr = w.d.copy()
        for neuron in range(WIDTH):
            node = (key[0], key[1], neuron)
            root = components[node]
            canon_node = canonical[root]
            if canon_node == node:
                continue
            replaced += 1
            ck = (canon_node[0], canon_node[1])
            cw = weights[ck]
            pair_key = (canon_node, node) if canon_node <= node else (node, canon_node)
            c = match_scale.get(pair_key)
            if c is None or pair_key[0] != canon_node:
                ua = cw.u[canon_node[2]].astype(np.float64)
                ub = w.u[neuron].astype(np.float64)
                c = float(np.dot(ub, ua) / max(np.dot(ua, ua), 1e-30))
            gr[neuron] = cw.g[canon_node[2]]
            ur[neuron] = cw.u[canon_node[2]] * c
            dr[neuron] = cw.d[canon_node[2]] / c
        a0 = silu(x @ w.g.T) * (x @ w.u.T)
        y0 = a0 @ w.d
        ar = silu(x @ gr.T) * (x @ ur.T)
        yr = ar @ dr
        gr16 = bf16_roundtrip(gr)
        ur16 = bf16_roundtrip(ur)
        dr16 = bf16_roundtrip(dr)
        ar16 = silu(x @ gr16.T) * (x @ ur16.T)
        yr16 = ar16 @ dr16
        denom = float(np.linalg.norm(y0))
        err = float(np.linalg.norm(y0 - yr))
        err16 = float(np.linalg.norm(y0 - yr16))
        total_norm += denom * denom
        total_err += err * err
        total_norm_rounded += denom * denom
        total_err_rounded += err16 * err16
        expert_metrics.append({
            "layer": key[0],
            "expert": key[1],
            "relative_output_error_unrounded_reconstruction": err / max(denom, 1e-30),
            "relative_output_error_bf16_rounded_reconstruction": err16 / max(denom, 1e-30),
        })
    return {
        "samples": samples,
        "replaced_noncanonical_neurons": replaced,
        "per_expert": expert_metrics,
        "aggregate_relative_output_error_unrounded_reconstruction": float(np.sqrt(total_err / max(total_norm, 1e-30))),
        "aggregate_relative_output_error_bf16_rounded_reconstruction": float(np.sqrt(total_err_rounded / max(total_norm_rounded, 1e-30))),
    }


def compression_metrics(weights: dict[tuple[int, int], ExpertWeights], components: dict[tuple[int, int, int], tuple[int, int, int]]) -> dict[str, Any]:
    total_slots = len(weights) * WIDTH
    unique_count = len(set(components.values()))
    duplicated_slots = total_slots - unique_count
    original = total_slots * BYTES_PER_NEURON
    # Conservative physical layout: BF16 canonical neuron payload once; every destination
    # slot stores a u32 canonical/permutation index, an f32 reciprocal scale, and a u16
    # source-neuron permutation index.  Small per-component header included.
    slot_index_bytes = 4 + 4 + 2
    component_header_bytes = 16
    encoded = unique_count * BYTES_PER_NEURON + total_slots * slot_index_bytes + unique_count * component_header_bytes
    return {
        "sampled_neuron_slots": total_slots,
        "unique_canonical_neurons": unique_count,
        "duplicate_or_reference_slots": duplicated_slots,
        "duplicate_slot_fraction": duplicated_slots / total_slots,
        "bytes_per_neuron_bf16": BYTES_PER_NEURON,
        "original_bf16_bytes": original,
        "permutation_encoded_bytes": encoded,
        "compression_ratio_vs_original": original / encoded,
        "size_ratio_vs_original": encoded / original,
        "physical_layout": "canonical BF16 neuron once + per-slot u32 canonical/permutation index + f32 reciprocal scale + u16 source-neuron index + 16B/component",
    }


def direction_only_matches(records: list[dict[str, Any]], threshold: float) -> list[dict[str, Any]]:
    return [
        r
        for r in records
        if r["sign_consistent_reciprocal_scaling"]
        and r["train_min_score"] >= threshold
        and r["heldout_min_score"] >= threshold
    ]


def evaluate_thresholds(weights: dict[tuple[int, int], ExpertWeights], records: list[dict[str, Any]], thresholds: list[float], reciprocity_tolerance: float, seed: int) -> list[dict[str, Any]]:
    out = []
    for threshold in thresholds:
        matches = eligible_matches(records, threshold, reciprocity_tolerance)
        direction_matches = direction_only_matches(records, threshold)
        assigned = greedy_pair_assignments(matches)
        components = build_components(weights, assigned)
        comp = compression_metrics(weights, components)
        recon = evaluate_reconstruction(weights, components, assigned, seed + int(threshold * 1000), 64)
        out.append({
            "threshold": threshold,
            "direction_only_edges_before_reciprocity_filter": len(direction_matches),
            "raw_eligible_match_edges": len(matches),
            "greedy_one_to_one_match_edges": len(assigned),
            **comp,
            "heldout_function_space": recon,
        })
    return out


def bf16_random_normal(shape: tuple[int, ...], scale: float, rng: np.random.Generator) -> np.ndarray:
    x = rng.normal(scale=scale, size=shape).astype(np.float32)
    return bf16_roundtrip(x)


def transplant_weights(base: ExpertWeights, rng: np.random.Generator, copies: int) -> tuple[ExpertWeights, dict[tuple[tuple[int, int], int, tuple[int, int], int], float]]:
    clone_key = (999, 1)
    g = bf16_random_normal(base.g.shape, 0.02, rng)
    u = bf16_random_normal(base.u.shape, 0.02, rng)
    d = bf16_random_normal(base.d.shape, 0.02, rng)
    permutation = rng.permutation(WIDTH)[:copies]
    scale_choices = np.asarray([0.5, 2.0, 4.0], dtype=np.float32)
    truth = {}
    base_key = (base.layer, base.expert)
    for pos, src in enumerate(permutation):
        dst = int(pos * WIDTH / copies)
        c = float(scale_choices[pos % len(scale_choices)])
        g[dst] = base.g[src]
        u[dst] = base.u[src] * c
        d[dst] = base.d[src] / c
        truth[(base_key, int(src), clone_key, dst)] = c
    clone = ExpertWeights(999, 1, "positive_control_transplant", None, g, u, d, "synthetic")
    return clone, truth


def synthetic_control_weights(seed: int, positive: bool, copies: int = 64) -> tuple[dict[tuple[int, int], ExpertWeights], dict[str, Any]]:
    rng = np.random.default_rng(seed)
    weights = {}
    for idx in range(3):
        g = bf16_random_normal((WIDTH, HIDDEN), 0.02, rng)
        u = bf16_random_normal((WIDTH, HIDDEN), 0.02, rng)
        d = bf16_random_normal((WIDTH, HIDDEN), 0.02, rng)
        weights[(998, idx)] = ExpertWeights(998, idx, "synthetic_control", None, g, u, d, "synthetic")
    truth = {}
    if positive:
        permutation = rng.permutation(WIDTH)[:copies]
        scale_choices = np.asarray([0.5, 2.0, 4.0], dtype=np.float32)
        for pos, src in enumerate(permutation):
            dst = int(pos * WIDTH / copies)
            c = float(scale_choices[pos % len(scale_choices)])
            weights[(998, 1)].g[dst] = weights[(998, 0)].g[src]
            weights[(998, 1)].u[dst] = weights[(998, 0)].u[src] * c
            weights[(998, 1)].d[dst] = weights[(998, 0)].d[src] / c
            truth[((998, 0), int(src), (998, 1), dst)] = c
    return weights, {"injected_copies": len(truth), "truth_edges": [list(k) for k in truth]}


def control_metrics(weights: dict[tuple[int, int], ExpertWeights], analysis: dict[str, Any], truth_edges: list[list[Any]] | None, seed: int) -> dict[str, Any]:
    matches = eligible_matches(analysis["candidate_records"], 0.95, 0.05)
    assigned = greedy_pair_assignments(matches)
    recovered = set()
    for r in assigned:
        a = tuple(r["key_a"])
        b = tuple(r["key_b"])
        recovered.add((tuple(a), int(r["neuron_a"]), tuple(b), int(r["neuron_b"])))
    truth = set()
    if truth_edges:
        for edge in truth_edges:
            truth.add((tuple(edge[0]), int(edge[1]), tuple(edge[2]), int(edge[3])))
    components = build_components(weights, assigned)
    comp = compression_metrics(weights, components)
    recon = evaluate_reconstruction(weights, components, assigned, seed, 64)
    assigned_scores = [r["heldout_min_score"] for r in assigned]
    return {
        "valid_edges_at_0p95": len(assigned),
        "injected_truth_edges": len(truth),
        "recovered_truth_edges": len(recovered & truth),
        "recall": len(recovered & truth) / max(len(truth), 1),
        "precision": len(recovered & truth) / max(len(recovered), 1),
        "assigned_heldout_min_score_min": float(min(assigned_scores)) if assigned_scores else None,
        "assigned_heldout_min_score_mean": float(np.mean(assigned_scores)) if assigned_scores else None,
        "pair_summary": summarize_pair_stats(analysis["pair_stats"]),
        "compression": comp,
        "heldout_function_space": recon,
    }


def summarize_pair_stats(pair_stats: list[dict[str, Any]]) -> dict[str, Any]:
    def summ(rows):
        if not rows:
            return {}
        vals = np.asarray([r["best_exact_heldout_min_score"] for r in rows])
        screen = np.asarray([r["max_screen_score"] for r in rows])
        return {
            "pairs": len(rows),
            "best_exact_heldout_min_score_max": float(vals.max()),
            "best_exact_heldout_min_score_p95": float(np.quantile(vals, 0.95)),
            "best_exact_heldout_min_score_mean": float(vals.mean()),
            "max_screen_score_max": float(screen.max()),
            "max_screen_score_p95": float(np.quantile(screen, 0.95)),
        }
    return {
        "same_layer": summ([r for r in pair_stats if r["same_layer"]]),
        "cross_layer": summ([r for r in pair_stats if not r["same_layer"]]),
        "same_expert_id_cross_layer": summ([r for r in pair_stats if not r["same_layer"] and r["same_expert_id"]]),
    }


def write_matches_csv(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "layer_a", "expert_a", "neuron_a", "layer_b", "expert_b", "neuron_b",
            "screen_score", "train_min", "heldout_min", "gate_ho", "up_ho", "down_ho", "scale", "scale_reciprocity_error", "neuron_replacement_rel_err",
        ])
        for r in records:
            writer.writerow([
                r["key_a"][0], r["key_a"][1], r["neuron_a"], r["key_b"][0], r["key_b"][1], r["neuron_b"],
                r["screen_score"], r["train_min_score"], r["heldout_min_score"],
                r["heldout_cosines"]["gate"], r["heldout_cosines"]["up"], r["heldout_cosines"]["down"],
                r["scale_relation"]["scale_b_from_a"], r["scale_relation"]["scale_reciprocity_abs_error"],
                r.get("heldout_neuron_replacement_relative_error"),
            ])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 10, 20, 39])
    parser.add_argument("--experts-per-layer", type=int, default=6)
    parser.add_argument("--projection-dim", type=int, default=256)
    parser.add_argument("--screen-threshold", type=float, default=0.30)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/phase2d_hf_cache"))
    parser.add_argument("--routing-summary", type=Path, default=Path("results/phase2/imatrix_routing_summary.json"))
    parser.add_argument("--output", type=Path, default=Path("results/phase2d/permutation_redundancy.json"))
    parser.add_argument("--matches-csv", type=Path, default=None)
    args = parser.parse_args()

    started = time.perf_counter()
    weights, load_metadata = load_real_experts(args)
    load_seconds = time.perf_counter() - started

    analysis_started = time.perf_counter()
    analysis = analyze_units(weights, args.projection_dim, args.screen_threshold, SEED)
    analysis_seconds = time.perf_counter() - analysis_started

    thresholds = [0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
    threshold_results = evaluate_thresholds(weights, analysis["candidate_records"], thresholds, 0.05, SEED + 300)

    # Independent random controls and a positive control on transplanted real weights.
    syn_pos, syn_pos_meta = synthetic_control_weights(SEED + 1000, positive=True)
    syn_pos_analysis = analyze_units(syn_pos, args.projection_dim, args.screen_threshold, SEED + 1100)
    syn_pos_metrics = control_metrics(syn_pos, syn_pos_analysis, syn_pos_meta["truth_edges"], SEED + 1200)

    syn_neg, _ = synthetic_control_weights(SEED + 2000, positive=False)
    syn_neg_analysis = analyze_units(syn_neg, args.projection_dim, args.screen_threshold, SEED + 2100)
    syn_neg_metrics = control_metrics(syn_neg, syn_neg_analysis, None, SEED + 2200)

    first_key = sorted(weights)[0]
    real_control = {first_key: weights[first_key]}
    clone, real_truth = transplant_weights(weights[first_key], np.random.default_rng(SEED + 3000), 64)
    real_control[(999, 1)] = clone
    real_control_analysis = analyze_units(real_control, args.projection_dim, args.screen_threshold, SEED + 3100)
    real_control_metrics = control_metrics(
        real_control,
        real_control_analysis,
        [list(k) for k in real_truth],
        SEED + 3200,
    )

    best_real = max(threshold_results, key=lambda x: x["compression_ratio_vs_original"])
    pair_count = len(analysis["pair_stats"])
    sampled_experts = len(weights)
    sampled_neurons = len(weights) * WIDTH
    positive_recalls = {
        "synthetic_positive": syn_pos_metrics["recall"],
        "real_weight_transplant_positive": real_control_metrics["recall"],
    }
    aggregate_error = best_real["heldout_function_space"]["aggregate_relative_output_error_unrounded_reconstruction"]
    if pair_count == 0:
        sampled_verdict = "INCONCLUSIVE"
        reason = (
            f"no expert pairs were compared because the run sampled {sampled_experts} expert(s); "
            f"synthetic positive recall={positive_recalls['synthetic_positive']:.6f}, "
            f"real transplant positive recall={positive_recalls['real_weight_transplant_positive']:.6f}"
        )
    else:
        meets_compression = best_real["compression_ratio_vs_original"] >= 2.0
        meets_error = aggregate_error <= 0.05
        sampled_verdict = "GO" if meets_compression and meets_error else "NO-GO"
        valid_edges = max(x["greedy_one_to_one_match_edges"] for x in threshold_results)
        reason = (
            f"{valid_edges} valid permutation+reciprocal-scaling matches in {sampled_neurons} sampled BF16 neurons "
            f"across {sampled_experts} experts and {pair_count} compared expert pairs; "
            f"synthetic positive recall={positive_recalls['synthetic_positive']:.6f}, "
            f"real transplant positive recall={positive_recalls['real_weight_transplant_positive']:.6f}; "
            "full-checkpoint coverage remains incomplete"
        )
    verdict = {
        "sampled_permutation_reciprocal_scaling_hypothesis": sampled_verdict,
        "full_checkpoint_impossibility": "INCONCLUSIVE",
        "reason": reason,
        "best_sampled_compression_ratio_vs_original": best_real["compression_ratio_vs_original"],
        "required_duplicate_slot_fraction_for_2x_physical_layout": 0.5014629388816645,
        "observed_duplicate_slot_fraction": best_real["duplicate_slot_fraction"],
        "compared_expert_pairs": pair_count,
        "positive_control_recall": positive_recalls,
    }
    output = {
        "experiment": "Phase 2D permutation-aware expert redundancy",
        "verdict": verdict,
        "seed": SEED,
        "repository": REPO,
        "revision": REVISION,
        "layers": args.layers,
        "experts_per_layer": args.experts_per_layer,
        "sampled_experts": len(weights),
        "sampled_neurons": len(weights) * WIDTH,
        "load_metadata": load_metadata,
        "method": {
            "gate_up_split": "first 512 rows gate, second 512 rows up, matching HF chunk(2, dim=-1)",
            "down_orientation": "down_proj columns transposed to neuron rows",
            "screen": "random projections on train coordinate half; exact train/heldout cosine validation on disjoint coordinates",
            "invariance": "joint permutation only; up/down reciprocal scaling; no rotations",
            "scale_reciprocity_tolerance": 0.05,
            "heldout_function_inputs": "64 independent standard-normal synthetic hidden states; not measured model activations",
        },
        "load_seconds": load_seconds,
        "analysis_seconds": analysis_seconds,
        "real_pair_summary": summarize_pair_stats(analysis["pair_stats"]),
        "real_threshold_results": threshold_results,
        "controls": {
            "synthetic_positive": syn_pos_metrics,
            "independent_random_negative": syn_neg_metrics,
            "real_weight_transplant_positive": real_control_metrics,
        },
        "wall_time_seconds": time.perf_counter() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True))
    if args.output.name == "permutation_redundancy.json":
        default_matches_csv = args.output.with_name("permutation_candidate_matches.csv")
        pair_path = args.output.with_name("permutation_pair_stats.json")
        matches_json_path = args.output.with_name("permutation_candidate_matches.json")
    else:
        default_matches_csv = args.output.with_name(f"{args.output.stem}_candidate_matches.csv")
        pair_path = args.output.with_name(f"{args.output.stem}_pair_stats.json")
        matches_json_path = args.output.with_name(f"{args.output.stem}_candidate_matches.json")
    matches_csv_path = args.matches_csv if args.matches_csv is not None else default_matches_csv
    write_matches_csv(matches_csv_path, analysis["candidate_records"])
    pair_path.write_text(json.dumps(analysis["pair_stats"], indent=2, sort_keys=True))
    matches_json_path.write_text(json.dumps(analysis["candidate_records"], indent=2, sort_keys=True))
    print(json.dumps({
        "output": str(args.output),
        "matches_csv": str(matches_csv_path),
        "matches_json": str(matches_json_path),
        "pair_stats": str(pair_path),
        "sampled_experts": len(weights),
        "range_read_mb": load_metadata["range_read_payload_decimal_mb"],
        "real_summary": output["real_pair_summary"],
        "best_threshold_result": max(threshold_results, key=lambda x: x["compression_ratio_vs_original"]),
        "controls": output["controls"],
        "wall_time_seconds": output["wall_time_seconds"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
