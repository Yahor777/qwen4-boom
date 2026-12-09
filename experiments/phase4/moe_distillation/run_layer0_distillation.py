#!/usr/bin/env python3
"""Run bounded original-weight layer0 MoE distillation screen."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_utils import DOMAINS, Qwen4Tiktoken, ids_digest, load_domain_token_ids
from moe_distill import (
    HIDDEN,
    NUM_EXPERTS,
    ReducedMoeStudent,
    build_text_config,
    embedding_lookup,
    ensure_config,
    evaluate_student,
    inverse_expert_positions,
    load_layer0_nonexpert,
    manual_mlp_input,
    router_probs,
    teacher_forward,
    topk_from_probs,
    train_student,
)
from qwen4_range import HfRangeReader, REVISION

ROOT = Path(__file__).resolve().parents[3]
SELECTIONS = Path(__file__).resolve().parent / "reference_inputs" / "layer0_selections.json"


def rss_bytes() -> int:
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def flatten_batch(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(-1, x.shape[-1]).float()


def domain_slices(tokens_per_domain: int, domains: list[str]) -> dict[str, slice]:
    return {domain: slice(i * tokens_per_domain, (i + 1) * tokens_per_domain) for i, domain in enumerate(domains)}


def add_tokenwise_records(rows: list[dict], architecture: str, mode: str, split: str, metrics: dict, slices: dict[str, slice]) -> dict:
    """Append per-token rows and return aggregate metrics without arrays."""
    tokenwise = metrics.get("tokenwise")
    if tokenwise:
        index_to_domain = {}
        for domain, sl in slices.items():
            for i in range(sl.start, sl.stop):
                index_to_domain[i] = domain
        n = len(tokenwise["output_mse"])
        for i in range(n):
            rows.append({
                "architecture": architecture,
                "mode": mode,
                "split": split,
                "token_index": i,
                "domain": index_to_domain.get(i, "unknown"),
                **{key: tokenwise[key][i] for key in tokenwise},
            })
    return {k: v for k, v in metrics.items() if k != "tokenwise"}


def leakage_audit(domain_data: dict) -> dict:
    chunk_hashes = {}
    exact_collisions = []
    for domain, item in domain_data.items():
        for split, ids in item["chunks"].items():
            h = ids_digest(ids)
            key = (domain, split)
            chunk_hashes[key] = h
    inverse = {}
    for key, h in chunk_hashes.items():
        if h in inverse:
            exact_collisions.append({"a": inverse[h], "b": key})
        inverse[h] = key
    return {
        "status": "PASS" if not exact_collisions else "FAIL",
        "method": "exact chunk token-id hash disjointness inside calibration/validation/test; split boundaries are disjoint by construction; PR8 output-influence selections are used, local-frequency selections are not used",
        "exact_chunk_collisions": exact_collisions,
        "chunk_hashes": {"|".join(k): v for k, v in chunk_hashes.items()},
    }


def analytic_size(num_experts: int) -> dict:
    expert_params = int(num_experts) * 3_145_728
    router_params = int(num_experts) * HIDDEN
    return {
        "evidence_type": "ANALYTICAL",
        "scope": "one MoE layer only; excludes attention, PLE, non-expert tensors, metadata, serializer overhead and shared expert unless explicitly listed",
        "experts_per_layer": int(num_experts),
        "routed_expert_params_per_layer": expert_params,
        "bf16_expert_bytes_per_layer": expert_params * 2,
        "router_params_per_layer": router_params,
        "bf16_router_bytes_per_layer": router_params * 2,
        "shared_expert_params_per_layer": 3 * HIDDEN * 512 + HIDDEN,
        "shared_expert_bf16_bytes_per_layer": (3 * HIDDEN * 512 + HIDDEN) * 2,
        "projected_uniform_40layer_expert_payload_bytes": expert_params * 2 * 40,
        "lora_rank_if_used": 8,
        "unmerged_lora_params_per_layer": int(num_experts) * 8 * (512 + HIDDEN),
        "unmerged_lora_bf16_bytes_per_layer": int(num_experts) * 8 * (512 + HIDDEN) * 2,
        "projected_unmerged_lora_bf16_bytes_40layer_uniform": int(num_experts) * 8 * (512 + HIDDEN) * 2 * 40,
        "adapter_merge_note": "LoRA is mergeable into down_proj before quantization; unmerged bytes are training-artifact overhead, not necessary runtime overhead",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default=str(ROOT / "data" / "hf_cache_phase4"))
    parser.add_argument("--out-dir", default=str(ROOT / "results" / "phase4" / "moe_distillation"))
    parser.add_argument("--tokens-per-domain", type=int, default=64, help="fixed pre-registered screen width; other values are smoke-only")
    parser.add_argument("--architectures", default="e128_pr8,e160_pr8,perlayer_total5760_layer0,perlayer_total6080_layer0")
    parser.add_argument("--modes", default="router,combined")
    parser.add_argument("--expert-train-mode", default="lora", choices=["lora", "full", "freeze"])
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--steps-per-epoch", type=int, default=4)
    parser.add_argument("--batch-tokens", type=int, default=224)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--smoke", action="store_true", help="use tiny data/training settings for implementation validation only")
    parser.add_argument("--domains", default=",".join(DOMAINS), help="comma-separated domain subset; default is the full pre-registered domain set")
    parser.add_argument("--smoke-experts", type=int, default=12, help="smoke-only cap on student experts, never valid for evidence")
    args = parser.parse_args()

    if args.smoke:
        args.tokens_per_domain = 16
        args.epochs = 1
        args.steps_per_epoch = 1
        args.batch_tokens = 32
    elif args.tokens_per_domain != 64:
        raise ValueError("non-smoke screen evidence requires the pre-registered --tokens-per-domain 64")

    started = time.time()
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reader = HfRangeReader(args.cache_dir)
    config_path = ensure_config(reader)
    tokenizer_path = reader.fetch_small_file("tiktoken.model")
    tokenizer = Qwen4Tiktoken(tokenizer_path)

    selected_domains = [x.strip() for x in args.domains.split(",") if x.strip()]
    unknown_domains = sorted(set(selected_domains) - set(DOMAINS))
    if unknown_domains:
        raise ValueError(f"unknown domains: {unknown_domains}")
    # Split chunks use the same width as evaluation rows, so domain slices remain
    # aligned for both the pre-registered 64-token screen and smaller smoke runs.
    domain_data, _ = load_domain_token_ids(ROOT, tokenizer, chunk_tokens=args.tokens_per_domain)
    leakage = leakage_audit(domain_data)
    if leakage["status"] != "PASS":
        raise RuntimeError("leakage audit failed")

    split_ids = {}
    for split in ["calibration", "validation", "test"]:
        rows = []
        for domain in selected_domains:
            ids = domain_data[domain]["chunks"][split]
            ids = ids[: args.tokens_per_domain]
            rows.append(torch.tensor(ids, dtype=torch.long))
        split_ids[split] = torch.stack(rows, dim=0)

    selections_doc = json.loads(SELECTIONS.read_text())
    arch_docs = selections_doc["architectures"]
    requested_archs = [x.strip() for x in args.architectures.split(",") if x.strip()]
    unknown = sorted(set(requested_archs) - set(arch_docs))
    if unknown:
        raise ValueError(f"unknown architectures: {unknown}")

    config = build_text_config(config_path)
    layer = load_layer0_nonexpert(reader, config)

    # Compute real embedding-derived layer0 MLP inputs for all splits.
    mlp_inputs = {}
    embeddings_meta = {}
    with torch.no_grad():
        # Run one batched attention pass rather than three separate split passes.
        # Split membership is preserved by row order: calibration rows, then
        # validation rows, then test rows; domains are ordered identically inside
        # each split.
        split_order = ["calibration", "validation", "test"]
        all_ids = torch.cat([split_ids[split] for split in split_order], dim=0)
        emb_all = embedding_lookup(reader, all_ids)
        mlp_all = manual_mlp_input(layer, emb_all.float())
        rows_per_split = len(selected_domains)
        for i, split in enumerate(split_order):
            ids = split_ids[split]
            emb_shape = list(emb_all[i * rows_per_split : (i + 1) * rows_per_split].shape)
            embeddings_meta[split] = {"shape": emb_shape, "unique_tokens": int(torch.unique(ids).numel())}
            mlp_inputs[split] = flatten_batch(mlp_all[i * rows_per_split : (i + 1) * rows_per_split])

    router_weight = layer.mlp.gate.weight.detach().float().clone()
    shared = {
        "gate_proj.weight": layer.mlp.shared_expert.gate_proj.weight.detach().float().clone(),
        "up_proj.weight": layer.mlp.shared_expert.up_proj.weight.detach().float().clone(),
        "down_proj.weight": layer.mlp.shared_expert.down_proj.weight.detach().float().clone(),
    }
    shared_gate = layer.mlp.shared_expert_gate.weight.detach().float().clone()

    # Determine the union of experts needed by teacher activations and student initialization.
    teacher_routing = {}
    activated = set()
    with torch.no_grad():
        for split, x in mlp_inputs.items():
            probs = router_probs(x, router_weight)
            values, indices = topk_from_probs(probs)
            teacher_routing[split] = {"probs": probs, "top_values": values, "top_indices": indices}
            activated.update(int(v) for v in torch.unique(indices).tolist())
    student_required = set()
    for arch in requested_archs:
        experts_for_cache = [int(x) for x in arch_docs[arch]["experts"]]
        if args.smoke:
            experts_for_cache = experts_for_cache[: args.smoke_experts]
        student_required.update(experts_for_cache)
    loaded_expert_ids = sorted(activated | student_required)
    expert_positions = inverse_expert_positions(loaded_expert_ids)

    download_started = time.time()
    cache_before = reader.cache_bytes()
    gate_up = reader.read_tensor("model.language_model.layers.0.mlp.experts.gate_up_proj", rows=loaded_expert_ids).float()
    down = reader.read_tensor("model.language_model.layers.0.mlp.experts.down_proj", rows=loaded_expert_ids).float()
    expert_download_seconds = time.time() - download_started

    artifact_key_payload = {
        "revision": REVISION,
        "domains": selected_domains,
        "tokens_per_domain": args.tokens_per_domain,
        "domain_token_hashes": {d: domain_data[d]["token_ids_sha256"] for d in selected_domains},
        "chunk_tokens": args.tokens_per_domain,
        "split_order": ["calibration", "validation", "test"],
        "layer": 0,
    }
    artifact_key = hashlib.sha256(json.dumps(artifact_key_payload, sort_keys=True).encode()).hexdigest()[:24]
    artifact_path = Path(args.cache_dir) / "artifacts" / f"teacher_layer0_{artifact_key}.pt"
    teacher_batches = {}
    if artifact_path.exists():
        loaded_artifact = torch.load(artifact_path, map_location="cpu", weights_only=False)
        teacher_batches = loaded_artifact["teacher_batches"]
    else:
        with torch.no_grad():
            for split, x in mlp_inputs.items():
                teacher_batches[split] = teacher_forward(
                    x,
                    router_weight,
                    gate_up,
                    down,
                    loaded_expert_ids,
                    shared,
                    shared_gate,
                )
                # Preserve routing computed before loading; verify exact equality.
                if not torch.equal(teacher_batches[split].top_indices, teacher_routing[split]["top_indices"]):
                    raise RuntimeError(f"teacher routing mismatch in {split}")
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"artifact_key_payload": artifact_key_payload, "teacher_batches": teacher_batches}, artifact_path)

    slices = domain_slices(args.tokens_per_domain, selected_domains)
    results = []
    tokenwise_rows = []
    modes = [x.strip() for x in args.modes.split(",") if x.strip()]
    for arch in requested_archs:
        selected = [int(x) for x in arch_docs[arch]["experts"]]
        if args.smoke:
            selected = selected[: args.smoke_experts]
        student = ReducedMoeStudent(
            selected,
            expert_positions,
            router_weight,
            gate_up,
            down,
            shared,
            shared_gate,
            lora_rank=8,
        )
        untrained_val_raw = evaluate_student(student, teacher_batches["validation"], slices, use_lora=False, return_tokenwise=True)
        untrained_test_raw = evaluate_student(student, teacher_batches["test"], slices, use_lora=False, return_tokenwise=True)
        untrained_val = add_tokenwise_records(tokenwise_rows, arch, "untrained", "validation", untrained_val_raw, slices)
        untrained_test = add_tokenwise_records(tokenwise_rows, arch, "untrained", "test", untrained_test_raw, slices)
        row = {
            "architecture": arch,
            "num_experts": len(selected),
            "selected_experts_sha256": ids_digest(selected),
            "untrained_validation": untrained_val,
            "untrained_test": untrained_test,
            "analytic_size": analytic_size(len(selected)),
            "trained": {},
        }
        for mode in modes:
            # Reset a fresh student for each mode so results are independent.
            student_mode = ReducedMoeStudent(
                selected,
                expert_positions,
                router_weight,
                gate_up,
                down,
                shared,
                shared_gate,
                lora_rank=8,
            )
            train_info = train_student(
                student_mode,
                teacher_batches["calibration"],
                teacher_batches["validation"],
                slices,
                slices,
                mode=mode,
                expert_train_mode=args.expert_train_mode,
                epochs=args.epochs,
                steps_per_epoch=args.steps_per_epoch,
                batch_tokens=args.batch_tokens,
                lr=args.lr,
            )
            val_raw = evaluate_student(student_mode, teacher_batches["validation"], slices, use_lora=True, return_tokenwise=True)
            test_raw = evaluate_student(student_mode, teacher_batches["test"], slices, use_lora=True, return_tokenwise=True)
            val = add_tokenwise_records(tokenwise_rows, arch, mode, "validation", val_raw, slices)
            test = add_tokenwise_records(tokenwise_rows, arch, mode, "test", test_raw, slices)
            row["trained"][mode] = {
                "train_info": train_info,
                "validation": val,
                "test": test,
                "validation_mse_improvement_vs_untrained": 1.0 - val["output_mse_mean"] / max(untrained_val["output_mse_mean"], 1e-30),
                "test_mse_improvement_vs_untrained": 1.0 - test["output_mse_mean"] / max(untrained_test["output_mse_mean"], 1e-30),
            }
            del student_mode
        results.append(row)
        del student

    manifest = reader.cache_manifest()
    output = {
        "evidence_type": "MEASURED layer-level teacher-student feasibility screen; SURROGATE for end-to-end quality" if not args.smoke else "SMOKE implementation test, not evidence",
        "checkpoint": {"repo": "Qwen/Qwen4-35B-A3B", "revision": REVISION, "teacher_precision": "original BF16 weights upcast to FP32 for CPU computation"},
        "seed": 20261209,
        "git_sha_at_start": git_sha(),
        "command": " ".join(sys.argv),
        "args": vars(args),
        "domains": selected_domains,
        "domain_data": {k: {kk: vv for kk, vv in v.items() if kk != "chunks"} for k, v in domain_data.items()},
        "leakage_audit": leakage,
        "embeddings_meta": embeddings_meta,
        "teacher": {
            "layer": 0,
            "activated_unique_experts_all_splits": len(activated),
            "loaded_union_experts": len(loaded_expert_ids),
            "loaded_union_expert_ids_sha256": ids_digest(loaded_expert_ids),
            "cache_before_note": "cache may already contain expert rows from a prior run; use cache_total_bytes for physical local cache accounting",
            "cache_bytes_before_expert_row_read_call": cache_before,
            "expert_row_fetch_seconds": expert_download_seconds,
        },
        "teacher_artifact_path": str(artifact_path),
        "resource_usage": {
            "peak_rss_bytes": rss_bytes(),
            "cache_total_bytes": manifest["total_bytes"],
            "cache_budget_bytes": manifest["budget_bytes"],
            "wall_time_seconds": time.time() - started,
            "peak_vram_bytes": 0,
            "gpu_used": False,
        },
        "results": results,
        "not_measured": [
            "end-to-end PPL/KL/top-p agreement",
            "complete-model physical artifact",
            "model loading time",
            "prefill/decode tokens per second",
            "downstream hidden-state propagation beyond layer0 MLP output",
        ],
    }
    suffix = "smoke" if args.smoke else "screen"
    out_json = out_dir / f"layer0_distillation_{suffix}.json"
    out_json.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")

    csv_path = out_dir / f"layer0_distillation_{suffix}.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["architecture", "mode", "split", "output_mse_mean", "router_kl_mean", "effective_experts_mean", "teacher_survivor_mass_mean", "mse_improvement_vs_untrained"])
        for row in results:
            for split_name, metrics in [("validation", row["untrained_validation"]), ("test", row["untrained_test"])]:
                writer.writerow([row["architecture"], "untrained", split_name, metrics["output_mse_mean"], metrics["router_kl_mean"], metrics["effective_experts_mean"], metrics["teacher_survivor_mass_mean"], 0.0])
            for mode, trained in row["trained"].items():
                for split_name in ["validation", "test"]:
                    metrics = trained[split_name]
                    key = f"{split_name}_mse_improvement_vs_untrained"
                    writer.writerow([row["architecture"], mode, split_name, metrics["output_mse_mean"], metrics["router_kl_mean"], metrics["effective_experts_mean"], metrics["teacher_survivor_mass_mean"], trained[key]])
    tokenwise_path = out_dir / f"layer0_distillation_{suffix}_tokenwise.csv"
    with tokenwise_path.open("w", newline="") as f:
        fieldnames = ["architecture", "mode", "split", "token_index", "domain", "output_mse", "router_kl", "router_entropy", "effective_experts", "teacher_survivor_mass", "teacher_top8_survivor_weight", "top8_overlap", "teacher_mass_captured_by_student_top8"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(tokenwise_rows)
    print(json.dumps({"json": str(out_json), "csv": str(csv_path), "tokenwise_csv": str(tokenwise_path), "cache_bytes": manifest["total_bytes"], "peak_rss_bytes": rss_bytes(), "wall_time_seconds": time.time() - started}, indent=2))


if __name__ == "__main__":
    main()
