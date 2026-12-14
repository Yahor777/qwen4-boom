#!/usr/bin/env python3
"""Consolidate Phase 8 correctness, environment and data audit artifacts."""

import csv
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/phase8/reference_correct"
DATA = Path("/home/ubuntu/data/phase8_reference")


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def domain_stats(rows):
    out = {}
    for cand in sorted({r["candidate_id"] for r in rows}):
        ds = [float(r["mean_kl"]) for r in rows if r["candidate_id"] == cand and r["domain"] != "ALL"]
        allrow = next((r for r in rows if r["candidate_id"] == cand and r["domain"] == "ALL"), None)
        out[cand] = {
            "mean_domain_kld": sum(ds) / len(ds),
            "max_domain_kld": max(ds),
            "mean_token_kld": float(allrow["mean_kl"]) if allrow else None,
            "p90_token_kld": float(allrow["p90_kl"]) if allrow else None,
            "p99_token_kld": float(allrow["p99_kl"]) if allrow else None,
            "delta_nll": float(allrow["delta_nll"]) if allrow else None,
            "ppl_ratio": float(allrow["ppl_ratio"]) if allrow else None,
            "top1": float(allrow["top1"]) if allrow else None,
        }
    return out


def main():
    repl = read_csv(OUT / "EXPERT_REPLACEMENT.csv")
    mixed = read_csv(OUT / "MIXED_PLE_VALIDATION.csv")
    residual_manifest = json.loads((OUT / "RESIDUAL_MANIFEST.json").read_text())
    native_capture = json.loads((OUT / "NATIVE_CAPTURE_RAW.json").read_text())
    mixed_runs = json.loads((OUT / "MIXED_PLE_RUNS.json").read_text())
    equivalence = json.loads((OUT / "MIXED_PLE_RUNTIME_EQUIVALENCE.json").read_text())
    allocation_audit = json.loads((OUT / "MIXED_PLE_ALLOCATION_AUDIT.json").read_text())
    corpus_manifest = json.loads((ROOT / "data/phase8/independent_domains/CORPUS_MANIFEST.json").read_text())

    rstats = domain_stats(repl)
    mstats = domain_stats(mixed)
    def replacement_all_row(candidate):
        return next(r for r in repl if r["candidate_id"] == candidate and r["domain"] == "ALL")

    def hidden_zero(row):
        return all(float(row[f"hidden_l{layer}_mean_rel_l2"]) == 0.0 for layer in (11, 20, 30))

    zero_row = replacement_all_row("zero_control")
    native_row = replacement_all_row("native_iq3_replacement")
    native_exact_positions = int(residual_manifest["methods"]["native_iq3_replacement"]["exact_zero_positions"])
    native_positions = int(residual_manifest["position_alignment"]["native_positions"])
    controls = {
        "zero_control_pass": rstats["zero_control"]["mean_token_kld"] <= 1e-4 and rstats["zero_control"]["top1"] >= 0.999 and hidden_zero(zero_row),
        "native_iq3_replacement_pass": rstats["native_iq3_replacement"]["mean_token_kld"] <= 1e-4 and rstats["native_iq3_replacement"]["top1"] >= 0.999 and hidden_zero(native_row) and native_exact_positions == native_positions,
        "exact_bf16_ple_control_pass": mstats["exact_bf16_control"]["mean_token_kld"] <= 1e-4 and mstats["exact_bf16_control"]["top1"] >= 0.999,
    }
    controls["all_pass"] = all(controls.values())
    reference_correctness = {
        "controls": controls,
        "position_alignment": residual_manifest["position_alignment"],
        "offline_iq3_vs_captured_native": residual_manifest["offline_iq3_vs_captured_native"],
        "replacement_methods": {k: {x: v[x] for x in ("sha256", "mean_relative_l2_to_native_iq3", "p90_relative_l2_to_native_iq3", "max_relative_l2_to_native_iq3", "exact_zero_positions")} for k, v in residual_manifest["methods"].items()},
        "expert_replacement_downstream": rstats,
        "mixed_ple_downstream": mstats,
        "runtime_equivalence": equivalence,
        "conclusion": ("reference-correct replacement controls pass; Phase7 raw parallel-microbatch order was corrected before residual construction; captured native runtime output is the reference for replay deltas" if controls["all_pass"] else "reference-correct replacement controls FAIL; downstream replacement metrics must not be interpreted as validated until control failures are resolved"),
    }
    (OUT / "REFERENCE_CORRECTNESS.json").write_text(json.dumps(reference_correctness, indent=2) + "\n")

    try:
        nvidia = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], text=True).strip()
    except Exception as e:
        nvidia = f"unavailable: {e}"
    router_summary_path = OUT / "ROUTER_CHANGE_SUMMARY.json"
    router_wall = 0.0
    if router_summary_path.exists():
        rs = json.loads(router_summary_path.read_text())
        router_wall = sum(float(x["wall_s"]) for x in rs["runs"].values())
    mixed_reference_wall = float(mixed_runs["reference_generation_wall_s"])
    gpu_total = float(native_capture["wall_s"]) + float(residual_manifest["gpu_wall_s_streaming_expert_evaluation"]) + float(json.loads((OUT / "EXPERT_REPLACEMENT_RUNS.json").read_text())["gpu_wall_new_replays_s"]) + float(mixed_runs["gpu_wall_total_including_reference_s"]) + router_wall
    gpu_env = {
        "gpu": nvidia,
        "torch_cuda_note": "PyTorch CUDA used for offline expert candidate evaluation; llama.cpp CUDA build used for controlled runtime",
        "controlled_runtime_core_sha256": "6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033",
        "bf16_ple_sha256": "7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49",
        "gpu_wall_accounting_s": {
            "native_capture_including_zero_control": float(native_capture["wall_s"]),
            "streaming_expert_candidate_evaluation": float(residual_manifest["gpu_wall_s_streaming_expert_evaluation"]),
            "replacement_replays_after_zero": float(json.loads((OUT / "EXPERT_REPLACEMENT_RUNS.json").read_text())["gpu_wall_new_replays_s"]),
            "mixed_reference_generation": mixed_reference_wall,
            "mixed_validation_runs": float(mixed_runs["validation_runs_wall_s"]),
            "router_capture": router_wall,
            "conservative_total": gpu_total,
            "cap": 900.0,
        },
        "peak_vram_mib": {
            "native_capture": native_capture["peak_vram_mib"],
            "residual_export": residual_manifest["gpu_peak_memory_bytes"] / 1048576,
            "mixed_reference": mixed_runs.get("reference_generation_peak_vram_mib"),
        },
        "hardware_boundary": "Tesla T4 research measurements only; not RX570/Polaris performance or compatibility evidence",
    }
    (OUT / "GPU_ENVIRONMENT.json").write_text(json.dumps(gpu_env, indent=2) + "\n")

    data_audit = {
        "phase8_independent_corpus": corpus_manifest,
        "phase8_corpus_file_sha256": sha256_file(ROOT / corpus_manifest["corpus"]),
        "phase6_replacement_corpus": {
            "path": "results/phase6/downstream_aware/phase6_test_corpus.txt",
            "sha256": sha256_file(ROOT / "results/phase6/downstream_aware/phase6_test_corpus.txt"),
            "use": "heldout replacement replay only; no training/tuning",
        },
        "activation_source": residual_manifest["activation_identity"],
        "selector_leakage_policy": allocation_audit["validation_usage"],
        "selector_source": allocation_audit["selector_source"],
        "allocation_coverage": allocation_audit["counts"],
        "independence_checks": {
            "all_domains_roundtrip_exact": all(x["roundtrip_exact_ids"] for x in corpus_manifest["domains"]),
            "max_exact_32token_shingle_overlap_with_prior": max((x["exact_32token_shingle_overlap_with_prior"] for x in corpus_manifest["domains"] if x["exact_32token_shingle_overlap_with_prior"] is not None), default=None),
            "domain_overlap_counts": {x["domain"]: x["exact_32token_shingle_overlap_with_prior"] for x in corpus_manifest["domains"]},
            "overlap_status": {x["domain"]: x.get("overlap_status", "measured") for x in corpus_manifest["domains"]},
        },
        "large_tensors_not_committed": [
            "/home/ubuntu/data/phase8_reference/*_delta_l10.f32",
            "/home/ubuntu/data/phase8_reference/mixed_ple/reference/phase8_ref.kld",
            "/home/ubuntu/data/phase8_reference/mixed_ple/combined10/ple_debug.bin",
        ],
    }
    (OUT / "DATA_AUDIT.json").write_text(json.dumps(data_audit, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"gpu_total_s": gpu_total, "controls": controls, "audit": "written"}))


if __name__ == "__main__":
    main()
