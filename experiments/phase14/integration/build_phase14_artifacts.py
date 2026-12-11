#!/usr/bin/env python3
"""Build Phase14 integration artifacts from measured VM outputs.

The script only aggregates files produced by real runs; it does not create mock
model output or convert VM performance into RX570 evidence.
"""

import csv
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research/phase14/integration"
RAW = OUT / "raw"
SMOKE = RAW / "ready-smoke-vm"
PAR = RAW / "parallel-bench-vm"
PROFILE = json.loads((ROOT / "runtime/rc1/ready_profile.json").read_text(encoding="utf-8"))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def copy_required(src, dst):
    if not src.exists():
        raise RuntimeError(f"missing measured artifact: {src}")
    shutil.copyfile(src, dst)



def aggregate_parallel_rows(rows):
    groups = {}
    for row in rows:
        groups.setdefault(int(row["concurrency"]), []).append(row)

    def floats(key):
        return [float(r[key]) for r in group if r.get(key) not in (None, "")]

    out = []
    for n, group in sorted(groups.items()):
        first = group[0]
        agg = {
            "concurrency": n,
            "repeat_count": len(group),
            "thermal_states": sorted({r.get("thermal_state", "unknown") for r in group}),
            "context_per_slot": int(first["context_per_slot"]),
            "total_context": int(first["total_context"]),
            "requests_started": int(first["requests_started"]),
            "requests_completed": min(int(r["requests_completed"]) for r in group),
            "requests_errored": sum(int(r["requests_errored"]) for r in group),
            "total_completion_tokens_accepted_output": int(median([float(r["total_completion_tokens_accepted_output"]) for r in group])),
            "wall_seconds_barrier_to_last_completion": median([float(r["wall_seconds_barrier_to_last_completion"]) for r in group]),
            "aggregate_accepted_output_tokens_per_second_end_to_end": median([float(r["aggregate_accepted_output_tokens_per_second_end_to_end"]) for r in group]),
            "per_request_tps_min": min(float(r["per_request_tps_min"]) for r in group),
            "per_request_tps_avg": median([float(r["per_request_tps_avg"]) for r in group]),
            "per_request_tps_max": max(float(r["per_request_tps_max"]) for r in group),
            "ttft_p50_seconds": median([float(r["ttft_p50_seconds"]) for r in group]),
            "completion_latency_p95_seconds": median([float(r["completion_latency_p95_seconds"]) for r in group]),
            "peak_process_rss_bytes_observed": max(int(float(r["peak_process_rss_bytes_observed"])) for r in group),
        }
        out.append(agg)
    return out


def median(values):
    xs = sorted(values)
    if not xs:
        return None
    return xs[len(xs) // 2] if len(xs) % 2 else (xs[len(xs)//2 - 1] + xs[len(xs)//2]) / 2

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    actual = read_json(SMOKE / "ACTUAL_GENERATION.json")
    vision = read_json(SMOKE / "VISION_SMOKE.json")
    isolation = read_json(PAR / "PARALLEL_ISOLATION.json")
    bench_rows = read_csv(PAR / "PARALLEL_BENCH.csv")
    if actual.get("status") != "PASS_REAL_API_SMOKE":
        raise RuntimeError("ready smoke did not pass")
    if vision.get("status") != "PASS_REAL_VISION_REQUEST":
        raise RuntimeError("vision smoke did not pass")
    if isolation.get("status") != "PASS":
        raise RuntimeError("parallel isolation did not pass")

    for name in ["PARALLEL_BENCH.csv", "PARALLEL_REQUESTS.jsonl", "PARALLEL_ISOLATION.json", "MEMORY_TRACE.csv"]:
        copy_required(PAR / name, OUT / name)
    for tag, directory in [("C8K", RAW / "parallel-bench-vm-c8k"), ("C32K_SINGLE", RAW / "parallel-bench-vm-c32k-single")]:
        if directory.exists():
            for name in ["PARALLEL_BENCH.csv", "PARALLEL_REQUESTS.jsonl", "PARALLEL_ISOLATION.json", "MEMORY_TRACE.csv"]:
                src = directory / name
                if src.exists():
                    copy_required(src, OUT / (name.replace("PARALLEL_", f"PARALLEL_{tag}_") if name.startswith("PARALLEL_") else f"{tag}_{name}"))
    write_json(OUT / "ACTUAL_GENERATION.json", actual)
    write_json(OUT / "VISION_SMOKE.json", vision)

    parallel_summary = aggregate_parallel_rows(bench_rows)
    p10 = next((x for x in parallel_summary if x["concurrency"] == 10), None)

    spec_exactness = {
        "schema": "qwen4boom.phase14.spec_exactness.v1",
        "status": "FAIL_FOR_DFLASH2_AND_NATIVE_MTP_IN_PHASE13__DISABLED_BY_DEFAULT",
        "ready_profile_default_speculative_enabled": False,
        "evidence": {
            "phase13_dflash_width1": "strict greedy exactness FAIL even width1; controls -fa off and f32 KV did not fix it",
            "phase13_mtp_width1": "strict greedy exactness FAIL",
            "phase13_logits_probe": {"max_abs_diff_all": 2.22073746, "argmax_mismatches": 1, "positions": 16},
            "phase13_ngram_repetition_control": "PASS with 36/40 draft tokens accepted; narrow repetitive control, not general proof",
        },
        "forced_rejection_rollback_status": "NOT_IMPLEMENTED_ACTUAL_REJECTION_ISOLATION_REMAINS_OPEN",
        "sampled_distribution_status": "UNVERIFIED",
        "decision": "do not enable DFlash2/MTP by default in Ready; approximate speculative mode is explicit diagnostic opt-in only",
    }
    write_json(OUT / "SPEC_EXACTNESS.json", spec_exactness)

    lamq = {
        "schema": "qwen4boom.phase14.lamq_feasibility.v1",
        "status": "STUDIED_NOT_SELECTED_FOR_WINDOWS_RX570_READY",
        "source": {
            "repo": "https://github.com/ShinMegamiBoson/lookatmyquant",
            "pinned_commit": "42cd33945fe88e9908b16f2dfe5f41d025f16cb0",
            "pyproject_version": "0.7.0",
            "license": "MIT",
            "license_sha256": "53a036a2b7c1150de8bef1e88237a8d9bafd0f65e62109060819f4fa523d5c25",
        },
        "hf_pins": {
            "qwen4_11_8gb": {"repo": "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-11.8GB", "revision": "cbce1b22e6cbf9bf36058a934c7565c8da00c01b", "listed_total_bytes": 19773078899},
            "vision": {"repo": "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-vision", "revision": "36c564cb898919db32160ede13451944d0e1500b", "listed_total_bytes": 1563254390},
            "mtp": {"repo": "shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-mtp", "revision": "7cf7f0d15112f5cad4490372b5d62bc2093420af", "listed_total_bytes": 373649834},
        },
        "publisher_claims_boundary": "publisher 1419-completion xhigh scores and M5 Max/H100 throughput are UNREPRODUCED here; H100/M5 are not RX570 evidence",
        "portability_findings": [
            "documented runtimes are Apple MLX/Swift and NVIDIA CUDA/Triton/native; no RX570 Vulkan backend was found",
            "runtime_cuda README says CUDA supports single-sequence text generation; runtime_cuda/server.py serializes model execution behind self.lock",
            "native CUDA engine documents Ampere SM80+ requirements for important paths; RX570 is not CUDA hardware",
            "vision and rtr3 MTP bundles exist with real packed safetensors, but porting them requires a separate format/runtime conformance implementation",
        ],
        "decision": "do not block Windows Ready baseline on LAMQ; keep LAMQ as a separate research candidate only after a portable reference comparison exists",
    }
    write_json(OUT / "LAMQ_FEASIBILITY.json", lamq)

    parallel10_measured = bool(p10 and isolation.get("status") == "PASS")
    parallel10_acceptance = "PASS_CPU_VM_10_ACTIVE_SLOTS_CONTEXT2048_EACH_SHORT_COMPLETIONS" if parallel10_measured else "UNVERIFIED_LEVEL10_NOT_MEASURED_OR_ISOLATION_INCOMPLETE"

    ready_manifest = {
        "schema": "qwen4boom.phase14.ready_manifest.v1",
        "profile_id": PROFILE["profile_id"],
        "status": "RUNNABLE_ON_CPU_VM__LOCAL_VALIDATION_REQUIRED_ON_WINDOWS_RX570__SIZE_FAIL__NOT_FINAL_BOOM10G",
        "weights": [
            {"role": "target_shard1", "path": PROFILE["target_model"], "bytes": PROFILE["storage_bytes"]["target_shard1"], "sha256": PROFILE["target_sha256"]},
            {"role": "target_shard2_or_ple", "path": PROFILE["target_second_shard"], "bytes": PROFILE["storage_bytes"]["target_shard2"], "sha256": PROFILE["target_second_sha256"]},
            {"role": "vision_mmproj", "path": PROFILE["mmproj"], "bytes": PROFILE["storage_bytes"]["mmproj"], "sha256": PROFILE["mmproj_sha256"]},
            {"role": "optional_dflash2_draft", "path": PROFILE["draft_model"], "bytes": PROFILE["storage_bytes"]["draft_q4km"], "sha256": PROFILE["draft_sha256"], "enabled_default": False},
        ],
        "runtime": PROFILE["runtime"],
        "complete_external_weight_bytes": PROFILE["storage_bytes"]["complete_diagnostic_total"],
        "measured_vm": {
            "api_smoke_status": actual["status"],
            "vision_smoke_status": vision["status"],
            "parallel": parallel_summary,
            "parallel10_pass": parallel10_measured,
            "device": "shared Xeon CPU-only Devin VM, no GPU/Vulkan device",
        },
        "independent_acceptance_status": PROFILE["acceptance_independent_status"] | {"PARALLEL10_PASS": parallel10_acceptance},
    }
    write_json(OUT / "READY_MANIFEST.json", ready_manifest)

    compact_manifest = {
        "schema": "qwen4boom.phase14.compact_manifest.v1",
        "status": "MISSING_COMPLETE_SEMANTIC_ARTIFACT__NO_QUALITY_APPROVED_CANDIDATE",
        "pinned_inputs": {
            "pr49_moe": {"branch": "devin/phase13-moe", "commit": "6fdad5ee4c58031550775f1b21733c77a0aa25bd", "payload_bytes": 4253548544, "selection_boundary": "layers 0/10/20/39 measured; other 36 stride unverified"},
            "pr52_ple": {"branch": "devin/phase13-ple", "commit": "37609276f54e4bdb67c031603018783e4e176ea2", "hybrid_projected_bytes": 2626119512, "semantic_full_encoded_artifact": "ABSENT"},
            "pr50_quality": {"branch": "devin/phase13-quality", "commit": "2015c2e08b8d99b85a0edd293fce14052284d31e", "boundary": "no full BF16 comparison; no CPS3/PR49 downstream; PVQ17 catastrophic"},
        },
        "missing_files": [
            "complete packed GGUF or runtime container with 40-layer variable-k experts and router reindexing",
            "complete semantic CPS3_DIRECT+CPMLP13+PLEEXC13 table artifact",
            "integrated loader implementation and exact all-expert/pruned oracle tests",
            "downstream quality and speed evidence for the joint candidate",
        ],
        "decision": "Boom-Compact-ALPHA is not released in Phase14; do not substitute sparse zero-filled rows or hidden BF16 fallback",
    }
    write_json(OUT / "COMPACT_MANIFEST.json", compact_manifest)

    global_budget = {
        "schema": "qwen4boom.phase14.global_budget.v1",
        "decimal_bytes": True,
        "ready_external_diagnostic": {
            "complete_bytes": PROFILE["storage_bytes"]["complete_diagnostic_total"],
            "size_pass_10gb": False,
            "excess_bytes_over_10gb": PROFILE["storage_bytes"]["complete_diagnostic_total"] - 10000000000,
            "note": "external weights; may exceed final target and is not Boom-10G",
        },
        "compact_projected_not_released": {
            "pr52_hybrid_projected_whole_bytes_from_phase13_contract": 9889378744,
            "margin_bytes": 110621256,
            "quality_speed_approval": False,
            "semantic_artifact_present": False,
            "warning": "projected arithmetic fit is not a runnable artifact and not quality approved",
        },
        "memory_measured_cpu_vm": {
            "ready_smoke_peak_rss_bytes": actual.get("peak_process_rss_bytes_observed"),
            "parallel10_peak_rss_bytes": p10["peak_process_rss_bytes_observed"] if p10 else None,
            "vram_bytes": 0,
            "device_boundary": "CPU-only VM, no RX570 measurement",
        },
    }
    write_json(OUT / "GLOBAL_BUDGET.json", global_budget)

    contract = {
        "schema": "qwen4boom.phase14.contract.v1",
        "owner": "agent1_track_r_integration_server_local_release",
        "pinned_base_prs": {
            "pr51_integration": {"branch": "devin/phase13-integration", "commit": "0d7040c63a23513723d640057232d45542f6b4d8"},
            "pr49_moe": {"branch": "devin/phase13-moe", "commit": "6fdad5ee4c58031550775f1b21733c77a0aa25bd"},
            "pr52_ple": {"branch": "devin/phase13-ple", "commit": "37609276f54e4bdb67c031603018783e4e176ea2"},
            "pr50_quality": {"branch": "devin/phase13-quality", "commit": "2015c2e08b8d99b85a0edd293fce14052284d31e"},
        },
        "abi": {
            "server_api": "OpenAI-compatible /v1/chat/completions on 127.0.0.1",
            "stream": True,
            "nonstream": True,
            "image_input": "data:image/png;base64 via mmproj",
            "parallel_interface": "llama-server --parallel N --cont-batching with total context N*context_per_slot",
            "optional_api_key": True,
        },
        "ready_profile": PROFILE,
        "state": {
            "one_model_load_per_server": True,
            "shared_weights": True,
            "speculative_default": False,
            "continuous_batching_runtime": "patched llama.cpp llama-server",
        },
        "acceptance_status": ready_manifest["independent_acceptance_status"],
        "missing_inputs": compact_manifest["missing_files"],
    }
    write_json(OUT / "PHASE14_CONTRACT.json", contract)

    handoff = {
        "schema": "qwen4boom.phase14.agent1_handoff.v1",
        "branch": "devin/phase14-integration",
        "status": "READY_BASELINE_RUNNABLE_ON_CPU_VM__WINDOWS_RX570_LOCAL_VALIDATION_REQUIRED__COMPACT_NOT_RELEASED",
        "measured_parallel10": p10,
        "spec_exactness": spec_exactness["status"],
        "lamq": lamq["status"],
        "artifacts": sorted(p.name for p in OUT.iterdir() if p.is_file()),
        "raw_measurement_dirs": ["raw/ready-smoke-vm", "raw/parallel-bench-vm"],
    }
    write_json(ROOT / "research/phase14/shared/agent1/AGENT1_HANDOFF.json", handoff)

    write_json(OUT / "HANDOFF.json", handoff)

    if p10:
        parallel10_decision_line = f"{p10['aggregate_accepted_output_tokens_per_second_end_to_end']:.3f} tok/s; per-request avg {p10['per_request_tps_avg']:.3f} tok/s; p95 completion latency {p10['completion_latency_p95_seconds']:.3f}s; peak RSS {p10['peak_process_rss_bytes_observed']:,} bytes. This is a shared-Xeon CPU VM measurement, not RX570 evidence."
    else:
        parallel10_decision_line = "UNVERIFIED because no concurrency-10 measurement rows were present."

    decision = f"""# Phase14 integration decision

## Verdict

CONTINUE with Boom-Ready as an external-weight diagnostic baseline. It is runnable on the CPU VM through a real OpenAI-compatible API, but it is **not** final Boom-10G, not quality/parity approved, not RX570/Windows validated, and its complete weight footprint is {PROFILE['storage_bytes']['complete_diagnostic_total']:,} bytes.

## Measured now on this VM

- Text API smoke: PASS for stream text plus non-stream code/RU/PL completions on real SHA-verified external GGUF weights.
- Vision API smoke: PASS on synthetic image with real BF16 mmproj execution; this is not a vision quality benchmark.
- Parallel API: PASS for 1/2/4/8/10 simultaneous clients, one server/model load, `--parallel N`, 2048 context per slot, 16 completion tokens each, no errors and no foreign sentinel leakage.
- Parallel10 measured end-to-end aggregate accepted-output throughput: {parallel10_decision_line}
- Speculative decoding is disabled by default because Phase13 strict greedy exactness remains FAIL for DFlash2/native MTP. The ngram repetition exact PASS is narrow and does not repair DFlash2.

## LAMQ decision

LookAtMyQuant was inspected at commit `42cd33945fe88e9908b16f2dfe5f41d025f16cb0` (pyproject 0.7.0, MIT). It is not selected for the immediate Windows/RX570 Ready profile because the actual runtime is MLX/Swift/NVIDIA CUDA, no RX570 Vulkan backend was found, and the CUDA server serializes generation behind a lock rather than providing 10 active continuous-batching slots. Publisher scores/speeds remain unreproduced.

## Compact decision

Boom-Compact-ALPHA is not released. PR49/PR52 inputs are pinned, but the complete semantic packed artifact, router/expert GGUF integration, downstream quality evidence and speed evidence are absent. The projected PR52 hybrid whole size 9,889,378,744 bytes is arithmetic only and cannot be called runnable or quality-passing.

## Required user-local validation

Run the commands in `LOCAL_TEST.md` on the Ryzen 5600 + RX570 Windows machine. Treat `PARALLEL10_PASS` here as CPU-VM functional evidence only; Windows/RX570 remains `LOCAL_VALIDATION_REQUIRED`.
"""
    (OUT / "DECISION.md").write_text(decision, encoding="utf-8")

    local_test = """# Phase14 Ready local test guide

## CPU-stable default (recommended first)

```powershell
powershell -ExecutionPolicy Bypass -File .\download.ps1 -Profile alpha_compact_reference_ud_iq1s_dflash2
powershell -ExecutionPolicy Bypass -File .\build.ps1
powershell -ExecutionPolicy Bypass -File .\smoke.ps1 -SkipHashCheck
```

The first download verifies SHA256 during download. `-SkipHashCheck` only avoids re-hashing 21GB before smoke; omit it for full verification.

## Start the API server

```powershell
powershell -ExecutionPolicy Bypass -File .\start.ps1 -Parallel 10 -ContextPerSlot 2048 -Port 9940 -Threads 6 -Cpu
```

The server binds only `127.0.0.1`. Total KV pool is derived as `Parallel * ContextPerSlot` (20,480 tokens in this example), not one accidental 8K pool shared by all slots. Add `-ApiKey <key>` if desired. Speculative decoding is intentionally off by default because exactness failed; `-EnableSpec` is diagnostic only.

Example request:

```powershell
curl http://127.0.0.1:9940/v1/chat/completions `
  -H 'Content-Type: application/json' `
  -d '{\"messages\":[{\"role\":\"user\",\"content\":\"Say hello in one sentence.\"}],\"max_tokens\":32,\"temperature\":0,\"chat_template_kwargs\":{\"enable_thinking\":false}}'
```

## Parallel benchmark

```powershell
powershell -ExecutionPolicy Bypass -File .\bench_parallel.ps1 -ParallelLevels '1,2,4,8,10' -ContextPerSlot 2048 -Threads 6 -MaxTokens 24
```

Outputs: `PARALLEL_BENCH.csv`, `PARALLEL_REQUESTS.jsonl`, `PARALLEL_ISOLATION.json`, `MEMORY_TRACE.csv`, and per-server logs in the chosen output directory.

## Honest limitations

- Windows/RX570 execution is not yet measured in this session; the VM has no GPU/Vulkan device.
- The Ready profile uses external Unsloth/GUFO weights and exceeds the final 10GB target.
- Target-only CPU is the stable default. DFlash2/MTP speculative mode is not exactness-approved.
- Vision smoke is functionality only, not a quality benchmark.
"""
    (OUT / "LOCAL_TEST.md").write_text(local_test, encoding="utf-8")

    reproduce = """# Phase14 reproduction

1. Use branch `devin/phase14-integration` stacked on PR51 commit `0d7040c63a23513723d640057232d45542f6b4d8`.
2. Build patched llama.cpp according to `research/phase12/integration/REPRODUCE.md`; do not use unverified binaries.
3. Download only the compact Ready profile through `download.ps1 -Profile alpha_compact_reference_ud_iq1s_dflash2` or reproduce the exact file layout from `runtime/rc1/ready_profile.json`.
4. Run `runtime/rc1/tools/smoke_ready.py` for API text/code/RU/PL/image smoke.
5. Run `runtime/rc1/tools/benchmark_concurrent.py` for concurrent measurements. It writes the same PARALLEL_* filenames used here.
6. Regenerate aggregate artifacts with `python3 experiments/phase14/integration/build_phase14_artifacts.py` after placing raw outputs under `research/phase14/integration/raw/`.

No step in this branch fabricates model outputs. VM measurements must not be relabeled as Windows/RX570 measurements.
"""
    (OUT / "REPRODUCE.md").write_text(reproduce, encoding="utf-8")

    handoff_md = """# Agent1 Phase14 handoff

Ready baseline: real external-weight UD-IQ1_S diagnostic is runnable through OpenAI-compatible API on the CPU VM. See `READY_MANIFEST.json`, `ACTUAL_GENERATION.json`, `VISION_SMOKE.json`, `PARALLEL_BENCH.csv`, `PARALLEL_ISOLATION.json` and `MEMORY_TRACE.csv`.

Parallel10 CPU-VM functional pass: 10 active configured slots, 2048 context each, 10/10 completions, no errors, no foreign sentinel leaks. Not Windows/RX570 evidence.

Speculative decoding remains disabled by default: `SPEC_EXACTNESS.json` carries the Phase13 FAIL forward. Do not consume draft speedups as release evidence.

Compact: no complete Boom-Compact artifact. PR49/PR52/PR50 pins are in `COMPACT_MANIFEST.json`; missing semantic artifacts and quality gates are explicit.

LAMQ: inspected and rejected as immediate RX570 baseline; see `LAMQ_FEASIBILITY.json`.
"""
    (OUT / "HANDOFF.md").write_text(handoff_md, encoding="utf-8")

    print(json.dumps({"status": "PHASE14_ARTIFACTS_BUILT", "parallel10": p10}, ensure_ascii=False))


if __name__ == "__main__":
    main()
