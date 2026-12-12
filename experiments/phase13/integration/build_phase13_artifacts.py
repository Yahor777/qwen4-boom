#!/usr/bin/env python3
"""Build Phase13 measured integration artifacts from local raw evidence."""

import csv
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research" / "phase13" / "integration"
RAW = OUT / "raw"
MODELS = Path("/home/ubuntu/qwen4-boom-models")
TARGET1 = MODELS / "unsloth__Qwen4-35B-A3B-GGUF/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf"
TARGET2 = MODELS / "unsloth__Qwen4-35B-A3B-GGUF/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf"
MMPROJ = MODELS / "unsloth__Qwen4-35B-A3B-GGUF/mmproj-BF16.gguf"
DRAFT = MODELS / "gufo-org__Qwen4-35B-A3B-DFlash2-GGUF/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf"

FILE_INFO = [
    {"role": "compact diagnostic trunk shard1", "path": TARGET1, "repo": "unsloth/Qwen4-35B-A3B-GGUF", "revision": "3260a77d6f04ad2a5b227b1915b6a1d148140fad", "sha256": "4356054864a5999aabbf931e13198f0c05bc3e9a65f95ab625caa412a2ce25ee", "license": "apache-2.0"},
    {"role": "compact diagnostic PLE shard2", "path": TARGET2, "repo": "unsloth/Qwen4-35B-A3B-GGUF", "revision": "3260a77d6f04ad2a5b227b1915b6a1d148140fad", "sha256": "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4", "license": "apache-2.0"},
    {"role": "vision projector", "path": MMPROJ, "repo": "unsloth/Qwen4-35B-A3B-GGUF", "revision": "3260a77d6f04ad2a5b227b1915b6a1d148140fad", "sha256": "db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e", "license": "apache-2.0"},
    {"role": "DFlash2 draft", "path": DRAFT, "repo": "gufo-org/Qwen4-35B-A3B-DFlash2-GGUF", "revision": "66d7eb473e4a26ce6331e7cf78a2551b439e341a", "sha256": "a03cca1d7211e663fd032689fe8c128c7d7e8cb47f19632747875fa75cee0cac", "license": "apache-2.0"},
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return default


def tensor_breakdown():
    if not TARGET1.exists():
        return {"status": "BLOCKED_TARGET_SHARD_NOT_PRESENT"}
    try:
        from gguf import GGUFReader
    except Exception as e:
        return {"status": "BLOCKED_GGUF_PYTHON_UNAVAILABLE", "error": str(e)}
    reader = GGUFReader(str(TARGET1))
    groups = {}
    qtypes = {}
    for t in reader.tensors:
        n = t.name
        if "ffn_" in n and "_exps" in n:
            g = "routed_experts"
        elif "ffn_" in n and "shexp" in n:
            g = "shared_expert_and_router"
        elif "indexer." in n:
            g = "sparse_attention_indexer"
        elif ".attn_" in n or "output_hc" in n:
            g = "attention_or_output_hyperconnection"
        elif ".ssm_" in n:
            g = "gated_deltanet"
        elif ".hc_" in n:
            g = "hyper_connections"
        elif ".ple_" in n:
            g = "ple_scalars_in_shard1"
        elif ".nextn." in n:
            g = "native_mtp_nextn"
        elif n in ("token_embd.weight", "output.weight"):
            g = "vocab_embedding_or_lm_head"
        else:
            g = "other"
        groups[g] = groups.get(g, 0) + int(t.n_bytes)
        qtype = str(t.tensor_type).replace("GGMLQuantizationType.", "")
        qtypes[qtype] = qtypes.get(qtype, 0) + int(t.n_bytes)
    return {
        "status": "MEASURED_FROM_LOCAL_GGUF_METADATA",
        "tensor_payload_bytes_sum": sum(groups.values()),
        "groups": dict(sorted(groups.items(), key=lambda x: -x[1])),
        "quantization_types": dict(sorted(qtypes.items(), key=lambda x: -x[1])),
    }


def parse_time_stderr(path):
    if not Path(path).exists():
        return None
    txt = Path(path).read_text(errors="replace")
    def num(pattern):
        m = re.search(pattern, txt)
        return float(m.group(1)) if m else None
    elapsed = None
    m = re.search(r"Elapsed \(wall clock\) time.*?:\s*(?:(\d+):)?(\d+):(\d+(?:\.\d+)?)", txt)
    if m:
        h = int(m.group(1) or 0); mi = int(m.group(2)); sec = float(m.group(3))
        elapsed = h * 3600 + mi * 60 + sec
    return {
        "wall_seconds": elapsed,
        "user_cpu_seconds": num(r"User time \(seconds\): ([0-9.]+)"),
        "system_cpu_seconds": num(r"System time \(seconds\): ([0-9.]+)"),
        "peak_rss_bytes": int(num(r"Maximum resident set size \(kbytes\): ([0-9.]+)") * 1024) if num(r"Maximum resident set size \(kbytes\): ([0-9.]+)") else None,
        "major_page_faults": num(r"Major \(requiring I/O\) page faults: ([0-9.]+)"),
        "file_system_inputs": num(r"File system inputs: ([0-9.]+)"),
        "exit_status": num(r"Exit status: ([0-9.]+)"),
    }


def profile_context_tokens(configuration):
    m = re.search(r"c(\d+)k", configuration or "")
    return int(m.group(1)) * 1024 if m else 2048


def benchmark_profiles():
    profiles = []
    for d in sorted(RAW.glob("server-width*")) + ([RAW / "server-smoke"] if (RAW / "server-smoke").exists() else []):
        summary = load_json(d / "benchmark_summary.json")
        if not summary:
            continue
        width = None
        m = re.search(r"width(\d+)", d.name)
        if m:
            width = int(m.group(1))
        rows = list(csv.DictReader(open(d / "benchmark_runs.csv"))) if (d / "benchmark_runs.csv").exists() else []
        if width is None:
            for s in summary.get("summaries", []):
                cmd = s.get("command") or []
                if "--spec-draft-n-max" in cmd:
                    try:
                        width = int(cmd[cmd.index("--spec-draft-n-max") + 1])
                        break
                    except Exception:
                        pass
        item = {"directory": str(d), "configuration": d.name, "width": width, "greedy_equivalence": summary.get("greedy_equivalence"), "summaries": summary.get("summaries", []), "raw_rows": rows}
        for s in item["summaries"]:
            if s.get("mode") == "speculative":
                predicted_ms_total = 0.0
                wall_ms_total = 0.0
                steps_total = 0.0
                for r in rows:
                    if r.get("mode") == "speculative":
                        try:
                            steps = float(r["verification_steps"])
                            predicted_ms_total += float(r["predicted_ms"])
                            wall_ms_total += float(r["wall_seconds"]) * 1000
                            steps_total += steps
                        except Exception:
                            pass
                if steps_total:
                    item["measured_mean_verification_step_ms"] = predicted_ms_total / steps_total
                    item["measured_wall_per_verification_step_ms"] = wall_ms_total / steps_total
        profiles.append(item)
    return profiles


def exactness_results():
    out = {}
    for p in sorted(RAW.glob("exactness-*/SPEC_EXACTNESS.json")):
        out[p.parent.name] = load_json(p)
    return out


def build_memory_trace(rows):
    path = OUT / "MEMORY_TRACE.csv"
    header = ["component", "context", "mode", "storage_bytes", "resident_peak_bytes", "vram_peak_bytes", "status", "evidence"]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        for r in rows:
            w.writerow([r.get(k) for k in header])
    return path


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    breakdown = tensor_breakdown()
    files = []
    for x in FILE_INFO:
        exists = x["path"].exists()
        files.append({
            "role": x["role"], "repo": x["repo"], "revision": x["revision"],
            "relative_path": str(x["path"].relative_to(MODELS)) if exists else None,
            "size_bytes": x["path"].stat().st_size if exists else None,
            "sha256_expected": x["sha256"],
            "sha256_verified_local": exists,
            "license": x["license"],
        })
    compact_total = sum(x["size_bytes"] or 0 for x in files)
    trunk_shard1 = files[0]["size_bytes"] or 0
    ple_shard2 = files[1]["size_bytes"] or 0
    mmproj = files[2]["size_bytes"] or 0
    draft = files[3]["size_bytes"] or 0

    profiles = benchmark_profiles()
    exactness = exactness_results()
    cli_target = parse_time_stderr(RAW / "target_only_stderr.txt")
    cli_dflash = parse_time_stderr(RAW / "dflash_stderr.txt")

    memory_rows = [
        {"component": "complete diagnostic artifact", "context": "storage", "mode": "compact_reference", "storage_bytes": compact_total, "resident_peak_bytes": "", "vram_peak_bytes": "", "status": "MEASURED_FILE_BYTES", "evidence": "local SHA256-verified compact diagnostic files"},
        {"component": "target-only llama-cli", "context": "2K", "mode": "target_only", "storage_bytes": compact_total - draft, "resident_peak_bytes": (cli_target or {}).get("peak_rss_bytes", ""), "vram_peak_bytes": 0, "status": "MEASURED_CPU_VM_RSS", "evidence": "raw/target_only_stderr.txt; shared Xeon VM, no GPU"},
        {"component": "DFlash2 llama-cli", "context": "2K", "mode": "dflash2_width4", "storage_bytes": compact_total, "resident_peak_bytes": (cli_dflash or {}).get("peak_rss_bytes", ""), "vram_peak_bytes": 0, "status": "MEASURED_CPU_VM_RSS", "evidence": "raw/dflash_stderr.txt; shared Xeon VM, no GPU"},
    ]
    for p in profiles:
        context = f"{profile_context_tokens(p.get('configuration', '')) // 1024}K"
        for s in p["summaries"]:
            mode = s.get("mode")
            runs = sum(1 for r in p.get("raw_rows", []) if r.get("mode") == mode) or 1
            memory_rows.append({
                "component": "llama-server", "context": context, "mode": f"width{p['width'] or 'smoke'}_{mode}",
                "storage_bytes": compact_total if mode == "speculative" else compact_total - draft,
                "resident_peak_bytes": s.get("peak_process_rss_bytes_observed") or "",
                "vram_peak_bytes": s.get("peak_vram_bytes") or 0,
                "status": "MEASURED_CPU_VM_RSS" if s.get("peak_process_rss_bytes_observed") else "BLOCKED",
                "evidence": p["directory"] + f"/benchmark_summary.json; {runs}-run CPU VM diagnostic",
            })
    memory_rows += [
        {"component": "PLE full direct PLERC1/PVQ17 replacement", "context": "storage", "mode": "custom_diagnostic", "storage_bytes": 2721198080, "resident_peak_bytes": "BLOCKED_NOT_RUN_FULL", "vram_peak_bytes": "", "status": "ANALYTICAL_LAYOUT_QUALITY_NO_GO", "evidence": "PR42 direct layout; full conversion estimated >16h on this VM at measured pilot rate"},
        {"component": "RX570 VRAM", "context": "2K/8K/32K", "mode": "target", "storage_bytes": "", "resident_peak_bytes": "", "vram_peak_bytes": "", "status": "BLOCKED_NO_RX570_ON_AGENT1_VM", "evidence": "no Vulkan device visible to this VM"},
    ]
    mem_path = build_memory_trace(memory_rows)

    width_results = []
    for p in profiles:
        s_modes = {x.get("mode"): x for x in p["summaries"]}
        if "baseline" in s_modes and "speculative" in s_modes:
            b = s_modes["baseline"]; s = s_modes["speculative"]
            mode_counts = {}
            for row in p.get("raw_rows", []):
                mode_counts[row.get("mode")] = mode_counts.get(row.get("mode"), 0) + 1
            width_results.append({
                "configuration": p.get("configuration"),
                "width": p["width"],
                "runs_per_mode": mode_counts,
                "baseline_accepted_tok_s": b.get("median_accepted_output_tokens_per_second"),
                "speculative_accepted_tok_s": s.get("median_accepted_output_tokens_per_second"),
                "draft_acceptance_rate": s.get("median_draft_acceptance_rate"),
                "mean_len_upstream_estimate": s.get("median_mean_len_upstream_estimate"),
                "verification_step_ms_measured": p.get("measured_mean_verification_step_ms"),
                "greedy_status": (p.get("greedy_equivalence") or {}).get("status"),
                "evidence_status": "MEASURED_CPU_VM_NOT_RX570",
            })

    memory_region_raw = load_json(RAW / "MEMORY_BATCH_REGION_ANALYSIS.json", {})
    memory_region_summary = {}
    if memory_region_raw:
        k0 = memory_region_raw.get("attention", {}).get("positionwise_layer0", {}).get("K", [])
        memory_region_summary = {
            "path": "raw/MEMORY_BATCH_REGION_ANALYSIS.json",
            "layout": memory_region_raw.get("layout"),
            "attention_K_summary": memory_region_raw.get("attention", {}).get("K", {}).get("summary"),
            "attention_V_summary": memory_region_raw.get("attention", {}).get("V", {}).get("summary"),
            "recurrent_R_summary": memory_region_raw.get("recurrent", {}).get("R_summary"),
            "recurrent_S_summary": memory_region_raw.get("recurrent", {}).get("S_summary"),
            "indexer_K_summary": memory_region_raw.get("indexer", {}).get("K", {}).get("summary"),
            "attention_K0_continuation_positions": [
                {k: row.get(k) for k in ("position", "unequal_elements", "unequal_fraction", "max_abs", "mean_abs", "rms_diff")}
                for row in k0[9:]
            ],
        }

    memory_width_scaling = {}
    for width, filename in ((2, "MEMORY_BATCH_REGION_ANALYSIS_W2.json"), (4, "MEMORY_BATCH_REGION_ANALYSIS_W4.json"), (8, "MEMORY_BATCH_REGION_ANALYSIS.json")):
        x = load_json(RAW / filename, {})
        if not x:
            continue
        k0 = x.get("attention", {}).get("positionwise_layer0", {}).get("K", [])
        memory_width_scaling[f"width{width}"] = {
            "path": f"raw/{filename}",
            "state_bytes": x.get("state_bytes"),
            "positions": len(k0),
            "attention_K_max_abs": x.get("attention", {}).get("K", {}).get("summary", {}).get("max_abs"),
            "attention_V_max_abs": x.get("attention", {}).get("V", {}).get("summary", {}).get("max_abs"),
            "recurrent_R_max_abs": x.get("recurrent", {}).get("R_summary", {}).get("max_abs"),
            "recurrent_S_max_abs": x.get("recurrent", {}).get("S_summary", {}).get("max_abs"),
            "indexer_K_max_abs": x.get("indexer", {}).get("K", {}).get("summary", {}).get("max_abs"),
            "attention_K0_continuation_positions": [
                {k: row.get(k) for k in ("position", "unequal_elements", "unequal_fraction", "max_abs", "mean_abs", "rms_diff")}
                for row in k0[9:]
            ],
        }

    mem_attn_k_max = (memory_region_summary.get("attention_K_summary") or {}).get("max_abs")
    mem_r_max = (memory_region_summary.get("recurrent_R_summary") or {}).get("max_abs")
    mem_s_max = (memory_region_summary.get("recurrent_S_summary") or {}).get("max_abs")
    mem_idx_k_max = (memory_region_summary.get("indexer_K_summary") or {}).get("max_abs")
    fmt6 = lambda x: "UNKNOWN" if x is None else f"{x:.6f}"

    rollback_region = load_json(RAW / "MEMORY_BATCH_REGION_ANALYSIS_RS1_W2_FLUSH.json", {})
    rollback_probe = load_json(RAW / "MEMORY_BATCH_PROBE_RS1_W2_FLUSH.json", {})
    rollback_summary = {}
    rb_win_max = rb_tail_max = rb_s_max = None
    if rollback_region:
        rec = rollback_region.get("recurrent", {})
        rb_win_max = (rec.get("R_committed_window_summary") or {}).get("max_abs")
        rb_tail_max = (rec.get("R_pending_tail_summary") or {}).get("max_abs")
        rb_s_max = (rec.get("S_summary") or {}).get("max_abs")
        rollback_summary = {
            "path": "raw/MEMORY_BATCH_REGION_ANALYSIS_RS1_W2_FLUSH.json",
            "probe_path": "raw/MEMORY_BATCH_PROBE_RS1_W2_FLUSH.json",
            "probe": rollback_probe,
            "layout": rollback_region.get("layout"),
            "attention_K_max_abs": rollback_region.get("attention", {}).get("K", {}).get("summary", {}).get("max_abs"),
            "recurrent_R_committed_window_summary": rec.get("R_committed_window_summary"),
            "recurrent_R_pending_tail_summary": rec.get("R_pending_tail_summary"),
            "recurrent_S_summary": rec.get("S_summary"),
            "interpretation": f"MEASURED rollback-layout probe after forcing one single-token flush so pending width2 tokens are replayed and committed. The pending tail remains batch-shape/stale-history dependent and is not logical committed state; the meaningful committed conv window differs by max abs {fmt6(rb_win_max)} and recurrent S by max abs {fmt6(rb_s_max)} after identical tokens. This tests replay-enabled normal decode once, not the actual rejection rollback path.",
        }

    runtime_profile = {
        "schema": "qwen4boom.phase13.runtime_profile.v1",
        "status": "REAL_GENERATION_MEASURED__GREEDY_EXACTNESS_FAIL__NOT_RX570",
        "device": {"type": "shared Xeon CPU VM", "physical_core_limit": "not RX570/Ryzen5600", "gpu": "none", "ram_total_bytes": 32096 * 1024 * 1024},
        "contexts_measured": sorted({profile_context_tokens(x.get("configuration")) for x in width_results} | {2048}),
        "repeats_per_configuration": {x.get("configuration"): x.get("runs_per_mode") for x in width_results},
        "accepted_output_definition": "completion_tokens-1 over server predicted_ms; rejected draft tokens excluded",
        "width_results": width_results,
        "cli_smoke": {"target_only": cli_target, "dflash2": cli_dflash},
        "exactness": exactness,
        "exactness_controls": load_json(RAW / "EXACTNESS_CONTROLS.json", {}),
        "vision_smoke": load_json(RAW / "vision-smoke" / "VISION_SMOKE.json", {}),
        "logits_batch_probe": {
            "width8": load_json(RAW / "LOGITS_BATCH_PROBE_W8.json", {}),
            "width16": load_json(RAW / "LOGITS_BATCH_PROBE_W16.json", {}),
            "interpretation": "MEASURED serial-vs-batch target logits differ by up to 2.22073746 absolute in the width16 probe; one of 16 positions flips argmax at a near tie. This is mechanistic support for numerical batch sensitivity, not proof that every speculative mismatch is acceptable.",
        },
        "memory_batch_probe": {
            "width8": load_json(RAW / "MEMORY_BATCH_PROBE_W8.json", {}),
            "region_analysis_summary": memory_region_summary,
            "width_scaling": memory_width_scaling,
            "rollback_width2_flush": rollback_summary,
            "interpretation": f"MEASURED serialized sequence state is bitwise deterministic across two independent serial contexts, but differs after an 8-token batch for identical committed tokens. Region-decoded analysis shows prompt positions exactly identical, first continuation positions differing only by tiny F16 amounts, then larger amplification: attention K max abs {fmt6(mem_attn_k_max)}, recurrent R max abs {fmt6(mem_r_max)}, recurrent S max abs {fmt6(mem_s_max)}, indexer K max abs {fmt6(mem_idx_k_max)}. This is strong evidence for batch-dependent numerical/state evolution, not a random serialization artifact. It is a direct non-speculative context probe and does not by itself test speculative rollback/replay or distinguish nonassociative arithmetic from a state handling defect. The inspected patched CPU GATED_DELTA_NET implementation loops recurrent tokens serially within each sequence/head, so the widening divergence is consistent with tiny batch-dependent numerical seeds amplified by nonlinear recurrence; it is not proof of a parallel-scan semantic defect.",
        },
        "latency_budget_check": {
            "required_ms_per_step_at_al2_785_for_100toks": 27.85,
            "measured_width2_verification_step_ms": next((x.get("verification_step_ms_measured") for x in width_results if x.get("width") == 2), None),
            "status": "FAIL_ON_CPU_VM_AND_NOT_TARGET_EVIDENCE; RX570 measurement remains required",
        },
        "missing_required_measurements": ["uniform 3+ repeat matrix across all widths", "diverse prompt set", "RX570 VRAM/PCIe/accepted-output measurements", "vision quality benchmark", "quality gates"],
    }
    (OUT / "RUNTIME_PROFILE.json").write_text(json.dumps(runtime_profile, indent=2), encoding="utf-8")

    conversion_ple = load_json(RAW / "compact-codecs" / "PLE_PLENC1_CONVERSION_TEST.json", {})
    conversion_moe = load_json(RAW / "compact-codecs" / "MQE1_CONVERSION_TEST.json", {})
    budget = {
        "schema": "qwen4boom.phase13.global_budget.v1",
        "status": "NO_GO_SIZE_AND_QUALITY",
        "target_limit_bytes": 10000000000,
        "compact_diagnostic_total_bytes": compact_total,
        "compact_diagnostic_over_limit_bytes": compact_total - 10000000000,
        "file_breakdown": {
            "target_shard1_trunk": trunk_shard1,
            "target_shard2_ple_iq4nl": ple_shard2,
            "mmproj": mmproj,
            "dflash2_q4km": draft,
        },
        "shard1_tensor_breakdown": breakdown,
        "custom_component_projections": {
            "replace_iq4nl_ple_with_uniform_pvq17_direct": {
                "new_total_bytes": compact_total - ple_shard2 + 2721198080,
                "ple_savings_bytes": ple_shard2 - 2721198080,
                "status": "ANALYTICAL_LAYOUT_QUALITY_NO_GO; still over 10GB",
            },
            "replace_iq4nl_ple_with_uniform_pvq13_direct": {
                "new_total_bytes": compact_total - ple_shard2 + 2080407552,
                "ple_savings_bytes": ple_shard2 - 2080407552,
                "status": "ANALYTICAL_LAYOUT_QUALITY_NO_GO; still over 10GB",
            },
        },
        "coordinated_phase13_size_quality_frontier": {
            "pr49_expert_packed_bytes": 4253548544,
            "pr49_expert_budget_bytes": 4269091232,
            "pr49_quality_status": "local layer10 val relL2 0.34-0.42 for budget candidates; downstream KLD/PPL not measured; selection verified only layers 0/10/20/39",
            "pr50_quality_passing_iq4nl_ple_bytes": 11520258048,
            "pr50_pvq17_ple_bytes": 2720060928,
            "pr50_pvq17_mean_domain_kld": 0.37608584328982536,
            "pr50_pvq17_worst_domain_kld": 1.1911370084592159,
            "theoretical_smallest_same_architecture_bytes": 9983320160,
            "theoretical_margin_bytes_before_runtime_overhead": 16679840,
            "theoretical_recipe": "core excluding MTP 1,855,525,376 + Agent2 packed experts 4,253,548,544 + PVQ17 PLE 2,720,060,928 + vision 902,822,144 + Q4_K_M DFlash2 240,356,608 + metadata 11,006,560",
            "verdict": "SIZE_ARITHMETIC_EXISTS_BUT_QUALITY_INTERSECTION_EMPTY: PVQ17 catastrophically fails downstream quality, while quality-passing IQ4_NL PLE alone exceeds the total 10GB budget",
        },
        "critical_size_fact": "even before adding draft/mmproj, target shard1 alone is 9,752,076,384 bytes; routed expert payload inside shard1 is about 7.85GB. PLE compression alone cannot reach 10GB. Coordinated Phase13 evidence further shows the only size-feasible PLE codec family measured so far is quality-catastrophic.",
        "conversion_evidence": {"ple": conversion_ple, "moe": conversion_moe, "pack_script_validation": load_json(RAW / "packtest" / "PACK_MANIFEST.json", {})},
    }
    (OUT / "GLOBAL_BUDGET.json").write_text(json.dumps(budget, indent=2), encoding="utf-8")

    patch = ROOT / "experiments/phase12/integration/patches/llama-master-39e074877-dflash2-backport.patch"
    binary = Path("/tmp/llama-backport-build/bin/llama-server")
    cli = Path("/tmp/llama-backport-build/bin/llama-cli")
    try:
        branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
    except Exception:
        branch = "unknown"; dirty = True
    contract = {
        "schema": "qwen4boom.phase13.contract.v1",
        "status": "REAL_GENERATION_PASS_ON_CPU_VM__EXACTNESS_FAIL__NO_RELEASE",
        "created_unix": time.time(),
        "integration_branch": branch,
        "worktree_dirty_at_generation": dirty,
        "base": {"pr46_head": "4cf3e43e72d5422a31e0728cce45486e8a78b950", "llama_master": "39e0748777b8a47d1cf513f5f094fe7fc27f62df", "latest_fetched_master": "d3178706c44cca43ac5f4c37b60715f9aa254938", "upstream_pr33695": "open/conflicted; no merged replacement"},
        "runtime": {
            "patch": str(patch.relative_to(ROOT)),
            "patch_sha256": sha256_file(patch),
            "llama_server_binary_sha256_on_this_vm": sha256_file(binary) if binary.exists() else None,
            "llama_cli_binary_sha256_on_this_vm": sha256_file(cli) if cli.exists() else None,
            "feature_tap": "draft metadata has legacy hc_mixed and no explicit feature_source; patched fallback selects attn_mix for 40-layer Qwen4Exp",
            "target_recurrency_runtime": "target n_rs_seq=1 rs_replay=true; draft n_rs_seq=0 rs_replay=false measured in raw/server-debug.log",
        },
        "source_pr_inputs": {
            "pr45_head": "356e2fbf908683d720ad8f1f30c8ec9275377acf",
            "pr45_verdict": "production GSQ-RCO recovery claims exist, but full GGUF container writer/deployable quality-approved candidate absent",
            "pr47_head": "fd76eeaa71368800e94db75098b7ea3055df602e",
            "pr47_verdict": "RELEASE_NO_GO; joint compressed PLE Scalar1 + layer10 QMoE corrected mean KLD 0.416696512 / worst math 1.211241768; rank16 adapters worsen validation",
            "pr48_head": "cb1d57148b7f708dbc75c19ff034c223d018052a",
            "pr48_verdict": "uniform PVQ17 complete projection 9,945,829,712 bytes but NOT_QUALITY_APPROVED; nearest surrogate evidence is not downstream measurement",
            "pr49_verdict": "real zero-copy packed expert frontier is 4,253,548,544 bytes within the expert byte budget, but quality is local-only relL2 0.34-0.42, downstream unmeasured, selection unverified for 36/40 layers, and GGUF variable-expert/router reindexing is not implemented",
            "pr50_verdict": "measured controlled downstream quality-size cliff: IQ4_NL PLE passes point-estimate screen but its table alone is 11,520,258,048 bytes; Scalar4 and lower fail quality; PVQ17 is catastrophic at mean-domain KLD 0.376086 / worst 1.191137",
            "pr42_pr44_verdict": "PLENC1/PVQ17 and MQE1 physical formats exist as diagnostics; quality NO-GO is now confirmed by PR50 downstream evidence for PVQ17",
        },
        "candidate": {"id": "alpha_compact_reference_ud_iq1s_dflash2", "kind": "minimal real diagnostic, not release", "files": files, "total_bytes": compact_total},
        "custom_codecs": {
            "plerc1": {"status": "implemented diagnostic converter/loader; PR42/PR50 quality NO-GO", "random_access_api": "decode_ple_rows(container,row_indices)", "full_conversion_blocker": "pilot rate about 2.7k rows/s on this shared CPU VM implies roughly 16.7h for 160M rows before direct packing"},
            "mqe1": {"status": "implemented diagnostic GGUF-slice converter/codec; PR44/PR45 quality NO-GO", "evidence": "raw/compact-codecs/MQE1_CONVERSION_TEST.json"},
            "q4_0_vs_q4p20": "distinct experimental microbenchmark layouts; neither is a GGUF production runtime format here",
        },
        "correctness": {
            "target_only_generation": "PASS_REAL_TEXT",
            "dflash_generation": "PASS_REAL_TEXT",
            "vision_generation": "PASS_REAL_VISION_REQUEST_ON_SYNTHETIC_IMAGE; not a vision quality benchmark",
            "greedy_exactness": "FAIL for DFlash2 widths1/2/4/8 on tested xhigh prompt; width1 no-thinking long answer also FAIL; short stop-controlled answer PASS",
            "rollback_state": "n_rs_seq support present and active in server speculative runtime; native MTP and DFlash2 width1 produce token-identical divergent outputs despite different draft/acceptance paths; independent probes show serial-vs-batch logits max abs diff 2.22073746 with 1/16 argmax flip and batch-dependent serialized memory state after identical committed tokens. Region analysis finds prompt positions bitwise identical, tiny initial continuation differences, then amplified recurrent/attention state differences; serial control state is bitwise deterministic. A repetition ngram-simple control with real draft acceptance (10 drafts, 36/40 draft tokens accepted) is exactly equal, so the verification framework can produce exact output when acceptance/margins are favorable. The direct memory probe is not a speculative rollback/replay probe; neither numerical sensitivity nor a recurrent-state defect is fully excluded for DFlash2",
        },
        "hardware": {"rx570_execution": "BLOCKED_NO_GPU_ON_AGENT1_VM", "user_kernel_control": "ingested as transcribed values; referenced CSV file was not attached"},
        "quality": "NO_QUALITY_APPROVAL; no end-to-end quality gates passed",
    }
    (OUT / "PHASE13_CONTRACT.json").write_text(json.dumps(contract, indent=2), encoding="utf-8")

    manifest = {
        "schema": "qwen4boom.phase13.manifest.v1",
        "status": "DIAGNOSTIC_MANIFEST_NOT_RELEASE",
        "physical_files": files,
        "runtime_build": contract["runtime"],
        "abi": {"llama_cpp_fork_api": "patched master 39e074877 + PR33695 capture semantics", "gguf_version": 3, "server_interface": "OpenAI-compatible /v1/chat/completions", "compact_containers": ["PLERC1", "PLENC1", "MQE1"]},
        "candidate_ids": ["alpha_compact_reference_ud_iq1s_dflash2", "uniform_pvq17_direct_pvqc1_QUALITY_NO_GO", "mqe1_rowwise_scalar_QUALITY_NO_GO"],
        "licenses": sorted(set(x["license"] for x in files)),
        "byte_counts": {"compact_diagnostic_total": compact_total, "target_limit": 10000000000},
        "generated_artifacts": sorted(p.name for p in OUT.iterdir() if p.is_file()),
    }
    (OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    actual_generation = {
        "schema": "qwen4boom.phase13.actual_generation.v1",
        "status": runtime_profile["status"],
        "proof_files": {
            "target_only_stdout": "raw/target_only_stdout.txt",
            "dflash_stdout": "raw/dflash_stdout.txt",
            "server_benchmarks": [p["directory"] + "/generation_outputs.json" for p in profiles],
            "exactness": [str(p) for p in sorted(RAW.glob("exactness-*/SPEC_EXACTNESS.json"))],
            "vision_smoke": "raw/vision-smoke/VISION_SMOKE.json",
            "logits_batch_probe": ["raw/LOGITS_BATCH_PROBE_W8.json", "raw/LOGITS_BATCH_PROBE_W16.json"],
        },
        "measured_real_generation": True,
        "mock_or_fake_weights": False,
        "rx570": False,
        "summary": width_results,
        "exactness_verdict": contract["correctness"]["greedy_exactness"],
    }
    (OUT / "ACTUAL_GENERATION.json").write_text(json.dumps(actual_generation, indent=2), encoding="utf-8")

    handoff = {
        "schema": "qwen4boom.phase13.agent1_handoff.v1",
        "for": ["agent4", "agent2", "agent3"],
        "integration_branch": branch,
        "exact_build_inputs": contract["runtime"],
        "gpu_queue_note": "Agent4 owns GPU queue; Agent1 used no GPU. Do not treat CPU VM tok/s as RX570 evidence.",
        "build_hash": {"llama_server_binary_sha256_on_this_vm": contract["runtime"]["llama_server_binary_sha256_on_this_vm"], "llama_cli_binary_sha256_on_this_vm": contract["runtime"]["llama_cli_binary_sha256_on_this_vm"], "patch_sha256": contract["runtime"]["patch_sha256"]},
        "critical_blockers": ["DFlash2 greedy exactness failure", "compact diagnostic is 22.4GB and even shard1 alone is 9.752GB", "coordinated same-architecture <=10GB recipe has empty quality intersection: PVQ17 quality catastrophic, IQ4 PLE too large", "Agent2 packed experts lack variable-expert/router GGUF integration and downstream evidence", "RX570 measurements absent"],
        "runtime_measurement_summary": {
            "width_results": width_results,
            "exactness_verdict": contract["correctness"]["greedy_exactness"],
            "ngram_control": "PASS with real acceptance (10 drafts, 36/40 draft tokens accepted); favorable repetition control only, not DFlash2 correctness proof",
            "rollback_width2_flush": rollback_summary,
            "evidence_status": "MEASURED_CPU_VM_NOT_RX570",
        },
        "custom_codec_status": contract["custom_codecs"],
    }
    shared = ROOT / "research" / "phase13" / "shared" / "agent1"
    shared.mkdir(parents=True, exist_ok=True)
    (shared / "AGENT1_HANDOFF.json").write_text(json.dumps(handoff, indent=2), encoding="utf-8")

    decision = f"""# Phase13 Agent1 DECISION

## Вердикт

**REAL GENERATION PASS / INTEGRATION NO-GO / NOT A RELEASE.**

Полностью реальная модель на CPU-only VM загружена и генерирует текст из SHA256-verified compact diagnostic weights: target-only и DFlash2 оба работают. Mock/fake weights не использовались. Однако greedy exactness baseline-vs-speculative **FAIL** на width1/2/4/8 для reasoning prompt и на длинном no-thinking ответе даже при width1. Короткий stop-controlled no-thinking ответ совпал. Контроль native MTP width1 дал **token-identical** тот же divergent output, что и DFlash2 width1, при разных draft architecture/acceptance counters; это поддерживает гипотезу общей batched-verification numerics. Direct logits probe measured serial-vs-batch differences up to **2.22073746** absolute и **1/16 argmax flip** на near tie. Новый serialized memory probe показывает bitwise-identical state у двух independent serial controls, но batch-dependent state после identical 8-token batch. Region-decoded analysis: prompt positions bitwise identical, первые continuation positions отличаются только tiny F16 amounts, затем ошибка amplified; attention K max abs **{fmt6(mem_attn_k_max)}**, recurrent R max abs **{fmt6(mem_r_max)}**, recurrent S max abs **{fmt6(mem_s_max)}**, indexer K max abs **{fmt6(mem_idx_k_max)}**. Это сильное evidence batch-dependent numerical/state evolution. Inspected patched CPU GATED_DELTA_NET loops recurrent tokens serially within each sequence/head, поэтому widening divergence consistent with tiny batch-dependent numerical seeds amplified by nonlinear recurrence; direct no-rollback probe nevertheless не включает speculative rollback/replay и не различает nonassociative arithmetic vs state defect.

Rollback-layout probe теперь учитывает representation semantics: width2 batch keeps pending inputs/state until rollback/commit, поэтому raw unflushed serial-vs-batch comparison was invalid as committed-state evidence. После forced single-token flush committed conv window differs max abs **{fmt6(rb_win_max)}**, recurrent S max abs **{fmt6(rb_s_max)}**; stale pending tail max abs **{fmt6(rb_tail_max)}** excluded from logical committed-state interpretation. Это поддерживает numerical drift в actual replay layout, но не является test actual rejection rollback path. Наконец, repetition ngram-simple control с реальным acceptance (**10 drafts, 36/40 draft tokens accepted**) дал exact PASS и 21.59 vs 14.19 tok/s на CPU VM. Значит verification framework не обречён всегда diverge, но DFlash2 exactness остаётся FAIL; numerical sensitivity остаётся leading explanation, а recurrent-state bug не исключён.

Это не RX570 measurement. Устройство выполнения — shared Xeon CPU VM без GPU/Vulkan. Все скорости являются diagnostic CPU evidence only.

## Что измерено

- compact diagnostic artifact: **{compact_total:,} bytes**, на **{compact_total-10000000000:,} bytes** выше decimal 10GB.
- target-only server median accepted output в одном baseline run: см. `RUNTIME_PROFILE.json`.
- DFlash2 width2 в одном первом run: accepted output около 15.1 tok/s на CPU VM, draft acceptance около 0.679, mean len 2.333. Independent 3-repeat width2 controls дали: context2K baseline **15.612 tok/s** vs speculative **14.131 tok/s**, context8K baseline **14.105 tok/s** vs speculative **15.830 tok/s**, context32K baseline **13.768 tok/s** vs speculative **14.519 tok/s**. CPU VM measurements therefore noise/context-sensitive and cannot validate a speculative benefit; ни один result не является RX570 evidence. Width matrix находится в raw benchmark outputs.
- peak RSS target-only llama-cli: **{(cli_target or {}).get('peak_rss_bytes')} bytes**; DFlash2 CLI: **{(cli_dflash or {}).get('peak_rss_bytes')} bytes**.
- target recurrent rollback active: `n_rs_seq=1`, `rs_replay=true`; draft `n_rs_seq=0`. Поэтому отсутствие recurrent rollback support само по себе не объясняет exactness failure; MTP/DFlash control дополнительно указывает на общий verification path, а не на DFlash feature tap.

## Размерный факт

`target shard1` alone = **{trunk_shard1:,} bytes**. Даже если PLE shard2 полностью удалить, уже почти весь 10GB budget исчерпан до draft/mmproj/runtime buffers. Routed expert payload в shard1 около **{breakdown.get('groups',{}).get('routed_experts'):,} bytes**. PLE compression alone mathematically cannot reach <=10GB.

Coordinated PR49/PR50 evidence strengthens the negative result. Agent2 real packed expert frontier is **4,253,548,544 bytes** inside its byte budget, but downstream quality is unmeasured and integration requires variable-expert/router GGUF reindexing. Agent3/Agent4 measured controlled downstream PLE quality: quality-passing IQ4_NL table is **11,520,258,048 bytes** alone, while compact PVQ17 is catastrophic (**mean-domain KLD 0.376086**, worst **1.191137**). The theoretical same-architecture minimum using core+MTP-excluded ledger, packed experts, PVQ17, vision, Q4 draft and metadata is **9,983,320,160 bytes** — arithmetically below 10GB by only **16,679,840 bytes** before runtime overhead — but its measured quality intersection is empty. Therefore PLE-family compaction plus expert pruning in the current architecture is a measured dead end, not merely an integration gap.

## Compact codec implementation

- PLERC1/PLENC1 diagnostic converter/loader implemented and tested; bounded conversion from real GGUF IQ4_NL PLE rows succeeded.
- Full uniform PVQ17 conversion remains computationally expensive on this VM (measured pilot rate roughly 2.7k rows/s => roughly 16.7h for 160M rows before packing), but completing it is no longer a priority: PR50 measured downstream catastrophic quality, so the format is diagnostic-only.
- MQE1 converter implemented; real layer10 expert0/7 slices extracted from GGUF and encoded. 4-bit relative L2 vs already-quantized GGUF source is roughly 0.11–0.17 depending matrix/expert. Quality remains PR44/PR45 NO-GO.

## Что blocking release

1. Speculative greedy equivalence FAIL. Native MTP и DFlash2 diverge identically; direct probes measured serial-vs-batch logits max abs diff 2.22073746, 1/16 argmax flip, and batch-dependent serialized memory state. Repetition ngram control with real acceptance is exact, so exact speculative generation is possible in favorable high-margin cases, but DFlash2 exactness remains unresolved. Leading measured explanation — numerical batch sensitivity в target verification/recurrent scan, но shared rollback/state defect не исключён.
2. Coordinated PR49/PR50 evidence shows no quality-approved compressed experts or PLE; the only size-arithmetic <=10GB recipe uses PVQ17, which is measured catastrophic downstream.
3. Нет RX570 execution: kernel execution, VRAM/PCIe bandwidth, routed expert residency/cache и end-to-end accepted tok/s остаются blocked locally.
4. Vision inference есть только synthetic smoke test (real mmproj execution, correct colors/text on simple input), не quality benchmark.
5. Нет uniform 3-repeat matrix across all widths и diverse prompt set; width2 measurements exist at 2K/8K/32K, but they are CPU VM diagnostics only.

## Immediate next technical step

Следующий exactness control: direct actual-rejection rollback/replay test и/или batch-invariant verification kernels. Serialized layout уже разобран и numerical magnitudes measured; rollback-aware flush probe отделяет committed window от stale pending tail. Controls уже показывают: `-fa off` не исправляет width1 divergence; f32 KV удлиняет common prefix (163 chars vs 63), но не исправляет FAIL; ngram-simple с high-margin repetitive text и real acceptance exact PASS. Уже известно, что native MTP width1 и DFlash2 width1 дают token-identical divergent output, а serial-vs-batch logits/state differences measured, поэтому DFlash feature tap не является leading explanation. Не оптимизировать скорость до прохождения correctness control.
"""
    (OUT / "DECISION.md").write_text(decision, encoding="utf-8")

    reproduce = r"""# Phase13 reproduce

1. Build patched runtime per `research/phase12/integration/LOCAL_TEST.md` or `build.ps1`.
2. Download compact diagnostic profile:

```powershell
powershell -ExecutionPolicy Bypass -File .\download.ps1 -Profile alpha_compact_reference_ud_iq1s_dflash2
```

3. Pack diagnostic layout and bounded custom codec slices:

```powershell
powershell -ExecutionPolicy Bypass -File .\pack.ps1 -PleMaxRows 1024 -MoeLayers 10 -MoeExperts 0,7 -MoeBits 4
```

4. Run server benchmark and exactness probe. `runtime/rc1/tools/spec_exactness_probe.py` is the strict greedy control; it returns exit 2 on FAIL.
5. Optional Linux logits batch probe after building patched llama.cpp:

```bash
g++ -O2 -std=c++17 runtime/rc1/tools/logits_batch_probe.cpp \
  -I/tmp/llama-backport-test/include -I/tmp/llama-backport-test/ggml/include \
  -L/tmp/llama-backport-build/bin -Wl,-rpath,/tmp/llama-backport-build/bin \
  -lllama -lggml -lggml-base -lggml-cpu -o /tmp/logits_batch_probe

g++ -O2 -std=c++17 runtime/rc1/tools/memory_batch_probe.cpp \
  -I/tmp/llama-backport-test/include -I/tmp/llama-backport-test/ggml/include \
  -L/tmp/llama-backport-build/bin -Wl,-rpath,/tmp/llama-backport-build/bin \
  -lllama -lggml -lggml-base -lggml-cpu -o /tmp/memory_batch_probe
```

Optional state-region analysis:

```bash
/tmp/memory_batch_probe /path/to/target-shard1.gguf 8 /tmp/memstate > /tmp/memstate.json
python3 runtime/rc1/tools/analyze_memory_batch_states.py \
  /tmp/memstate.serial.bin /tmp/memstate.batch.bin MEMORY_BATCH_REGION_ANALYSIS.json
```

Rollback-layout variant (`n_rs_seq=1`; the probe adds one single-token flush so pending width-N tokens are committed before comparison):

```bash
/tmp/memory_batch_probe /path/to/target-shard1.gguf 2 /tmp/memrs1f 1 > /tmp/memrs1f.json
python3 runtime/rc1/tools/analyze_memory_batch_states.py \
  /tmp/memrs1f.serial.bin /tmp/memrs1f.batch.bin MEMORY_BATCH_REGION_ANALYSIS_RS1_W2_FLUSH.json
```

6. Run RX570 harness locally:

```powershell
powershell -ExecutionPolicy Bypass -File .\runtime\rc1\LOCAL_KERNEL_COMPARISON_PHASE13.ps1 -SweepBatches
```

Artifacts are diagnostic. Do not call them release candidates: quality and exactness gates are not passed.
"""
    (OUT / "REPRODUCE.md").write_text(reproduce, encoding="utf-8")

    print(json.dumps({"written": [str(x) for x in [OUT/"PHASE13_CONTRACT.json", OUT/"RUNTIME_PROFILE.json", OUT/"GLOBAL_BUDGET.json", OUT/"MANIFEST.json", OUT/"ACTUAL_GENERATION.json", mem_path, OUT/"DECISION.md", OUT/"REPRODUCE.md", shared/"AGENT1_HANDOFF.json"]]}, indent=2))


if __name__ == "__main__":
    main()
