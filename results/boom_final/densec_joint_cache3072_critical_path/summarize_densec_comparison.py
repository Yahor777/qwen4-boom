#!/usr/bin/env python3
"""Summarize matched cache3072 nospec fallback vs denseC-splithead diagnostics."""
import hashlib, json, re
from pathlib import Path

VK_RE = re.compile(r"^(.*): (\d+) x ([0-9.]+) us = ([0-9.e+]+) us")

SHA_CACHE = {}

def sha256_file(path):
    path = str(path)
    if path in SHA_CACHE:
        return SHA_CACHE[path]
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    SHA_CACHE[path] = h.hexdigest()
    return SHA_CACHE[path]

def load_json(path):
    return json.loads(Path(path).read_text())

def vk_category(name):
    # Output vocabulary projection. denseC split-head uses large prefix/suffix row counts;
    # no other batch-1 k=2048 projection in this model has m>60000.
    if name.startswith("MUL_MAT") and "k=2048" in name and re.search(r"\bm=(?:248320|182784|65536)\b", name):
        return "output_head"
    if name.startswith("CONCAT") and re.match(r"CONCAT\((?:248320|182784|65536),", name):
        return "output_head"
    if name.startswith("MUL_MAT_ID"):
        if "m=1024" in name and "k=2048" in name:
            return "expert_gate_up"
        if "m=2048" in name and "k=512" in name:
            return "expert_down"
        return "expert_other"
    if name.startswith("FLASH_ATTN_EXT"):
        return "flash_attention_kernel"
    if name.startswith("GATED_DELTA_NET") or name.startswith("SSM_"):
        return "gated_delta_net_and_conv"
    if name.startswith("TOPK_MOE") or name.startswith("TOP_K") or name.startswith("SOFT_MAX"):
        return "router_topk"
    if name.startswith("MUL_MAT_VEC") and "m=256" in name and "k=2048" in name:
        return "router_projection"
    if name.startswith("MUL_MAT_VEC") and "m=12288" in name and "k=2048" in name:
        return "attention_qkv_gate"
    if name.startswith("MUL_MAT_VEC") and "m=8192" in name and "k=2048" in name:
        return "attention_q"
    if name.startswith("MUL_MAT_VEC") and "m=512" in name and "k=2048" in name:
        if " q6_K " in name:
            return "attention_kv"
        return "shared_expert_gate_up"
    if name.startswith("MUL_MAT_VEC") and "m=2048" in name and "k=4096" in name:
        return "attention_or_ssm_output_projection"
    if name.startswith("MUL_MAT_VEC") and "m=8192" in name and "k=256" in name:
        return "hc_up"
    if name.startswith("MUL_MAT_VEC") and "m=260" in name and "k=8192" in name:
        return "hc_down_inject"
    if name.startswith("MUL_MAT_VEC") and "m=256" in name and "k=8192" in name:
        return "output_hc_down"
    if name.startswith("MUL_MAT_VEC") and "m=64" in name and "k=2048" in name:
        return "ssm_beta_alpha"
    if name.startswith("MUL_MAT_VEC") and "m=2048" in name and "k=512" in name:
        return "shared_expert_down"
    if name.startswith("MUL_MAT_VEC bf16"):
        return "ple_or_indexer_bf16"
    if name.startswith("MUL_MAT"):
        return "dense_projection_unresolved"
    return "elementwise_copy_runtime"

def vk_phase(name):
    if name.startswith("MUL_MAT_ID"):
        return "prompt_batch2" if " batch=2" in name else "decode_like"
    if name.startswith("MUL_MAT_VEC"):
        m = re.search(r"\bn=(\d+)", name)
        if m:
            return "decode_like" if m.group(1) == "1" else ("prompt_batch2" if m.group(1) == "2" else "unknown")
    if name.startswith("FLASH_ATTN_EXT"):
        m = re.search(r"q\([^,]+,(\d+),", name)
        if m:
            return "decode_like" if m.group(1) == "1" else ("prompt_batch2" if m.group(1) == "2" else "unknown")
    m = re.search(r"\((\d+),(\d+),(\d+),(\d+)\)", name)
    if m:
        ne1, ne2 = int(m.group(2)), int(m.group(3))
        if ne1 == 2 or ne2 == 2:
            return "prompt_batch2"
        if ne1 == 1 or ne2 == 1:
            return "decode_like"
    return "unknown"

def parse_vulkan_log(path, outputs):
    entries = []
    total_us = None
    active = False
    try:
        lines = Path(path).read_text(errors="replace").splitlines()
    except Exception:
        return None
    for line in lines:
        if line.strip() == "Vulkan Timings:":
            active = True
            continue
        if active and line.startswith("Total time:"):
            try:
                total_us = float(line.split(":", 1)[1].strip().split()[0])
            except Exception:
                pass
            continue
        if not active:
            continue
        m = VK_RE.match(line)
        if m:
            entries.append({
                "name": m.group(1), "count": int(m.group(2)), "avg_us": float(m.group(3)),
                "total_us": float(m.group(4)), "category": vk_category(m.group(1)), "phase": vk_phase(m.group(1)),
            })
    if not entries:
        return None
    cats = {}
    decode_total = prompt_total = unknown_total = 0.0
    for e in entries:
        c = cats.setdefault(e["category"], {"total_us": 0.0, "count": 0, "decode_like_us": 0.0, "prompt_batch2_us": 0.0, "unknown_phase_us": 0.0, "ops": []})
        c["total_us"] += e["total_us"]
        c["count"] += e["count"]
        c[e["phase"] + "_us" if e["phase"] != "unknown" else "unknown_phase_us"] += e["total_us"]
        if e["phase"] == "decode_like":
            decode_total += e["total_us"]
        elif e["phase"] == "prompt_batch2":
            prompt_total += e["total_us"]
        else:
            unknown_total += e["total_us"]
        c["ops"].append({"name": e["name"], "count": e["count"], "total_us": e["total_us"], "phase": e["phase"], "category": e["category"]})
    for c in cats.values():
        c["ops"].sort(key=lambda x: x["total_us"], reverse=True)
    return {
        "outputs": outputs,
        "total_us": total_us,
        "decode_like_total_us": decode_total,
        "decode_like_ms_per_output": decode_total / 1000 / outputs if outputs else None,
        "prompt_batch2_total_us": prompt_total,
        "unknown_phase_total_us": unknown_total,
        "categories": {k: {
            "total_us": v["total_us"], "count": v["count"],
            "decode_like_us": v["decode_like_us"],
            "decode_like_ms_per_output": v["decode_like_us"] / 1000 / outputs if outputs else None,
            "prompt_batch2_us": v["prompt_batch2_us"],
            "unknown_phase_us": v["unknown_phase_us"],
            "top_ops": v["ops"][:8],
        } for k, v in sorted(cats.items(), key=lambda kv: kv[1]["total_us"], reverse=True)},
    }

def summarize_run(path):
    path = Path(path)
    probe = load_json(path / "streaming_external_mtp_probe.json")
    arm = probe["arms"][0]
    stats = load_json(path / f"{arm['label']}.expert_stream_stats.json")
    rows = arm["rows"]
    outputs = sum((r.get("timings") or {}).get("predicted_n") or len(r.get("tokens") or []) for r in rows)
    wall = sum(r["wall_seconds"] for r in rows)
    prompt_ms = sum((r.get("timings") or {}).get("prompt_ms") or 0 for r in rows)
    decode_ms = sum((r.get("timings") or {}).get("predicted_ms") or 0 for r in rows)
    proc_b = sum(r.get("process_read_bytes_delta") or 0 for r in rows)
    disk_b = sum(r.get("disk_read_bytes_delta") or 0 for r in rows)
    cpu_s = sum(r.get("process_cpu_seconds_delta") or 0 for r in rows)
    gpu_utils = []
    for s in arm.get("gpu_samples", []):
        try: gpu_utils.append(float((s.get("csv") or "").split(",")[0].strip()))
        except Exception: pass
    out = {
        "label": path.name,
        "model": probe["model"],
        "model_bytes": probe["model"].get("bytes") if isinstance(probe["model"], dict) else Path(probe["model"]).stat().st_size,
        "model_sha256": probe["model"].get("sha256") if isinstance(probe["model"], dict) else sha256_file(probe["model"]),
        "server_sha256": sha256_file(arm["server_cmd"][0]),
        "server_cmd": arm["server_cmd"],
        "outputs": outputs,
        "startup_seconds": arm["startup_seconds"],
        "wall_s": wall,
        "server_prompt_s": prompt_ms / 1000,
        "server_decode_s": decode_ms / 1000,
        "accepted_decode_tps_server_weighted": outputs * 1000 / decode_ms if decode_ms else None,
        "accepted_end_to_end_tps": outputs / wall if wall else None,
        "process_read_bytes": proc_b,
        "process_read_mb_per_output": proc_b / outputs / 1e6 if outputs else None,
        "disk_read_bytes": disk_b,
        "process_cpu_s": cpu_s,
        "process_cpu_ms_per_output": cpu_s * 1000 / outputs if outputs else None,
        "process_cpu_utilization_wall": cpu_s / wall if wall else None,
        "memory_initial": arm.get("memory_initial"),
        "memory_final": arm.get("memory_final"),
        "max_process_gpu_mib": max((x.get("process_memory_mib") or 0 for x in arm.get("gpu_samples", [])), default=None),
        "gpu_utilization_avg_percent": sum(gpu_utils) / len(gpu_utils) if gpu_utils else None,
        "token_hashes": {r["case"]: r["tokens_sha256"] for r in rows},
        "content_hashes": {r["case"]: r["content_sha256"] for r in rows},
        "stream_stats": stats,
        "stream_per_output_ms": {
            "direct_io_read_wait_main_thread": (stats.get("stream_read_ns") or 0) / 1e6 / outputs,
            "direct_io_primary_read": (stats.get("stream_primary_read_ns") or 0) / 1e6 / outputs,
            "direct_io_parallel_wait": (stats.get("stream_parallel_wait_ns") or 0) / 1e6 / outputs,
            "pinned_upload_submit_cpu": (stats.get("stream_upload_submit_ns") or 0) / 1e6 / outputs,
            "pinned_upload_event_sync": (stats.get("stream_event_sync_ns") or 0) / 1e6 / outputs,
        },
        "rows": [{
            "case": r["case"], "wall_s": r["wall_seconds"], "timings": r.get("timings"),
            "process_read_bytes_delta": r.get("process_read_bytes_delta"),
            "disk_read_bytes_delta": r.get("disk_read_bytes_delta"),
            "process_cpu_seconds_delta": r.get("process_cpu_seconds_delta"),
            "tokens_sha256": r["tokens_sha256"], "content_sha256": r["content_sha256"],
        } for r in rows],
    }
    vk = parse_vulkan_log(path / f"{arm['label']}.server.log", outputs)
    if vk:
        out["vulkan_perf"] = vk
    return out

def ratio(a, b):
    return a / b if isinstance(a, (int, float)) and isinstance(b, (int, float)) and b else None

def compare_runs(fallback, densec):
    keys = ["accepted_decode_tps_server_weighted", "accepted_end_to_end_tps", "process_read_mb_per_output", "max_process_gpu_mib", "process_cpu_ms_per_output"]
    out = {k: {"densec_over_fallback_ratio": ratio(densec.get(k), fallback.get(k)), "densec_minus_fallback": (densec.get(k) - fallback.get(k)) if isinstance(densec.get(k), (int, float)) and isinstance(fallback.get(k), (int, float)) else None} for k in keys}
    out["stream_read_wait_ms_per_output"] = {
        "fallback": fallback["stream_per_output_ms"]["direct_io_read_wait_main_thread"],
        "densec": densec["stream_per_output_ms"]["direct_io_read_wait_main_thread"],
        "densec_over_fallback_ratio": ratio(densec["stream_per_output_ms"]["direct_io_read_wait_main_thread"], fallback["stream_per_output_ms"]["direct_io_read_wait_main_thread"]),
    }
    out["token_hashes_equal"] = {c: fallback["token_hashes"].get(c) == densec["token_hashes"].get(c) for c in sorted(set(fallback["token_hashes"]) & set(densec["token_hashes"]))}
    out["content_hashes_equal"] = {c: fallback["content_hashes"].get(c) == densec["content_hashes"].get(c) for c in sorted(set(fallback["content_hashes"]) & set(densec["content_hashes"]))}
    return out

def compare_profiles(fallback, densec):
    fv = fallback.get("vulkan_perf") or {}
    dv = densec.get("vulkan_perf") or {}
    cats = sorted(set((fv.get("categories") or {}).keys()) | set((dv.get("categories") or {}).keys()))
    rows = {}
    for c in cats:
        f = ((fv.get("categories") or {}).get(c) or {}).get("decode_like_ms_per_output") or 0.0
        d = ((dv.get("categories") or {}).get(c) or {}).get("decode_like_ms_per_output") or 0.0
        rows[c] = {"fallback_ms_per_output": f, "densec_ms_per_output": d, "densec_minus_fallback_ms_per_output": d - f, "densec_over_fallback_ratio": d / f if f else None}
    groups = {
        "output_head": ["output_head"],
        "hc_path": ["hc_up", "hc_down_inject", "output_hc_down"],
        "routed_expert_matmul": ["expert_gate_up", "expert_down", "expert_other"],
        "attention_qkv_flash": ["attention_qkv_gate", "attention_q", "attention_kv", "flash_attention_kernel"],
        "elementwise_copy_runtime": ["elementwise_copy_runtime"],
    }
    gout = {}
    for g, cs in groups.items():
        f = sum(rows.get(c, {}).get("fallback_ms_per_output") or 0 for c in cs)
        d = sum(rows.get(c, {}).get("densec_ms_per_output") or 0 for c in cs)
        gout[g] = {"fallback_ms_per_output": f, "densec_ms_per_output": d, "densec_minus_fallback_ms_per_output": d - f, "densec_over_fallback_ratio": d / f if f else None}
    return {
        "decode_like_total": {
            "fallback_ms_per_output": fv.get("decode_like_ms_per_output"),
            "densec_ms_per_output": dv.get("decode_like_ms_per_output"),
            "densec_minus_fallback_ms_per_output": (dv.get("decode_like_ms_per_output") or 0) - (fv.get("decode_like_ms_per_output") or 0),
            "densec_over_fallback_ratio": ratio(dv.get("decode_like_ms_per_output"), fv.get("decode_like_ms_per_output")),
        },
        "groups": gout,
        "categories": rows,
    }

def main():
    root = Path(__file__).parent
    runs = {}
    for d in sorted((root / "raw").glob("*")):
        if d.is_dir() and (d / "streaming_external_mtp_probe.json").exists():
            runs[d.name] = summarize_run(d)
    profiles = {}
    for d in sorted((root / "profiles").glob("*")):
        if d.is_dir() and (d / "streaming_external_mtp_probe.json").exists():
            profiles[d.name] = summarize_run(d)
    profiles_default = {}
    for d in sorted((root / "profiles_default").glob("*")) if (root / "profiles_default").exists() else []:
        if d.is_dir() and (d / "streaming_external_mtp_probe.json").exists():
            profiles_default[d.name] = summarize_run(d)
    out = {
        "schema": "qwen4boom.densec-cache3072-critical-path-comparison.v1",
        "status": "T4_VULKAN_DIAGNOSTIC_RESOURCE_LATENCY_ONLY_NOT_QUALITY_OR_RX570_PROOF",
        "speculation": "disabled_nospec_baseline_only",
        "shape": "cache3072,t2,b2,ub2,strict affinity 0-1,parallel-read diagnostic",
        "runs": runs,
        "profiles": profiles,
        "profiles_default_no_parallel_read": profiles_default,
    }
    prior_path = root.parent / "expert_cache_traffic_mechanism" / "production_critical_path_decomposition" / "raw" / "cache3072_parallel_t2b2ub2" / "streaming_external_mtp_probe.json"
    if prior_path.exists() and (root / "raw" / "fallback_cache3072_parallel_t2b2ub2" / "streaming_external_mtp_probe.json").exists():
        prior = load_json(prior_path)["arms"][0]["rows"]
        cur = load_json(root / "raw" / "fallback_cache3072_parallel_t2b2ub2" / "streaming_external_mtp_probe.json")["arms"][0]["rows"]
        out["fallback_regression_control_vs_prior_matrix"] = {
            r["case"]: {
                "tokens_equal": r.get("tokens_sha256") == (cur[i].get("tokens_sha256") if i < len(cur) else None),
                "process_read_bytes_equal": r.get("process_read_bytes_delta") == (cur[i].get("process_read_bytes_delta") if i < len(cur) else None),
                "prior_tokens_sha256": r.get("tokens_sha256"),
                "current_tokens_sha256": cur[i].get("tokens_sha256") if i < len(cur) else None,
            } for i, r in enumerate(prior)
        }
    if "fallback_cache3072_parallel_t2b2ub2" in runs and "densec_cache3072_parallel_t2b2ub2" in runs:
        out["main_comparison"] = compare_runs(runs["fallback_cache3072_parallel_t2b2ub2"], runs["densec_cache3072_parallel_t2b2ub2"])
    if "fallback_cache3072_parallel_vkperf" in profiles and "densec_cache3072_parallel_vkperf" in profiles:
        out["vulkan_profile_comparison"] = compare_profiles(profiles["fallback_cache3072_parallel_vkperf"], profiles["densec_cache3072_parallel_vkperf"])
    if "fallback_cache3072_default_vkperf" in profiles_default and "densec_cache3072_default_vkperf" in profiles_default:
        out["vulkan_profile_comparison_default_no_parallel_read"] = compare_profiles(profiles_default["fallback_cache3072_default_vkperf"], profiles_default["densec_cache3072_default_vkperf"])
    dest = root / "densec_cache3072_comparison_summary.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"out": str(dest), "sha256": sha256_file(dest)}, indent=2))

if __name__ == "__main__":
    main()
