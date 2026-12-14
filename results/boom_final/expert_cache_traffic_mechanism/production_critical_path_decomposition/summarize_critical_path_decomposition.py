#!/usr/bin/env python3
"""Aggregate owner-like streaming critical-path matrix and Vulkan perf profiles."""
import argparse, hashlib, json, re
from pathlib import Path

VK_RE = re.compile(r"^(.*): (\d+) x ([0-9.]+) us = ([0-9.e+]+) us")

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

def load_json(path):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return None

def vk_category(name):
    if "m=248320" in name and name.startswith("MUL_MAT"):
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
    if name.startswith("MUL_MAT_VEC f32 m=256"):
        return "router_projection"
    if name.startswith("MUL_MAT_VEC q4_K m=12288") and "k=2048" in name:
        return "attention_qkv_gate"
    if name.startswith("MUL_MAT_VEC q6_K m=8192") and "k=2048" in name:
        return "attention_q"
    if name.startswith("MUL_MAT_VEC q6_K m=512") and "k=2048" in name:
        return "attention_kv"
    if name.startswith("MUL_MAT_VEC q6_K m=2048") and "k=4096" in name:
        return "attention_or_ssm_output_projection"
    if name.startswith("MUL_MAT_VEC q6_K m=8192") and "k=256" in name:
        return "hc_up"
    if name.startswith("MUL_MAT_VEC q8_0 m=260") and "k=8192" in name:
        return "hc_down_inject"
    if name.startswith("MUL_MAT_VEC q8_0 m=256") and "k=8192" in name:
        return "output_hc_down"
    if name.startswith("MUL_MAT_VEC q8_0 m=64") and "k=2048" in name:
        return "ssm_beta_alpha"
    if name.startswith("MUL_MAT_VEC q5_K m=512") and "k=2048" in name:
        return "shared_expert_gate_up"
    if name.startswith("MUL_MAT_VEC q5_K m=2048") and "k=512" in name:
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

def parse_vulkan_log(path):
    entries = []
    total_us = None
    active = False
    try:
        lines = Path(path).read_text(errors="replace").splitlines()
    except Exception:
        return {"entries": [], "total_us": None, "categories": {}}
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
            name, count, avg_us, total = m.group(1), int(m.group(2)), float(m.group(3)), float(m.group(4))
            entries.append({"name": name, "count": count, "avg_us": avg_us, "total_us": total, "category": vk_category(name), "phase": vk_phase(name)})
    cats = {}
    for e in entries:
        c = cats.setdefault(e["category"], {"total_us": 0.0, "count": 0, "decode_like_us": 0.0, "prompt_batch2_us": 0.0, "unknown_phase_us": 0.0, "ops": []})
        c["total_us"] += e["total_us"]
        c["count"] += e["count"]
        if e["phase"] == "decode_like":
            c["decode_like_us"] += e["total_us"]
        elif e["phase"] == "prompt_batch2":
            c["prompt_batch2_us"] += e["total_us"]
        else:
            c["unknown_phase_us"] += e["total_us"]
        c["ops"].append({"name": e["name"], "count": e["count"], "total_us": e["total_us"], "phase": e["phase"]})
    for c in cats.values():
        c["ops"].sort(key=lambda x: x["total_us"], reverse=True)
    return {"entries": entries, "total_us": total_us, "categories": cats}

def summarize_run(path):
    path = Path(path)
    data = load_json(path / "streaming_external_mtp_probe.json")
    if not data:
        return None
    arm = data["arms"][0]
    stats = load_json(path / f"{arm['label']}.expert_stream_stats.json") or {}
    rows = arm["rows"]
    n = sum((r.get("timings") or {}).get("predicted_n") or len(r.get("tokens") or []) for r in rows)
    wall = sum(r["wall_seconds"] for r in rows)
    prompt_ms = sum((r.get("timings") or {}).get("prompt_ms") or 0 for r in rows)
    predicted_ms = sum((r.get("timings") or {}).get("predicted_ms") or 0 for r in rows)
    server_s = (prompt_ms + predicted_ms) / 1000.0
    proc_read = sum(r.get("process_read_bytes_delta") or 0 for r in rows)
    disk_read = sum(r.get("disk_read_bytes_delta") or 0 for r in rows)
    cpu_s = sum(r.get("process_cpu_seconds_delta") or 0 for r in rows)
    read_ns = stats.get("stream_read_ns") or 0
    primary_ns = stats.get("stream_primary_read_ns") or 0
    parallel_wait_ns = stats.get("stream_parallel_wait_ns") or 0
    submit_ns = stats.get("stream_upload_submit_ns") or 0
    event_ns = stats.get("stream_event_sync_ns") or 0
    hash_ns = stats.get("stream_hash_ns") or 0
    backend_ns = stats.get("stream_backend_sync_ns") or 0
    measured_io_thread_s = (read_ns + submit_ns + event_ns + hash_ns + backend_ns) / 1e9
    gpu_utils = []
    for sample in arm.get("gpu_samples", []):
        try:
            gpu_utils.append(float(str(sample.get("csv", "")).split(",")[0].strip()))
        except Exception:
            pass
    out = {
        "label": path.name,
        "outputs": n,
        "cases": [r["case"] for r in rows],
        "wall_s": wall,
        "server_prompt_plus_decode_s": server_s,
        "http_and_client_overhead_s": wall - server_s,
        "decode_s": predicted_ms / 1000.0,
        "prompt_s": prompt_ms / 1000.0,
        "accepted_decode_tps_server_weighted": (1000.0 * n / predicted_ms) if predicted_ms else None,
        "accepted_end_to_end_tps": n / wall if wall else None,
        "process_read_bytes": proc_read,
        "process_read_mb_per_output": proc_read / n / 1e6 if n else None,
        "disk_read_bytes": disk_read,
        "disk_read_mb_per_output": disk_read / n / 1e6 if n else None,
        "process_cpu_s": cpu_s,
        "process_cpu_s_per_output": cpu_s / n if n else None,
        "process_cpu_utilization_wall": cpu_s / wall if wall else None,
        "memory_initial": arm.get("memory_initial"),
        "memory_final": arm.get("memory_final"),
        "max_process_gpu_mib": max((x.get("process_memory_mib") or 0 for x in arm.get("gpu_samples", [])), default=None),
        "gpu_utilization_avg_percent": sum(gpu_utils) / len(gpu_utils) if gpu_utils else None,
        "gpu_utilization_max_percent": max(gpu_utils) if gpu_utils else None,
        "token_hashes": {r["case"]: r["tokens_sha256"] for r in rows},
        "content_hashes": {r["case"]: r["content_sha256"] for r in rows},
        "stream_stats": stats,
        "stream_decomposition_total_s": {
            "direct_io_read_wait_main_thread": read_ns / 1e9,
            "direct_io_primary_read": primary_ns / 1e9,
            "direct_io_parallel_wait": parallel_wait_ns / 1e9,
            "pinned_upload_submit_cpu": submit_ns / 1e9,
            "pinned_upload_event_sync": event_ns / 1e9,
            "stats_clock_overhead_or_hash": hash_ns / 1e9,
            "backend_sync": backend_ns / 1e9,
            "measured_expert_io_thread_time_sum": measured_io_thread_s,
            "unattributed_wall_after_expert_io_thread_time": wall - measured_io_thread_s,
        },
        "stream_decomposition_per_output_ms": {
            "direct_io_read_wait_main_thread": read_ns / 1e6 / n if n else None,
            "direct_io_primary_read": primary_ns / 1e6 / n if n else None,
            "direct_io_parallel_wait": parallel_wait_ns / 1e6 / n if n else None,
            "pinned_upload_submit_cpu": submit_ns / 1e6 / n if n else None,
            "pinned_upload_event_sync": event_ns / 1e6 / n if n else None,
            "measured_expert_io_thread_time_sum": measured_io_thread_s * 1000 / n if n else None,
            "unattributed_wall_after_expert_io_thread_time": (wall - measured_io_thread_s) * 1000 / n if n else None,
        },
        "parallel_helper": {
            "wall_s": (stats.get("parallel_helper_wall_ns") or 0) / 1e9,
            "cpu_s": (stats.get("parallel_helper_cpu_ns") or 0) / 1e9,
            "tasks": stats.get("parallel_tasks"),
            "bytes": stats.get("parallel_bytes"),
        },
        "rows": [{
            "case": r["case"], "wall_s": r["wall_seconds"],
            "prompt_ms": (r.get("timings") or {}).get("prompt_ms"),
            "predicted_ms": (r.get("timings") or {}).get("predicted_ms"),
            "tokens_sha256": r["tokens_sha256"],
            "process_read_bytes_delta": r.get("process_read_bytes_delta"),
            "disk_read_bytes_delta": r.get("disk_read_bytes_delta"),
            "process_cpu_seconds_delta": r.get("process_cpu_seconds_delta"),
            "process_num_threads_after": r.get("process_num_threads_after"),
        } for r in rows],
    }
    vk = parse_vulkan_log(path / f"{arm['label']}.server.log")
    if vk["entries"]:
        out["vulkan_perf"] = {
            "total_us": vk["total_us"],
            "total_s": (vk["total_us"] or 0) / 1e6,
            "per_output_ms": (vk["total_us"] or 0) / 1000 / n if n else None,
            "coverage_of_wall": ((vk["total_us"] or 0) / 1e6) / wall if wall else None,
            "categories": {k: {"total_us": v["total_us"], "count": v["count"], "share_of_vulkan_total": v["total_us"] / vk["total_us"] if vk["total_us"] else None, "per_output_ms": v["total_us"] / 1000 / n if n else None, "decode_like_us": v["decode_like_us"], "prompt_batch2_us": v["prompt_batch2_us"], "unknown_phase_us": v["unknown_phase_us"], "decode_like_per_output_ms": v["decode_like_us"] / 1000 / n if n else None, "top_ops": v["ops"][:8]} for k, v in sorted(vk["categories"].items(), key=lambda kv: kv[1]["total_us"], reverse=True)},
        }
    return out

def compare_pair(default, parallel):
    out = {"token_arrays_exact": {}, "process_read_bytes_identical": {}, "disk_read_bytes_identical": {}}
    for d in default["rows"]:
        p = next((x for x in parallel["rows"] if x["case"] == d["case"]), None)
        if not p:
            continue
        c = d["case"]
        out["token_arrays_exact"][c] = d["tokens_sha256"] == p["tokens_sha256"]
        out["process_read_bytes_identical"][c] = d["process_read_bytes_delta"] == p["process_read_bytes_delta"]
        out["disk_read_bytes_identical"][c] = d["disk_read_bytes_delta"] == p["disk_read_bytes_delta"]
    out["decode_tps_ratio_parallel_over_default"] = parallel["accepted_decode_tps_server_weighted"] / default["accepted_decode_tps_server_weighted"]
    out["end_to_end_tps_ratio_parallel_over_default"] = parallel["accepted_end_to_end_tps"] / default["accepted_end_to_end_tps"]
    out["read_wait_reduction_s"] = default["stream_decomposition_total_s"]["direct_io_read_wait_main_thread"] - parallel["stream_decomposition_total_s"]["direct_io_read_wait_main_thread"]
    return out

def hypothetical_byte_reductions(run):
    """Arithmetic sensitivity only; not measured bandwidth and not RX570 evidence."""
    wall = run["wall_s"]
    outputs = run["outputs"]
    read_s = run["stream_decomposition_total_s"]["direct_io_read_wait_main_thread"]
    io_sum_s = run["stream_decomposition_total_s"]["measured_expert_io_thread_time_sum"]
    rows = []
    for frac_remaining in (0.75, 0.50, 0.25):
        saved_read_s = (1.0 - frac_remaining) * read_s
        saved_io_sum_s = (1.0 - frac_remaining) * io_sum_s
        # Conservative exposed-read scaling scales only directly measured blocking read time.
        # Upper-bound IO-thread scaling additionally assumes submit/event stages scale linearly.
        pred_wall_conservative = wall - saved_read_s
        pred_wall_io_upper = wall - saved_io_sum_s
        rows.append({
            "expert_bytes_remaining_fraction": frac_remaining,
            "assumed_saved_main_read_s": saved_read_s,
            "predicted_wall_s_if_only_exposed_read_scales": pred_wall_conservative,
            "predicted_end_to_end_tps_if_only_exposed_read_scales": outputs / pred_wall_conservative if pred_wall_conservative > 0 else None,
            "predicted_wall_s_upper_bound_if_all_expert_io_thread_time_scales": pred_wall_io_upper,
            "predicted_end_to_end_tps_upper_bound_if_all_expert_io_thread_time_scales": outputs / pred_wall_io_upper if pred_wall_io_upper > 0 else None,
        })
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).parent))
    args = ap.parse_args()
    root = Path(args.root)
    runs = {}
    for d in sorted((root / "raw").glob("*")):
        if d.is_dir():
            r = summarize_run(d)
            if r:
                runs[d.name] = r
    for d in sorted((root / "profiles").glob("*")) if (root / "profiles").exists() else []:
        if d.is_dir():
            r = summarize_run(d)
            if r:
                runs["profile/" + d.name] = r
    comparisons = {}
    for cache in (1024, 3072):
        d = runs.get(f"cache{cache}_default_t2b2ub2")
        p = runs.get(f"cache{cache}_parallel_t2b2ub2")
        if d and p:
            comparisons[f"cache{cache}"] = compare_pair(d, p)
    profile_exactness = {}
    for arm in ("default", "parallel"):
        prof = root / "profiles" / f"cache1024_{arm}_vkperf_t2b2ub2" / "streaming_external_mtp_probe.json"
        mainf = root / "raw" / f"cache1024_{arm}_t2b2ub2" / "streaming_external_mtp_probe.json"
        if prof.exists() and mainf.exists():
            pj = load_json(prof); mj = load_json(mainf)
            pt = pj["arms"][0]["rows"][0].get("tokens") or []
            mt = mj["arms"][0]["rows"][0].get("tokens") or []
            profile_exactness[f"{arm}_profile_tokens_equal_unprofiled_prefix"] = pt == mt[:len(pt)]
    pd = root / "profiles" / "cache1024_default_vkperf_t2b2ub2" / "streaming_external_mtp_probe.json"
    pp = root / "profiles" / "cache1024_parallel_vkperf_t2b2ub2" / "streaming_external_mtp_probe.json"
    if pd.exists() and pp.exists():
        t0 = load_json(pd)["arms"][0]["rows"][0].get("tokens") or []
        t1 = load_json(pp)["arms"][0]["rows"][0].get("tokens") or []
        profile_exactness["default_profile_tokens_equal_parallel_profile"] = t0 == t1

    out = {
        "schema": "qwen4boom.production-critical-path-decomposition.v1",
        "status": "DIAGNOSTIC_NOT_RX570_PROOF",
        "runs": runs,
        "comparisons": comparisons,
        "profile_exactness": profile_exactness,
        "hypothetical_expert_byte_reduction_sensitivity": {k: hypothetical_byte_reductions(v) for k, v in runs.items() if not k.startswith("profile/")},
        "interpretation_limits": [
            "stream counters are request-total because server warmup is disabled and no other request runs in the process",
            "Vulkan perf logger serializes/fences graph execution and is a separate perturbed profile, not mixed into unperturbed wall measurements",
            "dense_projection_unresolved cannot separate attention QKV/output projections from other dense projections because the Vulkan perf logger exposes op shapes, not tensor names",
            "hypothetical byte-reduction rows are arithmetic scaling of measured exposed times, not measured bandwidth or target-hardware evidence",
        ],
    }
    dest = root / "critical_path_summary.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"out": str(dest), "sha256": sha256_file(dest), "runs": sorted(runs)}, indent=2))

if __name__ == "__main__":
    main()
