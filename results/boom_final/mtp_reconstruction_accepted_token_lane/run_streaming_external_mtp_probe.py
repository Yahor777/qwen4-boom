#!/usr/bin/env python3
"""Bounded streaming-like external-MTP probe for qwen4exp/Vulkan.

This harness is diagnostic-only. It never counts rejected draft tokens as output.
It is intentionally not run until a coordinator-supplied draft GGUF is available.
"""
import argparse, hashlib, json, os, re, signal, subprocess, threading, time, urllib.request
from pathlib import Path

PROMPTS = [
    ("math", "What is 17 times 23? Answer with only the final number."),
    ("code", "Write Python code for a function that returns the nth Fibonacci number."),
    ("ru", "Ответь по-русски: чем перплексия отличается от точности?"),
    ("en", "Explain memory bandwidth in one paragraph."),
]

POLARISLIKE_ENV = {
    "GGML_VK_DISABLE_INTEGER_DOT_PRODUCT": "1",
    "GGML_VK_DISABLE_COOPMAT": "1",
    "GGML_VK_DISABLE_COOPMAT2": "1",
    "GGML_VK_DISABLE_BFLOAT16": "1",
    "GGML_VK_DISABLE_F16": "1",
}
STREAMING_ENV = {
    "LLAMA_BOOM_STREAM_EXPERTS": "1",
    "LLAMA_BOOM_IO_FAIL_CLOSED": "1",
    "LLAMA_BOOM_EXPERT_STREAM_PIPELINE": "1",
    "LLAMA_SERVER_SPEC_ADAPTIVE": "0",
    "LLAMA_BOOM_SPEC_DIAG": "1",
    "LLAMA_BOOM_SPEC_DISABLE_DRAFT_EXPERT_STREAM": "1",
}
CPU_REFERENCE_COMPATIBLE_ENV = {
    "GGML_CPU_DISABLE_REPACK": "1",
    "GGML_CPU_DISABLE_TILED_MMID": "1",
    "GGML_CPU_DISABLE_TILED_MM": "1",
    "GGML_CPU_DISABLE_LLAMAFILE": "1",
    "GGML_CPU_DISABLE_TILED_FA": "1",
}

EXACT_ENV = {
    "GGML_VK_BATCH_INVARIANT_MM": "1",
    "GGML_VK_FORCE_MUL_MAT_VEC_ID": "1",
    "GGML_VK_FA_FIXED_SPLIT_K": "4",
}

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

def read_io(pid):
    out = {}
    try:
        for line in open(f"/proc/{pid}/io"):
            k, v = line.split(":", 1)
            out[k.strip()] = int(v.strip())
    except Exception:
        pass
    return out

def read_status(pid):
    out = {}
    try:
        for line in open(f"/proc/{pid}/status"):
            if line.startswith(("VmRSS:", "VmHWM:", "RssAnon:", "RssFile:", "VmSwap:")):
                out[line.split(":")[0]] = int(line.split()[1]) * 1024
    except Exception:
        pass
    return out


def read_cpu_stat(pid):
    try:
        text = open(f"/proc/{pid}/stat").read()
        rest = text[text.rfind(")") + 2:].split()
        hz = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
        return {
            "cpu_seconds": (int(rest[11]) + int(rest[12])) / hz,
            "num_threads": int(rest[17]),
        }
    except Exception:
        return {}

def read_diskstats(device):
    try:
        for line in open("/proc/diskstats"):
            parts = line.split()
            if len(parts) >= 14 and parts[2] == device:
                return {
                    "reads_completed": int(parts[3]),
                    "sectors_read": int(parts[5]),
                    "writes_completed": int(parts[7]),
                    "sectors_written": int(parts[9]),
                    "read_bytes": int(parts[5]) * 512,
                    "written_bytes": int(parts[9]) * 512,
                }
    except Exception:
        pass
    return {}


def gpu_sampler(stop, rows, pid=None):
    while not stop.is_set():
        row = {"t": time.time()}
        try:
            r = subprocess.run([
                "nvidia-smi", "--query-gpu=utilization.gpu,utilization.memory,power.draw,memory.used",
                "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=2)
            if r.returncode == 0:
                row["csv"] = r.stdout.strip()
        except Exception:
            pass
        if pid is not None:
            try:
                r = subprocess.run([
                    "nvidia-smi", "--query-compute-apps=pid,used_memory",
                    "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=2)
                if r.returncode == 0:
                    for line in r.stdout.strip().splitlines():
                        parts = [x.strip() for x in line.split(",")]
                        if len(parts) == 2 and int(parts[0]) == pid:
                            row["process_memory_mib"] = float(parts[1])
                            break
            except Exception:
                pass
        rows.append(row)
        stop.wait(0.5)

def post(port, payload, timeout=900):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=data,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())

def get_text(port, path):
    return urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5).read().decode()

def metrics(port):
    out = {}
    try:
        for line in get_text(port, "/metrics").splitlines():
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            if len(parts) >= 2:
                try: out[parts[0]] = float(parts[-1])
                except ValueError: pass
    except Exception:
        pass
    return out

def wait_ready(port, proc, timeout=600):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited rc={proc.returncode}")
        try:
            get_text(port, "/health")
            return time.perf_counter() - t0
        except Exception:
            time.sleep(0.5)
    raise TimeoutError("server startup timeout")

def run_arm(args, arm, port):
    env = os.environ.copy()
    env.update(POLARISLIKE_ENV)
    env.update(STREAMING_ENV)
    env.update(CPU_REFERENCE_COMPATIBLE_ENV)
    if args.exact_controls:
        env.update(EXACT_ENV)
    env["LLAMA_SERVER_SPEC_ADAPTIVE"] = str(args.spec_adaptive)
    if args.grouped_exact:
        env["GGML_VK_BATCH_INVARIANT_MM_GROUPED"] = "1"
    cmd = [args.server, "-m", args.model, "--host", "127.0.0.1", "--port", str(port),
           "-c", str(args.context), "-b", str(args.batch), "-ub", str(args.ubatch),
           "-ngl", "all", "-t", str(args.threads), "--lazy-mode", "on", "--load-mode", "dio",
           "-cmoe", "--moe-cache-mib", str(args.moe_cache_mib), "--moe-cache-cpu-share", str(args.moe_cache_cpu_share),
           "--fit", "off", "--parallel", "1", "--cont-batching", "--no-webui", "--metrics"]
    if arm["nmax"] is not None:
        if args.draft:
            cmd += ["-md", args.draft]
        cmd += ["--spec-draft-ngl", "all", "--spec-type", args.spec_type,
                "--spec-draft-n-max", str(arm["nmax"]), "--spec-draft-n-min", str(args.nmin),
                "--spec-draft-p-min", str(arm["pmin"])]
        if args.spec_draft_sampling:
            cmd += ["--spec-draft-sampling", args.spec_draft_sampling]
    cmd += list(args.extra_server_arg or [])
    log_path = Path(args.outdir) / f"{arm['label']}.server.log"
    ledger_path = Path(args.outdir) / f"{arm['label']}.ledger.json"
    try:
        ledger_path.unlink()
    except FileNotFoundError:
        pass
    env["LLAMA_BOOM_IO_LEDGER"] = str(ledger_path)
    if args.stream_stats:
        env["LLAMA_BOOM_EXPERT_STREAM_STATS_JSON"] = str(Path(args.outdir) / f"{arm['label']}.expert_stream_stats.json")
    if args.io_trace:
        env["LLAMA_MOE_CACHE_TRACE"] = str(Path(args.outdir) / f"{arm['label']}.mct")
    log = open(log_path, "wb")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    stop = threading.Event(); gpu_rows = []
    gt = threading.Thread(target=gpu_sampler, args=(stop, gpu_rows, proc.pid), daemon=True); gt.start()
    try:
        startup = wait_ready(port, proc, args.startup_timeout)
        st0 = read_status(proc.pid)
        rows = []
        for rep in range(args.repeats):
            for pi, (case, prompt) in enumerate(PROMPTS):
                if args.quick and not ((case == "math" and pi == 0) or rep == 0):
                    pass
                before = read_io(proc.pid)
                cpu_before = read_cpu_stat(proc.pid)
                disk_before = read_diskstats(args.disk_device)
                m0 = metrics(port)
                t0 = time.perf_counter()
                body = post(port, {
                    "prompt": prompt, "n_predict": args.n_predict, "temperature": args.temperature, "top_k": args.top_k, "top_p": args.top_p,
                    "seed": args.seed + 100 * rep + pi, "cache_prompt": False, "return_tokens": True,
                }, args.request_timeout)
                wall = time.perf_counter() - t0
                after = read_io(proc.pid)
                cpu_after = read_cpu_stat(proc.pid)
                disk_after = read_diskstats(args.disk_device)
                m1 = metrics(port)
                mdiff = {k: m1.get(k, 0) - m0.get(k, 0) for k in set(m0) | set(m1)}
                rows.append({
                    "case": case, "repeat": rep, "wall_seconds": wall,
                    "tokens": body.get("tokens"),
                    "tokens_sha256": hashlib.sha256(json.dumps(body.get("tokens"), separators=(",", ":")).encode()).hexdigest(),
                    "content_sha256": hashlib.sha256((body.get("content") or "").encode()).hexdigest(),
                    "timings": body.get("timings"), "metrics_delta": mdiff,
                    "process_read_bytes_delta": after.get("read_bytes", 0) - before.get("read_bytes", 0),
                    "process_cpu_seconds_delta": cpu_after.get("cpu_seconds", 0) - cpu_before.get("cpu_seconds", 0),
                    "process_num_threads_after": cpu_after.get("num_threads"),
                    "process_rchar_delta": after.get("rchar", 0) - before.get("rchar", 0),
                    "disk_read_bytes_delta": disk_after.get("read_bytes", 0) - disk_before.get("read_bytes", 0),
                    "disk_write_bytes_delta": disk_after.get("written_bytes", 0) - disk_before.get("written_bytes", 0),
                })
        st1 = read_status(proc.pid)
        streamed_experts_tail = ""
        try:
            txt = open(log_path, errors="replace").read()
            lines = [x for x in txt.splitlines() if "streamed experts:" in x or "llama_moe_cache:" in x]
            streamed_experts_tail = "\n".join(lines[-8:])
        except Exception:
            pass
        return {"label": arm["label"], "nmax": arm["nmax"], "pmin": arm["pmin"], "server_cmd": cmd,
                "startup_seconds": startup, "memory_initial": st0, "memory_final": st1,
                "gpu_samples": gpu_rows, "rows": rows, "log": str(log_path), "ledger": str(ledger_path),
                "moe_cache_log_tail": streamed_experts_tail, "env_exact_controls": args.exact_controls}
    finally:
        stop.set(); gt.join(timeout=2)
        if proc.poll() is None:
            proc.terminate()
            try: proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill(); proc.wait(timeout=5)
        log.close()

def summarize(rows):
    comp = []
    for r in rows:
        t = r.get("timings") or {}
        n = t.get("predicted_n") or len(r.get("tokens") or [])
        ms = t.get("predicted_ms")
        comp.append({
            "case": r["case"], "repeat": r["repeat"], "accepted_output_tokens": n,
            "accepted_decode_tps_server": (1000.0 * n / ms) if n and ms else None,
            "accepted_end_to_end_tps": n / r["wall_seconds"] if n and r["wall_seconds"] else None,
            "read_bytes_per_accepted_output": r["process_read_bytes_delta"] / n if n else None,
            "disk_read_bytes_per_accepted_output": r.get("disk_read_bytes_delta", 0) / n if n else None,
            "target_decode_batches": r["metrics_delta"].get("llamacpp:n_decode_total"),
            "draft_tokens": r["metrics_delta"].get("llamacpp:spec_decode_num_draft_tokens_total"),
            "accepted_draft_tokens": r["metrics_delta"].get("llamacpp:spec_decode_num_accepted_tokens_total"),
        })
    return comp

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="/home/ubuntu/llama-pr65-check/build-vulkan/bin/llama-server")
    ap.add_argument("--model", default="/home/ubuntu/models/release-20261212-a/Qwen4-Boom-q3d6-pleq1-bfimatrix-noNextn-finalcandidate.gguf")
    ap.add_argument("--draft")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--n-predict", type=int, default=48)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--context", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--ubatch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--moe-cache-mib", type=int, default=1024)
    ap.add_argument("--moe-cache-cpu-share", type=float, default=0.0)
    ap.add_argument("--disk-device", default="vda1")
    ap.add_argument("--stream-stats", action="store_true", help="enable expert stream stats; set LLAMA_BOOM_EXPERT_STREAM_STATS_NO_HASH=1 for low-perturbation timing without upload hashing")
    ap.add_argument("--io-trace", action="store_true", help="write binary MoE cache trace; diagnostic only")
    ap.add_argument("--nmin", type=int, default=1)
    ap.add_argument("--spec-type", default="draft-mtp")
    ap.add_argument("--widths", default="", help="comma-separated speculative n_max values; overrides arm-mode")
    ap.add_argument("--pmin", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-k", type=int, default=1)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--spec-draft-sampling", choices=["greedy", "probabilistic"], default=None)
    ap.add_argument("--startup-timeout", type=float, default=600)
    ap.add_argument("--request-timeout", type=float, default=900)
    ap.add_argument("--quick", action="store_true", help="math-only smoke")
    ap.add_argument("--baseline-only", action="store_true", help="run only the no-spec arm for harness/server validation")
    ap.add_argument("--arm-mode", choices=["full", "pair-nmax2", "pair-nmax2-norep", "nmax2-only", "nmax1-only"], default="full", help="bounded arm subsets for sensitivity runs")
    ap.add_argument("--integrated-mtp", action="store_true", help="use draft-mtp against the target model without an external -md draft")
    ap.add_argument("--cases", default="math,code,ru,en", help="comma-separated prompt cases to run")
    ap.add_argument("--prompt-repeat", type=int, default=1, help="repeat each fixed prompt text N times for long-prompt exactness controls")
    ap.add_argument("--no-exact-controls", dest="exact_controls", action="store_false")
    ap.add_argument("--spec-adaptive", choices=["0", "1"], default="0", help="override LLAMA_SERVER_SPEC_ADAPTIVE; default preserves fixed-width controls")
    ap.add_argument("--grouped-exact", action="store_true", help="set GGML_VK_BATCH_INVARIANT_MM_GROUPED=1 with exact controls")
    ap.add_argument("--extra-server-arg", action="append")
    args = ap.parse_args()
    Path(args.outdir).mkdir(parents=True, exist_ok=True)
    if not args.baseline_only and not args.draft and not args.integrated_mtp:
        ap.error("--draft is required unless --baseline-only or --integrated-mtp is set")
    if args.quick:
        global PROMPTS
        PROMPTS = PROMPTS[:1]
    wanted_cases = {x.strip() for x in args.cases.split(",") if x.strip()}
    PROMPTS = [x for x in PROMPTS if x[0] in wanted_cases]
    if args.prompt_repeat != 1:
        PROMPTS = [(case, "\n\n".join([prompt] * args.prompt_repeat)) for case, prompt in PROMPTS]
    if not PROMPTS:
        ap.error("no prompt cases selected")
    if args.widths:
        widths = [int(x) for x in args.widths.split(",") if x.strip()]
        arms = [{"label": "nospec", "nmax": None, "pmin": 0.0}]
        arms += [{"label": f"nmax{w}", "nmax": w, "pmin": args.pmin} for w in widths]
    elif args.baseline_only:
        arms = [{"label": "nospec", "nmax": None, "pmin": 0.0}]
    elif args.arm_mode == "pair-nmax2":
        arms = [
            {"label": "nospec", "nmax": None, "pmin": 0.0},
            {"label": "nmax2", "nmax": 2, "pmin": args.pmin},
            {"label": "nmax2_repeat", "nmax": 2, "pmin": args.pmin},
            {"label": "nospec_repeat", "nmax": None, "pmin": 0.0},
        ]
    elif args.arm_mode == "pair-nmax2-norep":
        arms = [
            {"label": "nospec", "nmax": None, "pmin": 0.0},
            {"label": "nmax2", "nmax": 2, "pmin": args.pmin},
        ]
    elif args.arm_mode == "nmax2-only":
        arms = [{"label": "nmax2", "nmax": 2, "pmin": args.pmin}]
    elif args.arm_mode == "nmax1-only":
        arms = [{"label": "nmax1", "nmax": 1, "pmin": args.pmin}]
    else:
        arms = [
            {"label": "nospec", "nmax": None, "pmin": 0.0},
            {"label": "nmax1", "nmax": 1, "pmin": args.pmin},
            {"label": "nmax2", "nmax": 2, "pmin": args.pmin},
            {"label": "nmax2_repeat", "nmax": 2, "pmin": args.pmin},
            {"label": "nmax1_repeat", "nmax": 1, "pmin": args.pmin},
            {"label": "nospec_repeat", "nmax": None, "pmin": 0.0},
        ]
    started = time.perf_counter()
    results = []
    for i, arm in enumerate(arms):
        results.append(run_arm(args, arm, 18150 + i))
    base_by_key = {(r["case"], r["repeat"]): r for a in results if a["label"] == "nospec" for r in a["rows"]}
    exact = {}
    for a in results:
        if a["nmax"] is None: continue
        vals = []
        for r in a["rows"]:
            b = base_by_key.get((r["case"], r["repeat"]))
            vals.append(bool(b and b["tokens"] == r["tokens"]))
        exact[a["label"]] = vals
    out = {
        "schema": "qwen4boom.streaming-external-mtp-probe.v1",
        "status": "DIAGNOSTIC_NOT_RX570_PROOF",
        "model": {"path": args.model, "sha256": sha256_file(args.model), "bytes": os.path.getsize(args.model)},
        "draft": ({"path": args.draft, "sha256": sha256_file(args.draft), "bytes": os.path.getsize(args.draft)} if args.draft else None),
        "environment": {
            "polarislike": POLARISLIKE_ENV, "streaming": STREAMING_ENV,
            "cpu_reference_compatible": CPU_REFERENCE_COMPATIBLE_ENV,
            "exact_controls": EXACT_ENV if args.exact_controls else {},
            "grouped_exact": bool(args.grouped_exact),
            "inherited_diagnostic_env": {k: os.environ.get(k) for k in (
                "LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ", "LLAMA_BOOM_EXPERT_STREAM_STATS_NO_HASH", "LLAMA_BOOM_EXPERT_STREAM_STAGE_BYTES", "LLAMA_BOOM_MOE_HOST_TIER_MIB", "LLAMA_BOOM_RS_ALLOW_EQUAL_UBATCH",
                "GGML_VK_PERF_LOGGER", "GGML_VK_PERF_LOGGER_CONCURRENT", "GGML_VK_PERF_LOGGER_FREQUENCY", "LLAMA_BOOM_IO_MAX_BPS", "LLAMA_BOOM_READ_BPS",
            ) if os.environ.get(k) is not None},
        },
        "wall_seconds_total": time.perf_counter() - started,
        "arms": results,
        "summary_by_arm": {a["label"]: summarize(a["rows"]) for a in results},
        "exact_tokens_vs_nospec": exact,
        "notes": [
            "accepted output means final completion tokens only; rejected drafts are never counted",
            "T4/Linux/Vulkan streaming-like diagnostic only, not RX570 evidence",
            "process read_bytes is a process-attributed kernel counter, not a complete physical device ledger",
        ],
    }
    out_path = Path(args.outdir) / "streaming_external_mtp_probe.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"out": str(out_path), "exact_tokens_vs_nospec": exact}, indent=2))

if __name__ == "__main__":
    main()
