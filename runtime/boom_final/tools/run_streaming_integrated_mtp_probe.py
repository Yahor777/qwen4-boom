#!/usr/bin/env python3
"""Bounded streaming-like integrated-MTP probe for qwen4exp/Vulkan.

This harness is diagnostic-only. It never counts rejected draft tokens as output.
It uses the target GGUF integrated NextN tensors; --draft is optional only for external-draft comparison controls.
"""
import argparse, hashlib, json, os, re, shutil, signal, subprocess, threading, time, urllib.request
from pathlib import Path

PROMPTS = [
    ("math", "What is 17 times 23? Answer with only the final number."),
    ("code", "Write Python code for a function that returns the nth Fibonacci number."),
    ("ru", "Ответь по-русски: чем перплексия отличается от точности?"),
    ("en", "Explain memory bandwidth in one paragraph."),
    ("longen", "Write a detailed technical explanation of memory bandwidth, caching, and speculative decoding in at least 250 words."),
]

POLARISLIKE_ENV = {
    "GGML_VK_DISABLE_INTEGER_DOT_PRODUCT": "1",
    "GGML_VK_DISABLE_COOPMAT": "1",
    "GGML_VK_DISABLE_COOPMAT2": "1",
    "GGML_VK_DISABLE_BFLOAT16": "1",
    "GGML_VK_DISABLE_F16": "1",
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

def gpu_sampler(stop, rows):
    while not stop.is_set():
        try:
            r = subprocess.run([
                "nvidia-smi", "--query-gpu=utilization.gpu,utilization.memory,power.draw,memory.used",
                "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=2)
            if r.returncode == 0:
                rows.append({"t": time.time(), "csv": r.stdout.strip()})
        except Exception:
            pass
        stop.wait(0.5)

def post(port, payload, timeout=900, path="/completion"):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data,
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


def load_json_file(path):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return None

def run_arm(args, arm, port):
    env = os.environ.copy()
    env.update(POLARISLIKE_ENV)
    if args.exact_controls:
        env.update(EXACT_ENV)
    env["LLAMA_BOOM_STREAM_EXPERTS"] = "1"
    env["LLAMA_BOOM_IO_RATE_LEDGER"] = str(Path(args.outdir) / f"{arm['label']}.io_rate_ledger.json")
    if args.expert_stream_stats:
        env["LLAMA_BOOM_EXPERT_STREAM_STATS_JSON"] = str(Path(args.outdir) / f"{arm['label']}.expert_stream_stats.json")
    if args.io_max_bps:
        env["LLAMA_BOOM_IO_MAX_BPS"] = str(args.io_max_bps)
    cmd = [args.server, "-m", args.model, "--host", "127.0.0.1", "--port", str(port),
           "-c", str(args.context), "-b", str(args.batch), "-ub", str(args.ubatch),
           "-ngl", "all", "-t", str(args.threads), "--lazy-mode", "on", "--load-mode", "dio",
           "-cmoe", "--moe-cache-mib", str(args.moe_cache_mib), "--moe-cache-cpu-share", str(args.moe_cache_cpu_share),
           "--fit", "off", "--parallel", "1", "--cont-batching", "--no-webui", "--metrics"]
    if arm["nmax"] is not None:
        if args.draft:
            cmd += ["-md", args.draft, "--spec-draft-ngl", "all"]
        cmd += ["--spec-type", args.spec_type,
                "--spec-draft-n-max", str(arm["nmax"]), "--spec-draft-n-min", str(args.nmin),
                "--spec-draft-p-min", str(arm["pmin"])]
    cmd += list(args.extra_server_arg or [])
    log_path = Path(args.outdir) / f"{arm['label']}.server.log"
    log = open(log_path, "wb")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    stop = threading.Event(); gpu_rows = []
    gt = threading.Thread(target=gpu_sampler, args=(stop, gpu_rows), daemon=True); gt.start()
    try:
        startup = wait_ready(port, proc, args.startup_timeout)
        ledger_path = Path(args.outdir) / f"{arm['label']}.io_rate_ledger.json"
        boundary_path = Path(args.outdir) / f"{arm['label']}.io_rate_ledger.load_boundary.json"
        time.sleep(1.1)
        if ledger_path.exists():
            shutil.copyfile(ledger_path, boundary_path)
        st0 = read_status(proc.pid)
        rows = []
        prompt_inputs = dict(PROMPTS)
        if args.chat_template:
            prompt_inputs = {}
            for case, prompt in PROMPTS:
                rendered = post(port, {"messages": [{"role": "user", "content": prompt}]}, timeout=30, path="/apply-template")
                prompt_inputs[case] = rendered["prompt"]
        for rep in range(args.repeats):
            for pi, (case, prompt) in enumerate(PROMPTS):
                prompt = prompt_inputs[case]
                before = read_io(proc.pid)
                m0 = metrics(port)
                t0 = time.perf_counter()
                body = post(port, {
                    "prompt": prompt, "n_predict": args.n_predict, "temperature": 0, "top_k": 1,
                    "seed": args.seed + 100 * rep + pi, "cache_prompt": False, "return_tokens": True,
                }, args.request_timeout)
                wall = time.perf_counter() - t0
                after = read_io(proc.pid)
                m1 = metrics(port)
                mdiff = {k: m1.get(k, 0) - m0.get(k, 0) for k in set(m0) | set(m1)}
                rows.append({
                    "case": case, "repeat": rep, "wall_seconds": wall,
                    "tokens": body.get("tokens"),
                    "tokens_sha256": hashlib.sha256(json.dumps(body.get("tokens"), separators=(",", ":")).encode()).hexdigest(),
                    "content_sha256": hashlib.sha256((body.get("content") or "").encode()).hexdigest(),
                    "timings": body.get("timings"), "metrics_delta": mdiff,
                    "process_read_bytes_delta": after.get("read_bytes", 0) - before.get("read_bytes", 0),
                    "process_rchar_delta": after.get("rchar", 0) - before.get("rchar", 0),
                })
        st1 = read_status(proc.pid)
        def load_json(path):
            try: return json.loads(Path(path).read_text())
            except Exception: return None
        return {"label": arm["label"], "nmax": arm["nmax"], "pmin": arm["pmin"], "server_cmd": cmd,
                "startup_seconds": startup, "memory_initial": st0, "memory_final": st1,
                "io_rate_ledger_load_boundary": load_json(boundary_path),
                "io_rate_ledger_final": load_json(ledger_path),
                "expert_stream_stats": load_json(Path(args.outdir) / f"{arm['label']}.expert_stream_stats.json"),
                "gpu_samples": gpu_rows, "rows": rows, "log": str(log_path), "env_exact_controls": args.exact_controls}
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
            "target_decode_batches": r["metrics_delta"].get("llamacpp:n_decode_total"),
            "draft_tokens": r["metrics_delta"].get("llamacpp:spec_decode_num_draft_tokens_total"),
            "accepted_draft_tokens": r["metrics_delta"].get("llamacpp:spec_decode_num_accepted_tokens_total"),
        })
    return comp

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="/home/ubuntu/llama-pr65-check/build-vulkan/bin/llama-server")
    ap.add_argument("--model", default="/home/ubuntu/models/release-20261212-a/Qwen4-Boom-q3d6-pleq1-bfimatrix-noNextn-finalcandidate.gguf")
    ap.add_argument("--draft", default=None, help="optional external draft control; omit for integrated NextN")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--n-predict", type=int, default=48)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--context", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--ubatch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--moe-cache-mib", type=int, default=1024)
    ap.add_argument("--moe-cache-cpu-share", type=float, default=0.0)
    ap.add_argument("--nmin", type=int, default=1)
    ap.add_argument("--pmin", type=float, default=0.0)
    ap.add_argument("--spec-type", default="draft-mtp")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--io-max-bps", type=int, default=0)
    ap.add_argument("--startup-timeout", type=float, default=600)
    ap.add_argument("--request-timeout", type=float, default=900)
    ap.add_argument("--quick", action="store_true", help="math-only smoke")
    ap.add_argument("--cases", default=None, help="comma-separated prompt cases to run: math,code,ru,en,longen")
    ap.add_argument("--chat-template", action="store_true", help="render prompts through /apply-template before /completion")
    ap.add_argument("--arms", default="nospec,nmax1,nmax2,nmax2_repeat,nmax1_repeat,nospec_repeat", help="comma-separated arm labels from the built-in matrix")
    ap.add_argument("--no-exact-controls", dest="exact_controls", action="store_false")
    ap.add_argument("--no-expert-stream-stats", dest="expert_stream_stats", action="store_false")
    ap.add_argument("--extra-server-arg", action="append")
    args = ap.parse_args()
    Path(args.outdir).mkdir(parents=True, exist_ok=True)
    if args.quick:
        global PROMPTS
        PROMPTS = PROMPTS[:1]
    if args.cases:
        wanted_cases = set(args.cases.split(","))
        PROMPTS = [x for x in PROMPTS if x[0] in wanted_cases]
        if not PROMPTS:
            raise SystemExit("no valid cases selected")
    arms = [
        {"label": "nospec", "nmax": None, "pmin": 0.0},
        {"label": "nmax1", "nmax": 1, "pmin": args.pmin},
        {"label": "nmax2", "nmax": 2, "pmin": args.pmin},
        {"label": "nmax3", "nmax": 3, "pmin": args.pmin},
        {"label": "nmax7", "nmax": 7, "pmin": args.pmin},
        {"label": "nmax2_repeat", "nmax": 2, "pmin": args.pmin},
        {"label": "nmax1_repeat", "nmax": 1, "pmin": args.pmin},
        {"label": "nospec_repeat", "nmax": None, "pmin": 0.0},
    ]
    started = time.perf_counter()
    wanted = set((args.arms or "").split(","))
    arms = [a for a in arms if a["label"] in wanted]
    if not arms:
        raise SystemExit("no valid arms selected")
    results = []
    for i, arm in enumerate(arms):
        arm_result = run_arm(args, arm, 18150 + i)
        # Ledger and stream stats are finalized during process shutdown. Reload them
        # here after run_arm's finally block has terminated the server.
        label = arm["label"]
        arm_result["io_rate_ledger_final"] = load_json_file(Path(args.outdir) / f"{label}.io_rate_ledger.json")
        arm_result["expert_stream_stats"] = load_json_file(Path(args.outdir) / f"{label}.expert_stream_stats.json")
        results.append(arm_result)
    base_by_key = {(r["case"], r["repeat"]): r for a in results if a["label"] == "nospec" for r in a["rows"]}
    exact = {}
    for a in results:
        if a["nmax"] is None: continue
        if not base_by_key:
            exact[a["label"]] = None
            continue
        vals = []
        for r in a["rows"]:
            b = base_by_key.get((r["case"], r["repeat"]))
            vals.append(bool(b and b["tokens"] == r["tokens"]))
        exact[a["label"]] = vals
    out = {
        "schema": "qwen4boom.streaming-integrated-mtp-probe.v1",
        "status": "DIAGNOSTIC_NOT_RX570_PROOF",
        "model": {"path": args.model, "sha256": sha256_file(args.model), "bytes": os.path.getsize(args.model)},
        "draft": ({"path": args.draft, "sha256": sha256_file(args.draft), "bytes": os.path.getsize(args.draft)} if args.draft else None),
        "environment": {"polarislike": POLARISLIKE_ENV, "exact_controls": EXACT_ENV if args.exact_controls else {}},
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
    out_path = Path(args.outdir) / "streaming_integrated_mtp_probe.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"out": str(out_path), "exact_tokens_vs_nospec": exact}, indent=2))

if __name__ == "__main__":
    main()
