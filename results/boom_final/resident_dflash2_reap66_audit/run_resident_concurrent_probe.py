#!/usr/bin/env python3
"""Bounded resident-DFlash2 concurrency/memory probe.

Diagnostic only: degenerate REAP66 target, T4/Vulkan, never RX570 proof.
Accepted speed means final completion tokens only; rejected draft tokens are never counted.
"""
import argparse, hashlib, json, os, signal, subprocess, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PROMPTS = [
    ("math23", "What is 17 times 23? Answer with only the final number."),
    ("math41", "What is 19 times 41? Answer with only the final number."),
    ("codefib", "Write Python code for a function that returns the nth Fibonacci number."),
    ("codeparse", "Write Python code for a function that parses comma-separated integers."),
    ("ruperp", "Ответь по-русски: чем перплексия отличается от точности?"),
    ("rucache", "Ответь по-русски: зачем нужен KV cache в языковой модели?"),
    ("enband", "Explain memory bandwidth in one paragraph."),
    ("encache", "Explain CPU cache hierarchy in one paragraph."),
    ("sql", "Write a SQL query that returns the ten most recent orders."),
    ("regex", "Write a Python regex that validates a simple ISO date."),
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
    "LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ": "1",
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
    "GGML_VK_BATCH_INVARIANT_MM_GROUPED": "1",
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
        return {"cpu_seconds": (int(rest[11]) + int(rest[12])) / hz, "num_threads": int(rest[17])}
    except Exception:
        return {}

def read_diskstats(device):
    try:
        for line in open("/proc/diskstats"):
            parts = line.split()
            if len(parts) >= 14 and parts[2] == device:
                return {"read_bytes": int(parts[5]) * 512, "written_bytes": int(parts[9]) * 512}
    except Exception:
        pass
    return {}

def gpu_sample(pid):
    row = {"t": time.time()}
    try:
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=2)
        if r.returncode == 0:
            for line in r.stdout.strip().splitlines():
                parts = [x.strip() for x in line.split(",")]
                if len(parts) == 2 and int(parts[0]) == pid:
                    row["process_memory_mib"] = float(parts[1])
    except Exception:
        pass
    return row

def gpu_sampler(stop, rows, pid):
    while not stop.is_set():
        rows.append(gpu_sample(pid))
        stop.wait(0.25)

def post(port, payload, timeout=900):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())

def get_text(port, path):
    return urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=5).read().decode()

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

def request_one(port, case, prompt, seed, n_predict):
    t0 = time.perf_counter()
    body = post(port, {"prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "top_k": 1, "top_p": 1.0, "seed": seed, "cache_prompt": False, "return_tokens": True})
    wall = time.perf_counter() - t0
    return {"case": case, "seed": seed, "wall_seconds": wall, "tokens": body.get("tokens", []), "timings": body.get("timings", {}), "content_sha256": hashlib.sha256((body.get("content") or "").encode()).hexdigest()}

def run_phase(port, concurrent, n_predict, seed0):
    if concurrent:
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=len(PROMPTS)) as ex:
            futs = [ex.submit(request_one, port, case, prompt, seed0 + i, n_predict) for i, (case, prompt) in enumerate(PROMPTS)]
            rows = [f.result() for f in futs]
        return rows, time.perf_counter() - t0
    t0 = time.perf_counter()
    rows = [request_one(port, case, prompt, seed0 + i, n_predict) for i, (case, prompt) in enumerate(PROMPTS)]
    return rows, time.perf_counter() - t0

def start_server(args, speculative, port):
    env = os.environ.copy()
    env.update(POLARISLIKE_ENV); env.update(STREAMING_ENV); env.update(CPU_REFERENCE_COMPATIBLE_ENV); env.update(EXACT_ENV)
    cmd = [args.server, "-m", args.model, "--host", "127.0.0.1", "--port", str(port),
           "-c", str(args.context), "-b", str(args.batch), "-ub", str(args.ubatch), "-np", str(args.parallel),
           "-ngl", "all", "-t", str(args.threads), "--lazy-mode", "on", "--load-mode", "dio",
           "--moe-cache-mib", str(args.moe_cache_mib), "--jinja", "-fa", "off"]
    if speculative:
        cmd += ["-md", args.draft, "--spec-draft-ngl", "all", "--spec-type", args.spec_type,
                "--spec-draft-n-max", str(args.nmax), "--spec-draft-n-min", "1", "--spec-draft-p-min", str(args.pmin)]
    log_path = Path(args.outdir) / (("spec" if speculative else "nospec") + ".server.log")
    log = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    startup = wait_ready(port, proc, args.startup_timeout)
    return proc, log, log_path, cmd, startup

def snapshot(proc):
    return {"io": read_io(proc.pid), "status": read_status(proc.pid), "cpu": read_cpu_stat(proc.pid)}

def delta(a, b, prefix=""):
    out = {}
    for k in sorted(set(a) | set(b)):
        av, bv = a.get(k), b.get(k)
        key = f"{prefix}{k}"
        if isinstance(av, dict) or isinstance(bv, dict):
            if isinstance(av, dict) and isinstance(bv, dict):
                out.update(delta(av, bv, key + "."))
        elif isinstance(av, (int, float)) and isinstance(bv, (int, float)):
            out[key] = bv - av
    return out

def run_server_arm(args, speculative, port):
    proc, log, log_path, cmd, startup = start_server(args, speculative, port)
    stop = threading.Event(); gpu_rows = []
    th = threading.Thread(target=gpu_sampler, args=(stop, gpu_rows, proc.pid), daemon=True); th.start()
    try:
        # one warm-up request so resident expert cache is populated before accounting
        request_one(port, "warmup", PROMPTS[0][1], 9000, 8)
        base = snapshot(proc); disk0 = read_diskstats(args.disk_device)
        conc_rows, conc_wall = run_phase(port, True, args.n_predict, 11000)
        conc_snap = snapshot(proc); disk1 = read_diskstats(args.disk_device)
        seq_rows, seq_wall = run_phase(port, False, args.n_predict, 21000)
        seq_snap = snapshot(proc); disk2 = read_diskstats(args.disk_device)
        return {"speculative": speculative, "server_cmd": cmd, "server_log": str(log_path), "startup_seconds": startup,
                "concurrent": {"rows": conc_rows, "wall_seconds": conc_wall, "process_delta": delta(base, conc_snap), "disk_delta": delta(disk0, disk1)},
                "sequential": {"rows": seq_rows, "wall_seconds": seq_wall, "process_delta": delta(conc_snap, seq_snap), "disk_delta": delta(disk1, disk2)},
                "final_status": read_status(proc.pid), "gpu_samples": gpu_rows,
                "process_vram_peak_mib": max((x.get("process_memory_mib") or 0) for x in gpu_rows)}
    finally:
        stop.set(); th.join(timeout=2)
        try: os.killpg(proc.pid, signal.SIGTERM); proc.wait(timeout=10)
        except Exception:
            try: os.killpg(proc.pid, signal.SIGKILL)
            except Exception: pass
        log.close()

def summarize(rows):
    vals = []
    for r in rows:
        t = r["timings"]
        vals.append({"case": r["case"], "predicted_n": t.get("predicted_n"), "accepted_output_tps": t.get("predicted_per_second"), "wall_tps": (t.get("predicted_n") or 0) / r["wall_seconds"] if r["wall_seconds"] else None, "draft_n": t.get("draft_n"), "draft_n_accepted": t.get("draft_n_accepted")})
    return vals

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True); ap.add_argument("--model", required=True); ap.add_argument("--draft", required=True)
    ap.add_argument("--outdir", required=True); ap.add_argument("--context", type=int, default=2048); ap.add_argument("--batch", type=int, default=64); ap.add_argument("--ubatch", type=int, default=8)
    ap.add_argument("--parallel", type=int, default=10); ap.add_argument("--threads", type=int, default=2); ap.add_argument("--moe-cache-mib", type=int, default=3328)
    ap.add_argument("--spec-type", default="draft-dflash2"); ap.add_argument("--nmax", type=int, default=4); ap.add_argument("--pmin", type=float, default=0.5); ap.add_argument("--n-predict", type=int, default=32)
    ap.add_argument("--disk-device", default="vda"); ap.add_argument("--startup-timeout", type=float, default=600)
    args = ap.parse_args()
    Path(args.outdir).mkdir(parents=True, exist_ok=True)
    spec = run_server_arm(args, True, 18160)
    nospec = run_server_arm(args, False, 18161)
    exact = []
    nospec_seq = {r["case"]: r["tokens"] for r in nospec["sequential"]["rows"]}
    for r in spec["concurrent"]["rows"]:
        exact.append({"case": r["case"], "spec_concurrent_equals_nospec_sequential": r["tokens"] == nospec_seq.get(r["case"])})
    spec_seq_exact = [{"case": r["case"], "spec_sequential_equals_nospec_sequential": r["tokens"] == nospec_seq.get(r["case"])} for r in spec["sequential"]["rows"]]
    out = {"schema": "qwen4boom.resident-dflash2-concurrency.v1", "status": "DIAGNOSTIC_DEGENERATE_TARGET_NOT_RX570_PROOF",
           "shape": vars(args), "model": {"path": args.model, "sha256": sha256_file(args.model), "bytes": os.path.getsize(args.model)},
           "draft": {"path": args.draft, "sha256": sha256_file(args.draft), "bytes": os.path.getsize(args.draft)},
           "spec": spec, "nospec": nospec, "exactness": {"concurrent": exact, "sequential_control": spec_seq_exact},
           "per_request_summary": {"spec_concurrent": summarize(spec["concurrent"]["rows"]), "spec_sequential": summarize(spec["sequential"]["rows"]), "nospec_sequential": summarize(nospec["sequential"]["rows"])}}
    out_path = Path(args.outdir) / "resident_concurrent_probe.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"out": str(out_path), "exactness": out["exactness"]}, indent=2))

if __name__ == "__main__":
    main()
