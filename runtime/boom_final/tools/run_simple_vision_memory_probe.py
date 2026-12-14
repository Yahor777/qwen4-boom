#!/usr/bin/env python3
"""Bounded simple-vision memory probe for streamed Qwen4-Boom server shapes."""
import argparse, base64, json, os, subprocess, threading, time, urllib.request
from pathlib import Path

EXACT_ENV = {
    "GGML_VK_BATCH_INVARIANT_MM": "1",
    "GGML_VK_FORCE_MUL_MAT_VEC_ID": "1",
    "GGML_VK_FA_FIXED_SPLIT_K": "4",
    "LLAMA_BOOM_STREAM_EXPERTS": "1",
    "LLAMA_BOOM_IO_FAIL_CLOSED": "1",
    "LLAMA_BOOM_EXPERT_STREAM_PIPELINE": "1",
    "LLAMA_SERVER_SPEC_ADAPTIVE": "0",
}


def wait_ready(port, proc, timeout=180):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited rc={proc.returncode}")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).read()
            return time.perf_counter() - t0
        except Exception:
            time.sleep(0.25)
    raise TimeoutError("server startup timeout")


def sampler(stop, pid, rows):
    while not stop.is_set():
        row = {"t": time.time()}
        try:
            r = subprocess.run([
                "nvidia-smi", "--query-compute-apps=pid,used_memory",
                "--format=csv,noheader,nounits",
            ], capture_output=True, text=True, timeout=2)
            if r.returncode == 0:
                for line in r.stdout.strip().splitlines():
                    parts = [x.strip() for x in line.split(",")]
                    if len(parts) == 2 and int(parts[0]) == pid:
                        row["process_memory_mib"] = float(parts[1])
                        break
        except Exception:
            pass
        rows.append(row)
        stop.wait(0.25)


def post_completion(port, image, prompt, n_predict, timeout=120):
    data64 = base64.b64encode(Path(image).read_bytes()).decode()
    payload = {
        "prompt": {
            "prompt_string": prompt,
            "multimodal_data": [data64],
        },
        "n_predict": n_predict,
        "temperature": 0.0,
        "top_k": 1,
        "stream": False,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--mmproj", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=18339)
    ap.add_argument("--moe-cache-mib", type=int, required=True)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--ubatch", type=int, default=2)
    ap.add_argument("--context", type=int, default=1024)
    ap.add_argument("--n-predict", type=int, default=8)
    ap.add_argument("--integrated-mtp", action="store_true")
    ap.add_argument("--pmin", default="0.5")
    args = ap.parse_args()

    cmd = [args.server, "-m", args.model, "--mmproj", args.mmproj,
           "-c", str(args.context), "--host", "127.0.0.1", "--port", str(args.port),
           "--parallel", "1", "--cont-batching", "--jinja", "-t", str(args.threads),
           "-ngl", "all", "--lazy-mode", "on", "--load-mode", "dio", "--reasoning", "off",
           "-b", str(args.batch), "-ub", str(args.ubatch), "-ctk", "q8_0", "-ctv", "f16",
           "--fit", "off", "--no-webui", "-cmoe", "--metrics", "--no-warmup",
           "--moe-cache-mib", str(args.moe_cache_mib), "--moe-cache-cpu-share", "0.0"]
    if args.integrated_mtp:
        cmd += ["--spec-draft-ngl", "all", "--spec-type", "draft-mtp",
                "--spec-draft-n-max", "1", "--spec-draft-n-min", "1",
                "--spec-draft-p-min", args.pmin]

    env = os.environ.copy()
    env.update(EXACT_ENV)
    env["LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ"] = "1"
    env["LLAMA_MEDIA_MARKER"] = "<__media__>"
    log_path = Path(args.out).with_suffix(".server.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "wb")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    stop = threading.Event()
    rows = []
    th = threading.Thread(target=sampler, args=(stop, proc.pid, rows), daemon=True)
    th.start()
    t0 = time.perf_counter()
    try:
        startup = wait_ready(args.port, proc)
        resp = post_completion(
            args.port, args.image,
            "What single color dominates this image? Answer with one word. <__media__>\n",
            args.n_predict,
        )
        wall = time.perf_counter() - t0
        out = {
            "schema": "qwen4boom.simple-vision-memory-probe.v1",
            "status": "PASS" if resp.get("content") else "EMPTY",
            "content": resp.get("content"),
            "usage": resp.get("usage"),
            "timings": resp.get("timings"),
            "startup_seconds": startup,
            "wall_seconds": wall,
            "max_process_vram_mib": max((r.get("process_memory_mib") or 0) for r in rows),
            "headroom_to_6144_mib": 6144 - max((r.get("process_memory_mib") or 0) for r in rows),
            "command": cmd,
            "boundary": "Linux/T4 simple synthetic vision memory/smoke diagnostic only; not RX570 proof or broad vision-quality proof",
        }
    finally:
        stop.set()
        th.join(timeout=2)
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        log.close()
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"out": args.out, "status": out["status"], "max_process_vram_mib": out["max_process_vram_mib"], "content": out["content"]}))


if __name__ == "__main__":
    main()
