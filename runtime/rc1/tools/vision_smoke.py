#!/usr/bin/env python3
"""Real mmproj vision smoke test for llama-server. The input image is synthetic;
the model execution and output are real."""

import argparse
import base64
import json
import subprocess
import time
import urllib.request
from pathlib import Path


def http_json(url, payload=None, timeout=30):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def wait_ready(base, proc, timeout_s):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with code {proc.returncode}")
        try:
            x = http_json(base + "/health", timeout=2)
            if x.get("status") in ("ok", "ready", "success"):
                return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("server did not become ready")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-exe", required=True)
    ap.add_argument("--target-model", required=True)
    ap.add_argument("--mmproj", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--port", type=int, default=9995)
    ap.add_argument("--context", type=int, default=4096)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=48)
    args = ap.parse_args(argv)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "server_vision.log"
    cmd = [
        str(args.server_exe), "-m", str(args.target_model), "--mmproj", str(args.mmproj),
        "-c", str(args.context), "--host", "127.0.0.1", "--port", str(args.port),
        "--parallel", "1", "-t", str(args.threads), "-ngl", "0", "--lazy-mode", "on",
        "--load-mode", "mmap", "--reasoning-effort", "off",
    ]
    log = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    try:
        base = f"http://127.0.0.1:{args.port}"
        wait_ready(base, proc, 180)
        image64 = base64.b64encode(Path(args.image).read_bytes()).decode("ascii")
        payload = {
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "Describe the dominant colors and whether the image contains text. Answer briefly."},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image64}},
            ]}],
            "temperature": 0.0,
            "top_k": 1,
            "max_tokens": args.max_tokens,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        t0 = time.time()
        data = http_json(base + "/v1/chat/completions", payload, timeout=240)
        wall = time.time() - t0
        msg = data["choices"][0]["message"]
        result = {
            "schema": "qwen4boom.phase13.vision_smoke.v1",
            "status": "PASS_REAL_VISION_REQUEST" if msg.get("content") else "FAIL_EMPTY_CONTENT",
            "content": msg.get("content") or "",
            "reasoning_content": msg.get("reasoning_content") or "",
            "usage": data.get("usage") or {},
            "timings": data.get("timings") or {},
            "wall_seconds": wall,
            "command": cmd,
            "image": str(args.image),
            "evidence_boundary": "synthetic input image, real model/mmproj execution; not a vision quality benchmark",
        }
    except Exception as e:
        result = {"schema": "qwen4boom.phase13.vision_smoke.v1", "status": "BLOCKED_OR_FAIL", "error": repr(e), "command": cmd}
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=8)
        log.close()
    (out / "VISION_SMOKE.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result.get("status") == "PASS_REAL_VISION_REQUEST" else 2


if __name__ == "__main__":
    raise SystemExit(main())
