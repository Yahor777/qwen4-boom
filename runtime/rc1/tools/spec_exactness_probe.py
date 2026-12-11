#!/usr/bin/env python3
"""Greedy exactness probe for target-only vs speculative llama-server runs.

The probe reports exact generated token-piece text equality for fixed requests.
It does not treat prefix truncation as equality and does not count rejected draft
tokens as output.
"""

import argparse
import json
import shlex
import subprocess
import time
import urllib.request
from pathlib import Path


def http_json(url, payload=None, timeout=30):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def http_text(url, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="replace")


def parse_metrics(text):
    import re
    out = {}
    for line in text.splitlines():
        m = re.match(r"llamacpp:([A-Za-z0-9_]+)(?:\{[^}]*\})?\s+([0-9.eE+-]+)$", line.strip())
        if m:
            try:
                out[m.group(1)] = float(m.group(2))
            except ValueError:
                pass
    return out


def get_metrics(base):
    try:
        return parse_metrics(http_text(base + "/metrics", timeout=5))
    except Exception:
        return {}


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


def launch(args, port, speculative, width, log_path):
    cmd = [
        str(args.server_exe), "-m", str(args.target_model),
        "-c", str(args.context), "--host", "127.0.0.1", "--port", str(port),
        "--parallel", "1", "--metrics", "-t", str(args.threads),
        "-ngl", str(args.gpu_layers), "--lazy-mode", args.lazy_mode,
        "--load-mode", "mmap", "--reasoning-effort", args.reasoning_effort,
    ]
    if speculative:
        cmd += ["--spec-type", args.spec_type, "--spec-draft-n-max", str(width)]
        if args.draft_model:
            cmd += ["-md", str(args.draft_model), "-ngld", str(args.draft_gpu_layers)]
    cmd += shlex.split(args.server_extra)
    log = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    return proc, log, cmd


def request_one(base, prompt, max_tokens, timeout, enable_thinking=None):
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "top_k": 1,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if enable_thinking is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}
    data = http_json(base + "/v1/chat/completions", payload, timeout=timeout)
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    return {
        "content": msg.get("content") or "",
        "reasoning_content": msg.get("reasoning_content") or "",
        "finish_reason": choice.get("finish_reason"),
        "usage": data.get("usage") or {},
        "timings": data.get("timings") or {},
    }


def sequence_of(row):
    return "\x00R\x00" + row["reasoning_content"] + "\x00A\x00" + row["content"]


def run_config(args, label, speculative, width, port):
    out_dir = Path(args.output_dir)
    log_path = out_dir / f"server_{label}.log"
    proc, log, cmd = launch(args, port, speculative, width, log_path)
    rows = []
    try:
        base = f"http://127.0.0.1:{port}"
        wait_ready(base, proc, args.startup_timeout)
        for repeat in range(args.repeats):
            for prompt_index, prompt in enumerate(args.prompts):
                before_metrics = get_metrics(base)
                row = request_one(base, prompt, args.max_tokens, args.request_timeout, args.enable_thinking)
                after_metrics = get_metrics(base)
                metric_delta = {k: after_metrics.get(k, 0.0) - before_metrics.get(k, 0.0) for k in set(after_metrics) | set(before_metrics)}
                row.update({"label": label, "repeat": repeat, "prompt_index": prompt_index, "metrics_delta": metric_delta})
                rows.append(row)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=8)
        log.close()
    return {"label": label, "speculative": speculative, "width": width, "command": cmd, "rows": rows}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-exe", required=True)
    ap.add_argument("--target-model", required=True)
    ap.add_argument("--draft-model", default=None)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--port", type=int, default=9980)
    ap.add_argument("--context", type=int, default=2048)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--gpu-layers", default="0")
    ap.add_argument("--draft-gpu-layers", default="0")
    ap.add_argument("--lazy-mode", choices=["on", "auto", "off"], default="on")
    ap.add_argument("--reasoning-effort", default="xhigh")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--widths", default="1,2,4,8")
    ap.add_argument("--prompt", action="append", dest="prompts", required=True)
    ap.add_argument("--server-extra", default="")
    ap.add_argument("--spec-type", default="draft-dflash2")
    ap.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--startup-timeout", type=float, default=180)
    ap.add_argument("--request-timeout", type=float, default=180)
    args = ap.parse_args(argv)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    widths = [int(x) for x in args.widths.split(",") if x.strip()]
    configs = [run_config(args, "baseline", False, 0, args.port)]
    if args.spec_type.startswith("draft-") and args.spec_type != "draft-mtp" and not args.draft_model:
        raise ValueError("--draft-model is required for draft speculative types")
    for i, width in enumerate(widths, 1):
        configs.append(run_config(args, f"dflash_w{width}", True, width, args.port + i))

    comparisons = []
    for cfg in configs[1:]:
        for rep in range(args.repeats):
            for prompt_index in range(len(args.prompts)):
                b = configs[0]["rows"][rep * len(args.prompts) + prompt_index]
                s = cfg["rows"][rep * len(args.prompts) + prompt_index]
                bseq = sequence_of(b)
                sseq = sequence_of(s)
                common = 0
                while common < min(len(bseq), len(sseq)) and bseq[common] == sseq[common]:
                    common += 1
                comparisons.append({
                    "width": cfg["width"], "repeat": rep, "prompt_index": prompt_index,
                    "exact_equal": bseq == sseq,
                    "common_prefix_chars": common,
                    "baseline_chars": len(bseq), "speculative_chars": len(sseq),
                    "baseline_finish_reason": b["finish_reason"], "speculative_finish_reason": s["finish_reason"],
                })
    exact_pass = all(x["exact_equal"] for x in comparisons)
    result = {
        "schema": "qwen4boom.phase13.spec_exactness.v1",
        "status": "PASS" if exact_pass else "FAIL",
        "interpretation": "exact generated text/reasoning equality at temperature=0/top_k=1; numeric logits equality is not measured",
        "comparisons": comparisons,
        "configs": configs,
    }
    path = out_dir / "SPEC_EXACTNESS.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": result["status"], "path": str(path), "comparisons": comparisons}, ensure_ascii=False))
    return 0 if exact_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())
