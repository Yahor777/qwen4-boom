#!/usr/bin/env python3
"""Phase14 Ready-profile API smoke test on real weights.

Launches one local llama-server, verifies SHA256 unless explicitly skipped,
performs non-stream and stream text calls plus a synthetic image request, and
writes ACTUAL_GENERATION.json / VISION_SMOKE.json. No mock output is generated.
"""

import argparse
import base64
import hashlib
import json
import subprocess
import time
import urllib.request
from pathlib import Path

from benchmark_server import process_rss_bytes, terminate_process_tree, wait_ready
from streaming import assert_port_free, redact_command, stream_chat


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024 * 16), b""):
            h.update(chunk)
    return h.hexdigest()


def http_json(url, payload=None, api_key=None, timeout=30):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def resolve_profile_path(root, rel):
    return Path(root).expanduser() / rel


def verify(path, expected, label):
    actual = sha256_file(path)
    if actual != expected.lower():
        raise RuntimeError(f"{label} sha256 mismatch: {actual} != {expected}")
    return actual


def build_server_cmd(args, profile):
    d = profile["server_defaults"]
    threads = args.threads or int(d["threads"])
    context = args.context or int(d["context_per_slot"]) * int(d["parallel"])
    cmd = [
        str(args.server_exe),
        "-m", str(args.target_model),
        "-c", str(context),
        "--host", "127.0.0.1",
        "--port", str(args.port),
        "--parallel", str(args.parallel or int(d["parallel"])),
        "--cont-batching",
        "--metrics",
        "-t", str(threads),
        "-ngl", str("0" if args.cpu_backend else (args.gpu_layers or d["gpu_layers"])),
        "--lazy-mode", str(d["lazy_mode"]),
        "--load-mode", "mmap",
        "--reasoning", str(args.reasoning or d.get("reasoning", "off")),
    ]
    if d.get("cpu_moe") and not args.cpu_backend:
        cmd.append("-cmoe")
    if int(d.get("moe_cache_mib") or 0) > 0 and not args.cpu_backend:
        cmd += ["--moe-cache-mib", str(d.get("moe_cache_mib")), "--moe-cache-cpu-share", str(d.get("moe_cache_cpu_share", 0.0))]
    if args.mmproj:
        cmd += ["--mmproj", str(args.mmproj)]
    if args.api_key:
        cmd += ["--api-key", args.api_key]
    if args.enable_spec:
        mtp = profile.get("mtp") or {}
        mode = mtp.get("mode", "external" if args.draft_model else "none")
        if mode == "external":
            if not args.draft_model:
                raise RuntimeError("--enable-spec with external MTP requires --draft-model")
            cmd += ["-md", str(args.draft_model)]
        elif mode != "integrated":
            raise RuntimeError(f"--enable-spec requested but profile MTP mode is {mode}")
        cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(args.draft_width)]
    return cmd


def response_text(data):
    msg = data.get("choices", [{}])[0].get("message", {})
    return msg.get("content") or data.get("choices", [{}])[0].get("text") or ""


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default=str(Path(__file__).parents[1] / "ready_profile.json"))
    ap.add_argument("--server-exe", required=True)
    ap.add_argument("--weights-root")
    ap.add_argument("--target-model")
    ap.add_argument("--draft-model")
    ap.add_argument("--mmproj")
    ap.add_argument("--image")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--port", type=int, default=9940)
    ap.add_argument("--parallel", type=int)
    ap.add_argument("--context", type=int)
    ap.add_argument("--threads", type=int)
    ap.add_argument("--gpu-layers")
    ap.add_argument("--cpu-backend", action="store_true", help="diagnostic CPU-only mode: disable GPU layers and GPU MoE cache")
    ap.add_argument("--draft-gpu-layers")
    ap.add_argument("--draft-width", type=int, default=1)
    ap.add_argument("--reasoning")
    ap.add_argument("--api-key")
    ap.add_argument("--enable-spec", action="store_true", help="opt-in experimental speculative MTP; exact-sequence compliance is not guaranteed")
    ap.add_argument("--skip-hash-check", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=24)
    ap.add_argument("--startup-timeout", type=float, default=300)
    ap.add_argument("--request-timeout", type=float, default=600)
    args = ap.parse_args(argv)

    profile = json.loads(Path(args.profile).read_text(encoding="utf-8"))
    root = Path(args.weights_root).expanduser() if args.weights_root else Path.home() / "qwen4-boom-models"
    target = Path(args.target_model).expanduser() if args.target_model else resolve_profile_path(root, profile["target_model"])
    second = target.with_name(target.name.replace("00001-of-00002", "00002-of-00002"))
    has_second = second != target and bool(profile.get("target_second_sha256"))
    mtp_profile = profile.get("mtp") or {}
    draft_rel = mtp_profile.get("draft_model") or profile.get("draft_model")
    draft = Path(args.draft_model).expanduser() if args.draft_model else (resolve_profile_path(root, draft_rel) if draft_rel else None)
    mmproj_rel = profile.get("mmproj")
    mmproj = Path(args.mmproj).expanduser() if args.mmproj else (resolve_profile_path(root, mmproj_rel) if mmproj_rel else None)
    required = [(target, "target")]
    if has_second:
        required.append((second, "target second shard"))
    for p, label in required:
        if not p.exists():
            raise RuntimeError(f"missing {label}: {p}; run download.ps1 first")
    if not args.skip_hash_check:
        verify(target, profile["target_sha256"], "target")
        if has_second:
            verify(second, profile["target_second_sha256"], "target shard2")
        if mmproj and mmproj.exists() and profile.get("mmproj_sha256"):
            verify(mmproj, profile["mmproj_sha256"], "mmproj")
        if args.enable_spec:
            if not draft or not draft.exists():
                raise RuntimeError("--enable-spec requires an existing draft model")
            verify(draft, mtp_profile.get("draft_sha256") or profile["draft_sha256"], "draft")
    args.target_model = target
    args.draft_model = draft if draft and draft.exists() else None
    args.mmproj = mmproj if mmproj and mmproj.exists() else None

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "server_ready_smoke.log"
    cmd = build_server_cmd(args, profile)
    assert_port_free("127.0.0.1", args.port)
    log = open(log_path, "wb")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{args.port}"
    text_results = []
    vision_result = {"status": "NOT_RUN"}
    peak_rss = 0
    try:
        wait_ready(base, proc, args.startup_timeout)
        peak_rss = max(peak_rss, process_rss_bytes(proc.pid) or 0)
        headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else None
        prompts = [
            ("text", "Explain speculative decoding in one sentence."),
            ("code", "Write a one-line Python function that returns x squared."),
            ("ru", "Ответь одним коротким предложением: что такое квантование модели?"),
            ("pl", "Odpowiedz jednym krótkim zdaniem: czym jest kwantyzacja modelu?"),
        ]
        for idx, (kind, prompt) in enumerate(prompts):
            payload = {"messages": [{"role": "user", "content": prompt}], "temperature": 0.0, "top_k": 1, "max_tokens": args.max_tokens, "stream": False, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}
            if idx == 0:
                data, text, ttft, intervals, wall = stream_chat(base + "/v1/chat/completions", payload, args.request_timeout, headers=headers)
                usage = data.get("usage") or {}
                result = {"kind": kind, "mode": "stream", "text": text, "usage": usage, "ttft_seconds": ttft, "wall_seconds": wall}
            else:
                t0 = time.perf_counter()
                data = http_json(base + "/v1/chat/completions", payload, api_key=args.api_key, timeout=args.request_timeout)
                result = {"kind": kind, "mode": "nonstream", "text": response_text(data), "usage": data.get("usage") or {}, "wall_seconds": time.perf_counter() - t0}
            result["status"] = "PASS_REAL_COMPLETION" if result["text"] else "FAIL_EMPTY_COMPLETION"
            text_results.append(result)
            peak_rss = max(peak_rss, process_rss_bytes(proc.pid) or 0)

        if args.image and args.mmproj and Path(args.image).exists():
            image64 = base64.b64encode(Path(args.image).read_bytes()).decode("ascii")
            payload = {"messages": [{"role": "user", "content": [
                {"type": "text", "text": "Describe dominant colors and whether the image contains text. Answer briefly."},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image64}},
            ]}], "temperature": 0.0, "top_k": 1, "max_tokens": args.max_tokens, "stream": False, "chat_template_kwargs": {"enable_thinking": False}}
            t0 = time.perf_counter()
            data = http_json(base + "/v1/chat/completions", payload, api_key=args.api_key, timeout=args.request_timeout)
            content = response_text(data)
            vision_result = {
                "schema": "qwen4boom.phase14.vision_smoke.v1",
                "status": "PASS_REAL_VISION_REQUEST" if content else "FAIL_EMPTY_CONTENT",
                "content": content,
                "usage": data.get("usage") or {},
                "wall_seconds": time.perf_counter() - t0,
                "evidence_boundary": "synthetic image; real mmproj/model execution; not a vision quality benchmark",
            }
            peak_rss = max(peak_rss, process_rss_bytes(proc.pid) or 0)
        elif args.mmproj:
            vision_result = {"schema": "qwen4boom.phase14.vision_smoke.v1", "status": "BLOCKED_MISSING_IMAGE"}
        else:
            vision_result = {"schema": "qwen4boom.phase14.vision_smoke.v1", "status": "BLOCKED_MISSING_MMPROJ"}
    except Exception as e:
        text_results.append({"kind": "harness", "status": "FAIL_OR_BLOCKED", "error": repr(e)})
    finally:
        terminate_process_tree(proc)
        log.close()

    required_kinds = {"text", "code", "ru", "pl"}
    passed_kinds = {r.get("kind") for r in text_results if r.get("status") == "PASS_REAL_COMPLETION" and r.get("text")}
    harness_failed = any(r.get("kind") == "harness" for r in text_results)
    vision_required = bool(args.image)
    vision_ok = (not vision_required) or vision_result.get("status") == "PASS_REAL_VISION_REQUEST"
    status = "PASS_REAL_API_SMOKE" if required_kinds.issubset(passed_kinds) and not harness_failed and vision_ok else "FAIL_OR_INCOMPLETE"
    actual = {
        "schema": "qwen4boom.phase14.actual_generation.v1",
        "status": status,
        "profile_id": profile["profile_id"],
        "evidence_boundary": "real external-weight diagnostic baseline; CPU VM result is not Windows/RX570 evidence; not a quality benchmark",
        "server_command": redact_command(cmd),
        "server_log": str(log_path),
        "peak_process_rss_bytes_observed": peak_rss or None,
        "speculative_enabled": bool(args.enable_spec),
        "spec_default_reason": (profile.get("mtp") or {}).get("disabled_reason") or profile.get("draft_disabled_reason"),
        "results": text_results,
    }
    (out / "ACTUAL_GENERATION.json").write_text(json.dumps(actual, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "VISION_SMOKE.json").write_text(json.dumps(vision_result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"status": status, "vision_status": vision_result.get("status"), "output_dir": str(out)}, ensure_ascii=False))
    return 0 if status == "PASS_REAL_API_SMOKE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
