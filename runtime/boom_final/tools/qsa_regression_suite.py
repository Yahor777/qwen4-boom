#!/usr/bin/env python3
import argparse
import hashlib
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

EXPECTED_TOKENS_HEX = "".join(["52735b7d", "643c6332", "606e1828", "245e151b", "7b"])



def hex_parts(value):
    return [value[i:i + 8] for i in range(0, len(value), 8)]


def run(name, cmd, timeout=120):
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout)
    out = proc.stdout + proc.stderr
    return {
        "name": name,
        "cmd": cmd,
        "returncode": proc.returncode,
        "stdout_sha256": hashlib.sha256(proc.stdout.encode()).hexdigest(),
        "stderr_sha256": hashlib.sha256(proc.stderr.encode()).hexdigest(),
        "output_tail": out[-2000:],
        "_stdout": proc.stdout,
        "_stderr": proc.stderr,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llama-build", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--threads", type=int, default=32)
    args = ap.parse_args()

    build = Path(args.llama_build)
    model = args.model
    tests = []

    def b(name):
        return str(build / "bin" / name)

    tests.append(run("qsa_compact_allocator", [b("test-qsa-compact")]))
    tests.append(run("qsa_shift_raw_pool_control", [b("test-qsa-shift"), model]))
    tests.append(run("qsa_streaming_topk", [b("test-qsa-streaming-topk")]))
    tests.append(run("qsa_packed_real_graph", [b("test-qsa-packed"), model], timeout=240))
    tests.append(run("qsa_rollback_repro", [b("test-qsa-rollback"), model], timeout=240))
    tests.append(run("qsa_context_rollback_replay_shared", [
        b("test-llama-context"), "--model", model, "--test", "rollback|replay|shared", "-t", str(args.threads),
    ], timeout=240))
    for arch in ["qwen4exp", "qwen3vl", "qwen2vl", "glm4"]:
        tests.append(run("mrope_kv_shift_" + arch, [
            b("test-llama-archs"), "--kv-shift", "-a", arch, "-s", "1", "-v", "0",
        ], timeout=120))

    completion = run("fixed_checkpoint_completion", [
        b("llama-completion"), "-m", model, "-p", "hello", "-n", "16", "--no-warmup", "-ngl", "0", "--seed", "1",
    ], timeout=120)
    hex_lines = [line.strip() for line in completion["_stdout"].splitlines() if re.fullmatch(r"[0-9a-f]{32,}", line.strip())]
    observed = hex_lines[0] if hex_lines else None
    completion["observed_token_hex_parts"] = hex_parts(observed) if observed else None
    completion["expected_token_hex_parts"] = hex_parts(EXPECTED_TOKENS_HEX)
    completion["token_exact"] = observed == EXPECTED_TOKENS_HEX
    tests.append(completion)

    scaling = run("qsa_memory_scaling_2048x1", [
        b("test-qsa-memory-scaling"), "--model", model, "--ctx-seq", "2048", "--n-seq", "1", "--n-ubatch", "512",
    ], timeout=120)
    try:
        probe = json.loads(scaling["_stdout"])
        context_bytes = sum(item.get("context", 0) for item in probe.get("breakdown", []))
        tensor_sum = sum(probe.get("allocated_groups", {}).values())
        scaling["context_minus_tensor_sum_bytes"] = context_bytes - tensor_sum
        scaling["backend_context_bytes"] = context_bytes
    except Exception as ex:
        scaling["parse_error"] = str(ex)
    tests.append(scaling)

    for test in tests:
        test.pop("_stdout", None)
        test.pop("_stderr", None)

    failed = []
    for test in tests:
        bad = test["returncode"] != 0
        if test["name"] == "fixed_checkpoint_completion" and not test["token_exact"]:
            bad = True
        if test["name"] == "qsa_memory_scaling_2048x1" and test.get("context_minus_tensor_sum_bytes") != 0:
            bad = True
        if bad:
            failed.append(test["name"])

    result = {
        "schema": "qwen4boom.qsa-regression-suite.v1",
        "created_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "status": "PASS_SYNTHETIC_CPU_REGRESSION_NOT_RUNTIME_OR_TARGET_PROOF" if not failed else "FAIL",
        "failed": failed,
        "tests": tests,
    }
    out = json.dumps(result, indent=2, sort_keys=True) + "\n"
    Path(args.output).write_text(out)
    print(json.dumps({"status": result["status"], "failed": failed, "output_sha256": hashlib.sha256(out.encode()).hexdigest()}, sort_keys=True))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
