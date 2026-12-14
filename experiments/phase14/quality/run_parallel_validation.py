#!/usr/bin/env python3
"""Measure llama-server concurrent API behavior on the controlled real surrogate."""
from __future__ import annotations

import concurrent.futures
import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/phase14/quality"
URL = "http://127.0.0.1:18090"
PROMPTS = [
    "2+2=", "17*23=", "def square(x):\n    return", "JSON: {\"a\":",
    "Столица Польши:", "The capital of France is", "Sort [3,1,2]:", "int('42')+1=",
    "Write one word: quantum", "9/3+5=",
]


def post(prompt: str, max_tokens: int = 8) -> dict:
    body = json.dumps({"prompt": prompt, "max_tokens": max_tokens, "temperature": 0, "stream": False}).encode()
    req = urllib.request.Request(URL + "/v1/completions", data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as f:
        data = json.loads(f.read())
    dt = time.perf_counter() - t0
    choice = data["choices"][0]
    usage = data.get("usage", {})
    timings = data.get("timings", {})
    return {
        "prompt": prompt,
        "text": choice.get("text", ""),
        "finish_reason": choice.get("finish_reason"),
        "wall_s": dt,
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "predicted_per_second": timings.get("predicted_per_second"),
        "prompt_per_second": timings.get("prompt_per_second"),
    }


def run_batch(prompts: list[str]) -> dict:
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as ex:
        rows = list(ex.map(post, prompts))
    wall = time.perf_counter() - t0
    return {
        "wall_s": wall,
        "completion_tokens": sum(r["completion_tokens"] for r in rows),
        "aggregate_completion_tok_s": sum(r["completion_tokens"] for r in rows) / wall,
        "mean_request_wall_s": sum(r["wall_s"] for r in rows) / len(rows),
        "p95_request_wall_s": sorted(r["wall_s"] for r in rows)[max(0, int(0.95 * len(rows)) - 1)],
        "rows": rows,
    }


def main() -> None:
    t0 = time.perf_counter()
    serial_rows = []
    st = time.perf_counter()
    for p in PROMPTS:
        serial_rows.append(post(p))
    serial_wall = time.perf_counter() - st
    serial = {
        "wall_s": serial_wall,
        "completion_tokens": sum(r["completion_tokens"] for r in serial_rows),
        "aggregate_completion_tok_s": sum(r["completion_tokens"] for r in serial_rows) / serial_wall,
        "rows": serial_rows,
    }
    serial_by_prompt = {r["prompt"]: r["text"] for r in serial_rows}
    levels = {}
    for n in (1, 2, 4, 8, 10):
        batch = run_batch(PROMPTS[:n])
        batch["serial_exact_matches"] = sum(r["text"] == serial_by_prompt[r["prompt"]] for r in batch["rows"])
        batch["serial_exact_rate"] = batch["serial_exact_matches"] / len(batch["rows"])
        batch["distinct_outputs"] = len({r["text"] for r in batch["rows"]})
        levels[str(n)] = batch
    result = {
        "schema": "qwen4boom.phase14.parallel-validation.v1",
        "evidence_boundary": "real llama.cpp-derived server on controlled IQ3_XXS core + external exact BF16 PLE surrogate, Tesla T4; not RX570 performance and not final packed model",
        "server": {
            "binary": "/home/ubuntu/repos/llama.cpp/build-cuda/bin/llama-server",
            "model": "/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
            "ple": "/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf",
            "args": "-ngl 99 -cmoe -c 2048 -np 10 -cb --seed 20261211",
            "n_slots_observed": 10,
            "n_ctx_slot_observed": 256,
        },
        "serial": serial,
        "levels": levels,
        "parallel10_pass_functional": bool(levels["10"]["distinct_outputs"] >= 2 and all(not r.get("error") for r in levels["10"]["rows"])),
        "wall_s_total_benchmark": time.perf_counter() - t0,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "PARALLEL_VALIDATION.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"event": "phase14_parallel_validation", "parallel10_tok_s": levels["10"]["aggregate_completion_tok_s"], "parallel10_exact_rate": levels["10"]["serial_exact_rate"], "wall_s": result["wall_s_total_benchmark"]}, indent=2))


if __name__ == "__main__":
    main()
