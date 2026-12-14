#!/usr/bin/env python3
"""Bounded paired integrated-generation diagnostic for exact vs Scalar1 PLE."""

import csv
import json
import os
import re
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/phase9/causal_validation"
DATA = Path("/home/ubuntu/data/phase9_causal/generation")
BIN = Path("/home/ubuntu/repos/llama.cpp/build-cuda/bin/llama-cli")
CORE = Path("/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
PLE = Path("/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf")
PROMPTS = {
    "capital_poland": "What is the capital of Poland?",
    "arithmetic": "Compute 17+25.",
}
ARMS = {"exact_ple": "dumponly", "scalar1_ple": "scalar1"}


def extract_generation(stdout, prompt):
    lines = stdout.splitlines()
    marker = "> " + prompt
    try:
        i = lines.index(marker)
    except ValueError:
        return stdout
    parts = []
    for line in lines[i+1:]:
        if line.startswith("[ Prompt:") or line.startswith("> ") or line.startswith("Exiting"):
            break
        parts.append(line)
    return "\n".join(parts).strip()


def common_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def run_one(prompt_id, prompt, arm, mode, n_predict=32):
    DATA.mkdir(parents=True, exist_ok=True)
    out = DATA / f"{prompt_id}_{arm}.stdout.txt"
    env = os.environ.copy()
    env["QWEN_PLE_MODE"] = mode
    env.pop("QWEN_PLE_CAUSAL_MODE", None)
    cmd = [
        str(BIN), "-m", str(CORE), "--ple", str(PLE), "-ngl", "99", "-cmoe",
        "-c", "512", "-n", str(n_predict), "--temp", "0", "-s", "20261210",
        "--single-turn", "--no-display-prompt", "--simple-io", "--log-disable",
        "-p", prompt,
    ]
    t0 = time.time()
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, timeout=75, text=True, errors="ignore")
    wall = time.time() - t0
    out.write_text(proc.stdout + "\n\n--- STDERR ---\n" + proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"generation failed {prompt_id}/{arm}: rc={proc.returncode}, {out}")
    gen = extract_generation(proc.stdout, prompt)
    m = re.search(r"Generation:\s*([0-9.]+) t/s", proc.stdout)
    return {
        "prompt_id": prompt_id, "arm": arm, "wall_s": wall, "returncode": proc.returncode,
        "output_path": str(out), "generation": gen,
        "generation_tps": float(m.group(1)) if m else None,
        "output_chars": len(gen),
        "start_thinking": int("[Start thinking]" in gen or "<think>" in gen),
        "thinking_closed": int("[/End thinking]" in gen or "[End thinking]" in gen or "</think>" in gen),
    }


def main():
    rows = []
    all_records = {}
    total_wall = 0.0
    for prompt_id, prompt in PROMPTS.items():
        recs = {}
        for arm, mode in ARMS.items():
            r = run_one(prompt_id, prompt, arm, mode)
            total_wall += r["wall_s"]
            recs[arm] = r
            all_records[(prompt_id, arm)] = r
        exact = recs["exact_ple"]["generation"]
        comp = recs["scalar1_ple"]["generation"]
        cp = common_prefix(exact, comp)
        rows.append({
            "prompt_id": prompt_id,
            "exact_output_chars": len(exact), "scalar1_output_chars": len(comp),
            "common_prefix_chars": cp,
            "common_prefix_fraction_of_shorter": cp / max(1, min(len(exact), len(comp))),
            "outputs_identical": int(exact == comp),
            "exact_thinking_closed": recs["exact_ple"]["thinking_closed"],
            "scalar1_thinking_closed": recs["scalar1_ple"]["thinking_closed"],
            "exact_generation_tps": recs["exact_ple"]["generation_tps"],
            "scalar1_generation_tps": recs["scalar1_ple"]["generation_tps"],
            "evidence": "MEASURED bounded paired integrated autoregressive generation in controlled IQ3+BF16-PLE surrogate; not RX570 evidence and not full BF16 evidence",
        })
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "GENERATION_DIAGNOSTICS.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    text_dump = {}
    for (pid, arm), r in all_records.items():
        text_dump[f"{pid}/{arm}"] = r["generation"]
    (OUT / "GENERATION_OUTPUTS.json").write_text(json.dumps(text_dump, indent=2, ensure_ascii=False) + "\n")
    summary = {
        "classification": "MEASURED bounded paired integrated autoregressive generation diagnostic",
        "gpu_wall_s": total_wall,
        "rtaq_methodology_note": "RTAQ (arXiv:2611.37751) allocates higher precision to termination-sensitive routed experts; this diagnostic only tests termination robustness of PLE scalar corruption and does not implement RTAQ expert allocation.",
        "rows": rows,
        "limitations": ["two prompts and 32 generated tokens only", "termination behavior is diagnostic, not a benchmark", "QMoE expert compression is not integrated in this generation arm"],
    }
    (OUT / "GENERATION_SUMMARY.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"gpu_wall_s": total_wall, "rows": rows}, ensure_ascii=False))


if __name__ == "__main__":
    main()
