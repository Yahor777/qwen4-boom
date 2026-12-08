#!/usr/bin/env python3
"""Run end-to-end structural expert-pruning validation in the existing llama.cpp pipeline.

The GGUF router tensors are patched in-place for each candidate and restored in a
finally block. All quality measurements use the same validation files for every
candidate. This is an end-to-end measurement of the already quantized local
GGUF surrogate, not of the original BF16 checkpoint.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
LLAMA = Path("/home/ubuntu/repos/llama.cpp")
BIN = LLAMA / "build-cuda/bin"
CORE = "/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
PLE = "/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf"
OUT = ROOT / "results/phase3/expert_validation"
LOGIT_DIR = Path("/home/ubuntu/data/phase3_expert_validation/logits")
DUMP_ROOT = Path("/home/ubuntu/data/phase3_expert_validation/routing_dumps")
MASK = ROOT / "experiments/phase3/expert_validation/router_mask.py"
MONITOR = ROOT / "experiments/run_monitored.py"

DOMAINS = {
    "english": ROOT / "data/phase2/validation_2048.txt",
    "javascript": ROOT / "data/phase2b/javascript_2048.txt",
    "json_tool": ROOT / "data/phase2b/json_tool_2048.txt",
    "math": ROOT / "data/phase2b/math_2048.txt",
    "polish": ROOT / "data/phase2b/polish_2048.txt",
    "python": ROOT / "data/phase2b/python_2048.txt",
    "russian": ROOT / "data/phase2b/russian_2048.txt",
}
CONFIGS = ["baseline", "e160", "e128"]


def run_json(cmd: list[str], cwd: Path = ROOT) -> dict:
    p = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f"command failed {cmd}: {p.stdout}\n{p.stderr}")
    return json.loads(p.stdout)


def mask_action(action: str, mode: str | None = None) -> None:
    cmd = [sys.executable, str(MASK), action]
    if mode:
        cmd += ["--mode", mode]
    run_json(cmd)


def monitored(name: str, cmd: list[str], timeout: int = 420) -> dict:
    out = OUT / "monitors" / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    full = [sys.executable, str(MONITOR), "--out", str(out), "--cwd", str(LLAMA), "--"] + cmd
    p = subprocess.run(full, cwd=ROOT, text=True, capture_output=True, timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f"monitor failed for {name}: {p.stdout}\n{p.stderr}")
    return json.loads(out.read_text())


def log_path(mon: dict) -> Path:
    # run_monitored writes command verbatim in JSON; derive the sibling log by finding the JSON path again is awkward,
    # so callers pass deterministic names through this helper.
    raise NotImplementedError


def read_log(name: str) -> str:
    return (OUT / "monitors" / f"{name}.log").read_text(errors="replace")


def parse_ppl(text: str) -> dict:
    m = re.search(r"Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)", text)
    if not m:
        raise ValueError("missing final PPL")
    t = re.search(r"perplexity: ([0-9.]+) seconds per pass", text)
    return {"ppl": float(m.group(1)), "ppl_uncertainty": float(m.group(2)), "seconds_per_pass": float(t.group(1)) if t else None}


def parse_kl(text: str) -> dict:
    def one(pattern: str, cast=float):
        m = re.search(pattern, text)
        return cast(m.group(1)) if m else None
    out = {
        "ppl_ratio": one(r"Mean PPL\(Q\)/PPL\(base\)\s*:\s*([0-9.]+)"),
        "ppl_diff": one(r"Mean PPL\(Q\)-PPL\(base\)\s*:\s*(-?[0-9.]+)"),
        "kld_mean": one(r"Mean\s+KLD:\s*([0-9.]+)"),
        "kld_max": one(r"Maximum KLD:\s*([0-9.]+)"),
        "kld_p99": one(r"99\.0%\s+KLD:\s*([0-9.]+)"),
        "kld_median": one(r"Median\s+KLD:\s*([0-9.]+)"),
        "mean_delta_p_percent": one(r"Mean\s+Δp:\s*(-?[0-9.]+)"),
        "rms_delta_p_percent": one(r"RMS Δp\s*:\s*([0-9.]+)"),
        "same_top_p_percent": one(r"Same top p:\s*([0-9.]+)"),
    }
    missing = [k for k, v in out.items() if v is None]
    if missing:
        raise ValueError(f"missing KL fields {missing}; log tail: {text[-2000:]}")
    return out


def common_ppl_cmd(input_path: Path, chunks: int, ctx: int) -> list[str]:
    return [
        str(BIN / "llama-perplexity"), "-m", CORE, "--ple", PLE,
        "-ngl", "99", "-cmoe", "-c", str(ctx), "-t", "4", "-tb", "4",
        "--seed", "20261208", "-f", str(input_path), "--chunks", str(chunks),
    ]


def run_ppl(config: str, domain: str, path: Path) -> dict:
    name = f"ppl_{config}_{domain}"
    mon = monitored(name, common_ppl_cmd(path, 4, 512))
    text = read_log(name)
    row = parse_ppl(text)
    row.update({
        "monitor": str(OUT / "monitors" / f"{name}.json"),
        "wall_time_s": mon["wall_time_s"],
        "process_rss_max_bytes": mon["process_rss_max_bytes"],
        "gpu_memory_max_bytes": mon["gpu_memory_max_bytes"],
        "read_bytes_delta": mon["process_read_bytes_delta"],
    })
    return row


def run_baseline_logits(domain: str, path: Path) -> dict:
    logit = LOGIT_DIR / f"baseline_{domain}.kld"
    logit.parent.mkdir(parents=True, exist_ok=True)
    name = f"logits_baseline_{domain}"
    cmd = common_ppl_cmd(path, 1, 1024) + ["--kl-divergence-base", str(logit)]
    mon = monitored(name, cmd)
    text = read_log(name)
    row = parse_ppl(text)
    row.update({"logit_file": str(logit), "logit_bytes": logit.stat().st_size, "wall_time_s": mon["wall_time_s"], "gpu_memory_max_bytes": mon["gpu_memory_max_bytes"]})
    return row


def run_kl(config: str, domain: str, path: Path) -> dict:
    logit = LOGIT_DIR / f"baseline_{domain}.kld"
    name = f"kl_{config}_{domain}"
    cmd = common_ppl_cmd(path, 1, 1024) + ["--kl-divergence-base", str(logit), "--kl-divergence"]
    mon = monitored(name, cmd)
    text = read_log(name)
    row = parse_kl(text)
    row.update({"wall_time_s": mon["wall_time_s"], "gpu_memory_max_bytes": mon["gpu_memory_max_bytes"], "process_rss_max_bytes": mon["process_rss_max_bytes"]})
    return row


def run_bench(config: str) -> dict:
    name = f"bench_{config}"
    cmd = [str(BIN / "llama-bench"), "-m", CORE, "--ple", PLE, "-ngl", "99", "-cmoe", "-t", "4", "-p", "32", "-n", "32"]
    mon = monitored(name, cmd, timeout=600)
    text = read_log(name)
    vals = {}
    for line in text.splitlines():
        if "| qwen4exp" in line and ("pp32" in line or "tg32" in line):
            parts = [x.strip() for x in line.split("|")]
            test = parts[-2]
            speed = parts[-1].split("±")[0].strip()
            vals[test + "_tokens_per_s"] = float(speed)
    vals.update({"wall_time_s": mon["wall_time_s"], "gpu_memory_max_bytes": mon["gpu_memory_max_bytes"], "process_rss_max_bytes": mon["process_rss_max_bytes"], "read_bytes_delta": mon["process_read_bytes_delta"]})
    return vals


def make_mixed_validation() -> Path:
    out = ROOT / "data/phase3/mixed_validation.txt"
    parts = []
    for domain, path in DOMAINS.items():
        text = path.read_text(errors="replace")
        # Use a deterministic leading slice from every domain. The exact token count is
        # not required for routing agreement; llama.cpp uses the first 4*512 tokens.
        slice_len = max(1, len(text) // 6)
        parts.append(f"\n===== DOMAIN {domain} =====\n" + text[:slice_len])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts))
    return out


def run_routing_capture(config: str, corpus: Path) -> dict:
    dump = DUMP_ROOT / config
    if dump.exists():
        shutil.rmtree(dump)
    dump.mkdir(parents=True, exist_ok=True)
    name = f"routing_{config}"
    cmd = [
        str(BIN / "llama-imatrix"), "-m", CORE, "--ple", PLE,
        "-ngl", "99", "-cmoe", "-c", "512", "-t", "4", "-tb", "4", "--seed", "20261208",
        "-f", str(corpus), "--chunks", "4", "-o", f"/tmp/phase3_expert_validation_{config}.imatrix.gguf", "--output-frequency", "1000",
    ]
    env = None
    # subprocess environment is controlled by prefixing env(1), keeping run_monitored unchanged.
    cmd = ["/usr/bin/env", "QWEN_ACT_DUMP_DIR=" + str(dump), "QWEN_ACT_NAME_FILTER=ffn_gate_exps"] + cmd
    mon = monitored(name, cmd, timeout=600)
    files = list(dump.glob("*_ids_chunk*.bin"))
    return {"dump_dir": str(dump), "id_files": len(files), "wall_time_s": mon["wall_time_s"], "gpu_memory_max_bytes": mon["gpu_memory_max_bytes"], "process_rss_max_bytes": mon["process_rss_max_bytes"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-bench", action="store_true")
    ap.add_argument("--skip-routing", action="store_true")
    ap.add_argument("--only", choices=["all", "ppl", "kl", "bench", "routing"], default="all")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    mask_action("backup")
    started = time.perf_counter()
    state = {"started_unix": time.time(), "configs": CONFIGS, "domains": sorted(DOMAINS), "ppl": [], "kl": [], "bench": [], "routing": []}
    try:
        # Baseline reference logits and full-context PPL are measured in the same environment
        # instead of reusing older runs with different runtime state.
        if args.only in ("all", "kl"):
            mask_action("restore")
            for domain, path in sorted(DOMAINS.items()):
                row = {"config": "baseline", "domain": domain, **run_baseline_logits(domain, path)}
                state["kl"].append({"config": "baseline", "domain": domain, "reference_logit_bytes": row["logit_bytes"], "ppl_reference_ctx1024": row["ppl"], "wall_time_s": row["wall_time_s"], "gpu_memory_max_bytes": row["gpu_memory_max_bytes"]})
                (OUT / "progress.json").write_text(json.dumps(state, indent=2) + "\n")

        for config in CONFIGS:
            if config == "baseline":
                mask_action("restore")
            else:
                mask_action("patch", config)
            if args.only in ("all", "ppl"):
                for domain, path in sorted(DOMAINS.items()):
                    row = {"config": config, "domain": domain, **run_ppl(config, domain, path)}
                    state["ppl"].append(row)
                    (OUT / "progress.json").write_text(json.dumps(state, indent=2) + "\n")
            if args.only in ("all", "kl") and config != "baseline":
                for domain, path in sorted(DOMAINS.items()):
                    row = {"config": config, "domain": domain, **run_kl(config, domain, path)}
                    state["kl"].append(row)
                    (OUT / "progress.json").write_text(json.dumps(state, indent=2) + "\n")
            if args.only in ("all", "bench") and not args.skip_bench:
                state["bench"].append({"config": config, **run_bench(config)})
                (OUT / "progress.json").write_text(json.dumps(state, indent=2) + "\n")
            if args.only in ("all", "routing") and not args.skip_routing:
                mixed = make_mixed_validation()
                state["routing"].append({"config": config, **run_routing_capture(config, mixed)})
                (OUT / "progress.json").write_text(json.dumps(state, indent=2) + "\n")
    finally:
        mask_action("restore")
        verify = run_json([sys.executable, str(MASK), "verify"])
        state["restore_verify"] = {"restored_exactly": verify["restored_exactly"], "mismatch_layers": verify["mismatch_layers"]}
        state["wall_time_s"] = time.perf_counter() - started
        (OUT / "end_to_end_raw.json").write_text(json.dumps(state, indent=2) + "\n")
    print(json.dumps({"out": str(OUT / "end_to_end_raw.json"), "wall_time_s": state["wall_time_s"], "restored": state["restore_verify"]}))


if __name__ == "__main__":
    main()
