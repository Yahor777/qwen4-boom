#!/usr/bin/env python3
"""End-to-end evaluation of a physically compacted GGUF artifact."""
from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/phase3/expert_validation"
TMP_LOGITS = Path("/tmp/phase3_physical_baseline_logits")
CORE = Path("/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
PLE = Path("/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf")
BIN = Path("/home/ubuntu/repos/llama.cpp/build-cuda/bin")

spec = importlib.util.spec_from_file_location("ree", ROOT / "experiments/phase3/expert_validation/run_end_to_end.py")
ree = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ree)


def ppl_cmd(model: Path, input_path: Path, chunks: int, ctx: int) -> list[str]:
    return [
        str(BIN / "llama-perplexity"), "-m", str(model), "--ple", str(PLE),
        "-ngl", "99", "-cmoe", "-c", str(ctx), "-t", "4", "-tb", "4",
        "--seed", "20261208", "-f", str(input_path), "--chunks", str(chunks),
    ]


def evaluate(mode: str, model: Path) -> dict:
    state = {"started_unix": time.time(), "mode": mode, "model": str(model), "model_bytes": model.stat().st_size, "ppl": [], "kl": []}
    TMP_LOGITS.mkdir(parents=True, exist_ok=True)
    try:
        for domain, path in sorted(ree.DOMAINS.items()):
            name = f"physical_ppl_{mode}_{domain}"
            mon = ree.monitored(name, ppl_cmd(model, path, 4, 512), timeout=600)
            row = ree.parse_ppl(ree.read_log(name))
            row.update({"config": mode, "domain": domain, "wall_time_s": mon["wall_time_s"], "process_rss_max_bytes": mon["process_rss_max_bytes"], "gpu_memory_max_bytes": mon["gpu_memory_max_bytes"]})
            state["ppl"].append(row)
            print("ppl", mode, domain, row["ppl"], flush=True)

            logit = TMP_LOGITS / f"baseline_{domain}.kld"
            if logit.exists():
                logit.unlink()
            name = f"physical_logits_baseline_{domain}"
            cmd = ppl_cmd(CORE, path, 2, 512) + ["--kl-divergence-base", str(logit)]
            ree.monitored(name, cmd, timeout=600)
            name = f"physical_kl_{mode}_{domain}"
            cmd = ppl_cmd(model, path, 2, 512) + ["--kl-divergence-base", str(logit), "--kl-divergence"]
            mon = ree.monitored(name, cmd, timeout=600)
            row = ree.parse_kl(ree.read_log(name))
            row.update({"config": mode, "domain": domain, "wall_time_s": mon["wall_time_s"], "process_rss_max_bytes": mon["process_rss_max_bytes"], "gpu_memory_max_bytes": mon["gpu_memory_max_bytes"]})
            state["kl"].append(row)
            print("kl", mode, domain, row["kld_mean"], flush=True)
            logit.unlink(missing_ok=True)
    finally:
        for path in TMP_LOGITS.glob("*.kld"):
            path.unlink()
    state["wall_time_s"] = time.time() - state["started_unix"]
    out = OUT / f"physical_{mode}_raw.json"
    out.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"out": str(out), "wall_time_s": state["wall_time_s"]}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True)
    ap.add_argument("--model", type=Path, required=True)
    args = ap.parse_args()
    evaluate(args.mode, args.model)


if __name__ == "__main__":
    main()
