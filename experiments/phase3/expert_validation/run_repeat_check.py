#!/usr/bin/env python3
"""Independent repeat check for the best strict-size candidate."""
from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/phase3/expert_validation"
MODEL = Path("/home/ubuntu/data/phase3_expert_validation/pruned_gguf/qwen4-35b-a3b-e128_freq-structural-pruned.gguf")
TMP = Path("/tmp/phase3_repeat_baseline_logits")
spec = importlib.util.spec_from_file_location("pe", ROOT / "experiments/phase3/expert_validation/run_physical_eval.py")
pe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pe)
ree = pe.ree


def cmd_model(model, path, chunks, ctx, seed):
    cmd = pe.ppl_cmd(model, path, chunks, ctx)
    cmd[cmd.index("20261208")] = str(seed)
    return cmd


def main():
    state = {"started_unix": time.time(), "seed": 20261209, "model": str(MODEL), "ppl": [], "kl": []}
    TMP.mkdir(exist_ok=True)
    try:
        for domain, path in sorted(ree.DOMAINS.items()):
            name = f"repeat_ppl_e128_freq_{domain}"
            mon = ree.monitored(name, cmd_model(MODEL, path, 4, 512, 20261209), timeout=600)
            row = ree.parse_ppl(ree.read_log(name)); row.update({"domain": domain, "wall_time_s": mon["wall_time_s"]})
            state["ppl"].append(row)
        for domain in ("english", "polish", "russian"):
            path = ree.DOMAINS[domain]
            logit = TMP / f"baseline_{domain}.kld"
            logit.unlink(missing_ok=True)
            ree.monitored(f"repeat_logits_baseline_{domain}", cmd_model(pe.CORE, path, 2, 512, 20261209) + ["--kl-divergence-base", str(logit)], timeout=600)
            name = f"repeat_kl_e128_freq_{domain}"
            mon = ree.monitored(name, cmd_model(MODEL, path, 2, 512, 20261209) + ["--kl-divergence-base", str(logit), "--kl-divergence"], timeout=600)
            row = ree.parse_kl(ree.read_log(name)); row.update({"domain": domain, "wall_time_s": mon["wall_time_s"]})
            state["kl"].append(row)
            logit.unlink(missing_ok=True)
    finally:
        for p in TMP.glob("*.kld"):
            p.unlink()
    state["wall_time_s"] = time.time() - state["started_unix"]
    out = OUT / "repeat_e128_freq_raw.json"
    out.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"out": str(out), "wall_time_s": state["wall_time_s"]}))


if __name__ == "__main__":
    main()
