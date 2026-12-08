#!/usr/bin/env python3
"""Evaluate frequency-selected E160/E128 structural pruning against saved baseline logits."""
from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ev = load("ev", ROOT / "experiments/phase3/expert_validation/run_end_to_end.py")
OUT = ROOT / "results/phase3/expert_validation"


def main() -> None:
    state = {"started_unix": time.time(), "ppl": [], "kl": [], "method": "frequency_selected_from_real_calibration_routing_rows"}
    start = time.perf_counter()
    try:
        for config in ("e160_freq", "e128_freq"):
            ev.mask_action("patch", config)
            for domain, path in sorted(ev.DOMAINS.items()):
                state["ppl"].append({"config": config, "domain": domain, **ev.run_ppl(config, domain, path)})
                (OUT / "frequency_progress.json").write_text(json.dumps(state, indent=2) + "\n")
            for domain, path in sorted(ev.DOMAINS.items()):
                state["kl"].append({"config": config, "domain": domain, **ev.run_kl(config, domain, path)})
                (OUT / "frequency_progress.json").write_text(json.dumps(state, indent=2) + "\n")
    finally:
        ev.mask_action("restore")
        verify = ev.run_json([ev.sys.executable, str(ev.MASK), "verify"])
        state["restore_verify"] = {"restored_exactly": verify["restored_exactly"], "mismatch_layers": verify["mismatch_layers"]}
        state["wall_time_s"] = time.perf_counter() - start
        (OUT / "frequency_raw.json").write_text(json.dumps(state, indent=2) + "\n")
    print(json.dumps({"out": str(OUT / "frequency_raw.json"), "wall_time_s": state["wall_time_s"], "restored": state["restore_verify"]}))


if __name__ == "__main__":
    main()
