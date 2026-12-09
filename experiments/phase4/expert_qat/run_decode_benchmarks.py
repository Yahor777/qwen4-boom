#!/usr/bin/env python3
"""Compile and run bounded C decode-cost benchmarks for the custom packed format."""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results" / "phase4" / "expert_qat"
SRC = ROOT / "benchmarks" / "phase4_qat_decode.c"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        binary = Path(td) / "phase4_qat_decode"
        subprocess.run(["cc", "-O3", "-mavx2", "-mfma", "-mf16c", "-Wall", "-Wextra", "-o", str(binary), str(SRC)], check=True)
        rows = []
        for bits in (2, 3, 4):
            for group in (64, 128, 256):
                parts = []
                for shape in ((1024, 2048), (2048, 512)):
                    cmd = [str(binary), str(shape[0]), str(shape[1]), str(bits), str(group), "50"]
                    parts.append(json.loads(subprocess.check_output(cmd, text=True)))
                gate_ms = parts[0]["packed_matvec_ms"]
                down_ms = parts[1]["packed_matvec_ms"]
                expert_ms = gate_ms + down_ms
                rows.append({
                    "bits": bits,
                    "group": group,
                    "gate_up": parts[0],
                    "down": parts[1],
                    "single_expert_packed_matvec_ms": expert_ms,
                    "analytical_top8_single_thread_ms_per_token": expert_ms * 8,
                    "analytical_top8_single_thread_decode_tok_per_s_expert_only": 1000.0 / (expert_ms * 8),
                    "evidence_type": "MEASURED",
                    "top8_extrapolation_evidence_type": "ANALYTICAL",
                })
        payload = {
            "note": "naive scalar C research kernel; not a llama.cpp/GGUF production kernel; matvec uses fp32 x and ignores threading/cache policy",
            "rows": rows,
        }
        (OUT / "decode_benchmarks.json").write_text(json.dumps(payload, indent=2) + "\n")
        print(json.dumps({"rows": len(rows), "out": str(OUT / "decode_benchmarks.json")}))


if __name__ == "__main__":
    main()
