#!/usr/bin/env python3
"""Shared CPU utilities for Phase13 Conditional Program / PLE memory research."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments" / "phase12" / "ple_quality"))
sys.path.insert(0, str(ROOT / "experiments" / "phase11" / "working_model_rc1"))
sys.path.insert(0, str(ROOT / "experiments" / "phase10" / "value_metric_ple"))
sys.path.insert(0, str(ROOT / "experiments" / "phase9" / "context_gated_ple"))
sys.path.insert(0, str(ROOT / "experiments" / "phase8" / "ple_deployment"))
sys.path.insert(0, str(ROOT / "experiments"))

from phase12_common import HEADS, TOTAL_ROWS, VALID_ROW_END, WIDTH, bf16_bits, bf16_from_bits, bf16_round, generic_direct_layout, json_dump, load_all, rel_l2_rows, sha256_file, write_csv  # noqa: E402,F401

OUT = ROOT / "results" / "phase13" / "ple_cp"
RESEARCH = ROOT / "research" / "phase13" / "ple_cp"
SHARED = ROOT / "research" / "phase13" / "shared" / "agent3"
P12_RESEARCH = ROOT / "research" / "phase12" / "ple_quality"
P11_RESEARCH = ROOT / "research" / "phase11" / "working_model_rc1"
LAYER10_HANDOFF = ROOT / "data" / "phase13" / "layer10_handoff"

CP_L = 16
CP_V = 2
CP_CODEBOOK_ENTRIES = 512
CP_STATE_COUNT = 1 << CP_L


def step_bits_for_bpp(bits_per_value: float) -> int:
    sb = int(round(bits_per_value * CP_V))
    if abs(bits_per_value * CP_V - sb) > 1e-9 or sb <= 0 or sb >= CP_L:
        raise ValueError(f"unsupported bits_per_value {bits_per_value}")
    return sb


def cp_payload_bytes(bits_per_value: float, scale_bytes: int) -> int:
    return WIDTH * step_bits_for_bpp(bits_per_value) // (8 * CP_V) + scale_bytes


def cp_code_bytes(bits_per_value: float) -> int:
    return WIDTH * step_bits_for_bpp(bits_per_value) // (8 * CP_V)
