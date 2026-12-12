#!/usr/bin/env python3
"""Combine per-chunk activation routing id dumps into the legacy single-file layout."""
from __future__ import annotations

import sys
from pathlib import Path


def combine(dump: Path) -> None:
    for layer in range(40):
        base = dump / f"blk_{layer}_ffn_gate_exps_weight_ids"
        chunks = sorted(dump.glob(f"blk_{layer}_ffn_gate_exps_weight_ids_chunk*.bin"))
        if not chunks:
            continue
        data = b"".join(p.read_bytes() for p in chunks)
        rows = []
        nb0 = nb1 = None
        ne0 = None
        for p in chunks:
            lines = p.with_suffix(".csv").read_text().splitlines()
            a, b, c, d = [int(x) for x in lines[1].split(",")]
            ne0 = a
            rows.append(b)
            nb0, nb1 = c, d
        base.with_suffix(".bin").write_bytes(data)
        base.with_suffix(".csv").write_text(f"ne0,ne1,nb0,nb1\n{ne0},{sum(rows)},{nb0},{nb1}\n")


if __name__ == "__main__":
    combine(Path(sys.argv[1] if len(sys.argv) > 1 else "/home/ubuntu/data/qwen4_activation_dump_2048"))
