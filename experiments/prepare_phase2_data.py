#!/usr/bin/env python3
"""Prepare disjoint calibration/validation/heldout text for Phase 2.

Inputs are local Salesforce/wikitext parquet files.  The test split is never
used for fitting; it is copied only to the heldout evaluation file.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = Path("/home/ubuntu/data/wikitext")
OUT_DATA = ROOT / "data" / "phase2"
OUT_RESULTS = ROOT / "results" / "phase2"

CALIBRATION_CHARS = 384_000
VALIDATION_CHARS = 192_000
HELDOUT_CHARS = 192_000


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_lines(lines: list[str]) -> str:
    # WikiText headings and empty lines are valid text; strip only whitespace-only tails.
    return "\n".join(line.rstrip() for line in lines if line.strip())


def bounded_text(lines: list[str], max_chars: int) -> str:
    parts: list[str] = []
    total = 0
    for line in lines:
        if total + len(line) + 1 > max_chars:
            break
        parts.append(line.rstrip())
        total += len(line) + 1
    return "\n".join(parts) + "\n"


def main() -> None:
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    OUT_RESULTS.mkdir(parents=True, exist_ok=True)

    inputs = {
        "train": DEFAULT_INPUT / "train.parquet",
        "validation": DEFAULT_INPUT / "validation.parquet",
        "test": DEFAULT_INPUT / "test.parquet",
    }
    missing = [str(p) for p in inputs.values() if not p.exists()]
    if missing:
        raise FileNotFoundError("missing parquet inputs: " + ", ".join(missing))

    frames = {k: pd.read_parquet(v) for k, v in inputs.items()}
    texts = {k: clean_lines(frames[k]["text"].astype(str).tolist()).splitlines() for k in frames}

    outputs = {
        "calibration": (bounded_text(texts["train"], CALIBRATION_CHARS), "wikitext-2-raw-v1 train prefix; fitting/calibration only"),
        "validation": (bounded_text(texts["validation"], VALIDATION_CHARS), "wikitext-2-raw-v1 validation prefix; method selection only"),
        "heldout": (bounded_text(texts["test"], HELDOUT_CHARS), "wikitext-2-raw-v1 test prefix; final evaluation only"),
    }

    manifest = {
        "seed": 20261207,
        "source": {
            "dataset": "Salesforce/wikitext",
            "config": "wikitext-2-raw-v1",
            "license": "cc-by-sa-3.0 / gfdl according to the dataset card",
            "input_sha256": {k: sha256_file(v) for k, v in inputs.items()},
        },
        "split_policy": {
            "calibration": "train prefix only; may be used for activation statistics and fitting",
            "validation": "validation prefix only; may be used for selecting methods",
            "heldout": "test prefix only; reserved for final reporting and never used for fitting or selection",
        },
        "multilingual_scope_note": "This bounded dataset is English encyclopedic text. It is not a complete proxy for multilingual, coding, math, or agentic use; those remain separate evaluation gaps.",
        "outputs": {},
    }

    for name, (text, desc) in outputs.items():
        path = OUT_DATA / f"{name}.txt"
        path.write_text(text, encoding="utf-8")
        manifest["outputs"][name] = {
            "path": str(path.relative_to(ROOT)),
            "description": desc,
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "lines": text.count("\n"),
        }

    manifest_path = OUT_RESULTS / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"manifest": str(manifest_path), "outputs": manifest["outputs"]}, indent=2))


if __name__ == "__main__":
    main()
