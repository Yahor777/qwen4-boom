#!/usr/bin/env python3
"""Prepare a small WikiText-2 English calibration/heldout probe for Phase 3."""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import requests
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from phase3_ple_compression import CACHE

URL = "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip"


def main() -> None:
    raw_path = ROOT / "data" / "phase2b" / "wikitext-2-wiki.test.raw"
    if not raw_path.exists():
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        data = requests.get(URL, timeout=120).content
        zpath = ROOT / "data" / "phase2b" / "wikitext-2-raw-v1.zip"
        zpath.write_bytes(data)
        with zipfile.ZipFile(zpath) as zf:
            raw_path.write_bytes(zf.read("wikitext-2-raw/wiki.test.raw"))
        zpath.unlink()
    tokenizer = Tokenizer.from_file(str(CACHE / "small" / "tokenizer-compat" / "tokenizer.json"))
    text = raw_path.read_text(encoding="utf-8")
    ids = tokenizer.encode(text, add_special_tokens=False).ids[:2048]
    probe_source = tokenizer.decode(ids, skip_special_tokens=False)
    source_path = ROOT / "data" / "phase2b" / "english_2048.txt"
    source_path.write_text(probe_source, encoding="utf-8")
    # Match the character-level calibration/heldout split used by the other six domains.
    heldout = probe_source[len(probe_source) // 2:]
    hids = tokenizer.encode(heldout, add_special_tokens=False).ids[:512]
    probe = tokenizer.decode(hids, skip_special_tokens=False)
    outdir = ROOT / "data" / "phase3" / "cpu2"
    outdir.mkdir(parents=True, exist_ok=True)
    probe_path = outdir / "english_heldout512.txt"
    probe_path.write_text(probe, encoding="utf-8")
    reencoded = tokenizer.encode(probe, add_special_tokens=False).ids
    meta = {"english": {"path": str(probe_path), "source_tokens": len(ids), "tokens": len(hids), "reencoded_tokens": len(reencoded), "same": reencoded == hids}}
    out = ROOT / "results" / "phase3" / "cpu2" / "english_probe_metadata.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
