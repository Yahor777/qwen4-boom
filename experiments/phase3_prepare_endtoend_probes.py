#!/usr/bin/env python3
"""Prepare exact 512-token heldout probes for Phase 3 end-to-end evaluation."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from huggingface_hub import snapshot_download
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from phase3_ple_compression import CACHE, DOMAINS, REVISION, REPO


def main() -> None:
    snapshot_download(
        repo_id=REPO,
        revision=REVISION,
        allow_patterns=["config.json", "generation_config.json", "model.safetensors.index.json", "tokenizer-compat/*"],
        local_dir=CACHE / "small",
    )
    tokenizer = Tokenizer.from_file(str(CACHE / "small" / "tokenizer-compat" / "tokenizer.json"))
    outdir = ROOT / "data" / "phase3" / "cpu2"
    outdir.mkdir(parents=True, exist_ok=True)
    meta = {}
    for domain, rel in DOMAINS.items():
        text = (ROOT / rel).read_text(encoding="utf-8")
        heldout = text[len(text) // 2:]
        ids = tokenizer.encode(heldout, add_special_tokens=False).ids[:512]
        probe = tokenizer.decode(ids, skip_special_tokens=False)
        path = outdir / f"{domain}_heldout512.txt"
        path.write_text(probe, encoding="utf-8")
        reencoded = tokenizer.encode(probe, add_special_tokens=False).ids
        meta[domain] = {"path": str(path), "tokens": len(ids), "reencoded_tokens": len(reencoded), "same": reencoded == ids}
    out = ROOT / "results" / "phase3" / "cpu2" / "endtoend_probe_metadata.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
