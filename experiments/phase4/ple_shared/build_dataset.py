#!/usr/bin/env python3
"""Build Phase 4 PLE shared-representation dataset manifest and row traces."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import requests
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments"))
from ngram_trace_analysis import ple_rows_for_tokens

TOKENIZER = ROOT / "data" / "phase4_hf_cache" / "small" / "tokenizer-compat" / "tokenizer.json"
TOKENIZER_URL = "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/e45bb9529f2e6c3f4c2c91984926a3e1619f296d/tokenizer-compat/tokenizer.json"
TOKENIZER_SHA256 = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"
OUTDIR = ROOT / "results" / "phase4" / "ple_shared"
PROBE_DIR = ROOT / "data" / "phase4" / "ple_shared"
WIKI_URL = "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip"

DOMAINS = {
    "math": "data/phase2b/math_2048.txt",
    "python": "data/phase2b/python_2048.txt",
    "javascript": "data/phase2b/javascript_2048.txt",
    "polish": "data/phase2b/polish_2048.txt",
    "russian": "data/phase2b/russian_2048.txt",
    "json_tool": "data/phase2b/json_tool_2048.txt",
    "english": "data/phase2b/english_2048.txt",
}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_tokenizer() -> None:
    if TOKENIZER.exists():
        digest = sha256_file(TOKENIZER)
        if digest != TOKENIZER_SHA256:
            raise SystemExit(f"tokenizer hash mismatch: {TOKENIZER}; remove the corrupt cache file and rerun")
        return
    TOKENIZER.parent.mkdir(parents=True, exist_ok=True)
    tmp = TOKENIZER.with_suffix(".tmp")
    try:
        with requests.get(TOKENIZER_URL, stream=True, timeout=120) as response:
            response.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
                f.flush()
                os.fsync(f.fileno())
        if sha256_file(tmp) != TOKENIZER_SHA256:
            raise RuntimeError("downloaded tokenizer hash mismatch")
        Tokenizer.from_file(str(tmp))
        os.replace(tmp, TOKENIZER)
    finally:
        tmp.unlink(missing_ok=True)


def ensure_english(tokenizer: Tokenizer) -> None:
    out = ROOT / "data" / "phase2b" / "english_2048.txt"
    if out.exists():
        return
    raw_path = ROOT / "data" / "phase2b" / "wikitext-2-wiki.test.raw"
    if not raw_path.exists():
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        data = requests.get(WIKI_URL, timeout=120).content
        zpath = ROOT / "data" / "phase2b" / "wikitext-2-raw-v1.zip"
        zpath.write_bytes(data)
        with zipfile.ZipFile(zpath) as zf:
            raw_path.write_bytes(zf.read("wikitext-2-raw/wiki.test.raw"))
        zpath.unlink()
    ids = tokenizer.encode(raw_path.read_text(encoding="utf-8"), add_special_tokens=False).ids[:2048]
    out.write_text(tokenizer.decode(ids, skip_special_tokens=False), encoding="utf-8")


def exact_overlap_needles(calibration: str, validation: str) -> dict:
    needles = {
        "validation_first_128_chars": validation[:128],
        "validation_first_512_chars": validation[:512],
        "validation_mid_512_chars": validation[len(validation) // 2:len(validation) // 2 + 512],
    }
    return {k: bool(v and v in calibration) for k, v in needles.items()}


def main() -> None:
    ensure_tokenizer()
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    ensure_english(tokenizer)
    PROBE_DIR.mkdir(parents=True, exist_ok=True)
    OUTDIR.mkdir(parents=True, exist_ok=True)

    manifest = {
        "evidence": "MEASURED",
        "seed": 20261209,
        "tokenizer": {"path": str(TOKENIZER.relative_to(ROOT)), "sha256": TOKENIZER_SHA256, "source_url": TOKENIZER_URL},
        "domains": {},
        "overlap": {},
    }
    arrays = {}
    for domain, rel in DOMAINS.items():
        path = ROOT / rel
        text = path.read_text(encoding="utf-8")
        mid = len(text) // 2
        parts = {"calibration": text[:mid], "validation": text[mid:]}
        dm = {"source_path": rel, "source_sha256": sha256_text(text), "source_chars": len(text), "splits": {}}
        cal_row_set = None
        val_row_set = None
        for split, part in parts.items():
            ids = tokenizer.encode(part, add_special_tokens=False).ids
            rows, mixed = ple_rows_for_tokens(ids)
            flat = rows.reshape(-1).astype(np.int64)
            uniq, counts = np.unique(flat, return_counts=True)
            arrays[f"{domain}_{split}_row_ids"] = uniq.astype(np.uint32)
            arrays[f"{domain}_{split}_counts"] = counts.astype(np.uint32)
            dm["splits"][split] = {
                "chars": len(part),
                "sha256": sha256_text(part),
                "tokens": len(ids),
                "lookup_positions": int(rows.shape[0] * rows.shape[1]),
                "unique_rows": int(len(uniq)),
                "row_count_sum": int(counts.sum()),
                "singleton_rows": int((counts == 1).sum()),
            }
            if split == "calibration":
                cal_row_set = set(int(x) for x in uniq)
            else:
                val_row_set = set(int(x) for x in uniq)
                vids = ids[:512]
                probe = tokenizer.decode(vids, skip_special_tokens=False)
                probe_path = PROBE_DIR / f"{domain}_validation512.txt"
                probe_path.write_text(probe, encoding="utf-8")
                reencoded = tokenizer.encode(probe, add_special_tokens=False).ids
                dm["validation_probe"] = {
                    "path": str(probe_path.relative_to(ROOT)),
                    "tokens": len(vids),
                    "reencoded_tokens": len(reencoded),
                    "tokenizer_roundtrip_exact": reencoded == vids,
                    "sha256": hashlib.sha256(probe.encode("utf-8")).hexdigest(),
                }
        overlap_rows = cal_row_set & val_row_set
        dm["row_overlap"] = {
            "validation_unique_rows": len(val_row_set),
            "validation_rows_seen_in_calibration": len(overlap_rows),
            "validation_seen_fraction": len(overlap_rows) / max(1, len(val_row_set)),
        }
        dm["exact_text_overlap"] = exact_overlap_needles(parts["calibration"], parts["validation"])
        manifest["domains"][domain] = dm

    all_cal = set()
    all_val = set()
    for domain in DOMAINS:
        all_cal.update(arrays[f"{domain}_calibration_row_ids"].astype(np.uint32).tolist())
        all_val.update(arrays[f"{domain}_validation_row_ids"].astype(np.uint32).tolist())
    manifest["overlap"]["union"] = {
        "calibration_unique_rows": len(all_cal),
        "validation_unique_rows": len(all_val),
        "validation_rows_seen_in_calibration": len(all_cal & all_val),
        "validation_seen_fraction": len(all_cal & all_val) / max(1, len(all_val)),
    }
    npz = OUTDIR / "row_trace_arrays.npz"
    np.savez_compressed(npz, **arrays)
    manifest["row_trace_arrays"] = {"path": str(npz.relative_to(ROOT)), "bytes": npz.stat().st_size, "sha256": hashlib.sha256(npz.read_bytes()).hexdigest()}
    (OUTDIR / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"domains": len(DOMAINS), "union": manifest["overlap"]["union"], "npz_bytes": npz.stat().st_size}, sort_keys=True))


if __name__ == "__main__":
    main()
