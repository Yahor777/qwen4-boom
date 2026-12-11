#!/usr/bin/env python3
"""Build independent balanced Phase 8 domain documents and an aligned evaluation corpus."""

import argparse
import hashlib
import json
import urllib.parse
import urllib.request
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[3]
OUTDIR = ROOT / "data/phase8/independent_domains"
TOKPATH = Path("/home/ubuntu/data/qwen_tokenizer/tokenizer-compat/tokenizer.json")
TOK = Tokenizer.from_file(str(TOKPATH))
DOMAINS = ["english", "russian", "python_code", "math", "json_tool", "javascript", "polish"]
PREVIOUS = {
    "english": ROOT / "data/phase2b/english_2048.txt",
    "russian": ROOT / "data/phase2b/russian_2048.txt",
    "python_code": ROOT / "data/phase2b/python_2048.txt",
    "math": ROOT / "data/phase2b/math_2048.txt",
    "json_tool": ROOT / "data/phase2b/json_tool_2048.txt",
    "javascript": ROOT / "data/phase2b/javascript_2048.txt",
    "polish": ROOT / "data/phase2b/polish_2048.txt",
}
NTOK = 512


def wiki(lang: str, title: str) -> str:
    q = urllib.parse.urlencode({"action": "query", "prop": "extracts", "explaintext": "1", "titles": title, "format": "json", "redirects": "1"})
    url = f"https://{lang}.wikipedia.org/w/api.php?{q}"
    req = urllib.request.Request(url, headers={"User-Agent": "qwen4boom-research/0.1"})
    data = json.loads(urllib.request.urlopen(req, timeout=30).read().decode())
    return next(iter(data["query"]["pages"].values())).get("extract", "")


def encode(text):
    return TOK.encode(text, add_special_tokens=False).ids


def decode(ids):
    return TOK.decode(ids, skip_special_tokens=False)


def truncate_exact(text: str, n=NTOK):
    ids = encode(text)
    if len(ids) < n - 1:
        raise RuntimeError(f"source too short: {len(ids)} < {n - 1}")
    boundary = encode("§")
    if len(boundary) != 1:
        raise RuntimeError("boundary marker is not a single token")
    out_ids = ids[:n - 1] + boundary
    text_out = decode(out_ids)
    roundtrip = encode(text_out)
    return text_out, out_ids, roundtrip


def python_source():
    files = [
        "experiments/phase5/gpu_functional_qat/run_qmoe_baseline.py",
        "experiments/phase5/gpu_functional_qat/qmoe_codec.py",
        "experiments/phase6/downstream_aware/run_downstream.py",
        "experiments/phase7/actual_residuals/export_qmoe_residuals.py",
    ]
    return "\n".join(f"\n# FILE: {x}\n" + (ROOT / x).read_text(encoding="utf-8", errors="ignore") for x in files)


def javascript_source():
    files = []
    for pat in ["**/*.js", "**/*.mjs", "**/*.ts"]:
        for p in sorted(Path("/home/ubuntu/repos/llama.cpp").glob(pat), reverse=True):
            if p.is_file() and ".git" not in p.parts and p.stat().st_size < 2_000_000:
                files.append(p)
    seen = set()
    parts = []
    for p in files:
        if p in seen:
            continue
        seen.add(p)
        parts.append(f"\n// FILE: {p.name}\n" + p.read_text(encoding="utf-8", errors="ignore"))
    return "\n".join(parts)


def json_source():
    rows = []
    for i in range(700):
        rows.append(json.dumps({
            "request_id": f"phase8-{i:04d}",
            "operation": ["lookup", "transform", "validate", "aggregate", "export"][i % 5],
            "payload": {"indices": [i, (i * 7) % 31, (i * 11) % 17], "enabled": i % 3 != 0, "threshold": ((i * 13) % 97) / 97.0},
            "response": {"status": "ok" if i % 11 else "retry", "latency_ms": 3 + (i * 5) % 41, "checksum": f"{(i * 2654435761) & 0xffffffff:08x}"},
        }, sort_keys=True))
    return "\n".join(rows)


def shingles(ids, n=32):
    return {tuple(ids[i:i+n]) for i in range(len(ids) - n + 1)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="fetch/regenerate upstream source text instead of using committed deterministic slices")
    args = parser.parse_args()
    OUTDIR.mkdir(parents=True, exist_ok=True)
    generators = {
        "english": lambda: (wiki("en", "Marie Curie"), "en.wikipedia article Marie Curie, fetched live with --refresh; disjoint title from prior English/WikiText slices"),
        "russian": lambda: (wiki("ru", "Санкт-Петербург"), "ru.wikipedia article Санкт-Петербург, fetched live with --refresh; disjoint title from prior Москва"),
        "python_code": lambda: (python_source(), "Phase5-7 experiment source files created after the Phase2B python corpus"),
        "math": lambda: (wiki("en", "Numerical analysis") + "\n\n" + wiki("en", "Measure theory"), "en.wikipedia Numerical analysis + Measure theory, fetched live with --refresh; disjoint titles from prior Linear algebra + Probability theory"),
        "json_tool": lambda: (json_source(), "independent deterministic synthetic JSON records, Phase8 schema/seed"),
        "javascript": lambda: (javascript_source(), "reverse-order local llama.cpp web assets; prior corpus used ascending-order prefix"),
        "polish": lambda: (wiki("pl", "Warszawa"), "pl.wikipedia article Warszawa, fetched live with --refresh; disjoint title from prior Polska"),
    }
    canonical_notes = {
        "english": "en.wikipedia article Marie Curie, fetched 2026-12-09; disjoint title from prior English/WikiText slices",
        "russian": "ru.wikipedia article Санкт-Петербург, fetched 2026-12-09; disjoint title from prior Москва",
        "python_code": "Phase5-7 experiment source files created after the Phase2B python corpus",
        "math": "en.wikipedia Numerical analysis + Measure theory; disjoint titles from prior Linear algebra + Probability theory",
        "json_tool": "independent deterministic synthetic JSON records, Phase8 schema/seed",
        "javascript": "reverse-order local llama.cpp web assets; prior corpus used ascending-order prefix",
        "polish": "pl.wikipedia article Warszawa, fetched 2026-12-09; disjoint title from prior Polska",
    }
    sources = {}
    for domain in DOMAINS:
        path = OUTDIR / f"{domain}_512.txt"
        if path.exists() and not args.refresh:
            sources[domain] = (path.read_text(encoding="utf-8"), canonical_notes[domain])
        else:
            sources[domain] = generators[domain]()
    manifest = {"tokenizer": str(TOKPATH), "tokenizer_sha256": hashlib.sha256(TOKPATH.read_bytes()).hexdigest(), "target_tokens_per_domain": NTOK, "domains": []}
    pieces = []
    for domain in DOMAINS:
        text, source = sources[domain]
        out, ids, roundtrip = truncate_exact(text)
        path = OUTDIR / f"{domain}_512.txt"
        path.write_text(out, encoding="utf-8")
        prior_path = PREVIOUS[domain]
        if prior_path.exists():
            prior_ids = encode(prior_path.read_text(encoding="utf-8"))
            overlap = len(shingles(ids) & shingles(prior_ids))
            prior_sha256 = hashlib.sha256(prior_path.read_bytes()).hexdigest()
            overlap_status = "measured"
        else:
            overlap = None
            prior_sha256 = None
            overlap_status = "unavailable: prior source is not present in this checkout"
        rec = {
            "domain": domain,
            "path": str(path.relative_to(ROOT)),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "token_count_source_slice": len(ids),
            "roundtrip_token_count": len(roundtrip),
            "roundtrip_exact_ids": roundtrip == ids,
            "source": source,
            "prior_source": str(PREVIOUS[domain].relative_to(ROOT)),
            "prior_sha256": prior_sha256,
            "exact_32token_shingle_overlap_with_prior": overlap,
            "overlap_status": overlap_status,
        }
        manifest["domains"].append(rec)
        pieces.append(out)
    corpus = "".join(pieces)
    corpus_path = OUTDIR / "phase8_balanced_corpus.txt"
    corpus_path.write_text(corpus, encoding="utf-8")
    all_ids = encode(corpus)
    manifest.update({
        "corpus": str(corpus_path.relative_to(ROOT)),
        "corpus_sha256": hashlib.sha256(corpus_path.read_bytes()).hexdigest(),
        "corpus_tokens_no_special": len(all_ids),
        "construction": "each domain independently tokenized/truncated to 511 content tokens plus one single-token section boundary, then concatenated only at exact 512-token chunk boundaries; no cross-domain content slices",
        "domain_chunks": {d: {"chunk_index": i, "token_start_independent_units": i * NTOK, "token_end_independent_units": (i + 1) * NTOK} for i, d in enumerate(DOMAINS)},
    })
    (OUTDIR / "CORPUS_MANIFEST.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"corpus": str(corpus_path), "tokens": len(all_ids), "sha256": manifest["corpus_sha256"], "roundtrip": {r["domain"]: r["roundtrip_exact_ids"] for r in manifest["domains"]}, "overlap": {r["domain"]: r["exact_32token_shingle_overlap_with_prior"] for r in manifest["domains"]}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
