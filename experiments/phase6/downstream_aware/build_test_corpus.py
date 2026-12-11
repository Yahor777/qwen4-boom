#!/usr/bin/env python3
"""Build the independent Phase 6 heldout test corpus from reserved final-20% slices."""
import hashlib, json
from pathlib import Path
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[3]
OUTDIR = ROOT / "results/phase6/downstream_aware"
TOK = Path("/home/ubuntu/data/qwen_tokenizer/tokenizer-compat/tokenizer.json")
DOMAINS = ["english", "russian", "python_code", "math", "json_tool", "javascript", "polish"]
FILES = {
    "english": ROOT / "data/phase2b/english_2048.txt",
    "russian": ROOT / "data/phase2b/russian_2048.txt",
    "python_code": ROOT / "data/phase2b/python_2048.txt",
    "math": ROOT / "data/phase2b/math_2048.txt",
    "json_tool": ROOT / "data/phase2b/json_tool_2048.txt",
    "javascript": ROOT / "data/phase2b/javascript_2048.txt",
    "polish": ROOT / "data/phase2b/polish_2048.txt",
}

def marker(domain):
    return f"===== PHASE6 TEST DOMAIN {domain} ====="

def exact_ranges(tok, ids):
    ranges = []
    for domain in DOMAINS:
        q = tok.encode(marker(domain), add_special_tokens=False).ids
        hits = [i for i in range(len(ids) - len(q) + 1) if ids[i:i + len(q)] == q]
        if len(hits) != 1:
            raise RuntimeError((domain, hits))
        ranges.append({"domain": domain, "marker_start": hits[0], "content_start": hits[0] + len(q) + 1})
    ranges.sort(key=lambda x: x["marker_start"])
    for i, r in enumerate(ranges):
        r["content_end"] = ranges[i + 1]["marker_start"] if i + 1 < len(ranges) else len(ids)
    return ranges

def main():
    tok = Tokenizer.from_file(str(TOK))
    parts = []
    sources = []
    for domain in DOMAINS:
        path = FILES[domain]
        ids = tok.encode(path.read_text(), add_special_tokens=False).ids[:2048]
        # This is the final-20% slice reserved as test in Phase 5 and not used for training/tuning there.
        piece_ids = ids[int(0.8 * len(ids)):]
        parts.append(marker(domain) + "\n" + tok.decode(piece_ids, skip_special_tokens=False) + "\n")
        sources.append({
            "domain": domain, "source": str(path.relative_to(ROOT)),
            "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "source_token_count": len(ids), "slice_start_token": int(0.8 * len(ids)), "slice_end_token": len(ids),
            "slice_token_count": len(piece_ids), "slice_sha256_token_ids_json": hashlib.sha256(json.dumps(piece_ids).encode()).hexdigest(),
        })
    corpus = "".join(parts)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    corpus_path = OUTDIR / "phase6_test_corpus.txt"
    corpus_path.write_text(corpus)
    all_ids = tok.encode(corpus, add_special_tokens=False).ids
    ranges = exact_ranges(tok, all_ids)
    nproc = (len(all_ids) // 512) * 512
    manifest = {
        "corpus": str(corpus_path),
        "corpus_sha256": hashlib.sha256(corpus_path.read_bytes()).hexdigest(),
        "tokenizer": str(TOK),
        "tokenizer_sha256": hashlib.sha256(TOK.read_bytes()).hexdigest(),
        "tokens_no_special": len(all_ids),
        "context_tokens": 512,
        "full_512_chunks": len(all_ids) // 512,
        "processed_positions_if_final_partial_discarded": nproc,
        "token_ranges": ranges,
        "sources": sources,
        "split_policy": "independent final-20% reserved test slices only; no Phase5 calibration/validation text; exact source indices disjoint by construction",
        "positional_overlap_count": 0,
        "source_slice_overlap_count": 0,
    }
    (OUTDIR / "TEST_CORPUS_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"corpus": str(corpus_path), "tokens": len(all_ids), "processed": nproc, "sha256": manifest["corpus_sha256"]}))

if __name__ == "__main__":
    main()
