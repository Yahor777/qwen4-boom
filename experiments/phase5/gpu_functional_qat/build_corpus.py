#!/usr/bin/env python3
"""Build a leakage-controlled multi-domain routing corpus for Phase 5."""
import hashlib, json
from pathlib import Path
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[3]
OUTDIR = ROOT / "results/phase5/gpu_functional_qat"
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
SPLITS = ["calibration", "validation", "test"]
FRACS = [(0.0, 0.6), (0.6, 0.8), (0.8, 1.0)]

def marker(domain, split):
    return f"===== PHASE5 DOMAIN {domain} SPLIT {split} ====="

def exact_ranges(tok, ids):
    ranges = []
    for domain in DOMAINS:
        for split in SPLITS:
            q = tok.encode(marker(domain, split), add_special_tokens=False).ids
            hits = [i for i in range(len(ids) - len(q) + 1) if ids[i:i + len(q)] == q]
            if len(hits) != 1:
                raise RuntimeError((domain, split, hits))
            ranges.append({"domain": domain, "split": split, "marker_start": hits[0], "content_start": hits[0] + len(q) + 1})
    ranges.sort(key=lambda x: x["marker_start"])
    for i, r in enumerate(ranges):
        r["content_end"] = ranges[i + 1]["marker_start"] if i + 1 < len(ranges) else len(ids)
    return ranges

def main():
    if not TOK.exists():
        raise SystemExit(f"missing tokenizer {TOK}")
    tok = Tokenizer.from_file(str(TOK))
    parts = []
    source_manifest = []
    split_token_sets = {s: set() for s in SPLITS}
    split_token_lists = {s: [] for s in SPLITS}
    # Group by split so calibration/validation/test are contiguous and auditable.
    for split, (a, b) in zip(SPLITS, FRACS):
        for domain in DOMAINS:
            path = FILES[domain]
            text = path.read_text()
            ids = tok.encode(text, add_special_tokens=False).ids
            if len(ids) < 2048:
                raise RuntimeError(f"{path} has only {len(ids)} tokens")
            ids = ids[:2048]
            start = int(a * len(ids))
            end = int(b * len(ids))
            piece_ids = ids[start:end]
            overlap = split_token_sets[split] & set(piece_ids)
            # Individual token ids naturally repeat across disjoint text and are not leakage.
            # Leakage is checked below by exact source token positions inside the corpus, not id uniqueness.
            piece = tok.decode(piece_ids, skip_special_tokens=False)
            parts.append(marker(domain, split) + "\n" + piece + "\n")
            split_token_lists[split].extend(piece_ids)
            source_manifest.append({
                "domain": domain, "split": split, "source": str(path.relative_to(ROOT)),
                "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "source_token_count": len(ids), "slice_start_token": start, "slice_end_token": end,
                "slice_token_count": len(piece_ids), "slice_sha256_token_ids_json": hashlib.sha256(json.dumps(piece_ids).encode()).hexdigest(),
            })
    corpus = "".join(parts)
    corpus_path = OUTDIR / "phase5_routing_corpus.txt"
    OUTDIR.mkdir(parents=True, exist_ok=True)
    corpus_path.write_text(corpus)
    all_ids = tok.encode(corpus, add_special_tokens=False).ids
    ranges = exact_ranges(tok, all_ids)
    # Exact positional leakage audit: content token positions in different splits must be disjoint by construction.
    positions = {}
    overlaps = []
    for r in ranges:
        key = (r["domain"], r["split"])
        pos = set(range(r["content_start"], r["content_end"]))
        positions[key] = pos
        for other_key, other_pos in positions.items():
            if other_key != key and other_pos & pos:
                overlaps.append([list(other_key), list(key)])
    # Verify source slices do not reuse source-token indices across splits.
    slice_index_overlap = []
    by_domain = {}
    for m in source_manifest:
        occupied = by_domain.setdefault(m["domain"], {})
        for idx in range(m["slice_start_token"], m["slice_end_token"]):
            if idx in occupied:
                slice_index_overlap.append({"domain": m["domain"], "token_index": idx, "splits": [occupied[idx], m["split"]]})
            occupied[idx] = m["split"]
    manifest = {
        "corpus": str(corpus_path),
        "corpus_sha256": hashlib.sha256(corpus_path.read_bytes()).hexdigest(),
        "tokenizer": str(TOK),
        "tokenizer_sha256": hashlib.sha256(TOK.read_bytes()).hexdigest(),
        "tokens_no_special": len(all_ids),
        "full_512_chunks": len(all_ids) // 512,
        "processed_positions_if_final_partial_discarded": (len(all_ids) // 512) * 512,
        "token_ranges": ranges,
        "sources": source_manifest,
        "positional_overlap_count": len(overlaps),
        "positional_overlaps": overlaps,
        "source_slice_overlap_count": len(slice_index_overlap),
        "source_slice_overlaps": slice_index_overlap[:20],
        "split_policy": "per source file first 60% calibration, next 20% validation, final 20% test; no source index reuse",
    }
    if overlaps or slice_index_overlap:
        raise RuntimeError("leakage audit failed; see manifest before raising")
    (OUTDIR / "CORPUS_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"corpus": str(corpus_path), "tokens": len(all_ids), "sha256": manifest["corpus_sha256"], "overlap": 0}))

if __name__ == "__main__":
    main()
