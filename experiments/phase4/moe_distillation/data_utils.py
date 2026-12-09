#!/usr/bin/env python3
"""Real-text domain data utilities for the Phase 4 layer0 screen."""
from __future__ import annotations

import hashlib
import json
import urllib.parse
import urllib.request
from pathlib import Path

import base64

import tiktoken

DOMAINS = ["english", "russian", "polish", "math", "python", "javascript", "json_tool"]
PAT_STR = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


class Qwen4Tiktoken:
    """Minimal ordinary-text tokenizer matching tokenization_qwen4.py.

    Chat protocol special-token rendering is intentionally out of scope for the
    plain domain corpus.  Special-token IDs are nevertheless registered exactly
    as in the checkpoint tokenizer implementation.
    """

    def __init__(self, vocab_file: str | Path, num_reserved_special_tokens: int = 276):
        mergeable_ranks = {}
        for line in Path(vocab_file).read_bytes().splitlines():
            if line:
                token, rank = line.split()
                mergeable_ranks[base64.b64decode(token)] = int(rank)
        first_special = len(mergeable_ranks)
        final_vocab_size = first_special + num_reserved_special_tokens
        known_specials = {
            248044: "<|endoftext|>",
            248045: "<|im_start|>",
            248046: "<|im_end|>",
            248047: "<|object_ref_start|>",
            248048: "<|object_ref_end|>",
            248049: "<|box_start|>",
            248050: "<|box_end|>",
            248051: "<|quad_start|>",
            248052: "<|quad_end|>",
            248053: "<|vision_start|>",
            248054: "<|vision_end|>",
            248055: "<|vision_pad|>",
            248056: "<|image_pad|>",
            248057: "<|video_pad|>",
            248058: "<|audio_start|>",
            248059: "<|audio_end|>",
            248060: "<|audio_pad|>",
        }
        special_tokens = {
            known_specials.get(token_id, f"<|reserved_token_{token_id}|>"): token_id
            for token_id in range(first_special, final_vocab_size)
        }
        self.model = tiktoken.Encoding(
            name="qwen4_tiktoken",
            pat_str=PAT_STR,
            mergeable_ranks=mergeable_ranks,
            special_tokens=special_tokens,
        )
        if self.model.n_vocab != 248320:
            raise ValueError(f"unexpected Qwen4 vocabulary size: {self.model.n_vocab}")

    def encode(self, text: str) -> list[int]:
        return self.model.encode(text, allowed_special=set())

    def decode(self, ids: list[int]) -> str:
        return self.model.decode(ids)


def wiki_extract(lang: str, title: str) -> str:
    query = urllib.parse.urlencode({
        "action": "query",
        "prop": "extracts",
        "explaintext": "1",
        "titles": title,
        "format": "json",
        "redirects": "1",
    })
    url = f"https://{lang}.wikipedia.org/w/api.php?{query}"
    req = urllib.request.Request(url, headers={"User-Agent": "qwen4boom-phase4/0.1"})
    with urllib.request.urlopen(req, timeout=30) as response:
        data = json.loads(response.read().decode())
    return next(iter(data["query"]["pages"].values())).get("extract", "")


def ensure_english_text(path: Path) -> None:
    if path.exists() and path.stat().st_size > 1000:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    text = wiki_extract("en", "Natural language processing") + "\n\n" + wiki_extract("en", "Literature")
    if len(text) < 1000:
        raise RuntimeError("failed to fetch English real-text corpus")
    path.write_text(text, encoding="utf-8")


def load_domain_token_ids(
    root: str | Path,
    tokenizer: Qwen4Tiktoken,
    chunk_tokens: int = 128,
) -> tuple[dict, list[int] | None]:
    root = Path(root)
    data_dir = root / "data" / "phase4"
    phase2b = root / "data" / "phase2b"
    data_dir.mkdir(parents=True, exist_ok=True)
    english_path = Path(__file__).resolve().parent / "reference_inputs" / "english_source.txt"
    if not english_path.exists():
        english_path = data_dir / "english_source.txt"
        ensure_english_text(english_path)

    sources = {
        "english": english_path,
        "russian": phase2b / "russian_2048.txt",
        "polish": phase2b / "polish_2048.txt",
        "math": phase2b / "math_2048.txt",
        "python": phase2b / "python_2048.txt",
        "javascript": phase2b / "javascript_2048.txt",
        "json_tool": phase2b / "json_tool_2048.txt",
    }
    out = {}
    all_ids = []
    for domain in DOMAINS:
        path = sources[domain]
        raw = path.read_bytes()
        text = raw.decode("utf-8")
        ids = tokenizer.encode(text)
        needed = 3 * chunk_tokens
        if len(ids) < needed:
            raise ValueError(f"{domain} has only {len(ids)} tokens, need {needed}")
        chunks = {
            "calibration": ids[:chunk_tokens],
            "validation": ids[chunk_tokens : 2 * chunk_tokens],
            "test": ids[2 * chunk_tokens : 3 * chunk_tokens],
        }
        out[domain] = {
            "source_path": str(path),
            "text_sha256": sha256_bytes(raw),
            "token_ids_sha256": hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest(),
            "num_tokens": len(ids),
            "chunks": chunks,
        }
        all_ids.extend(chunks["calibration"])
    return out, all_ids


def ids_digest(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
