#!/usr/bin/env python3
"""Create small deterministic domain evaluation texts for Phase 2B."""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "phase2b"
OUT.mkdir(parents=True, exist_ok=True)
TOK = Tokenizer.from_file("/home/ubuntu/data/qwen_tokenizer/tokenizer-compat/tokenizer.json")


def truncate_tokens(text: str, n: int = 2048) -> str:
    enc = TOK.encode(text, add_special_tokens=False)
    ids = enc.ids[:n]
    return TOK.decode(ids)


def write(name: str, text: str, source: str) -> None:
    text = truncate_tokens(text)
    path = OUT / f"{name}_2048.txt"
    path.write_text(text, encoding="utf-8")
    print(name, len(TOK.encode(text, add_special_tokens=False).ids), len(text), source)


def wiki(lang: str, title: str) -> str:
    q = urllib.parse.urlencode({
        "action": "query", "prop": "extracts", "explaintext": "1", "titles": title, "format": "json", "redirects": "1"
    })
    url = f"https://{lang}.wikipedia.org/w/api.php?{q}"
    req = urllib.request.Request(url, headers={"User-Agent": "qwen4boom-research/0.1"})
    data = json.loads(urllib.request.urlopen(req, timeout=30).read().decode())
    return next(iter(data["query"]["pages"].values())).get("extract", "")

# Python: concatenate repository experiment code. This is a biased but real code distribution.
py = []
for p in sorted((ROOT / "experiments").glob("*.py")):
    py.append(f"\n# FILE: {p.name}\n" + p.read_text(encoding="utf-8", errors="ignore"))
write("python", "\n".join(py), "local qwen4-boom experiment sources")

# JavaScript/TypeScript-like source from llama.cpp web assets if present.
js = []
for pat in ["**/*.js", "**/*.mjs", "**/*.ts"]:
    for p in sorted(Path("/home/ubuntu/repos/llama.cpp").glob(pat)):
        if p.is_file() and ".git" not in p.parts and p.stat().st_size < 2_000_000:
            js.append(f"\n// FILE: {p.name}\n" + p.read_text(encoding="utf-8", errors="ignore"))
write("javascript", "\n".join(js), "local llama.cpp webui sources")

write("russian", wiki("ru", "Москва"), "ru.wikipedia article Москва")
write("polish", wiki("pl", "Polska"), "pl.wikipedia article Polska")
write("math", wiki("en", "Linear algebra") + "\n\n" + wiki("en", "Probability theory"), "en.wikipedia Linear algebra + Probability theory")

# Deterministic JSON tool-call-like records; not execution benchmark, just distribution probe.
records = []
for i in range(500):
    records.append(json.dumps({
        "tool": ["search", "read_file", "write_file", "run_command"][i % 4],
        "id": i,
        "arguments": {"path": f"/tmp/item_{i % 37}", "query": f"term {i % 19}", "timeout": 10 + i % 20, "recursive": bool(i % 2)},
        "result": {"ok": i % 7 != 0, "items": list(range(i % 5)), "score": (i % 100) / 100.0},
    }, sort_keys=True))
write("json_tool", "\n".join(records), "synthetic deterministic JSON tool records")
