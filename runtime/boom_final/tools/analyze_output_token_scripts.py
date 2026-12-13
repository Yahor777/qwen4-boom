#!/usr/bin/env python3
import argparse
import json
import sys
import unicodedata
from pathlib import Path


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    return dict(zip(bs, cs))


B2U = bytes_to_unicode()
U2B = {chr(v): k for k, v in B2U.items()}


def decode_bytelevel_token(raw):
    mapped = raw.decode("utf-8")
    try:
        original = bytes(U2B[ch] for ch in mapped)
        return original.decode("utf-8", "replace"), original
    except KeyError:
        return mapped, raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--gguf-py", required=True, help="path to the gguf-py directory of the pinned llama.cpp tree")
    ap.add_argument("--frequency-rows", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sys.path.insert(0, args.gguf_py)
    from gguf import GGUFReader

    reader = GGUFReader(args.gguf)
    field = reader.fields["tokenizer.ggml.tokens"]
    rows = []
    for token_id, idx in enumerate(field.data):
        text, original = decode_bytelevel_token(field.parts[idx].tobytes())
        rows.append({
            "id": token_id,
            "text": text,
            "cyrillic": any("CYRILLIC" in unicodedata.name(ch, "") for ch in text),
            "latin": any("LATIN" in unicodedata.name(ch, "") for ch in text),
            "hex": original.hex(),
        })

    freq = json.load(open(args.frequency_rows))
    cyrset = {row["id"] for row in rows if row["cyrillic"]}
    result = {
        "vocab_rows": len(rows),
        "cyrillic_token_rows": len(cyrset),
        "cyrillic_prefix_coverage": {
            str(prefix): sum(i < prefix for i in cyrset) / len(cyrset)
            for prefix in [32768, 65536, 131072, 196608, 248320]
        },
        "frequency_tiers": {
            tier: {
                "cyrillic_rows": sum(i in cyrset for i in value["rows"]),
                "rows_ge_65536": sum(i >= 65536 for i in value["rows"]),
                "cyrillic_rows_ge_65536": sum(i >= 65536 and i in cyrset for i in value["rows"]),
            }
            for tier, value in freq["tiers"].items()
        },
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"summary": result, "tokens": rows}, open(args.out, "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
