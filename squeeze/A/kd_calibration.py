"""Interleave A windows for imatrix with double RU/PL/code/chat weight."""
import hashlib
import json
import sys

import numpy as np

from fetch import MODEL, ROOT


def main():
    sys.path.insert(0, str(MODEL.parent))
    from model.tokenization_qwen4 import Qwen4Tokenizer

    tokenizer = Qwen4Tokenizer.from_pretrained(str(MODEL))
    manifest = json.loads((ROOT / "corpus.json").read_bytes())
    raw = (ROOT / "full.i32").read_bytes()
    if hashlib.sha256(raw).hexdigest() != manifest["full"]["sha256"]:
        raise ValueError("Corpus mismatch")
    corpus = np.frombuffer(raw, "<i4").reshape(7, 216, 1024)
    domains = manifest["domains"]
    offsets = dict.fromkeys(domains, 0)
    texts = []
    for _ in range(15):
        for domain in [*domains, "ru", "pl", "code", "chat"]:
            # Blocks 184..213 are disjoint from the distillation windows.
            tokens = corpus[domains.index(domain), 184 + offsets[domain], :256]
            texts.append(tokenizer.decode(tokens.tolist()))
            offsets[domain] += 1
    data = "\n".join(texts)
    path = ROOT.parent / "C/kd96-calib.txt"
    path.write_bytes(data.encode())
    print(offsets, len(tokenizer.encode(data)), hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
