"""Write top-64 and fixed decoder inputs atomically while the T4 trains."""
import hashlib
import json
import time

import numpy as np

from block_teacher import DOMAINS, Engine, LENGTH, MANIFEST, MODEL, OUT, ROOT

STREAM = ROOT / "stream96"
ROUNDS = 256


class Inputs(Engine):
    def observe(self, tensor, ask, user):
        if ask:
            return self.name(tensor).startswith((b"hc_init", b"ple_embd"))
        return super().observe(tensor, ask, user)


def main():
    raw = (ROOT / "full.i32").read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST["full"]["sha256"]:
        raise ValueError("Corpus mismatch")
    corpus = np.frombuffer(raw, "<i4").reshape(7, 216, 4, LENGTH)
    prior = json.loads((OUT / "manifest.json").read_bytes())
    reserved = {e["block"] for e in prior["records"]}
    seen = {e["sha256"] for e in prior["records"]}
    # Hold out whole 1K blocks, including calibration blocks 184..213.
    choices = [(b, w) for w in range(4) for b in range(184) if b not in reserved]
    np.random.default_rng(42).shuffle(choices)
    STREAM.mkdir(exist_ok=True)
    engine = Inputs(MODEL, True, LENGTH, cpu_only=True)
    records = []
    for d, domain in enumerate(DOMAINS):
        records.append([])
        for block, window in choices:
            tokens = corpus[d, block, window]
            digest = hashlib.sha256(tokens.tobytes()).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            records[d].append(dict(domain=domain, block=block, window=window, sha256=digest))
            if len(records[d]) == ROUNDS:
                break
        if len(records[d]) != ROUNDS:
            raise ValueError(domain)
    meta = dict(corpus=prior["corpus"], model=MODEL.name, records=records)
    (STREAM / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    for i in range(ROUNDS):
        for d, domain in enumerate(DOMAINS):
            entry = records[d][i]
            tokens = corpus[d, entry["block"], entry["window"]].copy()
            path = STREAM / f"{domain}-{i:03}.npz"
            if path.exists():
                with np.load(path) as data:
                    np.testing.assert_array_equal(data["ids"], tokens)
                continue
            start = time.monotonic()
            logits = engine.forward(tokens)
            top = np.argpartition(logits, -64, axis=1)[:, -64:].astype(np.int32)
            values = np.take_along_axis(logits, top, axis=1)
            tmp = path.with_suffix(".tmp.npz")
            h0 = engine.tensors["hc_init"].astype(np.float16)
            ple = engine.tensors["ple_embd"]
            if h0.shape != (LENGTH, 4, 2048) or ple.shape != (LENGTH, 2048):
                raise ValueError(path)
            np.savez(tmp, ids=tokens, top=top, values=values, h0=h0, ple=ple)
            tmp.replace(path)
            print(path.name, (7 * i + d + 1) * LENGTH, time.monotonic() - start, flush=True)


if __name__ == "__main__":
    main()
