"""Capture full-depth supervision on independent 256-token windows of corpus A."""
import argparse
import hashlib
import json
import time

import numpy as np

from routes import DOMAINS, MANIFEST, MODEL, ROOT, Engine

OUT = ROOT / "blocks96"
LENGTH = 256
TRAIN = 16
VALID = 2


class Hidden(Engine):
    def observe(self, tensor, ask, user):
        if ask:
            return self.name(tensor).startswith((b"l_last-", b"hc_init", b"ple_embd",
                                                 b"attn_gated-", b"final_output-", b"hc_combine-"))
        return super().observe(tensor, ask, user)


def windows():
    data = (ROOT / "full.i32").read_bytes()
    if hashlib.sha256(data).hexdigest() != MANIFEST["full"]["sha256"]:
        raise ValueError("Corpus mismatch")
    corpus = np.frombuffer(data, "<i4").reshape(7, 216, 4, LENGTH)
    # Disjoint 1K blocks outside quick. Sweep all four code and math sources.
    for i in range(TRAIN + VALID):
        for d, domain in enumerate(DOMAINS):
            block = 40 + 8 * i + i % 4
            tokens = corpus[d, block, (i // 4) % 4].copy()
            yield dict(domain=domain, block=block, window=(i // 4) % 4,
                       split="train" if i < TRAIN else "valid", index=i,
                       name=f"{domain}-{i:02}", sha256=hashlib.sha256(tokens.tobytes()).hexdigest()), tokens


def capture(engine, tokens, target, debug):
    logits = engine.forward(tokens)
    top = np.argpartition(logits, -64, axis=1)[:, -64:].astype(np.int32)
    values = np.take_along_axis(logits, top, axis=1)
    tensors = engine.tensors
    hidden = [tensors["hc_init"], *(tensors[f"l_last-{i}"] for i in range(40))]
    data = {f"h{i}": x.astype(np.float16) for i, x in enumerate(hidden)}
    if any(x.shape != (LENGTH, 4, 2048) or not np.isfinite(x).all() for x in data.values()):
        raise ValueError("Invalid hidden states")
    if debug:
        for i in range(40):
            key = "attn_gated" if i % 4 == 3 else "final_output"
            data[f"attn{i}"] = tensors[f"{key}-{i}"].astype(np.float16)
            data[f"mid{i}"] = tensors[f"hc_combine-{i}"].astype(np.float16)
    tmp = target.with_suffix(".tmp.npz")
    np.savez(tmp, ids=tokens, top=top, values=values, ple=tensors["ple_embd"], **data)
    tmp.replace(target)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--student", action="store_true", help="One REAP96 window for parity checks")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    source = ROOT.parent / "C/reap96-Q8_0-00001-of-00002.gguf" if args.student else MODEL
    engine = Hidden(source, True, LENGTH)
    records = []
    for entry, tokens in windows():
        start = time.monotonic()
        target = OUT / ("student.npz" if args.student else entry["name"] + ".npz")
        if args.student or not target.exists():
            capture(engine, tokens, target, args.student)
        with np.load(target) as data:
            np.testing.assert_array_equal(data["ids"], tokens)
            if data["top"].shape != (LENGTH, 64) or data["ple"].shape != (LENGTH, 2048):
                raise ValueError(target)
        print(target, target.stat().st_size, round(time.monotonic() - start, 2), flush=True)
        if args.student:
            return
        entry["bytes"] = target.stat().st_size
        records.append(entry)
    report = dict(model=source.name, corpus=MANIFEST["full"]["sha256"], length=LENGTH, records=records)
    (OUT / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
