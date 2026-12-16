"""Measure original Q8_0 routes and output similarity on co-routed token samples."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from acts_l20 import MODEL
from capture import Engine, ROOT

MANIFEST = json.loads(Path(__file__).with_name("corpus.json").read_bytes())
DOMAINS = MANIFEST["domains"]
BLOCK = 1024


class Routes(Engine):
    def observe(self, tensor, ask, user):
        if ask:
            return self.name(tensor).startswith((b"ffn_moe_topk-", b"ffn_moe_weights_norm-",
                                                 b"ffn_moe_weighted-"))
        return super().observe(tensor, ask, user)


def accumulate(tensors, stats, dots, pairs):
    for layer in range(40):
        ids = tensors[f"ffn_moe_topk-{layer}"].reshape(BLOCK, 8)
        weights = tensors[f"ffn_moe_weights_norm-{layer}"].reshape(BLOCK, 8)
        outputs = tensors[f"ffn_moe_weighted-{layer}"].reshape(BLOCK, 8, 2048)
        norms = np.linalg.norm(outputs, axis=-1)
        np.testing.assert_allclose(weights.sum(1), 1, atol=2e-6)
        if not np.isfinite(norms).all() or norms.min() <= 0 or ids.min() < 0 or ids.max() >= 256:
            raise ValueError(f"Invalid expert output at {layer}")
        for slot, values in enumerate((None, weights.ravel(), norms.ravel())):
            stats[layer, slot] += np.bincount(ids.ravel(), weights=values, minlength=256)
        sample = ids[::8]
        unit = outputs[::8] / norms[::8, :, None]
        cosine = unit @ unit.transpose(0, 2, 1)
        index = sample[:, :, None], sample[:, None, :]
        np.add.at(dots[layer], index, cosine)
        np.add.at(pairs[layer], index, 1)


def collect(run):
    meta = MANIFEST[run]
    path = ROOT / f"{run}.i32"
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
        raise ValueError("Corpus digest mismatch")
    blocks = np.fromfile(path, dtype="<i4").reshape(-1, BLOCK)
    short = meta["short_blocks_per_domain"]
    # Interleave documents while preserving the entire 8192-token state for long inputs.
    jobs = []
    for i in range(short):
        for domain in range(len(DOMAINS) - 1):
            jobs.append((domain, domain * short + i, 1))
        if i % 8 == 0:
            jobs.append((len(DOMAINS) - 1, (len(DOMAINS) - 1) * short + i, 8))
    if sum(count for _, _, count in jobs) != len(blocks):
        raise ValueError("Wrong domain boundaries")
    stats = np.zeros((len(DOMAINS), 40, 3, 256), np.float64)
    dots = np.zeros((40, 256, 256), np.float32)
    pairs = np.zeros_like(dots, np.int32)
    tokens = np.zeros(len(DOMAINS), np.int64)
    out = ROOT / f"routes-{run}.npz"
    start = 0
    if out.exists():
        with np.load(out) as checkpoint:
            start = int(checkpoint["next_job"])
            for key, array in (("stats", stats), ("dots", dots), ("pairs", pairs), ("tokens", tokens)):
                array[:] = checkpoint[key]
    if start == len(jobs):
        return
    engine = Routes(MODEL, True, BLOCK, cpu_only=True, context=8192)
    for job in range(start, len(jobs)):
        domain, index, count = jobs[job]
        begin = time.monotonic()
        for offset in range(count):
            engine.forward(blocks[index + offset], reset=offset == 0)
            accumulate(engine.tensors, stats[domain], dots, pairs)
            tokens[domain] += BLOCK
        print(job, DOMAINS[domain], tokens.sum(), time.monotonic() - begin, flush=True)
        if job % 6 == 0 or count == 8 or job + 1 == len(jobs):
            np.testing.assert_array_equal(stats[:, :, 0].sum(2), np.tile(tokens[:, None] * 8, (1, 40)))
            tmp = out.with_suffix(".tmp.npz")
            np.savez(tmp, stats=stats, dots=dots, pairs=pairs, tokens=tokens, next_job=job + 1,
                     domains=DOMAINS, corpus=meta["sha256"], model=MODEL.name)
            tmp.replace(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", choices=["quick", "full"])
    collect(parser.parse_args().run)
