"""Summarise completed Q8_0 routing statistics and allocate fixed expert budgets."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from routes import DOMAINS, MANIFEST, MODEL, ROOT

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "C"))
from prune_gguf import WEIGHTS


def allocate(scores, fraction):
    # Reserve top-8 everywhere, then maximize total retained mass over all layers.
    order = np.argsort(-scores, axis=1, kind="stable")
    selected = np.zeros_like(scores, dtype=bool)
    np.put_along_axis(selected, order[:, :8], True, axis=1)
    extra = round(scores.size * fraction) - selected.sum()
    ranked = np.argsort(-np.where(selected, -np.inf, scores).ravel(), kind="stable")
    selected.flat[ranked[:extra]] = True
    return selected


def coverage(mass, selected):
    retained = (mass * selected).sum(axis=2).mean(axis=1)
    return dict(zip(DOMAINS, retained.tolist()))


def summarize(path):
    with np.load(path) as sample:
        tokens, stats = sample["tokens"], sample["stats"]
        dots, pairs = sample["dots"], sample["pairs"]
        if sample["domains"].tolist() != DOMAINS or sample["model"].item() != MODEL.name:
            raise ValueError("Mismatched route source")
        corpus = sample["corpus"].item()
    counts, gates, norms = stats.transpose(2, 0, 1, 3)
    if (tokens <= 0).any() or not np.isfinite(stats).all() or stats.min() < 0:
        raise ValueError("Invalid statistics")
    np.testing.assert_array_equal(counts.sum(2), np.tile(tokens[:, None] * 8, (1, 40)))
    np.testing.assert_allclose(gates.sum(2), np.tile(tokens[:, None], (1, 40)), rtol=1e-5)
    np.testing.assert_array_equal(pairs, pairs.transpose(0, 2, 1))
    np.testing.assert_array_equal(pairs.sum((1, 2)), np.full(40, tokens.sum() * 8))
    cosine = np.divide(dots, pairs, out=np.zeros_like(dots), where=pairs > 0)
    if not np.isfinite(cosine).all() or np.abs(cosine).max() > 1.0001:
        raise ValueError("Invalid cosine")
    mass = norms / norms.sum(axis=2, keepdims=True)
    weights = {**WEIGHTS, "long": 1, "chat": 2}
    scores = np.average(mass, axis=0, weights=[weights[d] for d in DOMAINS])
    budgets = {}
    for pct in (25, 33, 40, 50):
        mask = allocate(scores, pct / 100)
        budgets[str(pct)] = dict(counts=mask.sum(1).tolist(), retained=coverage(mass, mask),
                                 mean=float(scores[mask].sum() / 40))

    pilot = json.loads((HERE.parent / "C" / "reap96.json").read_bytes())
    original = np.zeros_like(scores, dtype=bool)
    np.put_along_axis(original, np.asarray(pilot["experts"]), True, axis=1)
    new = np.zeros_like(original)
    np.put_along_axis(new, np.argsort(-scores, axis=1, kind="stable")[:, :96], True, axis=1)
    totals = counts.sum(0)
    report = dict(model=MODEL.name, corpus=corpus, tokens=dict(zip(DOMAINS, tokens.tolist())),
                  weights=weights, unused=int((totals == 0).sum()),
                  count_percentiles=np.percentile(totals, [0, 10, 50, 90, 100]).tolist(),
                  pilot96=coverage(mass, original), updated96=coverage(mass, new),
                  changed96=int((new & ~original).sum()), budgets=budgets)
    upper = np.triu_indices(256, 1)
    index = (slice(None), *upper)
    payload = dict(report=report, counts=counts.astype(np.int32).tolist(), gate_sum=gates.tolist(),
                   weighted_norm_sum=norms.tolist(), scores=scores.tolist())
    return payload, dict(stats=stats, scores=scores, tokens=tokens, domains=DOMAINS,
                         pairs=pairs[index], cosine=cosine[index], model=MODEL.name, corpus=corpus)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", choices=["quick", "full"])
    run = parser.parse_args().run
    source = ROOT / f"routes-{run}.npz"
    payload, arrays = summarize(source)
    meta = MANIFEST[run]
    expected = [meta["short_blocks_per_domain"] * 1024] * 6 + [meta["long_docs"] * 8192]
    if arrays["tokens"].tolist() != expected or arrays["corpus"] != meta["sha256"]:
        raise ValueError("Incomplete or incorrect corpus")
    report = payload["report"]
    report["files"] = {}
    archive = ROOT / f"saliency-{run}.npz"
    np.savez_compressed(archive, **arrays)
    for path in (source, archive):
        report["files"][path.name] = dict(bytes=path.stat().st_size,
                                          sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    out = ROOT / f"saliency-{run}.json"
    out.write_text(json.dumps(payload, allow_nan=False) + "\n")
    out.with_suffix(".summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
