#!/usr/bin/python3
"""Small calibration-only directional Jacobian probe for gated PLE output."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "experiments" / "phase5" / "ple_compensation"))
sys.path.insert(0, str(ROOT / "src"))

from phase5_common import CACHE, LOCAL, REPO, RESULTS as P5_RESULTS, REVISION, WIDTH, load_ple_weights, ple_forward
from phase6_common import EMBED, HEADS, RESULTS
from qwen4boom.hf_stream import HfStreamingCheckpoint

EPS = 0.01
POS = 128
DOMAINS = ["english", "math", "russian"]


def eigh_desc(g):
    vals, vecs = np.linalg.eigh(g.astype(np.float64))
    order = np.argsort(vals)[::-1]
    return vals[order], vecs[:, order].astype(np.float32)


def main() -> None:
    torch.set_grad_enabled(False)
    ck = HfStreamingCheckpoint(REPO, revision=REVISION, cache_dir=CACHE, timeout=60)
    w = load_ple_weights(ck)
    key = w["key_proj"].float().numpy()
    value = w["value_proj"].float().numpy()
    p = np.concatenate([key, value], axis=0)
    gram = p.T @ p
    gv, gu = eigh_desc(gram)
    gh = gram[:WIDTH, :WIDTH]
    _hv, hu = eigh_desc(gh)
    rng = np.random.default_rng(20261211)
    dirs = []
    labels = []
    for i in (0, 1, 2, 3, 7, 15, 31, 63, 127, 255, 511, 1023, 2047):
        dirs.append(gu[:, i]); labels.append(f"global_eig{i}")
    for i in (0, 1, 3, 7, 15, 31, 63, 127):
        d = np.zeros(EMBED, dtype=np.float32); d[:WIDTH] = hu[:, i]
        dirs.append(d); labels.append(f"head0_eig{i}")
    for i in range(3):
        d = rng.standard_normal(EMBED).astype(np.float32); d /= np.linalg.norm(d)
        dirs.append(d); labels.append(f"random{i}")
    dirs = torch.tensor(np.stack(dirs), dtype=torch.float32)
    pred = torch.sqrt(((dirs @ torch.tensor(gram, dtype=torch.float32)) * dirs).sum(dim=1) + 1e-30)

    z = np.load(LOCAL / "teacher_activations_s256_all.npz")
    manifest = json.loads((P5_RESULTS / "TEACHER_EXTRACTION_MANIFEST.json").read_text())
    records = []
    for m in manifest["sequences_meta"]:
        if m["split"] != "calibration" or m["domain"] not in DOMAINS:
            continue
        pfx = f"s{m['index']}"
        emb = torch.from_numpy(z[f"{pfx}_ple_embedding"]).float()
        hidden = torch.from_numpy(z[f"{pfx}_hidden_r"]).float()
        n = len(dirs)
        variants = emb.unsqueeze(0).repeat(n, 1, 1)
        variants[:, POS] += EPS * dirs
        hb = hidden.unsqueeze(0).repeat(n, 1, 1)
        _k, _v, outs = ple_forward(variants, hb, w)
        _k0, _v0, out0 = ple_forward(emb.unsqueeze(0), hidden.unsqueeze(0), w)
        diffs = (outs[:, POS] - out0[0, POS]).reshape(n, -1).norm(dim=1) / EPS
        for label, meas, pr in zip(labels, diffs.tolist(), pred.tolist()):
            records.append({"domain": m["domain"], "direction": label, "measured_directional_output_norm": float(meas), "projection_direction_norm": float(pr), "ratio": float(meas / (pr + 1e-20))})
        print(json.dumps({"event": "jacobian_probe_domain", "domain": m["domain"]}), flush=True)

    out = {"evidence": "MEASURED(calibration-only finite-difference directional Jacobian probe)", "epsilon": EPS, "position": POS, "domains": DOMAINS, "records": records, "correlations": {}}
    for domain in DOMAINS + ["pooled"]:
        rr = records if domain == "pooled" else [r for r in records if r["domain"] == domain]
        lp = np.log([r["projection_direction_norm"] for r in rr])
        lm = np.log([r["measured_directional_output_norm"] for r in rr])
        out["correlations"][domain] = {
            "pearson_log": float(pearsonr(lp, lm).statistic),
            "spearman": float(spearmanr(lp, lm).statistic),
            "n": len(rr),
            "ratio_mean": float(np.mean([r["ratio"] for r in rr])),
            "ratio_p10": float(np.percentile([r["ratio"] for r in rr], 10)),
            "ratio_p90": float(np.percentile([r["ratio"] for r in rr], 90)),
        }
    (RESULTS / "FUNCTIONAL_JACOBIAN_PROBE.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"event": "functional_jacobian_probe_complete", "records": len(records), "correlations": out["correlations"]}))


if __name__ == "__main__":
    main()
