#!/usr/bin/env python3
"""Phase 11 — specialization/utilization analysis for the redistribution candidate.

Produces EXPERT_RECOVERY.csv: per-expert statistics relevant to knowledge
preservation — frequency, routing mass shift teacher vs student, home/foreign
activation norms, domain affinity — plus domain-level routing mass coverage.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/phase6/entropy_expert_coding"))
sys.path.insert(0, str(ROOT / "experiments/phase8/width_adaptive"))
sys.path.insert(0, str(ROOT / "experiments/phase11/expert_redistribution"))

import run_phase11_ewu as p11  # noqa: E402
from phase6_core import load_layer_activation, routing_probs  # noqa: E402
import run_phase8_width_oracle as p8  # noqa: E402
from qwen4boom.hf_stream import HfStreamingCheckpoint  # noqa: E402

torch.set_num_threads(8)
SEED = 20261210
HID = 2048


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--activation-dump", default=str(ROOT / "data/phase8_activation_dump_full"))
    ap.add_argument("--outdir", default=str(ROOT / "results/phase11/expert_redistribution"))
    ap.add_argument("--hf-cache", default=str(ROOT / "data/phase5_hf_cache"))
    ap.add_argument("--layer", type=int, default=10)
    ap.add_argument("--selection", default="influence")
    ap.add_argument("--k", type=int, default=120)
    ap.add_argument("--max-experts", type=int, default=40)
    args = ap.parse_args()
    t0 = time.time()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    dump = Path(args.activation_dump)
    corpus_path = dump / "capture_corpus.txt"
    labels_path = dump / "capture_corpus.txt.domains"
    tokenizer_path = dump / "capture_tokenizer.json"
    ck = HfStreamingCheckpoint(p8.REPO_ID, p8.REVISION, args.hf_cache)
    if not tokenizer_path.exists():
        tokenizer_path = ck.cache_dir / "small/tokenizer-compat/tokenizer.json"
    layer = args.layer
    x, ids = load_layer_activation(dump, layer)
    rows_total = len(x)
    doc_ids, row_domain, docs, _n, corpus_sha, labels_sha = p8.exact_document_map(rows_total, corpus_path, tokenizer_path, labels_path)
    _assign, rows_by_split, domain_details, _excluded, split_meta = p8.document_splits(doc_ids, row_domain, rows_total)
    cal_rows = rows_by_split["calibration"]

    router_bytes = ck.cached_first_dim(f"model.language_model.layers.{layer}.mlp.gate.weight", 0, 256, namespace=f"phase8_router_l{layer}")
    router = torch.tensor(p8.tensor_bytes_to_float32(router_bytes, "BF16").reshape(256, HID), dtype=torch.float32)
    orig_probs = routing_probs(x, ids, router)

    # reuse candidate kept list if available
    cand_path = outdir / "MOE_CANDIDATE.json"
    if cand_path.exists():
        raw = json.loads(cand_path.read_text())
        if "kept_experts" in raw:
            kept = raw["kept_experts"]
        else:
            cands = raw.get("candidates", {})
            matches = [c for c in cands.values() if int(c.get("k", -1)) == args.k]
            if len(matches) > 1:
                layered = [c for c in matches if int(c.get("layer", -1)) == args.layer]
                if len(layered) == 1:
                    matches = layered
            if len(matches) != 1:
                raise RuntimeError(f"candidate registry has {len(matches)} entries for k={args.k}; need exactly 1")
            kept = matches[0]["kept_experts"]
    else:
        cal_freq = Counter()
        for r in cal_rows:
            for c in range(ids.shape[1]):
                cal_freq[int(ids[r, c])] += 1
        kept = sorted([e for e, _ in cal_freq.most_common(args.k)])
    kset = set(kept)

    # teacher vs student routing mass per expert on calibration rows
    eval_rows = sorted(cal_rows)[:2000]
    xe_all = x[torch.tensor(eval_rows, dtype=torch.long)]
    ids_eval = ids[torch.tensor(eval_rows, dtype=torch.long)]
    probs_eval = orig_probs[torch.tensor(eval_rows, dtype=torch.long)]
    logits_eval = xe_all @ router.T

    teacher_mass = Counter()
    for pos in range(len(eval_rows)):
        for c in range(ids_eval.shape[1]):
            teacher_mass[int(ids_eval[pos, c])] += float(probs_eval[pos, c])

    rlists, wmats = p11.student_routing_refill(logits_eval, kept, 8)
    student_mass = Counter()
    for pos, lst in enumerate(rlists):
        for c, e in enumerate(lst):
            student_mass[e] += float(wmats[pos, c])

    # domain affinity per expert + domain mass retention
    domain_teacher: dict[str, Counter] = defaultdict(Counter)
    for pos in range(len(eval_rows)):
        d = row_domain[eval_rows[pos]]
        for c in range(ids_eval.shape[1]):
            domain_teacher[d][int(ids_eval[pos, c])] += float(probs_eval[pos, c])
    domain_retention = {}
    for d, cnt in domain_teacher.items():
        total = sum(cnt.values())
        retained = sum(v for e, v in cnt.items() if e in kset)
        domain_retention[d] = {"teacher_mass": total, "retained_mass": retained, "retained_frac": retained / max(total, 1e-12)}

    # home/foreign activation norms for a bounded expert subset
    rows_out = []
    probe_experts = sorted(kept, key=lambda e: -teacher_mass.get(e, 0.0))[: args.max_experts]
    probe_experts += sorted(kept, key=lambda e: teacher_mass.get(e, 0.0))[:10]
    probe_experts = sorted(set(probe_experts))
    n_probe = min(400, len(eval_rows))
    xs = xe_all[:n_probe]
    ids_probe = ids_eval[:n_probe]
    for e in probe_experts:
        g, u, dd, hg, hd = p8.load_bf16_expert(ck, layer, e)
        gt = torch.tensor(g, dtype=torch.float32)
        ut = torch.tensor(u, dtype=torch.float32)
        home, foreign = [], []
        for r in range(n_probe):
            (home if e in ids_probe[r].tolist() else foreign).append(r)
        if not home:
            home = [0]
        fr = foreign[: max(len(home), 20)]
        def hn(rows):
            xe = xs[torch.tensor(rows, dtype=torch.long)]
            h = torch.nn.functional.silu(xe @ gt.T) * (xe @ ut.T)
            return float(h.norm(dim=1).mean())
        hh, fh = hn(home), hn(fr)
        rows_out.append({
            "expert": e,
            "teacher_mass": teacher_mass.get(e, 0.0),
            "student_mass": student_mass.get(e, 0.0),
            "mass_ratio_student_over_teacher": student_mass.get(e, 0.0) / max(teacher_mass.get(e, 1e-12), 1e-12),
            "home_hnorm": hh, "foreign_hnorm": fh, "foreign_home_ratio": fh / max(hh, 1e-12),
            "in_candidate": e in kset,
        })

    keys = sorted({k for r in rows_out for k in r})
    with open(outdir / "EXPERT_RECOVERY.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows_out:
            w.writerow(r)
    (outdir / "DOMAIN_RETENTION.json").write_text(json.dumps(domain_retention, indent=2))
    print("domain retention:", {d: round(v["retained_frac"], 3) for d, v in domain_retention.items()})
    print(f"analysis done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
