#!/usr/bin/env python3
"""Extract bounded real teacher activations for Phase 5 PLE compensation.

Computes embedding + layer0 partial forward from pinned checkpoint weights by HTTP range
reads, then exact local PLE injection outputs. No GPU and no full checkpoint download.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "src"))

from phase5_common import (
    CACHE,
    DOMAINS,
    HIDDEN,
    LOCAL,
    REPO,
    RESULTS,
    REVISION,
    WIDTH,
    fetch_embedding_rows,
    fetch_expert_slices,
    fetch_scattered_rows,
    finish_layer0,
    json_dump,
    layer0_attention_and_premlp,
    load_layer0_static,
    load_ple_weights,
    moe_forward,
    ple_embeddings_from_rows,
    ple_forward,
    ensure_tokenizer,
    sha256_text,
)
from ngram_trace_analysis import ple_rows_for_tokens
from qwen4boom.hf_stream import HfStreamingCheckpoint


def prepare_sequences(seq_len: int, domains: list[str]) -> list[dict]:
    tok = ensure_tokenizer()
    seqs = []
    for domain in domains:
        path = ROOT / DOMAINS[domain]
        text = path.read_text(encoding="utf-8")
        mid = len(text) // 2
        for split, part in [("calibration", text[:mid]), ("validation", text[mid:])]:
            ids = tok.encode(part, add_special_tokens=False).ids[:seq_len]
            if len(ids) < seq_len:
                raise RuntimeError(f"{domain}/{split}: only {len(ids)} tokens")
            rows, mixed = ple_rows_for_tokens(ids)
            seqs.append({
                "domain": domain,
                "split": split,
                "text_sha256": sha256_text(part),
                "source_sha256": sha256_text(text),
                "tokens": np.array(ids, dtype=np.int64),
                "rows": rows.astype(np.int64),
                "mixed": mixed,
            })
    return seqs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--domains", nargs="+", default=list(DOMAINS))
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    for d in args.domains:
        if d not in DOMAINS:
            raise SystemExit(f"unknown domain {d}")
    torch.set_grad_enabled(False)
    t0 = time.time()
    LOCAL.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    seqs = prepare_sequences(args.seq_len, args.domains)
    all_tokens = [int(x) for s in seqs for x in s["tokens"].tolist()]
    all_rows = np.concatenate([s["rows"].reshape(-1) for s in seqs]).astype(np.int64)
    manifest = {
        "event": "phase5_teacher_extraction",
        "seq_len": args.seq_len,
        "domains": args.domains,
        "sequences": len(seqs),
        "positions": len(seqs) * args.seq_len,
        "unique_tokens": len(set(all_tokens)),
        "unique_ple_rows": int(len(np.unique(all_rows))),
        "started_unix": t0,
    }
    print(json.dumps(manifest), flush=True)

    emb = fetch_embedding_rows(all_tokens, workers=min(args.workers, 24))
    cursor = 0
    for s in seqs:
        n = len(s["tokens"])
        s["token_embedding"] = emb[cursor:cursor + n].float()
        cursor += n
    assert cursor == len(all_tokens)

    uniq_rows, inverse = np.unique(all_rows, return_inverse=True)
    uniq_vals = fetch_scattered_rows(uniq_rows, workers=args.workers)
    row_vals = uniq_vals[inverse].reshape(len(seqs), args.seq_len, 16, WIDTH)
    for i, s in enumerate(seqs):
        s["ple_embedding"] = ple_embeddings_from_rows(row_vals[i]).float()

    ck = HfStreamingCheckpoint(REPO, revision=REVISION, cache_dir=CACHE, timeout=60)
    static = load_layer0_static(ck)
    ple_w = load_ple_weights(ck)

    pre = []
    print(json.dumps({"event": "layer0_attention_start", "sequences": len(seqs)}), flush=True)
    for s in seqs:
        p = layer0_attention_and_premlp(s["token_embedding"], static)
        pre.append(p)
        print(json.dumps({"event": "layer0_attention_done", "domain": s["domain"], "split": s["split"]}), flush=True)

    # Determine the exact routed expert union from calibration and validation inputs.
    with torch.no_grad():
        all_mixed = torch.cat([p["mlp_mixed"] for p in pre], dim=0)
        probs = torch.softmax((all_mixed @ static["mlp_static"]["router"].t()).float(), dim=-1)
        _, topi = torch.topk(probs, 8, dim=-1)
        expert_ids = sorted(int(x) for x in torch.unique(topi).tolist())
    print(json.dumps({"event": "router_union", "positions": int(all_mixed.shape[0]), "unique_experts": len(expert_ids), "expert_ids": expert_ids}), flush=True)
    experts = fetch_expert_slices(ck, expert_ids, workers=min(args.workers, 12))

    out_path = Path(args.out) if args.out else LOCAL / f"teacher_activations_s{args.seq_len}_{'all' if len(args.domains) == len(DOMAINS) else 'partial'}.npz"
    arrays = {}
    meta = []
    for i, (s, p) in enumerate(zip(seqs, pre)):
        mlp_out, topi_s, topv_s = moe_forward(p["mlp_mixed"], static["mlp_static"], experts)
        hidden_r = finish_layer0(p, mlp_out)
        key, value, ple_out = ple_forward(s["ple_embedding"], hidden_r, ple_w)
        prefix = f"s{i}"
        arrays[f"{prefix}_tokens"] = s["tokens"].astype(np.int64)
        arrays[f"{prefix}_rows"] = s["rows"].astype(np.int64)
        arrays[f"{prefix}_ple_embedding"] = s["ple_embedding"].numpy().astype(np.float32)
        arrays[f"{prefix}_hidden_r"] = hidden_r.numpy().astype(np.float32)
        arrays[f"{prefix}_key"] = key.numpy().astype(np.float32)
        arrays[f"{prefix}_value"] = value.numpy().astype(np.float32)
        arrays[f"{prefix}_ple_out"] = ple_out.numpy().astype(np.float32)
        arrays[f"{prefix}_router_topi"] = topi_s.numpy().astype(np.int16)
        arrays[f"{prefix}_router_topv"] = topv_s.numpy().astype(np.float32)
        meta.append({
            "index": i,
            "domain": s["domain"],
            "split": s["split"],
            "text_sha256": s["text_sha256"],
            "source_sha256": s["source_sha256"],
            "tokens": int(len(s["tokens"])),
            "unique_rows": int(len(np.unique(s["rows"]))),
        })
        print(json.dumps({"event": "sequence_done", **meta[-1]}), flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **arrays)
    manifest.update({
        "output": str(out_path.relative_to(ROOT) if out_path.is_absolute() and out_path.is_relative_to(ROOT) else out_path),
        "sequences_meta": meta,
        "unique_experts": len(expert_ids),
        "wall_time_s": time.time() - t0,
        "evidence": "MEASURED(real checkpoint weights and rows; bounded partial forward approximation in float32)",
    })
    json_dump(RESULTS / "TEACHER_EXTRACTION_MANIFEST.json", manifest)
    print(json.dumps({"event": "extraction_complete", "wall_time_s": time.time() - t0, "output": str(out_path)}), flush=True)


if __name__ == "__main__":
    main()
