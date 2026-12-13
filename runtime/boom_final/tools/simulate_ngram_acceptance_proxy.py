#!/usr/bin/env python3
import argparse
import hashlib
import json
import struct

import numpy as np


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def qlog_tokens(path):
    with open(path, "rb") as f:
        if f.read(8) != b"_logits_":
            raise ValueError("bad qlog magic")
        n_ctx = struct.unpack("<i", f.read(4))[0]
        n_vocab = struct.unpack("<i", f.read(4))[0]
        n_chunk = struct.unpack("<i", f.read(4))[0]
        tokens = np.frombuffer(f.read(4 * n_chunk * n_ctx), dtype="<i4").copy().reshape(n_chunk, n_ctx)
    return tokens, n_ctx, n_vocab


def draft(history, sampled, size_n, size_m):
    cur_len = len(history)
    if cur_len <= size_n + size_m + 1:
        return []
    pattern = list(history[cur_len - size_n + 1:cur_len]) + [sampled]
    match_pos = 0
    for j in range(cur_len - size_n - 1, 0, -1):
        if list(history[j:j + size_n]) == pattern:
            match_pos = j
            break
    if match_pos == 0:
        return []
    copy_max = min(size_m, cur_len - (match_pos + size_n))
    if copy_max < size_n:
        return []
    return list(history[match_pos + size_n:match_pos + size_n + copy_max])


def simulate(seq, size_n, size_m, start):
    pos = start
    rounds = 0
    progress = 0
    accepted_draft = 0
    drafted = 0
    hit_rounds = 0
    lengths = []
    while pos + 1 < len(seq):
        history = seq[:pos]
        sampled = int(seq[pos])
        candidate = draft(history, sampled, size_n, size_m)
        if not candidate:
            advance = 1
        else:
            hit_rounds += 1
            drafted += len(candidate)
            accepted = 0
            while accepted < len(candidate) and pos + 1 + accepted < len(seq) and int(seq[pos + 1 + accepted]) == candidate[accepted]:
                accepted += 1
            accepted_draft += accepted
            advance = 1 + accepted
        pos += advance
        rounds += 1
        progress += advance
        lengths.append(advance)
    return {
        "rounds": rounds,
        "progress": progress,
        "mean_outputs_per_verify": progress / max(1, rounds),
        "hit_round_fraction": hit_rounds / max(1, rounds),
        "mean_draft_len_when_hit": drafted / max(1, hit_rounds),
        "draft_token_accept_rate": accepted_draft / max(1, drafted),
        "mean_accepted_draft_per_round": accepted_draft / max(1, rounds),
        "progress_len_distribution": {str(k): lengths.count(k) for k in sorted(set(lengths))},
    }


def aggregate(rows):
    out = {
        "rounds": sum(row["rounds"] for row in rows),
        "progress": sum(row["progress"] for row in rows),
    }
    for key in ["mean_outputs_per_verify", "hit_round_fraction", "mean_draft_len_when_hit", "draft_token_accept_rate", "mean_accepted_draft_per_round"]:
        out[key] = float(np.mean([row[key] for row in rows]))
        out[key + "_std_chunks"] = float(np.std([row[key] for row in rows], ddof=1)) if len(rows) > 1 else 0.0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-qlog", required=True)
    ap.add_argument("--heldout-qlog", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-chunks", type=int, default=20)
    args = ap.parse_args()

    result = {
        "schema": "qwen4boom.ngram-acceptance-proxy.v1",
        "date": "2026-12-13",
        "worker": "coordinator-b65086",
        "status": "NATURAL_TEXT_TEACHER_FORCED_PROXY_NOT_ACTUAL_GENERATED_OUTPUT_OR_RUNTIME_PROOF",
        "method": "Offline exact common_ngram_simple_draft-shaped replay over qlog token chunks. At each position the actual next document tokens are treated as if they were greedy model continuations; a verification round advances one corrected token plus the longest accepted draft prefix. This omits draft reuse, server batching details, checkpoint/replay cost, and the difference between natural text and model-generated text.",
        "inputs": {},
        "results": {},
    }
    for name, path in [("train", args.train_qlog), ("heldout", args.heldout_qlog)]:
        tokens, n_ctx, n_vocab = qlog_tokens(path)
        rows = {}
        for size_n in [1, 2, 3, 4, 6, 8, 12]:
            for size_m in [1, 2, 3, 4, 8, 16, 48]:
                if size_m < size_n:
                    continue
                vals = [simulate(seq, size_n, size_m, n_ctx // 2) for seq in tokens[:args.max_chunks]]
                rows[f"n{size_n}_m{size_m}"] = aggregate(vals)
        result["inputs"][name] = {"path": path, "sha256": sha256_file(path), "n_ctx": n_ctx, "n_vocab": n_vocab, "n_chunks": int(tokens.shape[0]), "chunks_simulated": min(args.max_chunks, int(tokens.shape[0]))}
        result["results"][name] = rows

    train_small = result["results"]["train"]["n1_m1"]["mean_outputs_per_verify"]
    heldout_small = result["results"]["heldout"]["n1_m1"]["mean_outputs_per_verify"]
    result["key_findings"] = [
        f"Owner-compatible tiny-draft upside is modest in this proxy: n1/m1 mean outputs per verification {heldout_small:.3f} heldout versus {train_small:.3f} train, before rollback/checkpoint and extra expert-scan costs.",
        "Long drafts can look better on repetitive train text, but heldout gains are much smaller; ngram acceptance is corpus- and repetition-sensitive.",
        "This proxy cannot validate speculative decoding. It motivates exact bitwise rollback validation and real generated-output acceptance measurement before any speed claim.",
    ]
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
