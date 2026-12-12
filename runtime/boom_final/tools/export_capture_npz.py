#!/usr/bin/env python3
"""Export aligned result_norm hidden states and compressed logits from a capture smoke run."""

import argparse
import hashlib
import json
import os
import struct
import sys
import time

import numpy as np

from inspect_qcap import iter_qcap, sha256_file


def parse_qlog(path):
    with open(path, "rb") as f:
        magic = f.read(8)
        if magic != b"_logits_":
            raise ValueError(f"bad logits magic {magic!r}")
        n_ctx = struct.unpack("<i", f.read(4))[0]
        n_vocab = struct.unpack("<i", f.read(4))[0]
        n_chunk = struct.unpack("<i", f.read(4))[0]
        tokens = np.frombuffer(f.read(4 * n_chunk * n_ctx), dtype="<i4").copy()
        nv = 2 * ((n_vocab + 1) // 2) + 4
        raw = np.frombuffer(f.read(), dtype="<u2")
    row_bytes = nv * 2
    if raw.nbytes % row_bytes:
        raise ValueError(f"trailing bytes in logits file: {raw.nbytes % row_bytes}")
    rows = raw.reshape(-1, nv)
    scale_min = rows[:, :4].copy().view("<f4")
    scales = scale_min[:, 0].astype(np.float32)
    mins = scale_min[:, 1].astype(np.float32)
    q = rows[:, 4:4 + n_vocab].astype(np.float32)
    logprobs = q * scales[:, None] + mins[:, None]
    return {
        "n_ctx": n_ctx,
        "n_vocab": n_vocab,
        "n_chunk": n_chunk,
        "tokens": tokens,
        "logprobs": logprobs,
        "rows_per_chunk": n_ctx - 1 - n_ctx // 2,
    }


def load_result_norm(path):
    records = list(iter_qcap(path))
    if not records:
        raise ValueError("no result_norm records")
    rec = max(records, key=lambda r: r["array"].size)
    a = rec["array"].squeeze()
    if a.ndim == 1:
        a = a[None, :]
    if a.ndim != 2:
        raise ValueError(f"unexpected result_norm shape {a.shape}")
    # qcap payload is ne0-fastest; after squeeze rows are tokens/outputs.
    return a, records


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--qcap", required=True)
    ap.add_argument("--qlog", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json-out")
    args = ap.parse_args(argv)

    hidden, hidden_records = load_result_norm(args.qcap)
    parsed = parse_qlog(args.qlog)
    n_ctx = parsed["n_ctx"]
    first = n_ctx // 2
    rows_per_chunk = parsed["rows_per_chunk"]
    lp = parsed["logprobs"]
    if lp.shape[0] % rows_per_chunk:
        raise ValueError(f"decoded logit rows {lp.shape[0]} do not divide rows_per_chunk {rows_per_chunk}")
    n_chunks = lp.shape[0] // rows_per_chunk
    hidden_rows_needed = n_chunks * (rows_per_chunk + 1)
    if hidden.shape[0] < hidden_rows_needed:
        raise ValueError(f"hidden rows {hidden.shape[0]} smaller than expected output rows {hidden_rows_needed}")

    # Keep rows 0..rows_per_chunk-1 of each output block. The final output row in
    # each block has no within-chunk target and is therefore not present in qlog.
    blocks = []
    for c in range(n_chunks):
        off = c * (rows_per_chunk + 1)
        blocks.append(hidden[off:off + rows_per_chunk])
    hidden_aligned = np.concatenate(blocks, axis=0)

    token_start = []
    token_target = []
    for c in range(n_chunks):
        base = c * n_ctx + first
        token_start.append(parsed["tokens"][base:base + rows_per_chunk])
        token_target.append(parsed["tokens"][base + 1:base + rows_per_chunk + 1])
    token_input = np.concatenate(token_start).astype(np.int32)
    token_target = np.concatenate(token_target).astype(np.int32)
    target_lp = lp[np.arange(lp.shape[0]), token_target]
    nll = -float(target_lp.mean())
    ppl = float(np.exp(nll))

    meta = {
        "schema": "qwen4boom.aligned-capture-export.v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "qcap": {"path": args.qcap, "sha256": sha256_file(args.qcap), "record_count": len(hidden_records)},
        "qlog": {"path": args.qlog, "sha256": sha256_file(args.qlog)},
        "n_ctx": n_ctx,
        "first_output_position": first,
        "rows_per_chunk": rows_per_chunk,
        "decoded_rows": int(lp.shape[0]),
        "n_vocab": int(lp.shape[1]),
        "hidden_shape": list(hidden_aligned.shape),
        "target_mean_nll": nll,
        "target_ppl_from_quantized_logits": ppl,
        "alignment_note": "hidden row k predicts token_target[k]; final output row of each model batch is dropped because qlog stores loss rows only",
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(
        args.out,
        hidden=hidden_aligned.astype(np.float32),
        logprobs=lp.astype(np.float32),
        token_input=token_input,
        token_target=token_target,
        target_logprob=target_lp.astype(np.float32),
    )
    meta["out"] = args.out
    meta["out_sha256"] = sha256_file(args.out)
    text = json.dumps(meta, indent=2)
    if args.json_out:
        with open(args.json_out, "w") as f:
            f.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
