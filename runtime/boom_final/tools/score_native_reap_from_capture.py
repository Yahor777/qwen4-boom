#!/usr/bin/env python3
"""Compute TableFree-native REAP-style expert scores from runtime captures.

This intentionally uses the student/runtime-distribution capture files: expert
inputs come from x_blk_<layer>_ffn_gate_exps_weight.bin, while expert ids and
router logits come from the same positions.  For each expert the score is the
mean over tokens routed to that expert of:

    renormalized_top8_router_weight * ||expert_output(x)||_2

The output ranking is native to the exact base GGUF being scored.  Public REAP
selections computed on the original PLE model must not be assumed valid for a
TableFree-distilled base.
"""

import argparse
import json
import os
import struct
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from devin2_parse_capture import parse_xfile
import gguf


def parse_logits(path):
    arrs = []
    raw = open(path, 'rb').read()
    pos = 0
    while pos + 64 <= len(raw):
        nexp, ntok = struct.unpack_from('<2q', raw, pos)
        need = ntok * nexp * 4
        body = raw[pos + 64:pos + 64 + need]
        if len(body) < need:
            break
        arrs.append(np.frombuffer(body, dtype=np.float32).reshape(ntok, nexp).copy())
        pos += 64 + need
    return np.concatenate(arrs)


def expert_out(x, gate, up, down):
    hg = x @ gate.T
    hu = x @ up.T
    h = hg / (1.0 + np.exp(-hg)) * hu
    return h @ down.T


def load_tensor(reader, name):
    for tensor in reader.tensors:
        if tensor.name == name:
            return gguf.dequantize(tensor.data, tensor.tensor_type).astype(np.float32)
    raise KeyError(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--capture-dir', required=True)
    ap.add_argument('--layer', type=int, required=True)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()

    t0 = time.time()
    xfile = os.path.join(args.capture_dir, f'x_blk_{args.layer}_ffn_gate_exps_weight.bin')
    lgfile = os.path.join(args.capture_dir, f't_ffn_moe_logits-{args.layer}.bin')

    rows = []
    ids = []
    for xrows, idrows, typ, ne0, nids in parse_xfile(xfile):
        rows.extend(xrows)
        ids.extend(idrows)
    x = np.stack(rows).astype(np.float32)
    ids = np.stack(ids)
    logits = parse_logits(lgfile)
    ntok = min(len(x), len(logits))
    x = x[:ntok]
    ids = ids[:ntok]
    logits = logits[:ntok]

    # Renormalize the original top-8 routing distribution exactly as the
    # teacher mixture does.  Scores are conditional on an expert being routed.
    topw = np.zeros_like(ids, dtype=np.float32)
    for i in range(ntok):
        lg8 = logits[i][ids[i]]
        e = np.exp(lg8 - lg8.max())
        topw[i] = e / e.sum()

    reader = gguf.GGUFReader(args.model)
    gate = np.ascontiguousarray(load_tensor(reader, f'blk.{args.layer}.ffn_gate_exps.weight'))
    up = np.ascontiguousarray(load_tensor(reader, f'blk.{args.layer}.ffn_up_exps.weight'))
    down = np.ascontiguousarray(load_tensor(reader, f'blk.{args.layer}.ffn_down_exps.weight'))

    nexperts = gate.shape[0]
    score_sum = np.zeros(nexperts, dtype=np.float64)
    routed_count = np.zeros(nexperts, dtype=np.int64)

    # Compute each expert once across all top-8 slots.  The per-expert loops in
    # the original proof-of-fit repeated this work once per slot.
    flat_tokens, flat_slots = np.where(ids >= 0)
    order = np.argsort(ids[flat_tokens, flat_slots], kind='stable')
    flat_tokens = flat_tokens[order]
    flat_slots = flat_slots[order]
    flat_experts = ids[flat_tokens, flat_slots]

    start = 0
    while start < len(flat_experts):
        expert = int(flat_experts[start])
        end = start + 1
        while end < len(flat_experts) and int(flat_experts[end]) == expert:
            end += 1
        tok = flat_tokens[start:end]
        slot = flat_slots[start:end]
        out = expert_out(x[tok], gate[expert], up[expert], down[expert])
        norms = np.linalg.norm(out, axis=1)
        score_sum[expert] += float(np.sum(topw[tok, slot] * norms))
        routed_count[expert] += len(tok)
        start = end

    valid = routed_count > 0
    mean_score = np.zeros(nexperts, dtype=np.float64)
    mean_score[valid] = score_sum[valid] / routed_count[valid]
    ranking = np.argsort(-mean_score).astype(int).tolist()

    result = {
        'schema': 'qwen4boom.native-reap-score.v1',
        'model': os.path.abspath(args.model),
        'capture_dir': os.path.abspath(args.capture_dir),
        'layer': args.layer,
        'tokens': int(ntok),
        'formula': 'mean over routed tokens of renormalized top8 router weight * L2(expert_output)',
        'score_sum': score_sum.tolist(),
        'routed_count': routed_count.tolist(),
        'mean_score': mean_score.tolist(),
        'ranking_desc': ranking,
        'elapsed_s': time.time() - t0,
    }
    with open(args.output, 'w') as f:
        json.dump(result, f, indent=1)
        f.write('\n')
    print(json.dumps({
        'layer': args.layer,
        'tokens': int(ntok),
        'routed_experts': int(valid.sum()),
        'top16': ranking[:16],
        'elapsed_s': round(time.time() - t0, 3),
        'output': args.output,
    }))


if __name__ == '__main__':
    main()
