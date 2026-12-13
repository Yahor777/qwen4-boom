#!/usr/bin/env python3
"""Score saved llama-perplexity logprobs on synthetic needle answer digits."""
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

ANSWER_TOKEN = 15666
COLON_TOKEN = 25
SPACE_TOKEN = 220
PERIOD_TOKEN = 13


def read_file(path):
    data = Path(path).read_bytes()
    if data[:8] != b'_logits_':
        raise ValueError('bad logits magic')
    n_ctx = struct.unpack_from('<I', data, 8)[0]
    n_vocab, n_chunk = struct.unpack_from('<ii', data, 12)
    nv = 2*((n_vocab + 1)//2) + 4
    row_bytes = nv*2
    tok_off = 20
    tokens = np.frombuffer(data[tok_off:tok_off + n_chunk*n_ctx*4], dtype=np.int32).copy()
    off = tok_off + n_chunk*n_ctx*4
    rows = []
    # chunks are independent; only the second half of every chunk is stored
    nrows = n_ctx - 1 - n_ctx//2
    expected = off + n_chunk*nrows*row_bytes
    if len(data) != expected:
        raise ValueError(f'logits size mismatch: got {len(data)}, expected {expected}, n_ctx={n_ctx} vocab={n_vocab} chunks={n_chunk}')
    first = n_ctx//2
    abs_positions = []
    for chunk in range(n_chunk):
        for r in range(nrows):
            pos = chunk*n_ctx + first + r
            abs_positions.append(pos)
            rows.append(data[off:off + row_bytes])
            off += row_bytes
    return n_ctx, n_vocab, n_chunk, tokens, abs_positions, rows


def row_logprob(row, token):
    scale, min_log_prob = struct.unpack_from('<ff', row, 0)
    q = struct.unpack_from('<H', row, 8 + token*2)[0]
    return float(min_log_prob + q*scale), int(q)


def score(path):
    n_ctx, n_vocab, n_chunk, tokens, positions, rows = read_file(path)
    pos_to_row = {p: i for i, p in enumerate(positions)}
    targets = []
    for i, tok in enumerate(tokens):
        if tok != ANSWER_TOKEN:
            continue
        if i + 10 >= len(tokens):
            continue
        if tokens[i + 1] != COLON_TOKEN or tokens[i + 2] != SPACE_TOKEN:
            continue
        digit_positions = []
        j = i + 3
        while j < len(tokens) and tokens[j] != PERIOD_TOKEN:
            digit_positions.append(j)
            j += 1
        if not digit_positions or tokens[j] != PERIOD_TOKEN:
            continue
        vals = []
        missing = []
        for p in digit_positions:
            ri = pos_to_row.get(p - 1)
            if ri is None:
                missing.append(p)
                continue
            lp, q = row_logprob(rows[ri], int(tokens[p]))
            vals.append({'token_position': p, 'token': int(tokens[p]), 'logprob': lp, 'quantized_index': q})
        if vals:
            targets.append({'answer_token_position': i, 'digits': vals, 'missing_count': len(missing), 'mean_nll': -sum(x['logprob'] for x in vals)/len(vals)})
    if not targets:
        raise ValueError('no scored answer targets in stored context half')
    alln = [d['logprob'] for t in targets for d in t['digits']]
    correct_digit = sum(1 for t in targets for d in t['digits'] if d['quantized_index'] > 0)
    return {
        'schema': 'qwen4boom.needle-copy-logprob-score.v1',
        'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'input': path,
        'n_ctx': n_ctx,
        'n_vocab': n_vocab,
        'n_chunk': n_chunk,
        'answers_scored': len(targets),
        'digit_positions_scored': len(alln),
        'mean_answer_digit_nll': float(-sum(alln)/len(alln)),
        'mean_answer_digit_logprob': float(sum(alln)/len(alln)),
        'answer_digit_nll_by_answer': [{'answer_token_position': t['answer_token_position'], 'mean_nll': t['mean_nll'], 'missing_count': t['missing_count']} for t in targets],
        'boundary': 'quantized uint16 logprob representation; q=0 is a floor approximation, sufficient for large retrieval differences but not exact small-delta quality proof',
    }


if __name__ == '__main__':
    out = score(sys.argv[1])
    if len(sys.argv) > 2:
        Path(sys.argv[2]).parent.mkdir(parents=True, exist_ok=True)
        Path(sys.argv[2]).write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({k: out[k] for k in ['answers_scored', 'digit_positions_scored', 'mean_answer_digit_nll']}, sort_keys=True))
