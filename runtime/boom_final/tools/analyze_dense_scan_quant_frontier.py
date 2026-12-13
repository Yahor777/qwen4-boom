#!/usr/bin/env python3
"""Static per-token dense-scan byte ledger and conservative quantization byte deltas."""
import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

# ggml block/type sizes for relevant types, bytes per element exact rational numerator/denominator.
TYPE_SIZE = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 8: (32, 34),
    10: (256, 82), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210),
    20: (32, 18), 30: (1, 2),
}
TYPE_NAME = {0:'F32',1:'F16',2:'Q4_0',8:'Q8_0',10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',20:'IQ4_NL',30:'BF16'}
Q3K, Q4K, Q8_0 = 11, 12, 8

def nbytes(tt, dims):
    bs, ts = TYPE_SIZE[tt]
    ne = 1
    for d in dims: ne *= int(d)
    if ne % bs: raise ValueError(f'elements {ne} not divisible by block {bs}')
    return ne//bs*ts

def group_name(name):
    pats = [
        ('attn_qkv_gate', r'blk\.\d+\.attn_qkv_gate\.weight$'),
        ('ssm_out', r'blk\.\d+\.ssm_out\.weight$'),
        ('attn_q', r'blk\.\d+\.attn_q\.weight$'),
        ('attn_k', r'blk\.\d+\.attn_k\.weight$'),
        ('attn_v', r'blk\.\d+\.attn_v\.weight$'),
        ('attn_output', r'blk\.\d+\.attn_output\.weight$'),
        ('hc_attn_up', r'blk\.\d+\.hc_attn_up\.weight$'),
        ('hc_ffn_up', r'blk\.\d+\.hc_ffn_up\.weight$'),
        ('hc_inject', r'blk\.\d+\.hc_(attn|ffn)_down_inject\.weight$'),
        ('shared_expert', r'blk\.\d+\.ffn_(gate|up|down)_shexp\.weight$'),
        ('router', r'blk\.\d+\.ffn_gate_inp\.weight$'),
        ('output_head', r'output\.weight$'),
    ]
    for group, pat in pats:
        if re.search(pat, name): return group
    return None

def load_tensors(path):
    sys.path.insert(0, '/home/ubuntu/.local/lib/python3.12/site-packages')
    import gguf
    r = gguf.GGUFReader(path)
    return [{'name':t.name, 'type':int(t.tensor_type), 'dims':[int(x) for x in t.shape]} for t in r.tensors]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('gguf')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    tensors = load_tensors(args.gguf)
    groups = defaultdict(lambda: {'tensors':0, 'bytes_per_token':0, 'types':defaultdict(int), 'elements':0})
    for t in tensors:
        gname = group_name(t['name'])
        if not gname: continue
        tt = t['type']
        nb = nbytes(tt, t['dims'])
        g = groups[gname]
        g['tensors'] += 1
        g['bytes_per_token'] += nb
        g['types'][TYPE_NAME.get(tt, str(tt))] += nb
        g['elements'] += int(t['dims'][0])*int(t['dims'][1])
    rows = []
    for name, g in sorted(groups.items(), key=lambda kv: -kv[1]['bytes_per_token']):
        elems = g['elements']
        def cost(tt):
            bs, ts = TYPE_SIZE[tt]
            return elems//bs*ts if elems % bs == 0 else None
        row = {
            'group': name,
            'tensors': g['tensors'],
            'bytes_per_token': g['bytes_per_token'],
            'mb_per_token': g['bytes_per_token']/1e6,
            'types': dict(g['types']),
            'counterfactual_bytes_per_token': {},
            'counterfactual_savings_bytes_per_token': {},
        }
        for label, tt in [('q3k', Q3K), ('q4k', Q4K), ('q8_0', Q8_0)]:
            c = cost(tt)
            if c is not None:
                row['counterfactual_bytes_per_token'][label] = c
                row['counterfactual_savings_bytes_per_token'][label] = g['bytes_per_token'] - c
        rows.append(row)
    out = {
        'schema': 'qwen4boom.dense-scan-quant-frontier.v1',
        'status': 'STATIC_BYTE_LEDGER_ONLY_NOT_QUALITY_OR_RUNTIME_PROOF',
        'created_epoch': time.time(),
        'gguf': args.gguf,
        'method': 'bytes/token assumes every listed dense/output/router/shared-expert matrix is scanned once per decoded token. Token embedding row lookup and routed expert/MTP/PLE sparse traffic are excluded. Counterfactuals use exact ggml type byte arithmetic and do not assert kernel support or quality.',
        'total_listed_bytes_per_token': sum(r['bytes_per_token'] for r in rows),
        'groups': rows,
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({'status': out['status'], 'output': str(path)}, indent=2))

if __name__ == '__main__':
    main()
