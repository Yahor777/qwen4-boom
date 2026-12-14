#!/usr/bin/env python3
"""Estimate direct-I/O read amplification for H7-style dynamic width selection in q3_K experts.

This is a layout arithmetic/simulation probe. It does not execute the model and does not
claim quality or speed. Random scattered selections are a pessimistic neutral model for
token-dependent top-k indices; contiguous selections are the best-case layout control.
"""
import argparse
import hashlib
import json
import random
import statistics
import struct
from pathlib import Path

QK_K = 256
Q3_K_BLOCK_BYTES = 110  # sizeof(block_q3_K): fp16 scale + 64 + 32 + 12 bytes
GGML_TYPE_Q3_K = 11

TYPE_SIZES = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}

def read_exact(f, n):
    b = f.read(n)
    if len(b) != n:
        raise ValueError('truncated GGUF')
    return b

def read_scalar(f, fmt):
    return struct.unpack(fmt, read_exact(f, struct.calcsize(fmt)))[0]

def read_string(f):
    n = read_scalar(f, '<Q')
    return read_exact(f, n).decode('utf-8')

def skip_value(f, t):
    if t == 8:
        n = read_scalar(f, '<Q')
        f.seek(n, 1)
    elif t == 9:
        et = read_scalar(f, '<I')
        n = read_scalar(f, '<Q')
        if et == 8:
            for _ in range(n):
                sl = read_scalar(f, '<Q')
                f.seek(sl, 1)
        else:
            f.seek(TYPE_SIZES[et] * n, 1)
    else:
        f.seek(TYPE_SIZES[t], 1)

def parse_gguf(path):
    with open(path, 'rb') as f:
        magic, version, n_tensors, n_kv = struct.unpack('<IIQQ', read_exact(f, 24))
        if magic != 0x46554747:
            raise ValueError('not a GGUF file')
        alignment = 32
        for _ in range(n_kv):
            key = read_string(f)
            vt = read_scalar(f, '<I')
            if key == 'general.alignment' and vt == 4:
                alignment = read_scalar(f, '<I')
                continue
            skip_value(f, vt)
        tensors = {}
        for _ in range(n_tensors):
            name = read_string(f)
            nd = read_scalar(f, '<I')
            dims = struct.unpack('<' + 'Q'*nd, read_exact(f, 8*nd))
            typ = read_scalar(f, '<I')
            off = read_scalar(f, '<Q')
            tensors[name] = {'dims': dims, 'type': typ, 'offset': off}
        data_start = (f.tell() + alignment - 1) // alignment * alignment
        return {'version': version, 'alignment': alignment, 'data_start': data_start, 'tensors': tensors}

def align_down(x, a): return x // a * a
def align_up(x, a): return (x + a - 1) // a * a

def merged_len(intervals):
    if not intervals:
        return 0
    intervals = sorted(intervals)
    total = 0
    lo, hi = intervals[0]
    for a, b in intervals[1:]:
        if a <= hi:
            hi = max(hi, b)
        else:
            total += hi - lo
            lo, hi = a, b
    return total + hi - lo

def runs_from_selection(sel):
    sel = sorted(sel)
    if not sel:
        return []
    runs = []
    start = prev = sel[0]
    for x in sel[1:]:
        if x == prev + 1:
            prev = x
        else:
            runs.append((start, prev))
            start = prev = x
    runs.append((start, prev))
    return runs

def physical_gate_up_bytes(base_abs, row_bytes, selected_up_rows, io_align):
    # rows 0..511 are gate and are always needed; rows 512..1023 are up.
    intervals = []
    gate_lo = align_down(base_abs, io_align)
    gate_hi = align_up(base_abs + 512*row_bytes, io_align)
    intervals.append((gate_lo, gate_hi))
    for a, b in runs_from_selection(selected_up_rows):
        lo = align_down(base_abs + (512 + a)*row_bytes, io_align)
        hi = align_up(base_abs + (512 + b + 1)*row_bytes, io_align)
        intervals.append((lo, hi))
    return merged_len(intervals)

def summarize(vals):
    return {
        'mean': statistics.mean(vals),
        'min': min(vals),
        'max': max(vals),
        'p50': statistics.median(vals),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('--layer', type=int, default=10)
    ap.add_argument('--io-align', type=int, default=4096)
    ap.add_argument('--trials', type=int, default=256)
    ap.add_argument('--seed', type=int, default=20261212)
    ap.add_argument('--model-sha256', default=None)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()

    meta = parse_gguf(args.model)
    prefix = f'blk.{args.layer}.ffn'
    gu = meta['tensors'][prefix + '_gate_up_exps.weight']
    dn = meta['tensors'][prefix + '_down_exps.weight']
    if gu['type'] != GGML_TYPE_Q3_K or dn['type'] != GGML_TYPE_Q3_K:
        raise ValueError('expected q3_K fused expert tensors')

    in_gu, out_gu, n_experts = gu['dims']
    in_dn, out_dn, n_experts_dn = dn['dims']
    if (in_gu, out_gu, in_dn, out_dn, n_experts_dn) != (2048, 1024, 512, 2048, n_experts):
        raise ValueError(f'unexpected qwen4exp expert shapes: gate_up={gu["dims"]} down={dn["dims"]}')

    gu_row_bytes = (in_gu // QK_K) * Q3_K_BLOCK_BYTES
    dn_row_bytes = (in_dn // QK_K) * Q3_K_BLOCK_BYTES
    gu_expert_bytes = gu_row_bytes * out_gu
    dn_expert_bytes = dn_row_bytes * out_dn
    full_pair = gu_expert_bytes + dn_expert_bytes
    gate_bytes = gu_row_bytes * 512
    gu_base_abs = meta['data_start'] + gu['offset']
    dn_base_abs = meta['data_start'] + dn['offset']

    result = {
        'schema': 'qwen4boom.h7-q3k-directio-layout.v1',
        'status': 'LAYOUT_ARITHMETIC_AND_SELECTION_SIMULATION_NOT_RUNTIME_OR_QUALITY_PROOF',
        'model': str(Path(args.model)),
        'model_sha256': args.model_sha256,
        'layer': args.layer,
        'tensor_metadata': {
            'gate_up': {'dims': gu['dims'], 'type': gu['type'], 'gguf_offset': gu['offset'], 'absolute_offset': gu_base_abs},
            'down': {'dims': dn['dims'], 'type': dn['type'], 'gguf_offset': dn['offset'], 'absolute_offset': dn_base_abs},
        },
        'layout_constants': {
            'qk_k': QK_K,
            'q3k_block_bytes': Q3_K_BLOCK_BYTES,
            'gate_up_row_bytes': gu_row_bytes,
            'down_row_bytes': dn_row_bytes,
            'gate_up_expert_bytes': gu_expert_bytes,
            'down_expert_bytes': dn_expert_bytes,
            'full_expert_pair_bytes': full_pair,
            'io_alignment_bytes': args.io_align,
        },
        'assumptions': [
            'gate rows 0..511 are always read; dynamic selection applies only to up rows 512..1023',
            'contiguous selected up rows are merged before direct-I/O alignment',
            'q3_K down rows pack two 256-input-column blocks per row, so H7 column selection does not give contiguous skippable traffic in the current layout',
            'random scattered top-k is a neutral simulation because tokenwise H7 index sets are not distributed in the integrated artifacts',
        ],
        'scenarios': {},
    }

    for k in (256, 320, 384, 448):
        rng = random.Random(args.seed + k)
        random_ratios = []
        random_bytes = []
        random_run_counts = []
        contiguous_bytes = None
        for trial in range(args.trials):
            sel = sorted(rng.sample(range(512), k))
            random_run_counts.append(len(runs_from_selection(sel)))
            phys_gu = physical_gate_up_bytes(gu_base_abs, gu_row_bytes, sel, args.io_align)
            phys = phys_gu + dn_expert_bytes
            random_bytes.append(phys)
            random_ratios.append(phys / full_pair)
            if trial == 0:
                contiguous = list(range(k))
                contiguous_bytes = physical_gate_up_bytes(gu_base_abs, gu_row_bytes, contiguous, args.io_align) + dn_expert_bytes
        logical_current_no_down_saving = gate_bytes + k*gu_row_bytes + dn_expert_bytes
        logical_ideal_all_parts = gate_bytes + k*gu_row_bytes + dn_expert_bytes*k/512
        result['scenarios'][str(k)] = {
            'selected_fraction_of_intermediate_channels': k/512,
            'full_expert_pair_bytes': full_pair,
            'logical_bytes_if_down_columns_were_free': logical_ideal_all_parts,
            'logical_ratio_if_down_columns_were_free': logical_ideal_all_parts/full_pair,
            'logical_bytes_current_down_layout': logical_current_no_down_saving,
            'logical_ratio_current_down_layout': logical_current_no_down_saving/full_pair,
            'random_selection_physical_bytes': summarize(random_bytes),
            'random_selection_physical_ratio_mean': statistics.mean(random_ratios),
            'random_selection_run_count': summarize(random_run_counts),
            'best_case_contiguous_selection_physical_bytes': contiguous_bytes,
            'best_case_contiguous_selection_physical_ratio': contiguous_bytes/full_pair,
        }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'output': str(out), 'sha256': hashlib.sha256(out.read_bytes()).hexdigest()}, indent=2))

if __name__ == '__main__':
    main()
