#!/usr/bin/env python3
"""Duplicate fused gate_up expert imatrix entries under separate gate/up tensor names."""
import argparse
import mmap
import os
import struct

from make_hybrid_ple_gguf import QT, align, parse, ser_tensor_info, copy_chunks

SUFFIXES = ('.in_sum2', '.counts', '.in_sum', '.stats')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('input')
    ap.add_argument('output')
    args = ap.parse_args()
    ver, nt, nk, ms, me, alignment, tensors, data_start = parse(args.input)
    expanded = []
    n_split = 0
    for t in sorted(tensors, key=lambda x: x['offset']):
        matched = False
        for suffix in SUFFIXES:
            stem = '.ffn_gate_up_exps.weight' + suffix
            if t['name'].endswith(stem):
                base = t['name'][:-len(stem)]
                for kind in ('gate', 'up'):
                    ntens = dict(t)
                    ntens['name'] = base + f'.ffn_{kind}_exps.weight' + suffix
                    ntens['source_name'] = t['name']
                    expanded.append(ntens)
                n_split += 1
                matched = True
                break
        if not matched:
            ntens = dict(t)
            ntens['source_name'] = t['name']
            expanded.append(ntens)
    if n_split == 0:
        raise RuntimeError('no fused gate_up imatrix entries found')
    rel = 0
    for t in expanded:
        rel = align(rel, alignment)
        t['new_offset'] = rel
        rel += t['bytes']
    by_name = {t['name']: t for t in tensors}
    src_file = open(args.input, 'rb')
    src = mmap.mmap(src_file.fileno(), 0, access=mmap.ACCESS_COPY)
    with open(args.output + '.tmp', 'xb') as dst:
        dst.write(b'GGUF')
        dst.write(struct.pack('<IQQ', ver, nt + n_split, nk))
        copy_chunks(dst, src, me - ms, ms)
        for t in expanded:
            dst.write(ser_tensor_info(t))
        pad = align(dst.tell(), alignment) - dst.tell()
        if pad:
            dst.write(b'\0' * pad)
        cur = 0
        for t in expanded:
            pad = t['new_offset'] - cur
            if pad:
                dst.write(b'\0' * pad)
                cur += pad
            source = by_name[t['source_name']]
            copy_chunks(dst, src, t['bytes'], data_start + source['offset'])
            cur += t['bytes']
        final_pad = align(cur, alignment) - cur
        if final_pad:
            dst.write(b'\0' * final_pad)
    os.replace(args.output + '.tmp', args.output)
    print({'output': args.output, 'size': os.path.getsize(args.output), 'input_tensors': nt, 'output_tensors': nt + n_split, 'split_entries': n_split})


if __name__ == '__main__':
    main()
