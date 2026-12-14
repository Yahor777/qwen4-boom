#!/usr/bin/env python3
"""Copy a qwen4exp GGUF while keeping a selected subset of transformer layers.

Selected layer tensors are renumbered contiguously and layer-indexed metadata is
rewritten consistently.  The source GGUF is never modified.  The output is an
experimental derivative substrate, not a quality candidate by construction.
"""
import argparse
import mmap
import os
import struct

from make_hybrid_ple_gguf import align, parse, ser_string, ser_tensor_info, copy_chunks


def patch_layer_metadata(src, ms, me, selected):
    raw = src[ms:me]
    scalar_sizes = {0:1, 1:1, 2:2, 3:2, 4:4, 5:4, 6:4, 7:1, 10:8, 11:8, 12:8}
    out = bytearray()
    last = 0
    pos = 0
    old_to_new = {old: new for new, old in enumerate(selected)}

    def u32at(p): return struct.unpack_from('<I', raw, p)[0]
    def u64at(p): return struct.unpack_from('<Q', raw, p)[0]
    def skip_value(t, p):
        if t in scalar_sizes:
            return p + scalar_sizes[t]
        if t == 8:
            n = u64at(p)
            return p + 8 + n
        if t == 9:
            et = u32at(p)
            n = u64at(p + 4)
            q = p + 12
            if et == 8:
                for _ in range(n):
                    ln = u64at(q)
                    q += 8 + ln
                return q
            if et not in scalar_sizes:
                raise RuntimeError(f'unsupported array element type {et}')
            return q + scalar_sizes[et] * n
        raise RuntimeError(f'unsupported metadata type {t}')

    def selected_array_bytes(vpos, et, n):
        esz = scalar_sizes[et]
        if n != 40:
            raise RuntimeError(f'expected layer array length 40, got {n}')
        base = vpos + 12
        return b''.join(raw[base + old * esz:base + (old + 1) * esz] for old in selected)

    while pos < len(raw):
        start = pos
        klen = u64at(pos)
        pos += 8
        key = raw[pos:pos + klen].decode()
        pos += klen
        typ = u32at(pos)
        pos += 4
        vpos = pos
        end = skip_value(typ, vpos)
        replacement = None
        if key == 'qwen4exp.block_count' and typ == 4:
            replacement = ser_string(key) + struct.pack('<II', typ, len(selected))
        elif key in ('qwen4exp.attention.recurrent_layers', 'qwen4exp.attention.compress_ratios') and typ == 9:
            et = u32at(vpos)
            n = u64at(vpos + 4)
            vals = selected_array_bytes(vpos, et, n)
            replacement = ser_string(key) + struct.pack('<IIQ', typ, et, len(selected)) + vals
        elif key == 'qwen4exp.ple.layers' and typ == 9:
            et = u32at(vpos)
            n = u64at(vpos + 4)
            if n != 1 or et not in (4, 5):
                raise RuntimeError(f'unsupported qwen4exp.ple.layers type/length {et}/{n}')
            old_layer = u32at(vpos + 12)
            if old_layer not in old_to_new:
                raise RuntimeError(f'selected layers do not include required PLE layer {old_layer}')
            vals = struct.pack('<I', old_to_new[old_layer])
            replacement = ser_string(key) + struct.pack('<IIQ', typ, et, 1) + vals
        if replacement is not None:
            out += raw[last:start]
            out += replacement
            last = end
        pos = end
    out += raw[last:]
    return bytes(out)


def parse_selection(text):
    if text.startswith('prefix:'):
        n = int(text.split(':', 1)[1])
        return list(range(n))
    selected = [int(x) for x in text.split(',') if x.strip()]
    if not selected or len(set(selected)) != len(selected):
        raise RuntimeError('selection must be non-empty and unique')
    if selected != sorted(selected):
        raise RuntimeError('selection must be sorted to preserve teacher depth order')
    if min(selected) < 0 or max(selected) >= 40:
        raise RuntimeError('selection layers must be in 0..39')
    return selected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('input')
    ap.add_argument('output')
    ap.add_argument('--select', required=True, help='comma-separated sorted teacher layers, or prefix:N')
    args = ap.parse_args()
    selected = parse_selection(args.select)

    ver, nt, nk, ms, me, alignment, tensors, data_start = parse(args.input)
    selected_set = set(selected)
    old_to_new = {old: new for new, old in enumerate(selected)}

    def keep_tensor(t):
        name = t['name']
        if not name.startswith('blk.'):
            return True
        try:
            layer = int(name.split('.', 2)[1])
        except Exception:
            raise RuntimeError(f'unexpected layer tensor name {name}')
        return layer in selected_set

    ordered = []
    for t in sorted((t for t in tensors if keep_tensor(t)), key=lambda t: t['offset']):
        t = dict(t)
        if t['name'].startswith('blk.'):
            parts = t['name'].split('.', 2)
            old = int(parts[1])
            t['source_layer'] = old
            t['name'] = f'blk.{old_to_new[old]}.{parts[2]}'
        ordered.append(t)
    removed = nt - len(ordered)
    if removed == 0:
        raise RuntimeError('no layer tensors would be removed')
    names = [t['name'] for t in ordered]
    if len(names) != len(set(names)):
        raise RuntimeError('renumbering produced duplicate tensor names')

    rel = 0
    for t in ordered:
        rel = align(rel, alignment)
        t['new_offset'] = rel
        rel += t['bytes']

    src_file = open(args.input, 'rb')
    src = mmap.mmap(src_file.fileno(), 0, access=mmap.ACCESS_COPY)
    with open(args.output + '.tmp', 'wb') as dst:
        dst.write(b'GGUF')
        dst.write(struct.pack('<IQQ', ver, len(ordered), nk))
        dst.write(patch_layer_metadata(src, ms, me, selected))
        for t in ordered:
            dst.write(ser_tensor_info(t))
        pad = align(dst.tell(), alignment) - dst.tell()
        if pad:
            dst.write(b'\0' * pad)
        cur = 0
        for t in ordered:
            pad = t['new_offset'] - cur
            if pad:
                dst.write(b'\0' * pad)
                cur += pad
            copy_chunks(dst, src, t['bytes'], data_start + t['offset'])
            cur += t['bytes']
        final_pad = align(cur, alignment) - cur
        if final_pad:
            dst.write(b'\0' * final_pad)
    os.replace(args.output + '.tmp', args.output)
    print({'output': args.output, 'size': os.path.getsize(args.output), 'tensors': len(ordered), 'removed_tensors': removed, 'selected_teacher_layers': selected})


if __name__ == '__main__':
    main()
