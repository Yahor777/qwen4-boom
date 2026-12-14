#!/usr/bin/env python3
"""Copy a qwen4exp GGUF while keeping only prefix layers blk.0..blk.N-1.

This is an experimental derivative constructor.  It never modifies the source;
the output is a structural initialization substrate, not a quality candidate.
"""
import argparse
import mmap
import os
import struct

from make_hybrid_ple_gguf import align, parse, ser_string, ser_tensor_info, copy_chunks


def patch_prefix_metadata(src, ms, me, keep_layers):
    raw = src[ms:me]
    scalar_sizes = {0:1, 1:1, 2:2, 3:2, 4:4, 5:4, 6:4, 7:1, 10:8, 11:8, 12:8}
    out = bytearray()
    last = 0
    pos = 0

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
            replacement = ser_string(key) + struct.pack('<II', typ, keep_layers)
        elif key in ('qwen4exp.attention.recurrent_layers', 'qwen4exp.attention.compress_ratios') and typ == 9:
            et = u32at(vpos)
            n = u64at(vpos + 4)
            esz = scalar_sizes[et]
            if n != 40:
                raise RuntimeError(f'{key}: expected array length 40, got {n}')
            vals = raw[vpos + 12:vpos + 12 + esz * keep_layers]
            replacement = ser_string(key) + struct.pack('<IIQ', typ, et, keep_layers) + vals
        if replacement is not None:
            out += raw[last:start]
            out += replacement
            last = end
        pos = end
    out += raw[last:]
    return bytes(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('input')
    ap.add_argument('output')
    ap.add_argument('--layers', type=int, required=True)
    args = ap.parse_args()
    if args.layers < 1 or args.layers > 40:
        raise RuntimeError('--layers must be in 1..40')

    ver, nt, nk, ms, me, alignment, tensors, data_start = parse(args.input)
    prefix = f'blk.{args.layers}.'
    def keep_tensor(t):
        name = t['name']
        if not name.startswith('blk.'):
            return True
        try:
            layer = int(name.split('.', 2)[1])
        except Exception:
            raise RuntimeError(f'unexpected layer tensor name {name}')
        return layer < args.layers

    ordered = sorted((t for t in tensors if keep_tensor(t)), key=lambda t: t['offset'])
    removed = nt - len(ordered)
    if removed == 0:
        raise RuntimeError('no layer tensors would be removed')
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
        dst.write(patch_prefix_metadata(src, ms, me, args.layers))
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
    print({'output': args.output, 'size': os.path.getsize(args.output), 'tensors': len(ordered), 'removed_tensors': removed, 'layers': args.layers})


if __name__ == '__main__':
    main()
