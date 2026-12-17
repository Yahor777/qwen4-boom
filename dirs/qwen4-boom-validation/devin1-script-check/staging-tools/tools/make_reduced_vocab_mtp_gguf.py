#!/usr/bin/env python3
import argparse
import mmap
import os
import struct

TYPE_SIZE = {0: 4, 1: 2, 30: 2}
I64 = 27


def align(x, a):
    return (x + a - 1) // a * a


def rd(f, fmt):
    return struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))[0]


def rds(f):
    n = rd(f, 'Q')
    return f.read(n).decode('utf8')


def skipv(f, t):
    if t in (0, 1, 7):
        f.seek(1, 1)
    elif t in (2, 3):
        f.seek(2, 1)
    elif t in (4, 5, 6):
        f.seek(4, 1)
    elif t == 8:
        n = rd(f, 'Q')
        f.seek(n, 1)
    elif t == 9:
        st = rd(f, 'I')
        n = rd(f, 'Q')
        for _ in range(n):
            skipv(f, st)
    elif t in (10, 11, 12):
        f.seek(8, 1)
    else:
        raise ValueError(f'unsupported metadata type {t}')


def parse(path):
    f = open(path, 'rb')
    if f.read(4) != b'GGUF':
        raise ValueError('not GGUF')
    version = rd(f, 'I')
    ntensors = rd(f, 'Q')
    nkv = rd(f, 'Q')
    meta_start = f.tell()
    alignment = 32
    for _ in range(nkv):
        key = rds(f)
        typ = rd(f, 'I')
        if key == 'general.alignment' and typ == 4:
            alignment = rd(f, 'I')
        else:
            skipv(f, typ)
    meta_end = f.tell()
    tensors = []
    for _ in range(ntensors):
        name = rds(f)
        nd = rd(f, 'I')
        dims = [rd(f, 'Q') for _ in range(nd)]
        typ = rd(f, 'I')
        off = rd(f, 'Q')
        elems = 1
        for d in dims:
            elems *= d
        if typ not in TYPE_SIZE:
            raise ValueError(f'{name}: unsupported source type {typ}')
        tensors.append({
            'name': name,
            'dims': dims,
            'type': typ,
            'offset': off,
            'bytes': elems * TYPE_SIZE[typ],
        })
    info_end = f.tell()
    data_start = align(info_end, alignment)
    f.close()
    return version, ntensors, nkv, meta_start, meta_end, alignment, tensors, data_start


def ser_string(s):
    b = s.encode('utf8')
    return struct.pack('<Q', len(b)) + b


def ser_tensor_info(t):
    out = bytearray()
    out += ser_string(t['name'])
    out += struct.pack('<I', len(t['dims']))
    for d in t['dims']:
        out += struct.pack('<Q', d)
    out += struct.pack('<I', t['type'])
    out += struct.pack('<Q', t['new_offset'])
    return bytes(out)


def copy_chunks(dst, src, nbytes, chunk=64 * 1024 * 1024, src_pos=0):
    pos = 0
    while pos < nbytes:
        n = min(chunk, nbytes - pos)
        dst.write(src[src_pos + pos:src_pos + pos + n])
        pos += n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('input')
    ap.add_argument('output')
    ap.add_argument('tokens', help='JSON array of target token ids, in draft-row order')
    args = ap.parse_args()

    token_ids = [int(x) for x in open(args.tokens, encoding='utf8').read().strip('[] \n').split(',') if x.strip()]
    if len(token_ids) != len(set(token_ids)):
        raise ValueError('duplicate token ids')
    if not token_ids:
        raise ValueError('empty token list')

    version, ntensors, nkv, meta_start, meta_end, alignment, tensors, data_start = parse(args.input)
    src_file = open(args.input, 'rb')
    src = mmap.mmap(src_file.fileno(), 0, access=mmap.ACCESS_COPY)

    by_name = {t['name']: t for t in tensors}
    if 'output.weight' not in by_name:
        raise ValueError('output.weight missing')
    out_t = by_name['output.weight']
    if len(out_t['dims']) != 2:
        raise ValueError('output.weight must be 2-D')
    row_len = out_t['dims'][0] * TYPE_SIZE[out_t['type']]
    n_vocab_src = out_t['dims'][1]
    if max(token_ids) >= n_vocab_src or min(token_ids) < 0:
        raise ValueError('token id outside source vocabulary')

    ordered = sorted(tensors, key=lambda t: t['offset'])
    rel = 0
    for t in ordered:
        rel = align(rel, alignment)
        t['new_offset'] = rel
        if t['name'] == 'output.weight':
            t['dims'] = [t['dims'][0], len(token_ids)]
            t['bytes'] = row_len * len(token_ids)
        rel += t['bytes']

    rel = align(rel, alignment)
    d2t = {
        'name': 'd2t',
        'dims': [len(token_ids)],
        'type': I64,
        'offset': rel,
        'new_offset': rel,
        'bytes': 8 * len(token_ids),
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output + '.tmp', 'wb') as dst:
        dst.write(b'GGUF')
        dst.write(struct.pack('<IQQ', version, ntensors + 1, nkv))
        src_file.seek(meta_start)
        copy_chunks(dst, src, meta_end - meta_start, src_pos=meta_start)
        infos = sorted(tensors, key=lambda t: t['offset'])
        for t in infos:
            dst.write(ser_tensor_info(t))
        dst.write(ser_tensor_info(d2t))
        pad = align(dst.tell(), alignment) - dst.tell()
        if pad:
            dst.write(b'\0' * pad)

        cur = 0
        for t in ordered:
            pad = t['new_offset'] - cur
            if pad:
                dst.write(b'\0' * pad)
                cur += pad
            src_pos = data_start + t['offset']
            if t['name'] == 'output.weight':
                for token_id in token_ids:
                    begin = src_pos + token_id * row_len
                    dst.write(src[begin:begin + row_len])
            else:
                copy_chunks(dst, src, t['bytes'], src_pos=src_pos)
            cur += t['bytes']

        pad = d2t['new_offset'] - cur
        if pad:
            dst.write(b'\0' * pad)
        dst.write(struct.pack('<' + 'q' * len(token_ids), *token_ids))

    os.replace(args.output + '.tmp', args.output)
    print({'output': args.output, 'draft_vocab': len(token_ids), 'source_vocab': n_vocab_src, 'size': os.path.getsize(args.output)})


if __name__ == '__main__':
    main()
