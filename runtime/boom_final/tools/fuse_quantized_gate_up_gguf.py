#!/usr/bin/env python3
"""Fuse separate quantized gate/up expert tensors in a GGUF without dequantizing them."""
import argparse
import mmap
import os
import struct
import time

# Same compact type table as the other local GGUF rewriting tools.
QT = {
    0:(1,4,1), 1:(1,2,1), 10:(256,84,1), 11:(256,110,1), 12:(256,144,1), 13:(256,176,1),
    14:(256,210,1), 15:(256,292,1), 16:(256,66,1), 17:(256,74,1), 18:(256,98,1),
    19:(256,50,1), 20:(32,18,1), 21:(256,110,1), 22:(256,82,1), 23:(256,136,1),
    8:(32,34,1), 24:(1,1,1), 25:(1,2,1), 26:(1,4,1), 27:(1,8,1), 28:(1,8,1), 29:(256,56,1),
    30:(1,2,1), 41:(128,18,1), 42:(64,18,1),
}
BF16 = 30


def align(x, a):
    return (x + a - 1) // a * a


def rd(f, fmt):
    return struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))[0]


def rds(f):
    return f.read(rd(f, 'Q')).decode()


def skipv(f, t):
    if t in (0, 1, 7):
        f.seek(1, 1)
    elif t in (2, 3):
        f.seek(2, 1)
    elif t in (4, 5, 6):
        f.seek(4, 1)
    elif t == 8:
        f.seek(rd(f, 'Q'), 1)
    elif t == 9:
        st = rd(f, 'I')
        n = rd(f, 'Q')
        for _ in range(n):
            skipv(f, st)
    elif t in (10, 11, 12):
        f.seek(8, 1)
    else:
        raise ValueError(f'metadata type {t}')


def parse(path):
    f = open(path, 'rb')
    assert f.read(4) == b'GGUF'
    ver = rd(f, 'I')
    nt = rd(f, 'Q')
    nk = rd(f, 'Q')
    meta_start = f.tell()
    alignment = 32
    for _ in range(nk):
        key = rds(f)
        typ = rd(f, 'I')
        if key == 'general.alignment' and typ == 4:
            alignment = rd(f, 'I')
        else:
            skipv(f, typ)
    meta_end = f.tell()
    tensors = []
    for _ in range(nt):
        name = rds(f)
        nd = rd(f, 'I')
        dims = [rd(f, 'Q') for _ in range(nd)]
        typ = rd(f, 'I')
        off = rd(f, 'Q')
        if typ not in QT:
            raise ValueError(f'{name}: unsupported ggml type {typ}')
        ne = 1
        for d in dims:
            ne *= d
        bs, num, den = QT[typ]
        if ne % bs:
            raise ValueError(f'{name}: element count {ne} not divisible by block {bs}')
        nbytes = ne // bs * num // den
        tensors.append(dict(name=name, dims=dims, type=typ, offset=off, bytes=nbytes))
    info_end = f.tell()
    data_start = align(info_end, alignment)
    f.close()
    return ver, nt, nk, meta_start, meta_end, alignment, tensors, data_start


def ser_string(s):
    b = s.encode()
    return struct.pack('<Q', len(b)) + b


def ser_tensor_info(t):
    out = bytearray(ser_string(t['name']))
    out += struct.pack('<I', len(t['dims']))
    for d in t['dims']:
        out += struct.pack('<Q', d)
    out += struct.pack('<I', t['type'])
    out += struct.pack('<Q', t['new_offset'])
    return bytes(out)


def copy_chunks(dst, src, n, src_pos, chunk=64 * 1024 * 1024):
    pos = 0
    while pos < n:
        z = min(chunk, n - pos)
        dst.write(src[src_pos + pos:src_pos + pos + z])
        pos += z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('input')
    ap.add_argument('output')
    args = ap.parse_args()
    t0 = time.time()
    ver, nt, nk, ms, me, alignment, tensors, data_start = parse(args.input)
    by_name = {t['name']: t for t in tensors}
    ordered = sorted(tensors, key=lambda x: x['offset'])
    expanded = []
    used = set()
    n_pairs = 0
    for t in ordered:
        if t['name'] in used:
            continue
        if not t['name'].endswith('.ffn_gate_exps.weight'):
            expanded.append(dict(t, kind='copy', source=t))
            continue
        up_name = t['name'].replace('ffn_gate_exps.weight', 'ffn_up_exps.weight')
        if up_name not in by_name:
            raise RuntimeError(f'missing pair for {t["name"]}')
        up = by_name[up_name]
        if up['type'] != t['type'] or up['dims'] != t['dims'] or len(t['dims']) != 3:
            raise RuntimeError(f'unsupported or mismatched quantized gate/up pair: {t["name"]} dims={t["dims"]}/{up["dims"]} type={t["type"]}/{up["type"]}')
        n_embd, n_ff, n_expert = t['dims']
        fused_name = t['name'].replace('ffn_gate_exps.weight', 'ffn_gate_up_exps.weight')
        expanded.append(dict(t, name=fused_name, dims=[n_embd, n_ff * 2, n_expert], bytes=t['bytes'] * 2, kind='fuse', gate=t, up=up))
        used.add(t['name'])
        used.add(up_name)
        n_pairs += 1
    if n_pairs == 0:
        raise RuntimeError('no gate/up expert pairs found')

    rel = 0
    for t in expanded:
        rel = align(rel, alignment)
        t['new_offset'] = rel
        rel += t['bytes']

    src_file = open(args.input, 'rb')
    src = mmap.mmap(src_file.fileno(), 0, access=mmap.ACCESS_COPY)
    tmp = args.output + '.tmp'
    with open(tmp, 'xb') as dst:
        dst.write(b'GGUF')
        dst.write(struct.pack('<IQQ', ver, nt - n_pairs, nk))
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
            if t['kind'] == 'copy':
                source = t['source']
                copy_chunks(dst, src, t['bytes'], data_start + source['offset'])
            else:
                gate = t['gate']
                up = t['up']
                n_embd, n_ff, n_expert = gate['dims']
                per_expert = gate['bytes'] // n_expert
                if per_expert * n_expert != gate['bytes']:
                    raise RuntimeError(f'gate tensor byte size is not divisible by expert count for {gate["name"]}')
                for expert in range(n_expert):
                    copy_chunks(dst, src, per_expert, data_start + gate['offset'] + expert * per_expert)
                    copy_chunks(dst, src, per_expert, data_start + up['offset'] + expert * per_expert)
            cur += t['bytes']
        final_pad = align(cur, alignment) - cur
        if final_pad:
            dst.write(b'\0' * final_pad)
    os.replace(tmp, args.output)
    print({
        'output': args.output,
        'size': os.path.getsize(args.output),
        'input_tensors': nt,
        'output_tensors': nt - n_pairs,
        'fused_layers': n_pairs,
        'seconds': time.time() - t0,
    })


if __name__ == '__main__':
    main()
