#!/usr/bin/env python3
"""Verify split-head GGUF surgery: KV equality and byte equality of every non-output tensor payload."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import split_head_surgery as sh


def digest_at(f, off, nbytes):
    h = hashlib.sha256()
    f.seek(off)
    left = nbytes
    while left:
        b = f.read(min(sh.CHUNK, left))
        if not b:
            raise IOError('short read')
        h.update(b)
        left -= len(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('source_gguf')
    ap.add_argument('split_gguf')
    ap.add_argument('--out')
    args = ap.parse_args()
    with open(args.source_gguf, 'rb') as fs, open(args.split_gguf, 'rb') as fd:
        hs = sh.read_header(fs)
        hd = sh.read_header(fd)
        align = 32
        ds = ((hs['header_end'] + align - 1)//align)*align
        dd = ((hd['header_end'] + align - 1)//align)*align
        ts = {t['name']: t for t in hs['tensors'] if t['name'] != 'output.weight'}
        td = {t['name']: t for t in hd['tensors'] if t['name'] not in ('output_hi.weight', 'output_lo.weight')}
        bad = []
        if hs['kv_bytes'] != hd['kv_bytes']:
            bad.append('kv_bytes_mismatch')
        if set(ts) != set(td):
            bad.append('tensor_name_set_mismatch')
        ncompared = 0
        bytes_compared = 0
        for name in sorted(ts):
            a = ts[name]
            b = td[name]
            nbytes = sh.tensor_nbytes(a)
            same_meta = a['dims'] == b['dims'] and a['type'] == b['type']
            ha = digest_at(fs, ds + a['offset'], nbytes)
            hb = digest_at(fd, dd + b['offset'], nbytes)
            if not (same_meta and ha == hb):
                bad.append(name)
            ncompared += 1
            bytes_compared += nbytes
        out = {
            'schema': 'qwen4boom.split-head-gguf-verification.v1',
            'status': 'PASS' if not bad else 'FAIL',
            'source_gguf': args.source_gguf,
            'split_gguf': args.split_gguf,
            'bad': bad,
            'ncompared': ncompared,
            'bytes_compared': bytes_compared,
            'kv_equal': hs['kv_bytes'] == hd['kv_bytes'],
        }
    text = json.dumps(out, indent=2) + '\n'
    if args.out:
        Path(args.out).write_text(text)
    print(text, end='')
    return 0 if not bad else 1


if __name__ == '__main__':
    sys.exit(main())
