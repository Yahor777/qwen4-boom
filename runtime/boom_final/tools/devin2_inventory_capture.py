#!/usr/bin/env python3
"""Inventory devin2 capture record types, alignment and hashes without trusting payloads."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct

TYPE_NAMES = {0: 'f32', 1: 'f16', 30: 'bf16'}
ESIZE = {0: 4, 1: 2, 30: 2}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def scan_x(path):
    recs = []
    malformed = None
    total_rows = 0
    with open(path, 'rb') as f:
        idx = 0
        while True:
            pos = f.tell(); hdr = f.read(32)
            if not hdr:
                break
            if len(hdr) < 32:
                malformed = f'partial x header at record {idx}, offset {pos}, {len(hdr)} bytes'
                break
            ntok, ne0, nids, typ = struct.unpack('<4q', hdr)
            es = ESIZE.get(typ)
            valid = ntok >= 0 and ne0 > 0 and nids > 0 and es is not None
            payload = ntok * (ne0 * es + nids * 4) if valid else 0
            end = f.seek(0, os.SEEK_END)
            remaining = end - (pos + 32)
            f.seek(pos + 32, os.SEEK_SET)
            if not valid:
                malformed = f'invalid x header at record {idx}: {(ntok, ne0, nids, typ)}'
                break
            if remaining < payload:
                malformed = f'truncated x payload at record {idx}: remaining {remaining}, need {payload}'
                break
            recs.append({'record': idx, 'offset': pos, 'tokens': ntok, 'ne0': ne0, 'nids': nids, 'type': typ, 'type_name': TYPE_NAMES.get(typ, str(typ)), 'payload_bytes': payload})
            total_rows += ntok
            f.seek(payload, os.SEEK_CUR)
            idx += 1
    types = sorted({r['type'] for r in recs})
    return {'file': str(path), 'sha256': sha256_file(path), 'size_bytes': os.path.getsize(path), 'records': len(recs), 'rows': total_rows, 'types': types, 'type_names': [TYPE_NAMES.get(t, str(t)) for t in types], 'malformed': malformed, 'record_offsets': [r['offset'] for r in recs[:16]]}


def scan_t(path):
    recs = []
    malformed = None
    total_rows = 0
    with open(path, 'rb') as f:
        idx = 0
        while True:
            pos = f.tell(); hdr = f.read(64)
            if not hdr:
                break
            if len(hdr) < 64:
                malformed = f'partial tensor header at record {idx}, offset {pos}, {len(hdr)} bytes'
                break
            ne0, ne1, ne2, typ, nb0, nb1, nb2, nbytes = struct.unpack('<8q', hdr)
            es = ESIZE.get(typ)
            valid = ne0 > 0 and ne1 >= 0 and ne2 == 1 and es is not None
            payload = ne0 * ne1 * es if valid else 0
            end = f.seek(0, os.SEEK_END)
            remaining = end - (pos + 64)
            f.seek(pos + 64, os.SEEK_SET)
            if not valid:
                malformed = f'invalid tensor header at record {idx}: {(ne0, ne1, ne2, typ, nb0, nb1, nb2, nbytes)}'
                break
            if remaining < payload:
                malformed = f'truncated tensor payload at record {idx}: remaining {remaining}, need {payload}'
                break
            recs.append({'record': idx, 'offset': pos, 'ne0': ne0, 'ne1': ne1, 'ne2': ne2, 'type': typ, 'type_name': TYPE_NAMES.get(typ, str(typ)), 'payload_bytes': payload})
            total_rows += ne1
            f.seek(payload, os.SEEK_CUR)
            idx += 1
    types = sorted({r['type'] for r in recs})
    return {'file': str(path), 'sha256': sha256_file(path), 'size_bytes': os.path.getsize(path), 'records': len(recs), 'rows': total_rows, 'types': types, 'type_names': [TYPE_NAMES.get(t, str(t)) for t in types], 'malformed': malformed, 'record_offsets': [r['offset'] for r in recs[:16]]}


def inventory(capture_dir):
    root = Path(capture_dir)
    docs = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        doc = {'document': d.name, 'done': (d / 'done').exists(), 'x_files': [], 'tensor_files': []}
        for p in sorted(d.glob('x_*.bin')):
            doc['x_files'].append(scan_x(p))
        for p in sorted(d.glob('t_*.bin')):
            doc['tensor_files'].append(scan_t(p))
        docs.append(doc)
    all_malformed = []
    bf16_x = []
    type_sets = {}
    for doc in docs:
        for x in doc['x_files']:
            key = os.path.basename(x['file'])
            type_sets.setdefault(key, set()).update(x['type_names'])
            if x['malformed']:
                all_malformed.append({'file': x['file'], 'malformed': x['malformed']})
            if 30 in x['types']:
                bf16_x.append(x['file'])
        for t in doc['tensor_files']:
            key = os.path.basename(t['file'])
            type_sets.setdefault(key, set()).update(t['type_names'])
            if t['malformed']:
                all_malformed.append({'file': t['file'], 'malformed': t['malformed']})
    return {'schema': 'qwen4boom.capture-inventory.v1', 'capture_dir': str(root), 'documents': docs, 'summary': {'type_sets': {k: sorted(v) for k, v in sorted(type_sets.items())}, 'bf16_x_files': bf16_x, 'malformed_count': len(all_malformed), 'malformed': all_malformed, 'requires_regeneration_if_consumed': bool(bf16_x or all_malformed)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('capture_dir')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    doc = inventory(args.capture_dir)
    Path(args.out).write_text(json.dumps(doc, indent=2) + '\n')
    print(json.dumps({'out': args.out, 'malformed_count': doc['summary']['malformed_count'], 'bf16_x_file_count': len(doc['summary']['bf16_x_files']), 'requires_regeneration_if_consumed': doc['summary']['requires_regeneration_if_consumed']}, indent=2))


if __name__ == '__main__':
    main()
