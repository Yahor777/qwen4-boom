#!/usr/bin/env python3
"""Verify a GGUF produced by inject_nextn_gguf.py against its target and draft inputs."""
import argparse
import hashlib
import json
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(__file__))
from make_hybrid_ple_gguf import parse, align
from inject_nextn_gguf import EXPECTED_NEXTN_TENSORS, skip_value


def meta_entries(raw):
    out = {}
    pos = 0
    while pos < len(raw):
        start = pos
        klen = struct.unpack_from('<Q', raw, pos)[0]
        pos += 8
        key = raw[pos:pos + klen].decode()
        pos += klen
        typ = struct.unpack_from('<I', raw, pos)[0]
        pos += 4
        end = skip_value(raw, typ, pos)
        out[key] = {'type': typ, 'raw': raw[start:end], 'vpos': pos, 'end': end}
        pos = end
    return out


def read_header_meta(path, ms, me):
    with open(path, 'rb') as f:
        f.seek(ms)
        return meta_entries(f.read(me - ms))


def entry_values(entry, meta_raw):
    typ = entry['type']
    pos = entry['vpos']
    if typ == 4:
        return struct.unpack_from('<I', meta_raw, pos)[0]
    if typ != 9:
        return None
    et = struct.unpack_from('<I', meta_raw, pos)[0]
    n = struct.unpack_from('<Q', meta_raw, pos + 4)[0]
    data = meta_raw[pos + 12:entry['end']]
    if et == 5:
        return list(struct.unpack('<' + 'i' * n, data))
    if et == 7:
        return list(data)
    return {'element_type': et, 'count': n}


def cmp_payload(a_path, a_start, b_path, b_start, nbytes, chunk=8 * 1024 * 1024):
    with open(a_path, 'rb') as a, open(b_path, 'rb') as b:
        a.seek(a_start)
        b.seek(b_start)
        left = nbytes
        while left:
            n = min(chunk, left)
            x = a.read(n)
            y = b.read(n)
            if x != y:
                return False
            left -= n
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('target')
    ap.add_argument('draft')
    ap.add_argument('output')
    ap.add_argument('--skip-payload', action='store_true')
    ap.add_argument('--out')
    args = ap.parse_args()

    tver, tnt, tnk, tms, tme, tal, tt, tds = parse(args.target)
    dver, dnt, dnk, dms, dme, dal, dt, dds = parse(args.draft)
    over, ont, onk, oms, ome, oal, ot, ods = parse(args.output)
    errors = []
    if (tver, tnk, tal) != (over, onk, oal):
        errors.append('version/metadata-count/alignment mismatch')
    target_names = [x['name'] for x in sorted(tt, key=lambda x: x['offset'])]
    injected = sorted((x for x in dt if x['name'].startswith('blk.40.')), key=lambda x: x['offset'])
    injected_names = [x['name'] for x in injected]
    if set(injected_names) != EXPECTED_NEXTN_TENSORS:
        errors.append('draft blk.40 tensor set mismatch')
    out_names = [x['name'] for x in ot]
    if out_names != target_names + injected_names:
        errors.append('output tensor order/name list mismatch')
    if ont != tnt + len(injected):
        errors.append(f'output tensor count {ont}, expected {tnt + len(injected)}')

    with open(args.target, 'rb') as f:
        f.seek(tms); tmeta_raw = f.read(tme - tms)
    with open(args.output, 'rb') as f:
        f.seek(oms); ometa_raw = f.read(ome - oms)
    tm = meta_entries(tmeta_raw)
    om = meta_entries(ometa_raw)
    if set(tm) != set(om):
        errors.append('metadata key set mismatch')
    changed = {'qwen4exp.block_count', 'qwen4exp.nextn_predict_layers',
               'qwen4exp.attention.recurrent_layers', 'qwen4exp.attention.compress_ratios'}
    for key in sorted((set(tm) & set(om)) - changed):
        if tm[key]['raw'] != om[key]['raw']:
            errors.append(f'unmodified metadata entry changed: {key}')
    vals = {k: entry_values(om[k], ometa_raw) for k in changed if k in om}
    if vals.get('qwen4exp.block_count') != 41:
        errors.append('output block_count is not 41')
    if vals.get('qwen4exp.nextn_predict_layers') != 1:
        errors.append('output nextn_predict_layers is not 1')
    rec = vals.get('qwen4exp.attention.recurrent_layers')
    comp = vals.get('qwen4exp.attention.compress_ratios')
    if not (isinstance(rec, list) and len(rec) == 41 and rec[-1] == 0):
        errors.append('recurrent_layers did not gain false at layer 40')
    if not (isinstance(comp, list) and len(comp) == 41 and comp[-1] != 0):
        errors.append('compress_ratios did not gain nonzero ratio at layer 40')

    tby = {x['name']: x for x in tt}
    dby = {x['name']: x for x in dt}
    compared = 0
    compared_bytes = 0
    bad = []
    if not args.skip_payload:
        for x in ot:
            if x['name'] in tby:
                src, spath, sds = tby[x['name']], args.target, tds
            else:
                src, spath, sds = dby[x['name']], args.draft, dds
            if (x['dims'], x['type'], x['bytes']) != (src['dims'], src['type'], src['bytes']):
                bad.append(x['name'] + ':tensor-info')
                continue
            if not cmp_payload(spath, sds + src['offset'], args.output, ods + x['offset'], x['bytes']):
                bad.append(x['name'] + ':payload')
            compared += 1
            compared_bytes += x['bytes']
    result = {
        'status': 'PASS' if not errors and not bad else 'FAIL',
        'errors': errors,
        'bad_tensors': bad,
        'output': args.output,
        'output_size': os.path.getsize(args.output),
        'output_sha256': None,
        'target_tensors': tnt,
        'injected_tensors': len(injected),
        'output_tensors': ont,
        'payload_tensors_compared': compared,
        'payload_bytes_compared': compared_bytes,
        'payload_comparison': 'skipped' if args.skip_payload else 'byte-exact-required',
    }
    if result['status'] == 'PASS':
        h = hashlib.sha256()
        with open(args.output, 'rb') as f:
            for b in iter(lambda: f.read(16 * 1024 * 1024), b''):
                h.update(b)
        result['output_sha256'] = h.hexdigest()
    text = json.dumps(result, indent=2) + '\n'
    if args.out:
        open(args.out, 'w').write(text)
    print(text, end='')
    raise SystemExit(0 if result['status'] == 'PASS' else 1)


if __name__ == '__main__':
    main()
