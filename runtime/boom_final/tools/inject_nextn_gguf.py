#!/usr/bin/env python3
"""Inject blk.40/NextN tensors from an external MTP draft into a no-NextN target trunk."""
import argparse
import mmap
import os
import struct

from make_hybrid_ple_gguf import QT, align, parse, ser_tensor_info, copy_chunks, ser_string

SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
EXPECTED_NEXTN_TENSORS = {
    'blk.40.attn_k.weight',
    'blk.40.attn_k_norm.weight',
    'blk.40.attn_output.weight',
    'blk.40.attn_q.weight',
    'blk.40.attn_q_norm.weight',
    'blk.40.attn_v.weight',
    'blk.40.ffn_down_exps.weight',
    'blk.40.ffn_down_shexp.weight',
    'blk.40.ffn_gate_inp.weight',
    'blk.40.ffn_gate_inp_shexp.weight',
    'blk.40.ffn_gate_shexp.weight',
    'blk.40.ffn_gate_up_exps.weight',
    'blk.40.ffn_up_shexp.weight',
    'blk.40.hc_attn_down_inject.weight',
    'blk.40.hc_attn_norm.weight',
    'blk.40.hc_attn_up.weight',
    'blk.40.hc_ffn_down_inject.weight',
    'blk.40.hc_ffn_norm.weight',
    'blk.40.hc_ffn_up.weight',
    'blk.40.indexer.k_norm.weight',
    'blk.40.indexer.k_proj.weight',
    'blk.40.indexer.q_norm.weight',
    'blk.40.indexer.q_proj.weight',
    'blk.40.nextn.eh_proj.weight',
    'blk.40.nextn.enorm.weight',
    'blk.40.nextn.hc_head_down.weight',
    'blk.40.nextn.hc_head_norm.weight',
    'blk.40.nextn.hc_head_up.weight',
    'blk.40.nextn.hnorm.weight',
}


def skip_value(raw, typ, pos):
    def u32at(p):
        return struct.unpack_from('<I', raw, p)[0]
    def u64at(p):
        return struct.unpack_from('<Q', raw, p)[0]
    if typ in SCALAR_SIZES:
        return pos + SCALAR_SIZES[typ]
    if typ == 8:
        n = u64at(pos)
        return pos + 8 + n
    if typ == 9:
        et = u32at(pos)
        n = u64at(pos + 4)
        q = pos + 12
        if et == 8:
            for _ in range(n):
                ln = u64at(q)
                q += 8 + ln
            return q
        if et not in SCALAR_SIZES:
            raise RuntimeError(f'unsupported array element type {et}')
        return q + SCALAR_SIZES[et] * n
    raise RuntimeError(f'unsupported metadata type {typ}')


def inject_metadata(raw):
    out = bytearray()
    last = 0
    pos = 0
    changed = set()
    while pos < len(raw):
        start = pos
        klen = struct.unpack_from('<Q', raw, pos)[0]
        pos += 8
        key = raw[pos:pos + klen].decode()
        pos += klen
        typ = struct.unpack_from('<I', raw, pos)[0]
        pos += 4
        vpos = pos
        end = skip_value(raw, typ, vpos)
        replacement = None
        if key == 'qwen4exp.block_count' and typ == 4:
            value = struct.unpack_from('<I', raw, vpos)[0]
            if value != 40:
                raise RuntimeError(f'qwen4exp.block_count is {value}, expected 40')
            replacement = ser_string(key) + struct.pack('<II', typ, 41)
            changed.add(key)
        elif key == 'qwen4exp.nextn_predict_layers' and typ == 4:
            value = struct.unpack_from('<I', raw, vpos)[0]
            if value != 0:
                raise RuntimeError(f'qwen4exp.nextn_predict_layers is {value}, expected 0')
            replacement = ser_string(key) + struct.pack('<II', typ, 1)
            changed.add(key)
        elif key == 'qwen4exp.attention.recurrent_layers' and typ == 9:
            et = struct.unpack_from('<I', raw, vpos)[0]
            n = struct.unpack_from('<Q', raw, vpos + 4)[0]
            if et != 7 or n != 40:
                raise RuntimeError(f'recurrent_layers subtype/count are {et}/{n}, expected 7/40')
            vals = raw[vpos + 12:end]
            replacement = ser_string(key) + struct.pack('<IIQ', typ, et, 41) + vals + b'\0'
            changed.add(key)
        elif key == 'qwen4exp.attention.compress_ratios' and typ == 9:
            et = struct.unpack_from('<I', raw, vpos)[0]
            n = struct.unpack_from('<Q', raw, vpos + 4)[0]
            if n != 40 or et != 5:
                raise RuntimeError(f'compress_ratios subtype/count are {et}/{n}, expected int32/40')
            esz = SCALAR_SIZES[et]
            vals = raw[vpos + 12:end]
            ints = struct.unpack('<' + 'i' * n, vals)
            nonzero = {x for x in ints if x != 0}
            if len(nonzero) != 1:
                raise RuntimeError(f'compress_ratios nonzero values are not a single ratio: {sorted(nonzero)}')
            ratio = next(iter(nonzero))
            replacement = ser_string(key) + struct.pack('<IIQ', typ, et, 41) + vals + struct.pack('<i', ratio)
            changed.add(key)
        if replacement is not None:
            out += raw[last:start]
            out += replacement
            last = end
        pos = end
    out += raw[last:]
    missing = {'qwen4exp.block_count', 'qwen4exp.nextn_predict_layers',
               'qwen4exp.attention.recurrent_layers', 'qwen4exp.attention.compress_ratios'} - changed
    if missing:
        raise RuntimeError('required metadata keys missing or unchanged: ' + ','.join(sorted(missing)))
    return bytes(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('target', help='no-NextN target trunk GGUF')
    ap.add_argument('draft', help='external MTP draft GGUF containing blk.40 tensors')
    ap.add_argument('output')
    ap.add_argument('--dry-run', action='store_true', help='validate inputs and print the injection plan without writing output')
    ap.add_argument('--allow-unexpected-nextn-set', action='store_true',
                    help='allow a blk.40 tensor set different from the known 29-tensor qwen4exp MTP set')
    args = ap.parse_args()

    tver, tnt, tnk, tms, tme, alignment, target_tensors, target_data_start = parse(args.target)
    dver, dnt, dnk, dms, dme, draft_alignment, draft_tensors, draft_data_start = parse(args.draft)
    if tver != dver:
        raise RuntimeError(f'GGUF version mismatch target/draft: {tver}/{dver}')
    if alignment != draft_alignment:
        raise RuntimeError(f'alignment mismatch target/draft: {alignment}/{draft_alignment}')
    if any(t['name'].startswith('blk.40.') for t in target_tensors):
        raise RuntimeError('target already contains blk.40 tensors')
    injected = sorted((t for t in draft_tensors if t['name'].startswith('blk.40.')), key=lambda t: t['offset'])
    if not injected:
        raise RuntimeError('draft contains no blk.40 tensors')
    names = {t['name'] for t in injected}
    if len(names) != len(injected):
        raise RuntimeError('duplicate blk.40 tensor names in draft')
    if names != EXPECTED_NEXTN_TENSORS and not args.allow_unexpected_nextn_set:
        missing = sorted(EXPECTED_NEXTN_TENSORS - names)
        extra = sorted(names - EXPECTED_NEXTN_TENSORS)
        raise RuntimeError(f'unexpected blk.40 tensor set; missing={missing} extra={extra}')

    target_ordered = sorted(target_tensors, key=lambda t: t['offset'])
    rel = 0
    for t in target_ordered:
        rel = align(rel, alignment)
        t['new_offset'] = rel
        rel += t['bytes']
    for t in injected:
        rel = align(rel, alignment)
        t['new_offset'] = rel
        rel += t['bytes']
    out_nt = len(target_ordered) + len(injected)
    if args.dry_run:
        # Still exercise the exact production metadata transform; do not mmap or copy tensor payloads.
        target_file = open(args.target, 'rb')
        target_head = mmap.mmap(target_file.fileno(), min(os.path.getsize(args.target), tme), access=mmap.ACCESS_COPY)
        meta = inject_metadata(target_head[tms:tme])
        header_len = 24 + len(meta) + sum(len(ser_tensor_info(t)) for t in target_ordered + injected)
        data_len = 0
        for t in target_ordered + injected:
            data_len = max(data_len, align(t['new_offset'] + t['bytes'], alignment))
        print({'dry_run': True, 'target_tensors': len(target_ordered), 'injected_nextn_tensors': len(injected),
               'total_tensors': out_nt, 'metadata_delta_bytes': len(meta) - (tme - tms),
               'estimated_output_size': align(header_len, alignment) + data_len})
        return

    target_file = open(args.target, 'rb')
    draft_file = open(args.draft, 'rb')
    target_src = mmap.mmap(target_file.fileno(), 0, access=mmap.ACCESS_COPY)
    draft_src = mmap.mmap(draft_file.fileno(), 0, access=mmap.ACCESS_COPY)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output + '.tmp', 'wb') as dst:
        dst.write(b'GGUF')
        dst.write(struct.pack('<IQQ', tver, out_nt, tnk))
        dst.write(inject_metadata(target_src[tms:tme]))
        for t in target_ordered + injected:
            dst.write(ser_tensor_info(t))
        pad = align(dst.tell(), alignment) - dst.tell()
        if pad:
            dst.write(b'\0' * pad)
        cur = 0
        for t, src, data_start in [(t, target_src, target_data_start) for t in target_ordered] + [
                (t, draft_src, draft_data_start) for t in injected]:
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
    print({'output': args.output, 'size': os.path.getsize(args.output), 'target_tensors': len(target_ordered),
           'injected_nextn_tensors': len(injected), 'total_tensors': out_nt})


if __name__ == '__main__':
    main()
