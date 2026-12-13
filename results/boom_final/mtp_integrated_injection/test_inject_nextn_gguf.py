#!/usr/bin/env python3
"""Synthetic unit test for inject_nextn_gguf.py; uses tiny files, no model download."""
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

TOOLS = Path('/home/ubuntu/repos/qwen4-boom/runtime/boom_final/tools')
sys.path.insert(0, str(TOOLS))
from make_hybrid_ple_gguf import parse, align  # noqa: E402
from inject_nextn_gguf import EXPECTED_NEXTN_TENSORS  # noqa: E402


def s(x):
    b = x.encode()
    return struct.pack('<Q', len(b)) + b


def meta_value(key, typ, payload):
    return s(key) + struct.pack('<I', typ) + payload


def read_meta_values(path):
    raw = Path(path).read_bytes()
    pos = 4
    ver, nt, nk = struct.unpack_from('<IQQ', raw, pos)
    pos += 20
    vals = {}
    scalar_sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    for _ in range(nk):
        klen = struct.unpack_from('<Q', raw, pos)[0]
        pos += 8
        key = raw[pos:pos + klen].decode()
        pos += klen
        typ = struct.unpack_from('<I', raw, pos)[0]
        pos += 4
        if typ in scalar_sizes:
            n = scalar_sizes[typ]
            vals[key] = raw[pos:pos + n]
            pos += n
        elif typ == 8:
            n = struct.unpack_from('<Q', raw, pos)[0]
            pos += 8
            vals[key] = raw[pos:pos + n]
            pos += n
        elif typ == 9:
            et = struct.unpack_from('<I', raw, pos)[0]
            n = struct.unpack_from('<Q', raw, pos + 4)[0]
            q = pos + 12
            if et == 8:
                arr = []
                for _ in range(n):
                    ln = struct.unpack_from('<Q', raw, q)[0]
                    arr.append(raw[q + 8:q + 8 + ln])
                    q += 8 + ln
                vals[key] = (et, arr)
            else:
                esz = scalar_sizes[et]
                vals[key] = (et, raw[q:q + esz * n])
                q += esz * n
            pos = q
        else:
            raise ValueError(f'unsupported metadata type {typ}')
    return vals


def write_gguf(path, tensors, integrated):
    nkvs = []
    nkvs.append(meta_value('qwen4exp.block_count', 4, struct.pack('<I', 41 if integrated else 40)))
    nkvs.append(meta_value('qwen4exp.nextn_predict_layers', 4, struct.pack('<I', 1 if integrated else 0)))
    n = 41 if integrated else 40
    nkvs.append(meta_value('qwen4exp.attention.recurrent_layers', 9,
                           struct.pack('<IQ', 7, n) + b'\0' * n))
    nkvs.append(meta_value('qwen4exp.attention.compress_ratios', 9,
                           struct.pack('<IQ', 5, n) + struct.pack('<' + 'i' * n, *([4] * n))))
    nt = len(tensors)
    header = bytearray(b'GGUF' + struct.pack('<IQQ', 3, nt, len(nkvs)))
    for x in nkvs:
        header += x
    rel = 0
    infos = []
    for name, payload in tensors:
        rel = align(rel, 32)
        dims = [len(payload) // 4]
        infos.append((name, dims, rel, payload))
        rel += len(payload)
    for name, dims, off, payload in infos:
        header += s(name) + struct.pack('<I', len(dims))
        for d in dims:
            header += struct.pack('<Q', d)
        header += struct.pack('<IQ', 0, off)
    pad = align(len(header), 32) - len(header)
    if pad:
        header += b'\0' * pad
    data = bytearray()
    cur = 0
    for name, dims, off, payload in infos:
        data += b'\0' * (off - cur)
        data += payload
        cur = off + len(payload)
    Path(path).write_bytes(bytes(header) + bytes(data))


def main():
    tmp = Path(tempfile.mkdtemp(prefix='inject-nextn-test-'))
    target = tmp / 'target.gguf'
    draft = tmp / 'draft.gguf'
    out = tmp / 'out.gguf'
    target_payload = struct.pack('<4f', 1.0, 2.0, 3.0, 4.0)
    write_gguf(target, [('token_embd.weight', target_payload)], integrated=False)
    draft_tensors = []
    expected_payloads = {}
    for i, name in enumerate(sorted(EXPECTED_NEXTN_TENSORS)):
        payload = struct.pack('<4f', float(i), float(i + 1), float(i + 2), float(i + 3))
        expected_payloads[name] = payload
        draft_tensors.append((name, payload))
    write_gguf(draft, draft_tensors, integrated=True)
    cp = subprocess.run([sys.executable, str(TOOLS / 'inject_nextn_gguf.py'), str(target), str(draft), str(out)],
                        text=True, capture_output=True)
    if cp.returncode != 0:
        raise RuntimeError(cp.stdout + cp.stderr)
    ver, nt, nk, ms, me, alignment, tensors, data_start = parse(str(out))
    by_name = {t['name']: t for t in tensors}
    raw = out.read_bytes()
    details = {'output': str(out), 'ntensors': nt, 'tensor_names_ok': sorted(EXPECTED_NEXTN_TENSORS | {'token_embd.weight'}) == sorted(by_name)}
    details['target_payload_ok'] = raw[data_start + by_name['token_embd.weight']['offset']:data_start + by_name['token_embd.weight']['offset'] + 16] == target_payload
    bad = []
    for name, payload in expected_payloads.items():
        t = by_name.get(name)
        if t is None or raw[data_start + t['offset']:data_start + t['offset'] + 16] != payload:
            bad.append(name)
    details['injected_payload_bad'] = bad
    details['injected_payload_ok'] = not bad
    meta = read_meta_values(out)
    recurrent = meta['qwen4exp.attention.recurrent_layers'][1]
    ratios = meta['qwen4exp.attention.compress_ratios'][1]
    details['metadata_ok'] = (
        struct.unpack('<I', meta['qwen4exp.block_count'])[0] == 41 and
        struct.unpack('<I', meta['qwen4exp.nextn_predict_layers'])[0] == 1 and
        meta['qwen4exp.attention.recurrent_layers'][0] == 7 and len(recurrent) == 41 and recurrent[-1:] == b'\0' and
        meta['qwen4exp.attention.compress_ratios'][0] == 5 and len(ratios) == 41 * 4 and struct.unpack('<i', ratios[-4:])[0] == 4
    )
    details['tool_stdout'] = cp.stdout.strip()
    details['status'] = 'PASS' if details['tensor_names_ok'] and details['target_payload_ok'] and details['injected_payload_ok'] and details['metadata_ok'] else 'FAIL'
    print(json.dumps(details, indent=2))
    if details['status'] != 'PASS':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
