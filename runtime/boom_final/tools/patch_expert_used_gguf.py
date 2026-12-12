#!/usr/bin/env python3
"""Copy a GGUF and patch the scalar expert_used_count metadata value."""
import argparse
import json
import shutil
import struct
import time
from pathlib import Path

SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def scan_expert_used(path, arch):
    key_name = f'{arch}.expert_used_count'
    with open(path, 'rb') as f:
        magic, version, n_tensors, n_kv = struct.unpack('<4sIQQ', f.read(24))
        if magic != b'GGUF':
            raise RuntimeError('not a GGUF file')
        for _ in range(n_kv):
            key_len = struct.unpack('<Q', f.read(8))[0]
            key = f.read(key_len).decode('utf-8')
            value_type = struct.unpack('<I', f.read(4))[0]
            value_pos = f.tell()
            if key == key_name:
                if value_type != 4:
                    raise RuntimeError(f'{key_name} is type {value_type}, expected scalar uint32')
                value = struct.unpack('<I', f.read(4))[0]
                return {'key': key, 'value_pos': value_pos, 'old_value': value, 'version': version, 'n_tensors': n_tensors}
            if value_type in SCALAR_SIZES:
                f.seek(SCALAR_SIZES[value_type], 1)
            elif value_type == 8:
                strlen = struct.unpack('<Q', f.read(8))[0]
                f.seek(strlen, 1)
            elif value_type == 9:
                elem_type, count = struct.unpack('<IQ', f.read(12))
                if elem_type == 8:
                    for _ in range(count):
                        strlen = struct.unpack('<Q', f.read(8))[0]
                        f.seek(strlen, 1)
                elif elem_type in SCALAR_SIZES:
                    f.seek(SCALAR_SIZES[elem_type] * count, 1)
                else:
                    raise RuntimeError(f'unsupported array element type {elem_type} for {key}')
            else:
                raise RuntimeError(f'unsupported metadata type {value_type} for {key}')
    raise RuntimeError(f'{key_name} not found')


def copy_file(src, dst):
    with open(src, 'rb') as i, open(dst, 'xb') as o:
        shutil.copyfileobj(i, o, 64 * 1024 * 1024)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--arch', default='qwen4exp')
    ap.add_argument('--expert-used', type=int, required=True)
    args = ap.parse_args()
    if not 1 <= args.expert_used <= 256:
        raise RuntimeError('--expert-used must be in [1,256]')
    src = Path(args.input)
    dst = Path(args.output)
    if dst.exists():
        raise RuntimeError(f'output already exists: {dst}')
    t0 = time.time()
    copy_file(src, dst)
    meta = scan_expert_used(dst, args.arch)
    if meta['old_value'] == args.expert_used:
        raise RuntimeError('input already has requested expert_used_count')
    with open(dst, 'r+b') as f:
        f.seek(meta['value_pos'])
        f.write(struct.pack('<I', args.expert_used))
    result = dict(meta)
    result['new_value'] = args.expert_used
    result['input'] = str(src)
    result['output'] = str(dst)
    result['size_bytes'] = dst.stat().st_size
    result['copy_patch_seconds'] = time.time() - t0
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
