#!/usr/bin/env python3
"""Patch one scalar uint32 qwen4exp GGUF metadata value in-place and hash the result."""
import hashlib
import json
import struct
import sys


def rd(f, fmt):
    return struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))[0]


def rds(f):
    n = rd(f, 'Q')
    return f.read(n).decode()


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
        raise ValueError(t)


def main():
    model, key, newval_s, outjson = sys.argv[1:5]
    newval = int(newval_s)
    with open(model, 'r+b') as f:
        assert f.read(4) == b'GGUF'
        rd(f, 'I')
        rd(f, 'Q')
        nk = rd(f, 'Q')
        found = []
        for _ in range(nk):
            k = rds(f)
            typ = rd(f, 'I')
            pos = f.tell()
            if k == key:
                old = rd(f, 'I')
                assert typ == 4, (key, typ)
                f.seek(pos)
                f.write(struct.pack('<I', newval))
                found.append((pos, old, newval))
            else:
                skipv(f, typ)
    assert len(found) == 1, found
    h = hashlib.sha256()
    with open(model, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    res = {
        'model': model,
        'metadata_key': key,
        'old': found[0][1],
        'new': newval,
        'sha256_after': h.hexdigest(),
        'boundary': 'metadata-only same-shape architecture ablation; not compression or quality evidence',
    }
    json.dump(res, open(outjson, 'w'), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
