import struct, sys, numpy as np, gguf, json

SRC = '/home/ubuntu/work/devin2/active_candidate/hybrid_joined.gguf'
def align(x, a=32): return (x + a - 1)//a*a

def rewrite(dst, spec_json):
    spec = json.load(open(spec_json))  # {tensor_name: f16_path}
    r = gguf.GGUFReader(SRC)
    ts = r.tensors
    subs = {}
    for t in ts:
        if t.name in spec:
            f16 = np.memmap(spec[t.name], dtype=np.float16, mode='r')
            n_elems = int(np.prod(t.shape))
            assert f16.size == n_elems, (t.name, f16.size, n_elems)
            subs[t.name] = f16
    assert len(subs) == len(spec), (len(subs), len(spec))
    print('substituting', len(subs), 'tensors', flush=True)
    base = min(int(t.data_offset) for t in ts)
    offs, cur = [], 0
    for t in ts:
        cur = align(cur)
        offs.append(cur)
        cur += subs[t.name].size*2 if t.name in subs else int(t.n_bytes)
    with open(SRC,'rb') as f:
        hdr = bytearray(f.read(base))
    pos = 24
    def rstr(b, p):
        n = struct.unpack_from('<Q', b, p)[0]; p += 8
        return b[p:p+n], p + n
    nkv = struct.unpack_from('<Q', hdr, 16)[0]
    for _ in range(nkv):
        k, pos = rstr(hdr, pos)
        t = struct.unpack_from('<I', hdr, pos)[0]; pos += 4
        if t == 8: _, pos = rstr(hdr, pos)
        elif t == 9:
            at = struct.unpack_from('<I', hdr, pos)[0]; pos += 4
            n = struct.unpack_from('<Q', hdr, pos)[0]; pos += 8
            if at == 8:
                for _ in range(n): _, pos = rstr(hdr, pos)
            else:
                pos += {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}[at]*n
        else:
            pos += {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}[t]
    out = bytearray(hdr)
    for i, t in enumerate(ts):
        name, pos = rstr(hdr, pos)
        nd = struct.unpack_from('<I', hdr, pos)[0]; pos += 4
        pos += 8*nd
        tt_pos = pos; pos += 4
        off_pos = pos; pos += 8
        if t.name in subs:
            struct.pack_into('<I', out, tt_pos, 1)
        struct.pack_into('<Q', out, off_pos, offs[i])
    with open(dst,'wb') as o:
        o.write(out)
        if o.tell() < base: o.write(b'\0'*(base - o.tell()))
        with open(SRC,'rb') as f:
            for i, t in enumerate(ts):
                target = base + offs[i]
                if o.tell() < target: o.write(b'\0'*(target - o.tell()))
                if t.name in subs:
                    f16 = subs[t.name]
                    step = 4*2**20
                    for s in range(0, f16.size, step):
                        o.write(f16[s:s+step].tobytes())
                else:
                    f.seek(int(t.data_offset))
                    left = int(t.n_bytes)
                    while left:
                        b = f.read(min(left, 8*2**20))
                        if not b: raise IOError('short read')
                        o.write(b); left -= len(b)
    print('written', dst, flush=True)

if __name__ == '__main__':
    rewrite(sys.argv[1], sys.argv[2])
