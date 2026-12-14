import struct, sys, numpy as np, gguf

SRC = '/home/ubuntu/work/devin2/active_candidate/hybrid_joined.gguf'

def align(x, a=32): return (x + a - 1)//a*a

def rewrite(dst, f16_path):
    r = gguf.GGUFReader(SRC)
    ts = r.tensors
    oi = next(i for i,t in enumerate(ts) if t.name == 'output.weight')
    out_t = ts[oi]
    f16 = np.memmap(f16_path, dtype=np.float16, mode='r')
    n_elems = int(np.prod(out_t.shape))
    assert f16.size == n_elems, (f16.size, n_elems)
    # data section base: first tensor absolute offset minus its (zero) relative offset — find min data_offset
    base = min(int(t.data_offset) for t in ts)  # first tensor starts exactly at data base since offsets monotonic from 0
    # verify first tensor rel offset zero: absolute base == data section start
    print('data base', base, 'output idx', oi, flush=True)
    # new layout: sequential with 32-alignment, output replaced size
    new_nb = n_elems * 2
    offs, cur = [], 0
    for i, t in enumerate(ts):
        cur = align(cur)
        offs.append(cur)
        cur += new_nb if i == oi else int(t.n_bytes)
    # read original header bytes verbatim up to base, then patch? — simpler: copy header region verbatim and then patch tensor info for output type+ all offsets.
    # Because offsets change, we must rewrite tensor infos. Extract raw header:
    with open(SRC,'rb') as f:
        hdr = bytearray(f.read(base))
    # locate tensor infos by scanning: parse manually with struct on the header copy.
    pos = 24
    def rstr(b, p):
        n = struct.unpack_from('<Q', b, p)[0]; p += 8
        return b[p:p+n], p + n
    # skip kvs
    import gguf as g
    nkv = struct.unpack_from('<Q', hdr, 16)[0]
    nt = struct.unpack_from('<Q', hdr, 8)[0]
    # gguf layout: magic(4) ver(4) nt(8) nkv(8)
    for _ in range(nkv):
        k, pos = rstr(hdr, pos)
        t = struct.unpack_from('<I', hdr, pos)[0]; pos += 4
        if t == 8:
            _, pos = rstr(hdr, pos)
        elif t == 9:
            at = struct.unpack_from('<I', hdr, pos)[0]; pos += 4
            n = struct.unpack_from('<Q', hdr, pos)[0]; pos += 8
            if at == 8:
                for _ in range(n):
                    _, pos = rstr(hdr, pos)
            else:
                pos += {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}[at]*n
        else:
            pos += {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}[t]
    # now patch tensor infos in place: for each tensor, rewrite type (only output) and offset (all)
    out = bytearray(hdr)
    for i in range(len(ts)):
        name, pos = rstr(hdr, pos)
        nd = struct.unpack_from('<I', hdr, pos)[0]; pos += 4
        pos += 8*nd
        tt_pos = pos; pos += 4
        off_pos = pos; pos += 8
        if i == oi:
            struct.pack_into('<I', out, tt_pos, 1)  # F16
        struct.pack_into('<Q', out, off_pos, offs[i])
    assert pos <= base, (pos, base)
    print('header patched, writing data', flush=True)
    with open(dst,'wb') as o:
        o.write(out)
        if o.tell() < base: o.write(b'\0'*(base - o.tell()))
        with open(SRC,'rb') as f:
            for i, t in enumerate(ts):
                target = base + offs[i]
                if o.tell() < target: o.write(b'\0'*(target - o.tell()))
                if i == oi:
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
                if i % 200 == 0: print('tensor', i, '/', len(ts), flush=True)
    print('written', dst, flush=True)

if __name__ == '__main__':
    rewrite(sys.argv[1], sys.argv[2])
