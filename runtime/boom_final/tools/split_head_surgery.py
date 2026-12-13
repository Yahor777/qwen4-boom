#!/usr/bin/env python3
"""split-head GGUF surgery: output.weight -> output_hi.weight (byte-exact hi rows) + output_lo.weight (q4_K requant).

streaming production-safe: bounded memory. never loads full file. copies non-output payloads in chunks.
requires q4k_helper binary for exact ggml reference dequant/quant.
"""
import struct, sys, os, subprocess, hashlib, json, tempfile, mmap

GGML_TYPES = {  # ground truth from ggml_type_size/ggml_blck_size at pinned build
    0: (1, 4),  # f32
    1: (1, 2),  # f16
    2: (32, 18),  # q4_0
    3: (32, 20),  # q4_1
    6: (32, 22),  # q5_0
    7: (32, 24),  # q5_1
    8: (32, 34),  # q8_0
    9: (32, 36),  # q8_1
    10: (256, 84),  # q2_K
    11: (256, 110),  # q3_K
    12: (256, 144),  # q4_K
    13: (256, 176),  # q5_K
    14: (256, 210),  # q6_K
    15: (256, 292),  # q8_K
    16: (256, 66),  # iq2_xxs
    17: (256, 74),  # iq2_xs
    18: (256, 98),  # iq3_xxs
    19: (256, 50),  # iq1_s
    20: (32, 18),  # iq4_nl
    21: (256, 110),  # iq3_s
    22: (256, 82),  # iq2_s
    23: (256, 136),  # iq4_xs
    24: (1, 1),  # i8
    25: (1, 2),  # i16
    26: (1, 4),  # i32
    27: (1, 8),  # i64
    28: (1, 8),  # f64
    29: (256, 56),  # iq1_m
    30: (1, 2),  # bf16
    34: (256, 54),  # tq1_0
    35: (256, 66),  # tq2_0
    39: (32, 17),  # mxfp4
    40: (64, 36),  # nvfp4
    41: (128, 18),  # q1_0
    42: (64, 18),  # q2_0
    43: (1, 1),  # f8_e4m3
}
TNAME = {v:k for k,v in {0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',6:'Q5_0',8:'Q8_0',12:'Q4_K',13:'Q5_K',14:'Q6_K'}.items()}
Q4K = 12
CHUNK = 16*1024*1024

def sha256_file(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        while True:
            b = f.read(CHUNK)
            if not b: break
            h.update(b)
    return h.hexdigest()

def read_header(f):
    """parse gguf header from file object, streaming. returns metadata dict and list of tensor infos with absolute payload offsets."""
    assert f.read(4) == b'GGUF', 'bad magic'
    ver = struct.unpack('<I', f.read(4))[0]
    assert ver == 3
    nt, nkv = struct.unpack('<QQ', f.read(16))
    kv_bytes = bytearray()
    for _ in range(nkv):
        start_len = struct.unpack('<Q', f.read(8))[0]
        kv_bytes += struct.pack('<Q', start_len)
        key = f.read(start_len); kv_bytes += key
        vt = struct.unpack('<I', f.read(4))[0]
        kv_bytes += struct.pack('<I', vt)
        sz = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
        if vt == 9:
            et, cnt = struct.unpack('<IQ', f.read(12))
            kv_bytes += struct.pack('<IQ', et, cnt)
            if et == 8:
                for _ in range(cnt):
                    sl = struct.unpack('<Q', f.read(8))[0]
                    kv_bytes += struct.pack('<Q', sl) + f.read(sl)
            else:
                b = f.read(sz[et]*cnt); kv_bytes += b
        elif vt == 8:
            sl = struct.unpack('<Q', f.read(8))[0]
            kv_bytes += struct.pack('<Q', sl) + f.read(sl)
        else:
            kv_bytes += f.read(sz[vt])
    tensors = []
    for _ in range(nt):
        nl = struct.unpack('<Q', f.read(8))[0]
        name = f.read(nl).decode()
        nd = struct.unpack('<I', f.read(4))[0]
        dims = struct.unpack('<'+'Q'*nd, f.read(8*nd))
        tt = struct.unpack('<I', f.read(4))[0]
        off = struct.unpack('<Q', f.read(8))[0]
        tensors.append({'name':name,'dims':dims,'type':tt,'offset':off})
    header_end = f.tell()
    return {'tensors':tensors,'kv_bytes':bytes(kv_bytes),'nkv':nkv,'header_end':header_end}

def tensor_nbytes(t):
    bs, ts = GGML_TYPES[t['type']]
    ne = 1
    for d in t['dims']: ne *= d
    assert ne % bs == 0
    return ne//bs*ts

def copy_range(fin, fout, nbytes, chunk=CHUNK):
    left = nbytes
    while left > 0:
        b = fin.read(min(chunk, left))
        if not b: raise IOError('short read')
        fout.write(b)
        left -= len(b)

def main():
    if len(sys.argv) < 5:
        print('usage: split_head_surgery.py in.gguf out.gguf split_row helper_path')
        return 1
    src, dst, split_row, helper = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    fin = open(src,'rb')
    hdr = read_header(fin)
    tensors = hdr['tensors']
    outs = [t for t in tensors if t['name'] == 'output.weight']
    if len(outs) != 1:
        print('FAIL: output.weight not found exactly once'); return 1
    out_t = outs[0]
    convert_from_f32 = False
    if out_t['type'] == 0:
        convert_from_f32 = True
    elif out_t['type'] != 13:
        print(f"FAIL: output.weight type {out_t['type']}, expected Q5_K=13 (or F32=0 fixture)"); return 1
    if len(out_t['dims']) != 2:
        print('FAIL: output.weight must be 2D'); return 1
    n_embd, n_vocab = out_t['dims']
    if split_row <= 0 or split_row >= n_vocab:
        print('FAIL: split_row outside (0, n_vocab)'); return 1
    bs, ts = GGML_TYPES[13]
    if n_embd % bs:
        print('FAIL: n_embd not divisible by q5_K block'); return 1
    row_q5k = n_embd//bs*ts
    q4bs, q4ts = GGML_TYPES[Q4K]
    row_q4k = n_embd//q4bs*q4ts
    align = 32
    data_start = ((hdr['header_end'] + align - 1)//align)*align

    # stage 1: extract output rows to tempfiles (bounded memory: stream to disk)
    tmp = tempfile.mkdtemp()
    q5k_path = os.path.join(tmp,'out.q5k')
    src_off = data_start + out_t['offset']
    with open(q5k_path,'wb') as qo:
        if convert_from_f32:
            f32b = n_embd*n_vocab*4
            fin.seek(src_off)
            f32p = os.path.join(tmp,'out.f32')
            with open(f32p,'wb') as ff:
                copy_range(fin, ff, f32b)
            subprocess.run([helper,'quant_q5k',f32p,q5k_path,str(n_embd*n_vocab)], check=True)
            os.unlink(f32p)
        else:
            fin.seek(src_off)
            copy_range(fin, qo, row_q5k*n_vocab)
    src_size = os.path.getsize(src)
    hi_bytes_len = split_row*row_q5k
    lo_bytes_len = (n_vocab-split_row)*row_q5k
    # hash hi region streaming
    h_hi = hashlib.sha256()
    with open(q5k_path,'rb') as qf:
        left = hi_bytes_len
        while left > 0:
            b = qf.read(min(CHUNK,left)); h_hi.update(b); left -= len(b)
    # stage 2: lo rows -> dequant -> quant q4k (helper handles full tensor in memory inside C; file IO bounded here)
    lo_in = os.path.join(tmp,'lo.bin'); lo_f32 = os.path.join(tmp,'lo.f32'); lo_q4k = os.path.join(tmp,'lo.q4k')
    with open(q5k_path,'rb') as qf, open(lo_in,'wb') as lf:
        qf.seek(hi_bytes_len)
        copy_range(qf, lf, lo_bytes_len)
    # chunked conversion: bounded rows per helper invocation so peak memory stays small
    ROWS_CHUNK = 4096
    n_lo = n_vocab - split_row
    with open(lo_in,'rb') as li, open(lo_q4k,'wb') as qo:
        pos_row = 0
        cin = os.path.join(tmp,'c.bin'); cf32 = os.path.join(tmp,'c.f32'); cq = os.path.join(tmp,'c.q4k')
        while pos_row < n_lo:
            rows = min(ROWS_CHUNK, n_lo - pos_row)
            with open(cin,'wb') as cf:
                copy_range(li, cf, rows*row_q5k)
            subprocess.run([helper,'dequant_q5k',cin,cf32,str(rows*n_embd)], check=True)
            subprocess.run([helper,'quant_q4k',cf32,cq,str(rows*n_embd)], check=True)
            with open(cq,'rb') as cqin:
                copy_range(cqin, qo, rows*row_q4k)
            pos_row += rows
    for p in (lo_in, os.path.join(tmp,'c.bin'), os.path.join(tmp,'c.f32'), os.path.join(tmp,'c.q4k')):
        if os.path.exists(p): os.unlink(p)
    lo_q4k_len = os.path.getsize(lo_q4k)
    assert lo_q4k_len == (n_vocab-split_row)*row_q4k, f'q4k size mismatch {lo_q4k_len}'

    # stage 3: write output file incrementally
    # compute new header size deterministically
    def entry_len(name, nd):
        return 8+len(name)+4+8*nd+4+8
    seq = []
    for t in tensors:
        if t['name'] == 'output.weight':
            seq.append(('output_hi.weight', 2, 13, 'HI'))
            seq.append(('output_lo.weight', 2, Q4K, 'LO'))
        else:
            seq.append((t['name'], len(t['dims']), t['type'], t))
    nt_new = len(tensors)+1
    header_len = 4+4+16+len(hdr['kv_bytes']) + sum(entry_len(s[0],s[1]) for s in seq)
    data_start_new = ((header_len+align-1)//align)*align
    # assign offsets aligned
    offsets = []
    cur = 0
    sizes = []
    for s in seq:
        pad = (align - cur%align)%align
        cur += pad
        offsets.append(cur)
        if s[3] == 'HI': nb = hi_bytes_len
        elif s[3] == 'LO': nb = lo_q4k_len
        else: nb = tensor_nbytes(s[3])
        sizes.append(nb)
        cur += nb
    with open(dst,'wb') as fout:
        fout.write(b'GGUF'+struct.pack('<I',3)+struct.pack('<QQ',nt_new,hdr['nkv']))
        fout.write(hdr['kv_bytes'])
        for s, off in zip(seq, offsets):
            name = s[0].encode()
            fout.write(struct.pack('<Q',len(name))+name)
            if s[3] == 'HI':
                fout.write(struct.pack('<I',2)+struct.pack('<QQ',n_embd,split_row)+struct.pack('<I',13)+struct.pack('<Q',off))
            elif s[3] == 'LO':
                fout.write(struct.pack('<I',2)+struct.pack('<QQ',n_embd,n_vocab-split_row)+struct.pack('<I',Q4K)+struct.pack('<Q',off))
            else:
                t = s[3]
                fout.write(struct.pack('<I',len(t['dims']))+struct.pack('<'+'Q'*len(t['dims']),*t['dims'])+struct.pack('<I',t['type'])+struct.pack('<Q',off))
        pad0 = data_start_new - fout.tell()
        assert pad0 >= 0
        fout.write(b'\x00'*pad0)
        # payloads in seq order
        for s, nb in zip(seq, sizes):
            curpad = (align - fout.tell()%align)%align  # offsets are data-relative; alignment relative to data_start_new which is aligned, so file position alignment matches
            # simpler: write padding based on tracked position relative to data start
            pos_rel = fout.tell() - data_start_new
            pad = (align - pos_rel%align)%align
            fout.write(b'\x00'*pad)
            if s[3] == 'HI':
                with open(q5k_path,'rb') as qf:
                    copy_range(qf, fout, hi_bytes_len)
            elif s[3] == 'LO':
                with open(lo_q4k,'rb') as lf:
                    copy_range(lf, fout, lo_q4k_len)
            else:
                t = s[3]
                fin.seek(data_start + t['offset'])
                copy_range(fin, fout, nb)
    fin.close()
    rep = {
        'tool':'split_head_surgery.py streaming-v2',
        'src_sha256': sha256_file(src),
        'dst_sha256': sha256_file(dst),
        'split_row': split_row, 'n_vocab': n_vocab, 'n_embd': n_embd,
        'hi_sha256': h_hi.hexdigest(),
        'lo_q4k_sha256': sha256_file(lo_q4k),
        'src_bytes': src_size,
        'dst_bytes': os.path.getsize(dst),
        'delta_bytes': os.path.getsize(dst)-src_size,
        'converted_from_f32': convert_from_f32,
        'memory_bound':'streaming: 16MB copy chunks; lo conversion chunked at 4096 rows/helper-call (peak ~33MB f32 + quant buffers for 2048 embd); no full-file loads',
    }
    print(json.dumps(rep, indent=1))
    return 0

if __name__ == '__main__':
    sys.exit(main())
