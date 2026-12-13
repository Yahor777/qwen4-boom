#!/usr/bin/env python3
"""one-layer expert q3_K -> q2_K repack diagnostic (SPEED/KERNEL-PROBE ONLY - requant values are not quality evidence).

streaming/bounded memory. converts exactly one layer's ffn_gate_up_exps.weight + ffn_down_exps.weight
q3_K -> q2_K using exact ggml reference dequant/quant. all other tensors byte-preserved.
requires q4k_helper binary (extended with quant_q2k/dequant_q3k modes).
"""
import struct, sys, os, subprocess, hashlib, json, tempfile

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
Q2K, Q3K = 10, 11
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
    assert f.read(4) == b'GGUF'
    ver = struct.unpack('<I', f.read(4))[0]
    assert ver == 3
    nt, nkv = struct.unpack('<QQ', f.read(16))
    kv_bytes = bytearray()
    sz = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    for _ in range(nkv):
        kl = struct.unpack('<Q', f.read(8))[0]
        kv_bytes += struct.pack('<Q', kl) + f.read(kl)
        vt = struct.unpack('<I', f.read(4))[0]
        kv_bytes += struct.pack('<I', vt)
        if vt == 9:
            et, cnt = struct.unpack('<IQ', f.read(12))
            kv_bytes += struct.pack('<IQ', et, cnt)
            if et == 8:
                for _ in range(cnt):
                    sl = struct.unpack('<Q', f.read(8))[0]
                    kv_bytes += struct.pack('<Q', sl) + f.read(sl)
            else:
                kv_bytes += f.read(sz[et]*cnt)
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
    return {'tensors':tensors,'kv_bytes':bytes(kv_bytes),'nkv':nkv,'header_end':f.tell()}

def copy_range(fin, fout, nbytes, chunk=CHUNK):
    left = nbytes
    while left > 0:
        b = fin.read(min(chunk, left))
        if not b: raise IOError('short read')
        fout.write(b)
        left -= len(b)

def tensor_nbytes(t, types=GGML_TYPES):
    bs, ts = types[t['type']]
    ne = 1
    for d in t['dims']: ne *= d
    assert ne % bs == 0, f"{t['name']} ne{ne} not divisible by {bs}"
    return ne//bs*ts

def convert_tensor_q2k(fin, src_off, nbytes_q3k, nelems, helper, tmp, rows_chunk_elems, row_q3k, row_q2k, convert_from_f32):
    """stream rows -> chunked dequant/requant -> returns path of q2k payload file"""
    q3k_src = os.path.join(tmp,'tin.bin')
    q2k_out = os.path.join(tmp,'tout.q2k')
    if convert_from_f32:
        # fixture path: f32 -> q2k directly (no q3k intermediate needed for probe)
        f32p = os.path.join(tmp,'tin.f32')
        fin.seek(src_off)
        with open(f32p,'wb') as ff:
            copy_range(fin, ff, nelems*4)
        # chunked quant
        fin2 = open(f32p,'rb')
        out = open(q2k_out,'wb')
        cin = os.path.join(tmp,'c.f32'); cq = os.path.join(tmp,'c.q')
        left = nelems
        while left > 0:
            n = min(rows_chunk_elems, left)
            with open(cin,'wb') as cf:
                copy_range(fin2, cf, n*4)
            subprocess.run([helper,'quant_q2k',cin,cq,str(n)], check=True)
            with open(cq,'rb') as qf:
                copy_range(qf, out, n//256*84)
            left -= n
        fin2.close(); out.close()
        os.unlink(f32p)
        return q2k_out
    # production path: q3k -> dequant -> q2k, chunked
    fin.seek(src_off)
    with open(q3k_src,'wb') as qf:
        copy_range(fin, qf, nbytes_q3k)
    inp = open(q3k_src,'rb')
    out = open(q2k_out,'wb')
    cin = os.path.join(tmp,'c.bin'); cf32 = os.path.join(tmp,'c.f32'); cq = os.path.join(tmp,'c.q')
    left = nelems
    while left > 0:
        n = min(rows_chunk_elems, left)
        with open(cin,'wb') as cf:
            copy_range(inp, cf, n//256*110)
        subprocess.run([helper,'dequant_q3k',cin,cf32,str(n)], check=True)
        subprocess.run([helper,'quant_q2k',cf32,cq,str(n)], check=True)
        with open(cq,'rb') as qf:
            copy_range(qf, out, n//256*84)
        left -= n
    inp.close(); out.close()
    os.unlink(q3k_src)
    return q2k_out

def main():
    if len(sys.argv) < 5:
        print('usage: repack_expert_q2k.py in.gguf out.gguf layer_idx helper_path')
        return 1
    src, dst, layer, helper = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    only = sys.argv[5].split(',') if len(sys.argv) > 5 else None  # e.g. gate_up or down - diagnostic partial mode
    fin = open(src,'rb')
    hdr = read_header(fin)
    tensors = hdr['tensors']
    gu_name = f'blk.{layer}.ffn_gate_up_exps.weight'
    dn_name = f'blk.{layer}.ffn_down_exps.weight'
    want = set()
    if only is None or 'gate_up' in only: want.add(gu_name)
    if only is None or 'down' in only: want.add(dn_name)
    targets = {t['name']:t for t in tensors if t['name'] in want}
    if len(targets) != len(want):
        print(f'FAIL: target tensors not found for layer {layer}'); return 1
    for nm, t in targets.items():
        if t['type'] not in (Q3K, 0):
            print(f"FAIL: {nm} type {t['type']} - expected q3_K=11 production or F32=0 fixture"); return 1
    align = 32
    data_start = ((hdr['header_end']+align-1)//align)*align
    tmp = tempfile.mkdtemp()
    conv = {}
    manifest_targets = {}
    for nm, t in targets.items():
        ne = 1
        for d in t['dims']: ne *= d
        if ne % 256:
            print(f'FAIL: {nm} nelems {ne} not divisible by 256'); return 1
        if t['type'] == Q3K and t['dims'][0] % 256:
            print(f'FAIL: {nm} ne0 {t["dims"][0]} not divisible by 256 - invalid for row-quantized q3_K/q2_K (production n_embd must satisfy this)'); return 1
        convert_from_f32 = (t['type'] == 0)
        if convert_from_f32:
            nbytes_src = ne*4
        else:
            nbytes_src = tensor_nbytes(t)
        # chunk rows: keep each chunk multiple of 256 elems, ~8MB q3k per chunk
        rows_chunk_elems = 256*1024*8
        q2k_path = convert_tensor_q2k(fin, data_start+t['offset'], nbytes_src, ne, helper, tmp, rows_chunk_elems, None, None, convert_from_f32)
        conv[nm] = {'path':q2k_path,'nelems':ne,'dims':t['dims'],'convert_from_f32':convert_from_f32,'src_type':t['type']}
        manifest_targets[nm] = {'q2k_sha256': sha256_file(q2k_path), 'q2k_bytes': os.path.getsize(q2k_path), 'src_bytes': nbytes_src, 'nelems': ne}
    # write output gguf
    def entry_len(name, nd):
        return 8+len(name)+4+8*nd+4+8
    seq = []
    for t in tensors:
        if t['name'] in conv:
            seq.append((t['name'], len(t['dims']), Q2K, t))
        else:
            seq.append((t['name'], len(t['dims']), t['type'], t))
    nt_new = len(tensors)
    header_len = 4+4+16+len(hdr['kv_bytes']) + sum(entry_len(s[0],s[1]) for s in seq)
    data_start_new = ((header_len+align-1)//align)*align
    offsets = []
    sizes = []
    cur = 0
    for s in seq:
        pad = (align - cur%align)%align
        cur += pad
        offsets.append(cur)
        if s[0] in conv:
            nb = conv[s[0]]['nelems']//256*84
        else:
            nb = tensor_nbytes(s[3])
        sizes.append(nb)
        cur += nb
    with open(dst,'wb') as fout:
        fout.write(b'GGUF'+struct.pack('<I',3)+struct.pack('<QQ',nt_new,hdr['nkv']))
        fout.write(hdr['kv_bytes'])
        for s, off in zip(seq, offsets):
            name = s[0].encode()
            fout.write(struct.pack('<Q',len(name))+name)
            fout.write(struct.pack('<I',len(s[3]['dims']))+struct.pack('<'+'Q'*len(s[3]['dims']),*s[3]['dims']))
            fout.write(struct.pack('<I',s[2]))
            fout.write(struct.pack('<Q',off))
        pad0 = data_start_new - fout.tell()
        assert pad0 >= 0
        fout.write(b'\x00'*pad0)
        for s, nb in zip(seq, sizes):
            pos_rel = fout.tell() - data_start_new
            pad = (align - pos_rel%align)%align
            fout.write(b'\x00'*pad)
            if s[0] in conv:
                with open(conv[s[0]]['path'],'rb') as cf:
                    copy_range(cf, fout, nb)
            else:
                fin.seek(data_start + s[3]['offset'])
                copy_range(fin, fout, nb)
    fin.close()
    rep = {
        'tool':'repack_expert_q2k.py - SPEED/KERNEL-PROBE ONLY, requant values are NOT quality evidence',
        'layer': layer,
        'src_sha256': sha256_file(src),
        'dst_sha256': sha256_file(dst),
        'src_bytes': os.path.getsize(src),
        'dst_bytes': os.path.getsize(dst),
        'delta_bytes': os.path.getsize(dst)-os.path.getsize(src),
        'targets': manifest_targets,
    }
    print(json.dumps(rep, indent=1))
    return 0

if __name__ == '__main__':
    sys.exit(main())
