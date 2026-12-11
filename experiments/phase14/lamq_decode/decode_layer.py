import sys, numpy as np, time, json
sys.path.insert(0, '/home/ubuntu/repos/qwen4-boom/experiments/phase14/lamq_decode')
from decode import load_safetensors, decode_matrix, rotation_matrix
from pathlib import Path

def decode_layer(lnum):
    tag = f'{lnum:02d}'
    out = Path(f'/tmp/p14/lamq/deq_l{lnum}'); out.mkdir(exist_ok=True)
    L = load_safetensors(f'/tmp/p14/lamq/layer_{tag}_packed.safetensors')
    LUT = load_safetensors('/tmp/p14/lamq/luts.safetensors')
    t0 = time.time()
    NE = 256
    if 'exp.gu.s_in' not in L:
        print(f'layer {lnum}: no expert tensors'); return None
    sgu = np.where(L['exp.gu.s_in'] < 0, -1.0, 1.0).astype(np.float64)
    Rgu = rotation_matrix(2048, sgu).astype(np.float32)
    gates = np.zeros((NE, 512, 2048), dtype=np.float32)
    ups = np.zeros((NE, 512, 2048), dtype=np.float32)
    downs = np.zeros((NE, 2048, 512), dtype=np.float32)
    tiers = sorted({k.split('.')[2] for k in L if k.startswith('exp.gu.rtr') and k.endswith('.codes')})
    fmtmap = {}
    # fmt codes: infer mapping from counts per tier in meta order
    fmts_present = sorted(set(int(x) for x in L['exp.gu.fmt']))
    # assume ascending bits order matches ascending fmt code
    for part, n_in in (('gu', 2048), ('dn', 512)):
        tiers_p = sorted({k.split('.')[2] for k in L if k.startswith(f'exp.{part}.rtr') and k.endswith('.codes')})
        eid_map = {}
        for t in tiers_p:
            for sl, eid in enumerate(L[f'exp.{part}.{t}.eids']):
                eid_map[int(eid)] = (t, sl)
        for e in range(NE):
            tier, sl = eid_map[e]
            bits = int(tier[3:])
            codes = L[f'exp.{part}.{tier}.codes'][sl]
            scales = L[f'exp.{part}.{tier}.scales'][sl].astype(np.float32)
            vals = LUT[f'rtr{bits}'].astype(np.float32) if f'rtr{bits}' in LUT else LUT[tier].astype(np.float32)
            W = decode_matrix(codes, scales, vals, n_in, bits)
            if part == 'gu':
                Weff = W @ Rgu
            else:
                sbits = L[f'exp.dn.{tier}.s_in_bits'][sl]
                bitsarr = np.unpackbits(sbits, bitorder='little')[:n_in]
                sgn = np.where(bitsarr == 1, 1.0, -1.0)
                R = rotation_matrix(n_in, sgn.astype(np.float64)).astype(np.float32)
                Weff = W @ R
            if part == 'gu':
                gates[e] = Weff[:512]; ups[e] = Weff[512:]
            else:
                downs[e] = Weff
    for arr, name in ((gates, 'gate'), (ups, 'up'), (downs, 'down')):
        arr.tofile(out / f'blk.{lnum}.ffn_{name}_exps.weight.f32')
    # bytes
    gu_total = dn_total = 0
    counts = {}
    gumap = {}
    for t in sorted({k.split('.')[2] for k in L if k.startswith('exp.gu.rtr') and k.endswith('.codes')}):
        for sl, eid in enumerate(L[f'exp.gu.{t}.eids']):
            gumap[int(eid)] = t
    dnmap = {}
    for t in sorted({k.split('.')[2] for k in L if k.startswith('exp.dn.rtr') and k.endswith('.codes')}):
        for sl, eid in enumerate(L[f'exp.dn.{t}.eids']):
            dnmap[int(eid)] = t
    for e in range(NE):
        tg = gumap[e]; bg = int(tg[3:])
        td = dnmap[e]; bd = int(td[3:])
        gu_total += 1024 * (2048//32*bg) * 4 + 1024*2
        dn_total += 2048 * (512//32*bd) * 4 + 2048*2 + 64
        counts[tg] = counts.get(tg, 0) + 1
    gu_total += 2048
    idx = {}
    per_third = gu_total/2
    for role, bts in (('gate', per_third), ('up', per_third), ('down', dn_total)):
        n_out, n_in = (512, 2048) if role != 'down' else (2048, 512)
        idx[f'blk.{lnum}.ffn_{role}_exps.weight'] = dict(file=f'blk.{lnum}.ffn_{role}_exps.weight.qraw',
            dims=[n_in, n_out, NE], type='lamq_rtr', bytes=int(bts))
    json.dump(idx, open(out/'extract_index.json','w'), indent=1)
    meta = dict(total=int(gu_total+dn_total), tier_counts=counts, time=round(time.time()-t0,1))
    json.dump(meta, open(out/'lamq_bytes.json','w'))
    print(f'layer {lnum}: bytes {gu_total+dn_total:,} tiers {counts} time {meta["time"]}s')
    return meta

if __name__ == '__main__':
    for l in (0, 10, 20, 39):
        decode_layer(l)
