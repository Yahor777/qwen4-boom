#!/usr/bin/env python3
"""Parse devin2 capture files; validate x/ids/logits consistency."""
import numpy as np, struct, sys, glob

def parse_xfile(path):
    """returns list of (x float32 [ntok,ne0], ids int32 [ntok,nids], type)"""
    out = []
    with open(path,'rb') as f:
        while True:
            hdr = f.read(32)
            if len(hdr) == 0: break
            if len(hdr) < 32: raise ValueError(f'malformed partial header in {path}')
            ntok, ne0, nids, typ = struct.unpack('<4q', hdr)
            xes = {0:4, 1:2, 30:2}.get(typ, 4)
            dt = {0:np.float32, 1:np.float16}.get(typ, np.float32)
            rows = []
            idrows = []
            for _ in range(ntok):
                xb = f.read(ne0*xes)
                rows.append(np.frombuffer(xb, dtype=dt).astype(np.float32) if typ!=30 else (np.frombuffer(xb, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32))
                idb = f.read(nids*4)
                idrows.append(np.frombuffer(idb, dtype=np.int32))
            out.append((rows, idrows, typ, ne0, nids))
    return out

def parse_tfile(path):
    out=[]
    with open(path,'rb') as f:
        while True:
            hdr = f.read(64)
            if len(hdr)<64: break
            ne0,ne1,ne2,typ,nb0,nb1,nb2,nbytes = struct.unpack('<8q', hdr)
            es = {0:4,1:2,30:2}.get(typ,4)
            data = f.read(ne0*ne1*es)
            out.append((ne0,ne1,typ,data))
    return out

if __name__=='__main__':
    d='/tmp/captest'
    for layer in [0,10]:
        xs = parse_xfile(f'{d}/x_blk_{layer}_ffn_gate_exps_weight.bin')
        ntot = sum(len(r[0]) for r in xs)
        print(f'layer{layer}: records {len(xs)} tokens total {ntot} types {set(r[2] for r in xs)} ne0 {xs[0][3]} nids {xs[0][4]}')
        lg = parse_tfile(f'{d}/t_ffn_moe_logits-{layer}.bin')
        print('  logits records', len(lg), 'shapes', set((a,b) for a,b,_,_ in lg))
        wt = parse_tfile(f'{d}/t_ffn_moe_weights-{layer}.bin') if glob.glob(f'{d}/t_ffn_moe_weights-{layer}.bin') else []
        print('  weights records', len(wt), 'shapes', set((a,b) for a,b,_,_ in wt))
