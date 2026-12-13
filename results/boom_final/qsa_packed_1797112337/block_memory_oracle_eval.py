#!/usr/bin/env python3
"""Block-memory attention oracle evaluator (analysis only, no runtime implementation).
Input: directory of qcap files for aligned Kcur/qsa_qcur/Vcur captures (same run, same ctx).
For each 128-token block: mu=mean key, rho=max||k-mu||; upper logit bound q.mu/sqrt(d)+||q||rho/sqrt(d);
omitted mass bound U/(Z_ret+U); value error <= 2 max||v|| x mass. Reports omitted mass, tightness
vs exact mass, selection cost/bytes, sensitivity by layer/head/position."""
import sys, json, struct, os
import numpy as np

def read_qcap(path):
    recs=[]
    with open(path,'rb') as f:
        while True:
            h=f.read(96)
            if len(h)<96: break
            magic=h[:8]
            if magic!=b'QCAP0001': break
            name_len,elem_type,ndim,flags=struct.unpack('<IIII',h[8:24])
            ne=struct.unpack('<4q',h[24:56]); nb=struct.unpack('<4q',h[56:88])
            payload=struct.unpack('<Q',h[88:96])[0]
            name=f.read(name_len).decode()
            data=np.frombuffer(f.read(int(payload)),dtype=np.float32).reshape(ne[::-1])
            recs.append((name,ne,data))
    return recs

def evaluate(krecs,qrecs,vrecs,block=128,d=256):
    out=[]
    for (kn,ke,k),(qn,qe,q),(vn,ve,v) in zip(krecs,qrecs,vrecs):
        # shapes dense-packed [tok,head,dim] after reshape ne reversed: ne=(dim,heads,tokens,1)->array shape (1,tokens,heads,dim)
        k=k[0]; q=q[0]; v=v[0]
        T=k.shape[0]
        nb=T//block
        if nb<2: continue
        res={'tensor':kn,'tokens':T,'blocks':nb,'per_head':[]}
        for h in range(k.shape[1]):
            kh=k[:,h,:]; qh=q[:,h,:]; vh=v[:,h,:]
            scale=1.0/np.sqrt(d)
            ms=[];tight=[];cost=[]
            vmax=np.abs(vh).max()
            for t in range(nb*block, T):
                qq=qh[t]
                logits=kh[:t]@qq*scale
                z=np.exp(logits-logits.max()); exact=z/z.sum()
                # block bounds for all complete blocks
                nbcomp=(t)//block
                uppers=[]
                for b in range(nbcomp):
                    blk=kh[b*block:(b+1)*block]
                    mu=blk.mean(0); rho=np.linalg.norm(blk-mu,axis=1).max()
                    uppers.append(block*np.exp((qq@mu+np.linalg.norm(qq)*rho)*scale - logits.max()))
                # select top-8 blocks by upper bound, exact-mass the rest omitted
                uppers=np.array(uppers)
                order=np.argsort(-uppers)
                for keep in (4,8,16):
                    if nbcomp<=keep: continue
                    kept=order[:keep]
                    zret=sum(z[b*block:(b+1)*block].sum() for b in kept)
                    U=sum(uppers[b] for b in order[keep:])
                    mass_bound=U/(zret+U) if zret+U>0 else 1.0
                    zomitted=sum(z[b*block:(b+1)*block].sum() for b in order[keep:] if b*block<t)
                    ms.append((keep,float(mass_bound),float(zomitted/(z.sum())),float(2*vmax*mass_bound)))
            res['per_head'].append({'head':h,'samples':ms[:5]})
        out.append(res)
    return out

if __name__=='__main__':
    print(json.dumps({'error':'script template - wire to actual qcap directory layout'},indent=1))
