#!/usr/bin/env python3
"""Extended tensor-level codec tournament: scalar, vector quantization, mixed-bit allocation."""
import json,sys,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments'))
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,'/home/ubuntu/repos/llama.cpp/gguf-py')
from gguf import GGUFReader
from ngram_quantization_screen import fit_projections,load_gguf_rows,quantize_scalar
from ngram_trace_analysis import PLE_HEAD_OFFSETS
from phase2c_sensitivity_codec import ROW_WIDTH,TOTAL_ROWS,SEED,metrics,projection_error

def kmeans(x,k,seed,iters=25):
    rng=np.random.default_rng(seed)
    cent=x[rng.choice(len(x),k,replace=False)].astype(np.float32).copy()
    for _ in range(iters):
        d=((x[:,None,:]-cent[None,:,:])**2).sum(2)
        a=d.argmin(1)
        new=cent.copy()
        for j in range(k):
            xs=x[a==j]
            if len(xs):new[j]=xs.mean(0)
        if np.allclose(new,cent,rtol=1e-5,atol=1e-7):break
        cent=new
    return cent.astype(np.float32)

def bf16_round(x):
    return (((x.astype(np.float32).view(np.uint32)+0x8000)>>16).astype(np.uint32)<<16).view(np.float32)

def vq_rows(rows,cent,group=4):
    x=rows.reshape(len(rows),-1,group)
    recon=np.empty_like(x)
    indices=[]
    # vectorized assignment over all row-groups
    allx=x.reshape(-1,group)
    d=((allx[:,None,:]-cent[None,:,:])**2).sum(2)
    alla=d.argmin(1).astype(np.uint8)
    rec=cent[alla].reshape(rows.shape)
    return alla.reshape(len(rows),-1),bf16_round(rec.astype(np.float32))

def pack4(indices):
    flat=indices.reshape(-1)
    if len(flat)%2:flat=np.pad(flat,(0,1))
    return (flat[0::2] | (flat[1::2]<<4)).astype(np.uint8).tobytes()

def unpack4(data,nvals):
    b=np.frombuffer(data,dtype=np.uint8);out=np.empty(len(b)*2,dtype=np.uint8);out[0::2]=b&15;out[1::2]=b>>4
    return out[:nvals]

def summarize(records):
    by_head={}
    for x in records:
        if x['method']=='scalar1_rms':by_head[x['head']]=x['weighted_relative_error_mean']
    for x in records:
        x['weighted_error_ratio_vs_scalar1']=x['weighted_relative_error_mean']/by_head[x['head']]
    return records

def main():
    t0=time.time();rng=np.random.default_rng(SEED)
    reader=GGUFReader('/home/ubuntu/models/qwen4-ista/ngram/Qwen4-35B-A3B-ngram-BF16.gguf')
    key,value=fit_projections();proj=np.concatenate([key,value],0).astype(np.float32)
    screen=json.loads((ROOT/'results'/'phase2'/'ngram_quantization_screen.json').read_text())
    centers={b:np.array(next(x for x in screen['results'] if x['method']==f'scalar_lloyd_{b}bit_rms')['codebook'],dtype=np.float32) for b in [1,2]}
    allrec=[]
    for head in [0,1,2,8,15]:
        start=int(PLE_HEAD_OFFSETS[head]);end=int(PLE_HEAD_OFFSETS[head+1]) if head+1<len(PLE_HEAD_OFFSETS) else TOTAL_ROWS
        ids=rng.choice(end-start,320,replace=False);fit_ids=start+np.sort(ids[:128]);eval_ids=start+np.sort(ids[128:])
        fit=load_gguf_rows(reader,fit_ids);ev=load_gguf_rows(reader,eval_ids)
        ps=proj[:,head*ROW_WIDTH:(head+1)*ROW_WIDTH];hf=(ps.T@ps).astype(np.float32);hd=np.maximum(np.diag(hf),1e-12);hf=(hf/np.mean(hd)).astype(np.float32)
        cands=[]
        # scalar baselines: logical serialized bytes per row 18/34
        for bits in [1,2]:
            _,sc,rec=quantize_scalar(ev,centers[bits],'rms');cands.append((f'scalar{bits}_rms',18 if bits==1 else 34,rec,{}))
        # group-4 vector quantization trained only on fit rows
        xf=fit.reshape(len(fit),-1,4).reshape(-1,4)
        for bits,rowbytes in [(4,16),(8,32)]:
            cent=bf16_round(kmeans(xf,2**bits,SEED+head*17+bits,iters=20))
            idx,rec=vq_rows(ev,cent,4);cands.append((f'vq4d_{bits}bit',rowbytes,rec,{'codebook_rows':len(cent),'codebook_bytes':int(cent.size*2)}))
            if bits==4:
                blob=pack4(idx);rt=unpack4(blob,idx.size).reshape(idx.shape);packok=bool(np.array_equal(idx,rt))
            else:packok=True
        # mixed scalar allocation at mean 21.875 bytes/row, deterministic surrogate energy or random
        n=len(ev);k=int(np.floor(((21.875-18)/(34-18))*n))
        energy=np.sum((ev@hf)*ev,axis=1)
        _,_,rec1=quantize_scalar(ev,centers[1],'rms');_,_,rec2=quantize_scalar(ev,centers[2],'rms')
        for name,order in [('mixed_oracle_energy',np.argsort(-energy)),('mixed_random',rng.permutation(n))]:
            sel=np.zeros(n,dtype=bool);sel[order[:k]]=True;rec=rec1.copy();rec[sel]=rec2[sel]
            meanbytes=(18*(n-k)+34*k)/n
            cands.append((name,meanbytes,rec,{'rows_2bit':int(k),'fraction_2bit':float(k/n)}))
        for name,rowbytes,rec,extra in cands:
            m=metrics(ev,rec,hd,hf);m.update(projection_error(ev,rec,ps))
            allrec.append({'head':head,'method':name,'bytes_per_row_logical':float(rowbytes),'eval_rows':int(n),**m,**extra,'vq4_pack_roundtrip_exact':packok if name.startswith('vq4d') else None})
        print('done',head,flush=True)
    summarize(allrec)
    out={'seed':SEED,'scope':'tensor-level surrogate screen; H is projection energy, not full downstream Jacobian; VQ trained only on fit rows; mixed energy ranking is deterministic surrogate but not validated as functional importance','wall_time_s':time.time()-t0,'results':allrec}
    p=ROOT/'results'/'phase2c'/'codec_tournament.json';p.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({'out':str(p),'wall_time_s':out['wall_time_s']},indent=2))
if __name__=='__main__':main()
