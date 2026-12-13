#!/usr/bin/env python3
"""Paired distribution comparison for two llama-perplexity saved-logprob files."""
import sys,struct,time,json
from pathlib import Path
import numpy as np

def meta(path):
    d=Path(path).read_bytes()
    if d[:8]!=b'_logits_':raise ValueError('bad magic')
    n_ctx=struct.unpack_from('<I',d,8)[0];n_vocab,n_chunk=struct.unpack_from('<ii',d,12)
    nv=2*((n_vocab+1)//2)+4;row_bytes=nv*2;tok_off=20
    off=tok_off+n_chunk*n_ctx*4;nrows=n_ctx-1-n_ctx//2
    total=n_chunk*nrows
    if len(d)!=off+total*row_bytes:raise ValueError((len(d),off+total*row_bytes))
    arr=np.frombuffer(d,dtype=np.uint16,count=total*nv,offset=off).reshape(total,nv)
    return d,n_ctx,n_vocab,n_chunk,nrows,arr

def f32pair(u0,u1):
    bits=u0.astype(np.uint32)|(u1.astype(np.uint32)<<16)
    return bits.view(np.float32)

def compare(a,b):
    da,nc,nvocab,nchunk,nrows,aa=meta(a);db,nc2,nvocab2,nchunk2,nrows2,bb=meta(b)
    assert (nc,nvocab,nchunk,nrows)==(nc2,nvocab2,nchunk2,nrows2)
    total=aa.shape[0];bs=64
    kl=[];dlp=[];lpa=[];lpb=[];agree=[];tv=[];hell=[];top64ov=[];rows_out=[]
    first=nc//2
    positions=[]
    for chunk in range(nchunk):positions.extend(chunk*nc+first+r for r in range(nrows))
    for st in range(0,total,bs):
        en=min(total,st+bs)
        ua=aa[st:en];ub=bb[st:en]
        sa=f32pair(ua[:,0],ua[:,1]);ma=f32pair(ua[:,2],ua[:,3])
        sb=f32pair(ub[:,0],ub[:,1]);mb=f32pair(ub[:,2],ub[:,3])
        la=(ua[:,4:4+nvocab].astype(np.float32)*sa[:,None])+ma[:,None]
        lb=(ub[:,4:4+nvocab].astype(np.float32)*sb[:,None])+mb[:,None]
        # rows are saved as log-probabilities. Remove tiny exponentiation drift defensively.
        pa=np.exp(la);pb=np.exp(lb)
        pa=pa/np.sum(pa,axis=1,keepdims=True);pb=pb/np.sum(pb,axis=1,keepdims=True)
        k=np.sum(pa*(la-lb),axis=1)
        kl.append(k)
        tv.append(0.5*np.sum(np.abs(pa-pb),axis=1))
        hell.append(np.sqrt(np.maximum(0.0,1.0-np.sum(np.sqrt(pa*pb),axis=1))))
        ka=np.argpartition(pa,-64,axis=1)[:,-64:];kb=np.argpartition(pb,-64,axis=1)[:,-64:]
        ov=[]
        for ii in range(en-st):ov.append(len(set(ka[ii].tolist())&set(kb[ii].tolist()))/64.0)
        top64ov.append(np.array(ov,dtype=np.float32))
        ta=np.argmax(pa,axis=1);tb=np.argmax(pb,axis=1)
        agree.append((ta==tb).astype(np.float32))
        # compare logprob mass assigned by each model to baseline argmax token
        idx=np.arange(en-st)
        dlp.append(la[idx,ta]-lb[idx,ta])
        lpa.append(la[idx,ta]);lpb.append(lb[idx,ta])
    kl=np.concatenate(kl);agree=np.concatenate(agree);dlp=np.concatenate(dlp);lpa=np.concatenate(lpa);lpb=np.concatenate(lpb);tv=np.concatenate(tv);hell=np.concatenate(hell);top64ov=np.concatenate(top64ov)
    finite=np.isfinite(kl)
    order=np.argsort(kl)[-20:][::-1]
    worst=[{'row_index':int(i),'token_position':int(positions[i]),'kl_base_to_variant':float(kl[i]),'total_variation':float(tv[i]),'hellinger':float(hell[i]),'top1_same':bool(agree[i]>0),'top64_overlap':float(top64ov[i])} for i in order]
    return {'schema':'qwen4boom.saved-logprob-distribution-compare.v1','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'base_file':a,'variant_file':b,'n_ctx':int(nc),'n_vocab':int(nvocab),'rows_compared':int(total),'kl_base_to_variant_mean':float(np.mean(kl[finite])),'kl_base_to_variant_p50':float(np.percentile(kl[finite],50)),'kl_base_to_variant_p90':float(np.percentile(kl[finite],90)),'kl_base_to_variant_p99':float(np.percentile(kl[finite],99)),'kl_base_to_variant_max':float(np.max(kl[finite])),'top1_agreement_fraction':float(np.mean(agree)),'total_variation_mean':float(np.mean(tv)),'total_variation_p90':float(np.percentile(tv,90)),'hellinger_mean':float(np.mean(hell)),'hellinger_p90':float(np.percentile(hell,90)),'top64_overlap_mean':float(np.mean(top64ov)),'worst_kl_rows':worst,'mean_baseline_top_token_logprob_base':float(np.mean(lpa)),'mean_baseline_top_token_logprob_variant':float(np.mean(lpb)),'mean_top_token_logprob_delta_base_minus_variant':float(np.mean(dlp)),'boundary':'distribution comparison on saved quantized uint16 logprobs of two quantized runtime artifacts; measures divergence caused by the ablation on this corpus, not BF16 noninferiority'}
if __name__=='__main__':
    out=compare(sys.argv[1],sys.argv[2])
    if len(sys.argv)>3:Path(sys.argv[3]).write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
