#!/usr/bin/env python3
import sys,json,time
sys.path.insert(0,'/home/ubuntu/repos/qwen4-boom/runtime/boom_final/tools')
import numpy as np
from compare_saved_logprob_files import meta,f32pair

def row_kl(a,b):
    da,nc,nvocab,nchunk,nrows,aa=meta(a);db,nc2,nvocab2,nchunk2,nrows2,bb=meta(b)
    assert (nc,nvocab,nchunk,nrows)==(nc2,nvocab2,nchunk2,nrows2)
    total=aa.shape[0];bs=64
    first=nc//2
    positions=np.array([chunk*nc+first+r for chunk in range(nchunk) for r in range(nrows)],dtype=np.int32)
    out=np.empty(total,dtype=np.float32)
    for st in range(0,total,bs):
        en=min(total,st+bs);ua=aa[st:en];ub=bb[st:en]
        sa=f32pair(ua[:,0],ua[:,1]);ma=f32pair(ua[:,2],ua[:,3]);sb=f32pair(ub[:,0],ub[:,1]);mb=f32pair(ub[:,2],ub[:,3])
        la=(ua[:,4:4+nvocab].astype(np.float32)*sa[:,None])+ma[:,None]
        lb=(ub[:,4:4+nvocab].astype(np.float32)*sb[:,None])+mb[:,None]
        out[st:en]=np.sum(np.exp(la)*(la-lb),axis=1)
    return positions,out
base='/home/ubuntu/boom_raw_artifacts_b65086/'
variants={
 'q8k_f16v':'mixedheldout_q8k_f16v_logits.kld',
 'q8kv':'mixedheldout_q8kv_logits.kld',
 'q4k_q8v':'mixedheldout_q4k_q8v_logits.kld',
 'q8k_q4v':'mixedheldout_q8k_q4v_logits.kld',
 'q4kv':'mixedheldout_q4kv_logits.kld',
}
res={'schema':'qwen4boom.cache-positional-kld.v1','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'base':'mixedheldout_f16rerun_logits.kld','variants':{},'boundary':'same-binary deterministic CPU production-artifact probes; positions are evaluated rows 1024..2047 within one ctx2048 chunk, so positional trends include autoregressive state compounding and are not independent fresh-prefix measurements'}
for name,f in variants.items():
    pos,kl=row_kl(base+'mixedheldout_f16rerun_logits.kld',base+f)
    rows=[]
    for lo,hi in [(1024,1152),(1152,1280),(1280,1408),(1408,1536),(1536,1664),(1664,1792),(1792,1920),(1920,2048)]:
        m=(pos>=lo)&(pos<hi)
        rows.append({'position_range':[lo,hi],'n':int(m.sum()),'mean_kld':float(kl[m].mean()),'p50':float(np.percentile(kl[m],50)),'p90':float(np.percentile(kl[m],90)),'p99':float(np.percentile(kl[m],99))})
    res['variants'][name]={'overall_mean':float(kl.mean()),'positional':rows,'first_last_mean_ratio':float(rows[-1]['mean_kld']/max(rows[0]['mean_kld'],1e-12))}
print(json.dumps(res,indent=2))
