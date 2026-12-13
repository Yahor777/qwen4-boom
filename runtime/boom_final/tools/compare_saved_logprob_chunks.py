#!/usr/bin/env python3
"""Per-chunk paired distribution comparison for llama-perplexity saved-logprob files."""
import sys,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from compare_saved_logprob_files import meta,f32pair

def compare_chunks(a,b):
    da,nc,nvocab,nchunk,nrows,aa=meta(a);db,nc2,nvocab2,nchunk2,nrows2,bb=meta(b)
    assert (nc,nvocab,nchunk,nrows)==(nc2,nvocab2,nchunk2,nrows2)
    total=aa.shape[0];bs=64
    kl=np.empty(total,dtype=np.float32);agree=np.empty(total,dtype=np.float32)
    for st in range(0,total,bs):
        en=min(total,st+bs);ua=aa[st:en];ub=bb[st:en]
        sa=f32pair(ua[:,0],ua[:,1]);ma=f32pair(ua[:,2],ua[:,3]);sb=f32pair(ub[:,0],ub[:,1]);mb=f32pair(ub[:,2],ub[:,3])
        la=(ua[:,4:4+nvocab].astype(np.float32)*sa[:,None])+ma[:,None]
        lb=(ub[:,4:4+nvocab].astype(np.float32)*sb[:,None])+mb[:,None]
        kl[st:en]=np.sum(np.exp(la)*(la-lb),axis=1)
        agree[st:en]=(np.argmax(la,axis=1)==np.argmax(lb,axis=1)).astype(np.float32)
    chunks=[]
    for c in range(nchunk):
        x=kl[c*nrows:(c+1)*nrows];ag=agree[c*nrows:(c+1)*nrows]
        chunks.append({'chunk':c,'rows':int(len(x)),'mean_kld':float(x.mean()),'p50_kld':float(np.percentile(x,50)),'p90_kld':float(np.percentile(x,90)),'p99_kld':float(np.percentile(x,99)),'top1_agreement':float(ag.mean())})
    return {'schema':'qwen4boom.saved-logprob-chunk-compare.v1','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'base_file':a,'variant_file':b,'n_ctx':int(nc),'n_vocab':int(nvocab),'n_chunks':int(nchunk),'rows_per_chunk':int(nrows),'overall_mean_kld':float(kl.mean()),'overall_p50_kld':float(np.percentile(kl,50)),'overall_p90_kld':float(np.percentile(kl,90)),'overall_top1_agreement':float(agree.mean()),'chunks':chunks,'boundary':'per-chunk quantized saved-logprob comparison; chunks are contiguous corpus segments but only three chunks, so this improves but does not eliminate corpus-noise uncertainty'}

if __name__=='__main__':
    out=compare_chunks(sys.argv[1],sys.argv[2])
    if len(sys.argv)>3:Path(sys.argv[3]).write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
