#!/usr/bin/env python3
"""Evaluate exact-output-screening upper-bound feasibility on captured final hidden rows."""
import json,sys,os
import numpy as np

def load_rows(path):
    x=json.load(open(path));return x,np.array([r['hidden'] for r in x['rows']],dtype=np.float32)

def main():
    if len(sys.argv)<4:
        print('usage: analyze_hidden_screening.py W.npy capture.json out.json');return 2
    wpath,cappath,outpath=sys.argv[1:4]
    cap,H=load_rows(cappath)
    W=np.load(wpath,mmap_mode='r')
    print('dot',W.shape,H.shape,flush=True)
    # one BLAS batch; captures are small
    Z=np.asarray(W@H.T,dtype=np.float32)
    nrows=[]
    cache='/home/ubuntu/output_weight_norm_cache.npz'
    if os.path.exists(cache):
        z=np.load(cache)
        wnorm=z['wnorm'];mu=z['mu'];rnorm=z['rnorm']
        block_norms={int(k[5:]):(np.linspace(0,W.shape[1],int(k[5:])+1,dtype=int),z[k]) for k in z.files if k.startswith('block')}
    else:
        wnorm=np.linalg.norm(W,axis=1)
        mu=np.asarray(W.mean(axis=0),dtype=np.float32)
        print('center',flush=True)
        R=W-mu
        rnorm=np.linalg.norm(R,axis=1)
        block_norms={}
        saved={'wnorm':wnorm,'mu':mu,'rnorm':rnorm}
        for nc in (4,8,16):
            edges=np.linspace(0,W.shape[1],nc+1,dtype=int)
            arr=np.stack([np.linalg.norm(W[:,a:b],axis=1) for a,b in zip(edges[:-1],edges[1:])],axis=1)
            block_norms[nc]=(edges,arr);saved['block'+str(nc)]=arr
        np.savez(cache,**saved)
    for j,h in enumerate(H):
        z=Z[:,j];best=float(z.max());arg=int(z.argmax())
        hn=float(np.linalg.norm(h));base=float(h@mu)
        simple=int(np.sum(wnorm*hn>=best))
        centered=int(np.sum(base+rnorm*hn>=best))
        row={'step':j,'captured_argmax':cap['rows'][j]['logit_argmax'],'computed_argmax':arg,'argmax_match':bool(arg==cap['rows'][j]['logit_argmax']),'captured_logit_max':cap['rows'][j]['logit_max'],'computed_logit_max':best,'logit_max_abs_err':abs(best-cap['rows'][j]['logit_max']),'hidden_norm':hn,'top_gap':float(z[arg]-np.partition(z,-2)[-2]),'simple_cauchy_unpruned':simple,'mean_centered_unpruned':centered,'simple_fraction':simple/len(z),'centered_fraction':centered/len(z)}
        # progressive block-Cauchy with oracle best lower bound: optimistic exactness-preserving screen
        for nc in (4,8,16):
            edges,wb=block_norms[nc]
            hb=np.array([np.linalg.norm(h[a:b]) for a,b in zip(edges[:-1],edges[1:])],dtype=np.float32)
            rb=wb*hb
            future=np.zeros((len(z),nc+1),dtype=np.float32)
            for c in range(nc): future[:,c]=rb[:,c:].sum(axis=1)
            surv=np.arange(len(z),dtype=np.int64);partial=np.zeros(len(z),dtype=np.float32);elems=0
            hist=[]
            for c,(a,b) in enumerate(zip(edges[:-1],edges[1:])):
                partial[surv]+=np.asarray(W[surv,a:b]@h[a:b],dtype=np.float32)
                elems+=len(surv)*int(b-a)
                ub=partial+future[:,c+1]
                surv=surv[ub[surv]>=best]
                hist.append(int(len(surv)))
            row[f'progressive{nc}']={'survivors_by_chunk':hist,'final_unpruned':int(len(surv)),'multiplication_fraction_oracle':float(elems/(len(z)*W.shape[1])),'argmax_retained':bool(arg in surv)}
        rows.append(row) if False else None
        nrows.append(row)
    out={'schema':'qwen4boom.output-head-screening.v1','status':'ORACLE_UPPER_BOUND_FEASIBILITY_NOT_RUNTIME_PROOF','capture':cappath,'matrix':wpath,'rows':nrows,'matrix_stats':{'row_norm_mean':float(wnorm.mean()),'row_norm_std':float(wnorm.std()),'mean_center_residual_norm_mean':float(rnorm.mean()),'mean_center_residual_norm_p90':float(np.quantile(rnorm,.9)),'residual_to_norm_mean':float((rnorm/wnorm).mean())}}
    open(outpath,'w').write(json.dumps(out,indent=2)+'\n')
    print(json.dumps({'rows':len(nrows),'argmax_matches':sum(r['argmax_match'] for r in nrows),'mean_centered_fraction':sum(r['centered_fraction'] for r in nrows)/len(nrows),'mean_simple_fraction':sum(r['simple_fraction'] for r in nrows)/len(nrows),'out':outpath},indent=2))
if __name__=='__main__':raise SystemExit(main())
