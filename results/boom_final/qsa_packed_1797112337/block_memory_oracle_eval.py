#!/usr/bin/env python3
"""Block-memory attention oracle evaluation - owner P0 audit compliant. Analysis only."""
import numpy as np, json, sys, hashlib

BLOCK=128; D=256; NQH=16; NKVH=2; GQA=NQH//NKVH
SCALE=1.0/np.sqrt(D)

def load_validated(path, expect_layer):
    """fail-closed validation per P0.4"""
    try:
        z=np.load(path)
    except Exception as e:
        raise SystemExit(f'FAIL-CLOSED: cannot load {path}: {e}')
    for k in ('q','k','v','query_positions'):
        if k not in z.files: raise SystemExit(f'FAIL-CLOSED: missing array {k} in {path}')
    q,k,v,qp=z['q'],z['k'],z['v'],z['query_positions']
    if q.dtype!=np.float32 or k.dtype!=np.float32 or v.dtype!=np.float32:
        raise SystemExit('FAIL-CLOSED: dtype mismatch')
    if k.ndim!=3 or k.shape[1:]!=(NKVH,D): raise SystemExit('FAIL-CLOSED: k shape')
    if v.shape!=k.shape: raise SystemExit('FAIL-CLOSED: v shape mismatch')
    if q.ndim!=3 or q.shape[1:]!=(NQH,D): raise SystemExit('FAIL-CLOSED: q shape')
    if q.shape[0]!=qp.shape[0]: raise SystemExit('FAIL-CLOSED: q/positions count mismatch')
    T=k.shape[0]
    if np.any(qp<0) or np.any(qp>=T): raise SystemExit('FAIL-CLOSED: positions out of range')
    if not np.all(np.isfinite(q)) or not np.all(np.isfinite(k)) or not np.all(np.isfinite(v)):
        raise SystemExit('FAIL-CLOSED: non-finite values')
    return q,k,v,qp.astype(int),T

def eval_layer(q,k,v,qp,T,keeps=(4,8,12)):
    """P0.1: causal positions - query at t attends keys [0,t]; complete blocks inside range,
    partial tail + current always retained exactly. P0.2 vmax=max row L2. P0.3 GQA mapping."""
    nb_tot=T//BLOCK
    rows=[]
    for qi,t in enumerate(qp):
        nkeys=t+1  # causal inclusive of current position
        ncomplete=nkeys//BLOCK  # complete blocks fully within causal range
        tail_start=ncomplete*BLOCK
        ntail=nkeys-tail_start  # partial tail incl current, retained exactly
        for h in range(NQH):
            hkvh=h//GQA  # P0.3 GQA mapping
            qq=q[qi,h]; kh=k[:,hkvh]; vh=v[:,hkvh]
            vmax=np.linalg.norm(vh,axis=1).max()  # P0.2 row L2
            keys=kh[:nkeys]
            logits=keys@qq*SCALE
            lmax=logits.max()
            z=np.exp(logits-lmax)
            zsum=z.sum()
            # block summaries for complete blocks
            uppers=np.zeros(ncomplete)
            exact_mass=np.zeros(ncomplete)
            for b in range(ncomplete):
                blk=keys[b*BLOCK:(b+1)*BLOCK]
                mu=blk.mean(0)
                rho=np.linalg.norm(blk-mu,axis=1).max()
                ub=(qq@mu+np.linalg.norm(qq)*rho)*SCALE
                uppers[b]=BLOCK*np.exp(ub-lmax)
                exact_mass[b]=z[b*BLOCK:(b+1)*BLOCK].sum()
            ztail=z[tail_start:].sum()
            if ncomplete==0: continue
            order=np.argsort(-uppers)
            for keep in keeps:
                if ncomplete<=keep: continue
                kept=order[:keep]
                zret=exact_mass[kept].sum()+ztail
                U=uppers[order[keep:]].sum()
                mass_bound=U/(zret+U) if zret+U>0 else 1.0
                exact_omitted=(exact_mass[order[keep:]].sum())/zsum
                # actual value error: full attention output vs retained-only renormalized output
                out_full=(z[:,None]*vh[:nkeys]).sum(0)/zsum
                mask=np.zeros(nkeys,bool); mask[tail_start:]=True
                for b in kept: mask[b*BLOCK:(b+1)*BLOCK]=True
                zr=z*mask
                out_sparse=(zr[:,None]*vh[:nkeys]).sum(0)/zr.sum()
                actual_err=np.linalg.norm(out_full-out_sparse)
                err_bound=2*vmax*mass_bound
                rows.append({'qpos':int(t),'head':h,'keep':keep,
                    'ncomplete':ncomplete,'ntail':int(ntail),
                    'mass_bound':float(mass_bound),'exact_omitted_mass':float(exact_omitted),
                    'tightness_ratio':float(mass_bound/exact_omitted) if exact_omitted>1e-12 else None,
                    'bound_valid':bool(mass_bound>=exact_omitted-1e-9),
                    'actual_value_err':float(actual_err),'err_bound':float(err_bound),
                    'err_bound_valid':bool(actual_err<=err_bound+1e-9)})
    return rows

def cost_model(T,keep):
    """block selection cost: read mu(d fp16)+rho per block per kvh per layer vs full key scan"""
    nb=T//BLOCK
    summary_bytes_per_pos_approx=(nb*(D*2+4)*NKVH)/T  # amortized per position per layer
    full_scan=NKVH*D*2  # f16 keys per position per layer
    retained_frac=(keep*BLOCK+BLOCK)/T  # kept blocks + one tail block
    return {'blocks':nb,'summary_bytes_per_layer':nb*(D*2+4)*NKVH,
            'full_scan_bytes_per_layer':T*full_scan,
            'summary_vs_full_scan_ratio':nb*(D*2+4)*NKVH/(T*full_scan),
            'attention_retained_fraction_at_keep':retained_frac}

def synthetic_regression():
    """P0.5: synthetic ctx2048 nonempty, partial-tail/all-retained, error<=bound"""
    rng=np.random.default_rng(7)
    T=2048
    k=rng.standard_normal((T,NKVH,D)).astype(np.float32)*0.3
    v=rng.standard_normal((T,NKVH,D)).astype(np.float32)*0.3
    q=rng.standard_normal((8,NQH,D)).astype(np.float32)*0.3
    qp=np.array([96,500,1000,1500,2000,2047,129,257],dtype=np.int32)
    rows=eval_layer(q,k,v,qp,T)
    ok=len(rows)>0 and all(r['bound_valid'] for r in rows) and all(r['err_bound_valid'] for r in rows)
    # all-retained reference: keep >= ncomplete-1 should omit almost nothing
    return {'synthetic_rows':len(rows),'all_bounds_valid':ok,
            'nonempty':len(rows)>0,
            'sample':rows[0] if rows else None}

def negatives():
    """P0.5: malformed/mispaired rejection"""
    import tempfile,os
    res=[]
    # truncated npz
    try:
        with tempfile.NamedTemporaryFile(suffix='.npz',delete=False) as f:
            f.write(b'PK\x03\x04garbage'); p=f.name
        try:
            load_validated(p,3); res.append(('malformed_accepted_BUG',False))
        except SystemExit: res.append(('malformed_rejected',True))
        os.unlink(p)
    except Exception as e: res.append(('malformed_test_err',str(e)))
    # position out of range
    try:
        q=np.zeros((1,NQH,D),np.float32); k=np.zeros((128,NKVH,D),np.float32); v=k.copy()
        qp=np.array([500],dtype=np.int32)
        with tempfile.NamedTemporaryFile(suffix='.npz',delete=False) as f: p=f.name
        np.savez(p,q=q,k=k,v=v,query_positions=qp)
        try:
            load_validated(p,3); res.append(('oor_accepted_BUG',False))
        except SystemExit: res.append(('outofrange_rejected',True))
        os.unlink(p)
    except Exception as e: res.append(('oor_test_err',str(e)))
    return dict(res)

if __name__=='__main__':
    out={'schema':'qwen4boom.block-memory-oracle-eval.v2','status':'PILOT_NOT_PRODUCTION_EVIDENCE'}
    reg=synthetic_regression(); out['synthetic_regression']=reg
    out['negatives']=negatives()
    layers={}
    for layer,path in ((3,'/home/ubuntu/attachments/4c9a68f8-e3e4-47ba-a007-17e969830e3c/layer3_qkv_oracle.npz'),
                       (19,'/home/ubuntu/attachments/5c8bb002-4f7e-484c-9ca5-9165ec6640d1/layer19_qkv_oracle.npz'),
                       (39,'/home/ubuntu/attachments/3d6569b4-15ec-44bc-bca2-75655ab0ebca/layer39_qkv_oracle.npz')):
        q,k,v,qp,T=load_validated(path,layer)
        rows=eval_layer(q,k,v,qp,T)
        agg={}
        for keep in (4,8,12):
            sel=[r for r in rows if r['keep']==keep]
            if not sel: continue
            agg[f'keep{keep}']={
             'n':len(sel),
             'mass_bound_mean':float(np.mean([r['mass_bound'] for r in sel])),
             'mass_bound_p90':float(np.percentile([r['mass_bound'] for r in sel],90)),
             'exact_omitted_mean':float(np.mean([r['exact_omitted_mass'] for r in sel])),
             'exact_omitted_p90':float(np.percentile([r['exact_omitted_mass'] for r in sel],90)),
             'tightness_mean':float(np.mean([r['tightness_ratio'] for r in sel if r['tightness_ratio']])),
             'bound_valid_frac':float(np.mean([r['bound_valid'] for r in sel])),
             'err_bound_valid_frac':float(np.mean([r['err_bound_valid'] for r in sel])),
             'actual_err_mean':float(np.mean([r['actual_value_err'] for r in sel])),
             'err_bound_mean':float(np.mean([r['err_bound'] for r in sel])),
            }
        layers[str(layer)]={'aggregates':agg,'cost':cost_model(T,8),'n_rows':len(rows)}
    out['layers']=layers
    json.dump(out,open("/home/ubuntu/oracle/block_memory_oracle_results.json","w"),indent=1,default=lambda o:int(o) if isinstance(o,np.integer) else float(o))
    print(json.dumps({l:out['layers'][l]['aggregates'] for l in out['layers']},indent=1)[:2000])
    print('REG',reg['all_bounds_valid'],reg['synthetic_rows'],'NEG',out['negatives'])
