import sys,json,hashlib
import numpy as np
sys.path.insert(0,'/home/ubuntu/repos/qwen4-boom/runtime/boom_final/tools')
from inspect_qcap import iter_qcap,sha256_file

def rec1(path):
    rows=list(iter_qcap(path))
    assert len(rows)>=2,(path,len(rows))
    r=rows[1];a=r['array']
    assert a.shape[0]==1 and a.shape[1]==1
    return a[0,0]

def compare(base,variant):
    out={'layers':{},'files':{}}
    for layer in (10,30):
        lp=f'{base}/ffn_moe_logits-{layer}.qcap';tp=f'{base}/ffn_moe_topk-{layer}.qcap'
        lq=f'{variant}/ffn_moe_logits-{layer}.qcap';tq=f'{variant}/ffn_moe_topk-{layer}.qcap'
        l0=rec1(lp);l1=rec1(lq);i0=rec1(tp).astype(np.int32);i1=rec1(tq).astype(np.int32)
        assert l0.shape==l1.shape and i0.shape==i1.shape
        nt=l0.shape[0]
        exact=(i0==i1).all(axis=1)
        ov=np.array([len(set(i0[r])&set(i1[r]))/8 for r in range(nt)])
        d=l1-l0
        rel=np.linalg.norm(d,axis=1)/(np.linalg.norm(l0,axis=1)+1e-12)
        # normalized sparse routing-vector distance using observed selected weights
        p0=np.exp(l0-l0.max(axis=1,keepdims=True));p1=np.exp(l1-l1.max(axis=1,keepdims=True))
        v0=np.zeros_like(p0);v1=np.zeros_like(p1)
        w0=np.take_along_axis(p0,i0,axis=1);w1=np.take_along_axis(p1,i1,axis=1)
        w0=w0/w0.sum(axis=1,keepdims=True);w1=w1/w1.sum(axis=1,keepdims=True)
        np.put_along_axis(v0,i0,w0,axis=1);np.put_along_axis(v1,i1,w1,axis=1)
        rv=np.linalg.norm(v1-v0,axis=1)/(np.linalg.norm(v0,axis=1)+1e-12)
        srt=np.sort(l0,axis=1)
        margin=srt[:,-8]-srt[:,-9]
        maxerr=np.max(np.abs(d),axis=1)
        out['layers'][str(layer)]={
          'tokens':int(nt),
          'top8_exact_ordered_fraction':float(exact.mean()),
          'top8_overlap_mean':float(ov.mean()),
          'top8_overlap_p10':float(np.percentile(ov,10)),
          'router_logit_max_abs_mean':float(maxerr.mean()),
          'router_logit_max_abs_p99':float(np.percentile(maxerr,99)),
          'router_logit_rell2_mean':float(rel.mean()),
          'router_logit_rell2_p99':float(np.percentile(rel,99)),
          'routing_vector_rell2_mean':float(rv.mean()),
          'routing_vector_rell2_p99':float(np.percentile(rv,99)),
          'base_margin8_vs_9_mean':float(margin.mean()),
          'base_margin8_vs_9_p10':float(np.percentile(margin,10)),
          'maxerr_exceeds_half_margin_fraction':float((maxerr>0.5*margin).mean()),
          'file_hashes':{x:sha256_file(y) for x,y in [('base_logits',lp),('base_topk',tp),('variant_logits',lq),('variant_topk',tq)]},
        }
    return out
if __name__=='__main__':
 print(json.dumps(compare(sys.argv[1],sys.argv[2]),indent=2))
