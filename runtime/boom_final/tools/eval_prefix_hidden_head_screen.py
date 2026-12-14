#!/usr/bin/env python3
"""Evaluate hidden corrections through the actual GGUF output head on captured rows."""
import argparse,json,os,sys,time
import numpy as np
import torch
sys.path.insert(0,os.path.dirname(__file__))
from inspect_qcap import iter_qcap,sha256_file
from export_capture_npz import parse_qlog

def load_hidden(path):
    blocks=[]
    for r in iter_qcap(path):
        a=r['array'].reshape(-1,r['array'].shape[-1])
        if a.shape[0]>=256:blocks.append(a[:255])
    return np.concatenate(blocks,axis=0).astype(np.float32)

def fit_affine(x,y,lam):
    xm=x.mean(0);ym=y.mean(0);xc=x-xm;yc=y-ym
    w=np.linalg.solve(xc.T@xc+lam*np.eye(x.shape[1],dtype=np.float32),xc.T@yc)
    return xm,ym,w

def rel_l2(y,ref):return float(np.sqrt(np.mean(np.sum((y-ref)**2,axis=1)/np.sum(ref**2,axis=1))))
def row_logprob(logits,t):
    z=logits-logits.max(dim=1,keepdim=True).values
    lse=torch.logsumexp(z,dim=1)
    return (z[torch.arange(z.shape[0],device=z.device),t]-lse).cpu().numpy()

def kld_teacher(teacher_lp,student_lp):
    pt=np.exp(teacher_lp)
    return float(np.sum(pt*(teacher_lp-student_lp),axis=1).mean())

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--teacher-qcap',required=True);ap.add_argument('--student-qcap',required=True)
    ap.add_argument('--teacher-qlog',required=True);ap.add_argument('--student-qlog',required=True)
    ap.add_argument('--gguf',required=True);ap.add_argument('--out',required=True)
    args=ap.parse_args()
    xt=load_hidden(args.teacher_qcap);xs=load_hidden(args.student_qcap)
    n=min(len(xt),len(xs));xt=xt[:n];xs=xs[:n]
    tr=np.arange(n)<255;va=~tr
    qt=parse_qlog(args.teacher_qlog);qs=parse_qlog(args.student_qlog)
    rows=qt['rows_per_chunk'];targets=[]
    for c in range(qt['n_chunk']):
        base=c*qt['n_ctx']+qt['n_ctx']//2
        targets.append(qt['tokens'][base+1:base+rows+1])
    target=np.concatenate(targets).astype(np.int64)[:n]
    sys.path.insert(0,'/home/ubuntu/repos/llama.cpp/gguf-py')
    from gguf.gguf_reader import GGUFReader
    from gguf import dequantize
    st=time.time();r=GGUFReader(args.gguf)
    t=next(z for z in r.tensors if z.name=='output.weight')
    w=dequantize(t.data,t.tensor_type).astype(np.float32,copy=False)
    # GGUF dims [hidden,vocab] become numpy [vocab,hidden]
    if w.shape[-1]!=xs.shape[1]:raise RuntimeError(f'output shape {w.shape}, hidden {xs.shape}')
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    wt=torch.tensor(w,device=dev)
    target_t=torch.tensor(target,device=dev)
    out={'schema':'qwen4boom.prefix-hidden-head-screen.v1','status':'MEASURED_ACTUAL_OUTPUT_HEAD_LOGIT_SCREEN_NOT_RUNTIME_INJECTION_NOT_RELEASE_QUALITY','device':dev,'rows':int(n),'output_head_dequantize_seconds':time.time()-st,'teacher_qcap_sha256':sha256_file(args.teacher_qcap),'student_qcap_sha256':sha256_file(args.student_qcap),'variants':{}}
    teacher_lp=qt['logprobs'][:n]
    student_qlog_lp=qs['logprobs'][:n]
    variants={}
    variants['zero_student']=xs
    # channel affine correction fitted only first chunk
    xtr=xs[tr];ytr=xt[tr]
    scale=((xtr-xtr.mean(0))*(ytr-ytr.mean(0))).mean(0)/(np.var(xtr,axis=0)+1e-6)
    bias=ytr.mean(0)-scale*xtr.mean(0)
    variants['channel_affine_teacherfit']=xs*scale+bias
    xm,ym,wm=fit_affine(xs[tr],xt[tr],1.0)
    u,s,vh=np.linalg.svd(wm,full_matrices=False)
    for rr in [16,64]:
        wr=(u[:,:rr]*s[:rr])@vh[:rr]
        variants[f'lowrank{rr}_ridge']=((xs-xm)@wr+ym)
    variants['full_affine_ridge_overfit_control']=((xs-xm)@wm+ym)
    rng=np.random.default_rng(1);perm=rng.permutation(np.sum(tr));ysh=xt.copy();ysh[tr]=xt[np.where(tr)[0][perm]]
    sc=((xtr-xtr.mean(0))*(ysh[tr]-ysh[tr].mean(0))).mean(0)/(np.var(xtr,axis=0)+1e-6)
    bb=ysh[tr].mean(0)-sc*xtr.mean(0)
    variants['channel_affine_shuffled_negative_control']=xs*sc+bb
    for name,h in variants.items():
        hs=torch.tensor(h,device=dev)
        lps=[];batch=64
        for i in range(0,n,batch):
            logits=hs[i:i+batch]@wt.T
            lps.append(row_logprob(logits,target_t[i:i+batch]))
        target_lp=np.concatenate(lps)
        # KLD against saved quantized teacher distributions in batches, with recomputed student full logprobs
        kld=[]
        for i in range(0,n,batch):
            logits=hs[i:i+batch]@wt.T
            z=logits-logits.max(dim=1,keepdim=True).values
            lp=(z-torch.logsumexp(z,dim=1,keepdim=True)).cpu().numpy()
            kld.append(np.sum(np.exp(teacher_lp[i:i+len(lp)])*(teacher_lp[i:i+len(lp)]-lp),axis=1))
        kld=np.concatenate(kld)
        out['variants'][name]={'target_ppl_all_rows':float(np.exp(-target_lp.mean())),'target_ppl_validation_rows':float(np.exp(-target_lp[va].mean())),'teacher_kld_mean_all_rows':float(kld.mean()),'teacher_kld_mean_validation_rows':float(kld[va].mean()),'hidden_rel_l2_validation':rel_l2(h[va],xt[va])}
    out['qlog_reference']={'teacher_target_ppl':float(np.exp(np.mean(-teacher_lp[np.arange(n),target]))),'student_target_ppl':float(np.exp(np.mean(-student_qlog_lp[np.arange(n),target])))}
    os.makedirs(os.path.dirname(args.out),exist_ok=True)
    with open(args.out,'w') as f:json.dump(out,f,indent=2)
    print(json.dumps(out,indent=2)[:6000])
if __name__=='__main__':main()
