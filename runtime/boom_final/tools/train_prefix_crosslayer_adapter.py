#!/usr/bin/env python3
"""Train/evaluate bounded cross-layer hidden correction pilots for prefix derivatives."""
import argparse,json,os,sys,time
import numpy as np
sys.path.insert(0,os.path.dirname(__file__))
from inspect_qcap import iter_qcap,sha256_file


def load_hidden(path):
    recs=list(iter_qcap(path))
    blocks=[]
    for r in recs:
        a=r['array'].reshape(-1,r['array'].shape[-1])
        if a.shape[0]>=256:
            blocks.append(a[:255])
    if len(blocks)<2:
        raise RuntimeError(f'expected two 256-row chunk records in {path}')
    return np.concatenate(blocks,axis=0).astype(np.float32)

def rel_l2(y,ref):
    return float(np.sqrt(np.mean(np.sum((y-ref)**2,axis=1)/np.sum(ref**2,axis=1))))

def fit_affine(x,y,lam):
    xm=x.mean(0);ym=y.mean(0)
    xc=x-xm;yc=y-ym
    a=xc.T@xc+lam*np.eye(x.shape[1],dtype=np.float32)
    b=xc.T@yc
    w=np.linalg.solve(a,b)
    return xm,ym,w

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--teacher-qcap',required=True)
    ap.add_argument('--student-qcap',required=True)
    ap.add_argument('--out',required=True)
    ap.add_argument('--adapter-out',default=None)
    args=ap.parse_args()
    yt=load_hidden(args.teacher_qcap)
    xs=load_hidden(args.student_qcap)
    n=min(len(yt),len(xs));yt=yt[:n];xs=xs[:n]
    tr=np.arange(n)<255;va=~tr
    out={'schema':'qwen4boom.prefix-crosslayer-adapter-screen.v1','status':'OFFLINE_HIDDEN_SCREEN_NOT_DOWNSTREAM_QUALITY_CLAIM','rows':int(n),'train_rows':int(tr.sum()),'validation_rows':int(va.sum()),'teacher_qcap_sha256':sha256_file(args.teacher_qcap),'student_qcap_sha256':sha256_file(args.student_qcap),'baseline':{'train_rel_l2':rel_l2(xs[tr],yt[tr]),'validation_rel_l2':rel_l2(xs[va],yt[va])},'variants':{}}
    # negative shuffle control: teacher targets permuted within train split, evaluated against true validation
    rng=np.random.default_rng(20261212)
    perm=rng.permutation(np.sum(tr))
    ysh=yt.copy();ysh[tr]=yt[np.where(tr)[0][perm]]
    out['variants']['shuffled_teacher_control_affine_r1e3']={}
    for target,label in [(yt,'teacher'),(ysh,'shuffled')]:
        for lam in [1e-1,1.0,10.0]:
            xm,ym,w=fit_affine(xs[tr],target[tr],lam)
            pred=(xs-xm)@w+ym
            out['variants'][f'affine_ridge_lam{lam}_{label}']={'train_rel_l2':rel_l2(pred[tr],yt[tr]),'validation_rel_l2':rel_l2(pred[va],yt[va])}
        # channel affine control
        xtr=xs[tr];ytr=target[tr]
        scale=((xtr-xtr.mean(0))*(ytr-ytr.mean(0))).mean(0)/(np.var(xtr,axis=0)+1e-6)
        bias=ytr.mean(0)-scale*xtr.mean(0)
        pred=xs*scale+bias
        out['variants'][f'channel_affine_{label}']={'train_rel_l2':rel_l2(pred[tr],yt[tr]),'validation_rel_l2':rel_l2(pred[va],yt[va])}
    # low-rank truncation of the best ridge affine map as a deployability reference.
    xm,ym,w=fit_affine(xs[tr],yt[tr],1.0)
    u,s,vh=np.linalg.svd(w,full_matrices=False)
    for r in [16,32,64,128,256,512]:
        wr=(u[:,:r]*s[:r])@vh[:r]
        pred=(xs-xm)@wr+ym
        out['variants'][f'affine_ridge_lam1_lowrank{r}']={'train_rel_l2':rel_l2(pred[tr],yt[tr]),'validation_rel_l2':rel_l2(pred[va],yt[va])}
    out['boundary']='offline hidden-vector regression on two contiguous 255-row corpus chunks. Validation is chunk-split but not document-disjoint; no downstream logits/PPL improvement is claimed here.'
    os.makedirs(os.path.dirname(args.out),exist_ok=True)
    with open(args.out,'w') as f:json.dump(out,f,indent=2)
    # export exact linear correction as NPZ for a later runtime adapter converter
    if args.adapter_out:
        np.savez_compressed(args.adapter_out,x_mean=xm,y_mean=ym,w=w.astype(np.float32),train_rows=np.sum(tr),validation_rows=np.sum(va))
    print(json.dumps(out,indent=2)[:6000])
if __name__=='__main__':main()
