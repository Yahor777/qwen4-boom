#!/usr/bin/env python3
"""Joint mixture-level gain pilot for compressed routed experts.

Measures whether jointly fitted per-expert scalar gains reduce real weighted
mixture error on held-out activation rows. Diagnostic layerwise experiment.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np,torch

sys.path.insert(0,'/home/ubuntu/repos/qwen4-boom/runtime/boom_final/tools')
import pilot_k3pack_codec as k3

def row_metrics(est,ref):
    er=(est-ref).norm(dim=1)/ref.norm(dim=1).clamp_min(1e-20)
    cos=torch.nn.functional.cosine_similarity(est,ref,dim=1)
    return {'rel_l2_mean':float(er.mean()),'rel_l2_p90':float(torch.quantile(er,0.9)),'cos_mean':float(cos.mean())}

def solve_gains(rows,experts,vecs,ref,nexp=256,lam=1e-4):
    G=torch.zeros(nexp,nexp);b=torch.zeros(nexp)
    # group vectors by row; each row normally has top8 contributions
    order=torch.argsort(rows)
    rows=rows[order];experts=experts[order];vecs=vecs[order]
    start=0
    while start<len(rows):
        end=start+1
        while end<len(rows) and rows[end]==rows[start]:end+=1
        ee=experts[start:end];v=vecs[start:end];r=ref[int(rows[start])]
        G[ee[:,None],ee[None,:]]+=v@v.T
        b[ee]+=v@r
        start=end
    diag=torch.diagonal(G).mean().clamp_min(1e-12)
    Gr=G+lam*diag*torch.eye(nexp)
    try:g=torch.linalg.solve(Gr,b)
    except Exception:g=torch.linalg.lstsq(Gr,b.unsqueeze(1)).solution.squeeze(1)
    gd=b/torch.diagonal(Gr).clamp_min(1e-20)
    return g,gd,G,b

def apply_gains(rows,experts,vecs,g,nrows):
    out=torch.zeros(nrows,vecs.shape[1])
    out.index_add_(0,rows,vecs*g[experts].unsqueeze(1))
    return out

def main():
    torch.set_num_threads(4)
    ap=argparse.ArgumentParser();ap.add_argument('bf16_gguf');ap.add_argument('q3d6_gguf');ap.add_argument('activation_dump');ap.add_argument('--layer',type=int,default=10);ap.add_argument('--max-rows',type=int,default=1024);ap.add_argument('--out',required=True);ap.add_argument('--lam-grid',default='0.0001,0.001,0.01,0.1,1.0')
    args=ap.parse_args()
    x,ids=k3.load_act(args.activation_dump,args.layer)
    if args.max_rows:x=x[:args.max_rows];ids=ids[:args.max_rows]
    n=len(x);bt=k3.tensors_by_name(args.bf16_gguf);qt=k3.tensors_by_name(args.q3d6_gguf)
    rt=bt[f'blk.{args.layer}.ffn_gate_inp.weight'];router=torch.tensor(k3.deq_tensor(rt,rt.data),dtype=torch.float32)
    probs=torch.softmax(x@router.T,dim=1);top=torch.gather(probs,1,ids);top=top/top.sum(1,keepdim=True).clamp_min(1e-30)
    used=torch.unique(ids).tolist()
    eval_mask=torch.arange(n)%2==0;cal_mask=~eval_mask
    ref=torch.zeros(n,k3.HID)
    variants=['q3d6_q3k','k3_lloyd_g16']
    data={v:{'rows':[],'experts':[],'vecs':[]} for v in variants}
    # same table-learning subset as the codec pilot: most frequent experts in this capture
    freq=torch.bincount(ids.reshape(-1),minlength=256);sample_ids=torch.argsort(freq,descending=True)[:16].tolist()
    print('learning tables',flush=True)
    sample=[k3.load_bf16_expert(bt,args.layer,e) for e in sample_ids]
    cbs,tabs=k3.learn_tables(sample,16);del sample
    for ii,e in enumerate(used):
        pos=(ids==e).any(1).nonzero().reshape(-1)
        if len(pos)==0:continue
        pw=torch.zeros(len(pos))
        for j,row in enumerate(pos.tolist()):
            col=int((ids[row]==e).nonzero()[0,0]);pw[j]=top[row,col]
        xe=x[pos]
        bf=k3.load_bf16_expert(bt,args.layer,e)
        contrib_ref=k3.expert_fn(xe,*bf)*pw.unsqueeze(1)
        ref.index_add_(0,pos,contrib_ref)
        candidates={
            'q3d6_q3k':k3.load_fused_expert(qt,args.layer,e),
            'k3_lloyd_g16':k3.k3_quant_student(bf,16,cbs,tabs),
        }
        for v,st in candidates.items():
            cv=k3.expert_fn(xe,*st)*pw.unsqueeze(1)
            data[v]['rows'].append(pos);data[v]['experts'].append(torch.full((len(pos),),int(e),dtype=torch.long));data[v]['vecs'].append(cv)
        if ii%25==0:print('expert',ii+1,'/',len(used),flush=True)
        del bf,candidates,contrib_ref
    print('solving/evaluating',flush=True)
    results={}
    for v in variants:
        rows=torch.cat(data[v]['rows']);experts=torch.cat(data[v]['experts']);vecs=torch.cat(data[v]['vecs'])
        base=torch.zeros(n,k3.HID);base.index_add_(0,rows,vecs)
        tr=cal_mask[rows];te=eval_mask[rows]
        results[v]={
            'baseline_gain1':{'train':row_metrics(base[cal_mask],ref[cal_mask]),'test':row_metrics(base[eval_mask],ref[eval_mask])},
            'lambda_results':{},
        }
        for lam in [float(z) for z in args.lam_grid.split(',')]:
            g,gd,G,b=solve_gains(rows[tr],experts[tr],vecs[tr],ref,lam=lam)
            joint=apply_gains(rows,experts,vecs,g,n)
            diag=apply_gains(rows,experts,vecs,gd,n)
            results[v]['lambda_results'][str(lam)]={
                'joint_gain':{'train':row_metrics(joint[cal_mask],ref[cal_mask]),'test':row_metrics(joint[eval_mask],ref[eval_mask])},
                'diagonal_gain':{'train':row_metrics(diag[cal_mask],ref[cal_mask]),'test':row_metrics(diag[eval_mask],ref[eval_mask])},
                'gain_stats':{'min':float(g.min()),'max':float(g.max()),'mean':float(g.mean()),'nonfinite':int((~torch.isfinite(g)).sum())},
            }
    out={'schema':'qwen4boom.joint-expert-gain-pilot.v1','status':'LAYERWISE_MIXTURE_DIAGNOSTIC_NOT_DOWNSTREAM_PROOF','layer':args.layer,'rows':n,'used_experts':len(used),'split':'alternating rows; gains fitted on odd rows and reported on even rows','results':results}
    Path(args.out).parent.mkdir(parents=True,exist_ok=True);Path(args.out).write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(results,indent=2))
if __name__=='__main__':main()
