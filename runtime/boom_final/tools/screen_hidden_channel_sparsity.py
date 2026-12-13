#!/usr/bin/env python3
"""Offline oracle hidden-channel sparsity screen for one routed expert layer."""
import argparse,json,sys,time,hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,'/home/ubuntu/repos/qwen4-boom/runtime/boom_final/tools')
sys.path.insert(0,'/home/ubuntu/repos/llama.cpp/gguf-py')
from inspect_qcap import iter_qcap
from gguf.gguf_reader import GGUFReader
from gguf.quants import dequantize
import torch

def load_capture(path,max_tokens):
    xs=[]
    for rec in iter_qcap(path):
        a=rec['array'].reshape(-1,rec['ne'][0])
        xs.append(a)
    x=np.concatenate(xs,axis=0)[:max_tokens]
    return x

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('capture')
    ap.add_argument('--layer',type=int,default=0)
    ap.add_argument('--max-tokens',type=int,default=1024)
    ap.add_argument('--out',required=True)
    ap.add_argument('--device',default='cuda')
    args=ap.parse_args()
    dev=torch.device(args.device if torch.cuda.is_available() and args.device.startswith('cuda') else 'cpu')
    x_np=load_capture(args.capture,args.max_tokens).astype(np.float32,copy=False)
    r=GGUFReader(args.model)
    rt=next(t for t in r.tensors if t.name==f'blk.{args.layer}.ffn_gate_inp.weight')
    router=torch.tensor(np.asarray(rt.data),dtype=torch.float32,device=dev) # [experts,embd]
    gt=next(t for t in r.tensors if t.name==f'blk.{args.layer}.ffn_gate_up_exps.weight')
    x=torch.tensor(x_np,device=dev)
    logits=x@router.T
    probs=torch.softmax(logits,dim=1)
    vals,ids=torch.topk(probs,8,dim=1)
    # Renormalized qwen4exp router weights; expert input is scaled before the expert in llama.cpp.
    w=vals/vals.sum(dim=1,keepdim=True)
    unique=sorted(set(ids.reshape(-1).cpu().tolist()))
    # Dequantize only experts used by this bounded token sample. q3 provenance is explicit.
    weights={}
    for e in unique:
        weights[e]=torch.tensor(dequantize(np.asarray(gt.data[e]),gt.tensor_type),dtype=torch.float32,device=dev) # [2*hidden,embd]
    top_sizes=[512,448,384,320,256,192,128,64]
    sums={m:[] for m in top_sizes}
    total=[]
    need909599=[]
    entropy=[]
    exact_count=[]
    overlap_adj=[]
    prev_by_e={}
    channel_counts=torch.zeros(512,device=dev)
    rows_used=0
    for start in range(0,x.shape[0],64):
        xb=x[start:start+64]
        idb=ids[start:start+64]
        wb=w[start:start+64]
        for ei,e in enumerate(unique):
            mask=(idb==e)
            if not torch.any(mask):continue
            tokidx,slot=torch.nonzero(mask,as_tuple=True)
            xx=xb[tokidx]*wb[tokidx,slot,None]
            gu=xx@weights[e].T
            h=gu.shape[1]//2
            gate=gu[:,:h];up=gu[:,h:]
            act=torch.nn.functional.silu(gate)*up
            total_e=(act*act).sum(dim=1)+1e-30
            srt,_=torch.sort(act*act,dim=1,descending=True)
            csum=torch.cumsum(srt,dim=1)/total_e[:,None]
            for m in top_sizes:
                sums[m].append(csum[:,m-1])
            for target in (.90,.95,.99):
                pass
            need909599.append(torch.stack([(csum>=t).float().argmax(dim=1).float()+1 for t in (.90,.95,.99)],dim=1))
            # oracle top-channel identity by activation power, matching the existing diagnostic's magnitude oracle closely enough for a screen
            ordidx=torch.argsort(act*act,dim=1,descending=True)
            for row in range(ordidx.shape[0]):
                top=ordidx[row,:128]
                channel_counts[top]+=1
                rows_used+=1
                tok=int(tokidx[row])
                key=e
                if key in prev_by_e and tok==prev_by_e[key][0]+1:
                    overlap_adj.append(float(len(set(top.cpu().tolist())&set(prev_by_e[key][1].cpu().tolist()))/128.0))
                prev_by_e[key]=(tok,top)
            exact_count.append(torch.tensor([act.shape[0]],device=dev))
    def catstat(v):
        z=torch.cat(v).float().cpu().numpy() if v else np.array([])
        return {'n':int(z.size),'mean':float(z.mean()) if z.size else None,'p10':float(np.quantile(z,.1)) if z.size else None,'p50':float(np.quantile(z,.5)) if z.size else None,'p90':float(np.quantile(z,.9)) if z.size else None,'min':float(z.min()) if z.size else None}
    needs=torch.cat(need909599).cpu().numpy()
    out={
      'schema':'qwen4boom.hidden-channel-sparsity-screen.v1','status':'OFFLINE_ORACLE_ACTIVATION_SCREEN_NOT_DOWNSTREAM_QUALITY_OR_BYTE_PROOF','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
      'model':args.model,'capture':args.capture,'layer':args.layer,'tokens_loaded':int(x.shape[0]),'unique_experts_used':len(unique),'expert_activations':int(sum(int(z.sum()) for z in exact_count)) if exact_count else 0,
      'provenance':'production q3_K expert weights dequantized; capture/token provenance inherited; router top8 recomputed offline; not BF16 original weights',
      'oracle_activation_power_capture_by_top_channels':{str(m):catstat(v) for m,v in sums.items()},
      'channels_needed_percentiles':{str(t):{'p50':float(np.quantile(needs[:,i],.5)),'p90':float(np.quantile(needs[:,i],.9)),'p99':float(np.quantile(needs[:,i],.99)),'mean':float(needs[:,i].mean())} for i,t in enumerate((.90,.95,.99))},
      'adjacent_same_expert_top128_overlap':{'n':len(overlap_adj),'mean':float(np.mean(overlap_adj)) if overlap_adj else None,'p50':float(np.quantile(overlap_adj,.5)) if overlap_adj else None},
      'static_top128_channel_activation_coverage':float((channel_counts/max(rows_used,1)).mean()),
      'channel_selection_frequency_mean':float((channel_counts/max(rows_used,1)).mean()),'channel_selection_frequency_min':float((channel_counts/max(rows_used,1)).min()),'channel_selection_frequency_max':float((channel_counts/max(rows_used,1)).max())
    }
    Path(args.out).parent.mkdir(parents=True,exist_ok=True)
    Path(args.out).write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({'out':args.out,'activations':out['expert_activations'],'top256_mean':out['oracle_activation_power_capture_by_top_channels']['256']['mean'],'need95p50':out['channels_needed_percentiles']['0.95']['p50'],'adj_overlap':out['adjacent_same_expert_top128_overlap']['mean']},indent=2))
if __name__=='__main__':main()
