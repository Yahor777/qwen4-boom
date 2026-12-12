#!/usr/bin/env python3
import sys,os,json,time,mmap,argparse
import numpy as np
import torch
sys.path.insert(0,'/home/ubuntu/repos/qwen4-boom/runtime/boom_final/tools')
sys.path.insert(0,'/home/ubuntu/repos/llama.cpp/gguf-py')
from export_capture_npz import iter_qcap
from make_hybrid_ple_gguf import parse
from gguf.quants import dequantize,GGMLQuantizationType

def load_capture(dir,name,layer=10):
    recs=list(iter_qcap(f'{dir}/{name}-{layer}.qcap'))[1:]
    return np.concatenate([r['array'].reshape(r['shape_outer_first'])[0,0] for r in recs],axis=0).astype(np.float32)

def load_tensor_data(model,names):
    *_,ts,ds=parse(model);mp={t['name']:t for t in ts};f=open(model,'rb');mm=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_COPY)
    out={}
    for name in names:
        t=mp[name];raw=np.frombuffer(mm[ds+t['offset']:ds+t['offset']+t['bytes']],dtype=np.uint8)
        out[name]=dequantize(raw,GGMLQuantizationType(t['type'])).reshape(tuple(reversed(t['dims']))).astype(np.float32)
        print('loaded tensor',name,out[name].shape,flush=True)
    return out

def rel_l2(pred,y):return float(torch.linalg.vector_norm(pred-y)/torch.linalg.vector_norm(y))
def metrics(pred,y):
    return {'rel_l2':rel_l2(pred,y),'cosine_flat':float(torch.sum(pred*y)/(torch.linalg.vector_norm(pred)*torch.linalg.vector_norm(y))),'mse_mean':float(torch.mean((pred-y)**2))}

class SmallMoE(torch.nn.Module):
    def __init__(self,nexp=64,topk=8,d=2048,width=512):
        super().__init__();self.nexp=nexp;self.topk=topk
        self.router=torch.nn.Linear(d,nexp,bias=False)
        self.gate=torch.nn.Parameter(torch.empty(nexp,width,d))
        self.up=torch.nn.Parameter(torch.empty(nexp,width,d))
        self.down=torch.nn.Parameter(torch.empty(nexp,d,width))
    def forward(self,x):
        probs=torch.softmax(self.router(x),dim=-1)
        topw,topi=torch.topk(probs,self.topk,dim=-1)
        topw=topw/topw.sum(dim=-1,keepdim=True)
        out=torch.zeros_like(x)
        for e in range(self.nexp):
            mask=topi==e
            if not bool(mask.any()):continue
            tok,slot=mask.nonzero(as_tuple=True)
            xb=x[tok]
            h=torch.nn.functional.silu(xb@self.gate[e].T)*(xb@self.up[e].T)
            ye=h@self.down[e].T
            out.index_add_(0,tok,ye*topw[tok,slot,None])
        return out

def eval_model(model,x,y,bs=1024):
    ps=[]
    with torch.no_grad():
        for i in range(0,x.shape[0],bs):ps.append(model(x[i:i+bs]))
    return metrics(torch.cat(ps,0),y)

def shared_forward(x,w1,w2,w3,sg):
    h=torch.nn.functional.silu(x@w1.T)*(x@w3.T)
    return (h@w2.T)*torch.sigmoid(x@sg)[:,None]

def save_checkpoint(path,m,sel,meta):
    state={k:v.detach().cpu().to(torch.float16) for k,v in m.state_dict().items()}
    torch.save({'state_fp16':state,'selected_experts':sel.astype(np.int32),'meta':meta},path)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('traindir');ap.add_argument('valdir');ap.add_argument('outbase')
    ap.add_argument('--testdir',default='');ap.add_argument('--nexp',type=int,default=64);ap.add_argument('--topk',type=int,default=8);ap.add_argument('--steps',type=int,default=1400)
    ap.add_argument('--variants',default='learned,frozen_router')
    args=ap.parse_args()
    layer=10;nexp=args.nexp;topk=args.topk;width=512
    model='/home/ubuntu/models/boom-final-20261212-c/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf'
    print('loading captures',flush=True)
    xtr=load_capture(args.traindir,'ffn_moe_in');ytr_full=load_capture(args.traindir,'ffn_out')
    xv=load_capture(args.valdir,'ffn_moe_in');yv_full=load_capture(args.valdir,'ffn_out')
    xt=yt_full=None
    if args.testdir:
        xt=load_capture(args.testdir,'ffn_moe_in');yt_full=load_capture(args.testdir,'ffn_out')
    print('captures train/val/test',xtr.shape,xv.shape,None if xt is None else xt.shape,flush=True)
    names=[f'blk.{layer}.ffn_gate_up_exps.weight',f'blk.{layer}.ffn_down_exps.weight',f'blk.{layer}.ffn_gate_inp.weight',f'blk.{layer}.ffn_up_shexp.weight',f'blk.{layer}.ffn_down_shexp.weight',f'blk.{layer}.ffn_gate_shexp.weight',f'blk.{layer}.ffn_gate_inp_shexp.weight']
    t=load_tensor_data(model,names)
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu');torch.set_float32_matmul_precision('high')
    w1=torch.tensor(t[f'blk.{layer}.ffn_up_shexp.weight'],device=dev);w2=torch.tensor(t[f'blk.{layer}.ffn_down_shexp.weight'],device=dev);w3=torch.tensor(t[f'blk.{layer}.ffn_gate_shexp.weight'],device=dev);sg=torch.tensor(t[f'blk.{layer}.ffn_gate_inp_shexp.weight'],device=dev)
    xtr_t=torch.tensor(xtr,device=dev);xv_t=torch.tensor(xv,device=dev)
    with torch.no_grad():
        ytr=torch.tensor(ytr_full,device=dev)-shared_forward(xtr_t,w1,w2,w3,sg)
        yv=torch.tensor(yv_full,device=dev)-shared_forward(xv_t,w1,w2,w3,sg)
        xt_t=yt=None
        if xt is not None:
            xt_t=torch.tensor(xt,device=dev);yt=torch.tensor(yt_full,device=dev)-shared_forward(xt_t,w1,w2,w3,sg)
    gu=t[names[0]];dn=t[names[1]];rw=t[f'blk.{layer}.ffn_gate_inp.weight'];del t
    rw_t=torch.tensor(rw,device=dev)
    with torch.no_grad():ids=torch.topk(xtr_t@rw_t.T,topk,dim=1).indices.cpu().numpy()
    freq=np.bincount(ids.ravel(),minlength=256);sel=np.argsort(freq)[::-1][:nexp].copy();coverage=float(np.sort(freq)[::-1][:nexp].sum()/freq.sum())
    print('frequency coverage',coverage,'sel',sel[:12].tolist(),flush=True)
    results={'schema':'qwen4boom.moe-subset-student-screen.v2','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'layer':layer,'nexp':nexp,'topk':topk,'train_tokens':int(xtr.shape[0]),'validation_tokens':int(xv.shape[0]),'test_tokens':0 if xt is None else int(xt.shape[0]),'selected_expert_frequency_coverage_train':coverage,'boundary':'operator-level layer10 routed-MoE distillation against quantized production component. Validation is mixed_activation_heldout document-disjoint capture; optional tail test is same-corpus later-byte diagnostic. No downstream quality claim. Best checkpoints selected on validation, so positive results require further final test replication.'}
    for variant in args.variants.split(','):
        torch.manual_seed(19+nexp);m=SmallMoE(nexp,topk).to(dev)
        with torch.no_grad():
            m.router.weight.copy_(torch.tensor(rw[sel],device=dev));m.gate.copy_(torch.tensor(gu[sel,:width],device=dev));m.up.copy_(torch.tensor(gu[sel,width:],device=dev));m.down.copy_(torch.tensor(dn[sel],device=dev))
        freeze=variant=='frozen_router'
        if freeze:
            for p in m.router.parameters():p.requires_grad_(False)
        params=[p for p in m.parameters() if p.requires_grad]
        initial=eval_model(m,xv_t,yv)
        opt=torch.optim.AdamW(params,lr=1e-3,weight_decay=0.0)
        n=xtr_t.shape[0];bs=512;perm=torch.randperm(n,device=dev)
        best={'validation_rel_l2':initial['rel_l2'],'step':0};beststate=None;hist=[];st=time.time()
        for step in range(1,args.steps+1):
            pos=((step-1)*bs)%n
            if pos==0:perm=torch.randperm(n,device=dev)
            idx=perm[pos:pos+bs];xb=xtr_t[idx];yb=ytr[idx]
            pred=m(xb)
            loss=torch.mean((pred-yb)**2)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            if step%100==0 or step==1:
                ev=eval_model(m,xv_t,yv);tr=eval_model(m,xtr_t,ytr)
                hist.append({'step':step,'train_rel_l2':tr['rel_l2'],'validation_rel_l2':ev['rel_l2'],'validation_cosine_flat':ev['cosine_flat'],'loss':float(loss.detach().cpu())})
                print(variant,step,hist[-1],flush=True)
                if ev['rel_l2']<best['validation_rel_l2']:
                    best={'validation_rel_l2':ev['rel_l2'],'step':step};beststate={k:v.detach().clone() for k,v in m.state_dict().items()}
        if beststate is not None:m.load_state_dict(beststate)
        finalval=eval_model(m,xv_t,yv);test=eval_model(m,xt_t,yt) if xt_t is not None else None
        ckpt=os.path.join(args.outbase,f'moe_subset_n{nexp}_top{topk}_{variant}_best.pt')
        save_checkpoint(ckpt,m,sel,{'layer':layer,'nexp':nexp,'topk':topk,'variant':variant,'best':best})
        results[variant]={'initial_validation':initial,'best_validation_rel_l2':best['validation_rel_l2'],'best_step':best['step'],'best_validation':finalval,'tail_test_diagnostic':test,'history':hist,'checkpoint':ckpt,'wall_time_s':time.time()-st}
        json.dump(results,open(os.path.join(args.outbase,f'MOE_SUBSET{nexp}_STUDENT_SCREEN_V2.json'),'w'),indent=2)
    print(json.dumps({k:v for k,v in results.items() if isinstance(v,dict) and 'best_validation' in v},indent=2),flush=True)
if __name__=='__main__':main()
