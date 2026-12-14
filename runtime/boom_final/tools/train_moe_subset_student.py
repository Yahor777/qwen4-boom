#!/usr/bin/env python3
import sys,os,json,time,mmap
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
def metrics(pred,y):return {'rel_l2':rel_l2(pred,y),'cosine_flat':float(torch.sum(pred*y)/(torch.linalg.vector_norm(pred)*torch.linalg.vector_norm(y))),'mse_mean':float(torch.mean((pred-y)**2))}

class SmallMoE(torch.nn.Module):
    def __init__(self,nexp=32,topk=8,d=2048,width=512):
        super().__init__()
        self.nexp=nexp;self.topk=topk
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

def main():
    outbase=sys.argv[1] if len(sys.argv)>1 else '/home/ubuntu/repos/qwen4-boom/results/boom_final/moe_dense_distill_b65086'
    layer=10;nexp=32;topk=8;width=512
    traindir=outbase+'/capture_l10_train32k';valdir=outbase+'/capture_l10_validtail8192'
    model='/home/ubuntu/models/boom-final-20261212-c/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf'
    print('loading captures',flush=True)
    xtr=load_capture(traindir,'ffn_moe_in');ytr_full=load_capture(traindir,'ffn_out')
    xv=load_capture(valdir,'ffn_moe_in');yv_full=load_capture(valdir,'ffn_out')
    print('captures',xtr.shape,xv.shape,flush=True)
    names=[f'blk.{layer}.ffn_gate_up_exps.weight',f'blk.{layer}.ffn_down_exps.weight',f'blk.{layer}.ffn_gate_inp.weight',f'blk.{layer}.ffn_up_shexp.weight',f'blk.{layer}.ffn_down_shexp.weight',f'blk.{layer}.ffn_gate_shexp.weight',f'blk.{layer}.ffn_gate_inp_shexp.weight']
    t=load_tensor_data(model,names)
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_float32_matmul_precision('high')
    w1=torch.tensor(t[f'blk.{layer}.ffn_up_shexp.weight'],device=dev)
    w2=torch.tensor(t[f'blk.{layer}.ffn_down_shexp.weight'],device=dev)
    w3=torch.tensor(t[f'blk.{layer}.ffn_gate_shexp.weight'],device=dev)
    sg=torch.tensor(t[f'blk.{layer}.ffn_gate_inp_shexp.weight'],device=dev)
    xtr_t=torch.tensor(xtr,device=dev);xv_t=torch.tensor(xv,device=dev)
    with torch.no_grad():
        sh_tr=shared_forward(xtr_t,w1,w2,w3,sg);sh_v=shared_forward(xv_t,w1,w2,w3,sg)
    ytr=torch.tensor(ytr_full,device=dev)-sh_tr
    yv=torch.tensor(yv_full,device=dev)-sh_v
    print('target norms',float(torch.linalg.vector_norm(ytr)),float(torch.linalg.vector_norm(yv)),flush=True)
    gu=t[names[0]];dn=t[names[1]];rw=t[f'blk.{layer}.ffn_gate_inp.weight']
    rw_t=torch.tensor(rw,device=dev)
    with torch.no_grad():
        logits=xtr_t@rw_t.T
        ids=torch.topk(logits,topk,dim=1).indices.cpu().numpy()
    freq=np.bincount(ids.ravel(),minlength=256);sel=np.argsort(freq)[::-1][:nexp].copy()
    print('derived train32k frequency coverage32',float(np.sort(freq)[::-1][:nexp].sum()/freq.sum()),'sel',sel[:10].tolist(),flush=True)
    del t
    variants=[]
    for init in ['frequency','random']:
        variants.append((f'n{nexp}_top{topk}_{init}',init))
    results={'layer':layer,'nexp':nexp,'topk':topk,'train_tokens':int(xtr.shape[0]),'validation_tokens':int(xv.shape[0]),'selected_expert_frequency_coverage_train_capture':float(np.sort(freq)[::-1][:nexp].sum()/freq.sum()),'boundary':'operator-level layer10 routed-MoE distillation against quantized production component; no downstream quality claim; validation tail byte-disjoint from first 32768-token train prefix'}
    for name,init in variants:
        torch.manual_seed(17);m=SmallMoE(nexp,topk).to(dev)
        with torch.no_grad():
            if init=='frequency':
                m.router.weight.copy_(torch.tensor(rw[sel],device=dev))
                m.gate.copy_(torch.tensor(gu[sel,:width],device=dev))
                m.up.copy_(torch.tensor(gu[sel,width:],device=dev))
                m.down.copy_(torch.tensor(dn[sel],device=dev))
            else:
                torch.nn.init.normal_(m.router.weight,std=0.02)
                torch.nn.init.normal_(m.gate,std=0.02);torch.nn.init.normal_(m.up,std=0.02);torch.nn.init.normal_(m.down,std=0.02)
        initial=eval_model(m,xv_t,yv)
        opt=torch.optim.AdamW(m.parameters(),lr=1e-3,weight_decay=0.0)
        n=xtr_t.shape[0];bs=512;steps=1200;best=None;hist=[]
        perm=torch.randperm(n,device=dev)
        st=time.time()
        for step in range(1,steps+1):
            pos=((step-1)*bs)%n
            if pos==0:perm=torch.randperm(n,device=dev)
            idx=perm[pos:pos+bs]
            xb=xtr_t[idx];yb=ytr[idx]
            pred=m(xb);loss=torch.mean((pred-yb)**2)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            if step%100==0 or step==1:
                ev=eval_model(m,xv_t,yv);tr=eval_model(m,xtr_t,ytr)
                if best is None or ev['rel_l2']<best[0]:best=(ev['rel_l2'],step)
                hist.append({'step':step,'train_rel_l2':tr['rel_l2'],'validation_rel_l2':ev['rel_l2'],'loss':float(loss.detach().cpu())})
                print(name,step,hist[-1],flush=True)
        final=eval_model(m,xv_t,yv)
        results[name]={'initial_validation':initial,'final_validation':final,'best_validation_rel_l2':best[0],'best_step':best[1],'history':hist,'wall_time_s':time.time()-st}
    json.dump(results,open(outbase+'/MOE_SUBSET_STUDENT_SCREEN.json','w'),indent=2)
    print(json.dumps({k:v for k,v in results.items() if isinstance(v,dict) and 'final_validation' in v},indent=2))
if __name__=='__main__':main()
