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
    path=f'{dir}/{name}-{layer}.qcap'
    recs=list(iter_qcap(path))[1:]
    return np.concatenate([r['array'].reshape(r['shape_outer_first'])[0,0] for r in recs],axis=0).astype(np.float32)

def load_shared(model,layer=10):
    *_,ts,ds=parse(model);mp={t['name']:t for t in ts}
    f=open(model,'rb');mm=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_COPY)
    def tensor(name):
        t=mp[name];raw=np.frombuffer(mm[ds+t['offset']:ds+t['offset']+t['bytes']],dtype=np.uint8)
        a=dequantize(raw,GGMLQuantizationType(t['type']));return a.reshape(tuple(reversed(t['dims']))).astype(np.float32)
    p=f'blk.{layer}.'
    return tensor(p+'ffn_gate_shexp.weight'),tensor(p+'ffn_up_shexp.weight'),tensor(p+'ffn_down_shexp.weight'),tensor(p+'ffn_gate_inp_shexp.weight').ravel()

class Student(torch.nn.Module):
    def __init__(self,d=2048,width=512):
        super().__init__();self.gate=torch.nn.Linear(d,width,bias=False);self.up=torch.nn.Linear(d,width,bias=False);self.down=torch.nn.Linear(width,d,bias=False);self.shared_gate=torch.nn.Linear(d,1,bias=False)
    def forward(self,x):
        h=torch.nn.functional.silu(self.gate(x))*self.up(x)
        return self.down(h)*torch.sigmoid(self.shared_gate(x))

def rel_l2(pred,y):
    return float(torch.linalg.vector_norm(pred-y)/torch.linalg.vector_norm(y))

def eval_student(model,x,y,bs=2048):
    outs=[]
    with torch.no_grad():
        for i in range(0,len(x),bs):outs.append(model(x[i:i+bs]))
    z=torch.cat(outs);return {'rel_l2':rel_l2(z,y),'mse_mean':float(torch.mean((z-y)**2)),'target_mean_square':float(torch.mean(y**2)),'cosine_flat':float(torch.sum(z*y)/(torch.linalg.vector_norm(z)*torch.linalg.vector_norm(y)))}

def fit_ridge(x,y,lam=1e-2):
    xm=x.mean(0,keepdim=True);ym=y.mean(0,keepdim=True);xc=x-xm;yc=y-ym
    a=xc.T@xc+lam*torch.eye(x.shape[1],device=x.device);b=xc.T@yc
    w=torch.linalg.solve(a,b);return xm,ym,w

def eval_ridge(model,x,y):
    xm,ym,w=model;z=(x-xm)@w+ym
    return {'rel_l2':rel_l2(z,y),'cosine_flat':float(torch.sum(z*y)/(torch.linalg.vector_norm(z)*torch.linalg.vector_norm(y)))}

def main():
    base='/home/ubuntu/repos/qwen4-boom/results/boom_final/moe_dense_distill_b65086'
    traindir=sys.argv[1] if len(sys.argv)>1 else base+'/capture_l10_ctx8192'
    valdir=sys.argv[2] if len(sys.argv)>2 else base+'/capture_l10_heldout'
    modelpath='/home/ubuntu/models/boom-final-20261212-c/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf'
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tx=load_capture(traindir,'ffn_moe_in');tm=load_capture(traindir,'ffn_moe_out');ts=load_capture(traindir,'ffn_shexp_gated');ty=load_capture(traindir,'ffn_out')
    vx=load_capture(valdir,'ffn_moe_in');vm=load_capture(valdir,'ffn_moe_out');vs=load_capture(valdir,'ffn_shexp_gated');vy=load_capture(valdir,'ffn_out')
    print('loaded',tx.shape,vx.shape,'dev',dev,flush=True)
    tx=torch.tensor(tx,device=dev);tm=torch.tensor(tm,device=dev);ts=torch.tensor(ts,device=dev);ty=torch.tensor(ty,device=dev)
    vx=torch.tensor(vx,device=dev);vm=torch.tensor(vm,device=dev);vs=torch.tensor(vs,device=dev);vy=torch.tensor(vy,device=dev)
    wg,wu,wd,gs=load_shared(modelpath)
    baselines={'zero':{'train_rel_l2':rel_l2(torch.zeros_like(ty),ty),'val_rel_l2':rel_l2(torch.zeros_like(vy),vy)},'shared_exact':{'train_rel_l2':rel_l2(ts,ty),'val_rel_l2':rel_l2(vs,vy)},'moe_component_as_output_negative_control':{'train_rel_l2':rel_l2(tm,ty),'val_rel_l2':rel_l2(vm,vy)}}
    # verify quantized shared-weight forward implementation against captured shared output
    sm=Student().to(dev)
    with torch.no_grad():
        sm.gate.weight.copy_(torch.tensor(wg,device=dev));sm.up.weight.copy_(torch.tensor(wu,device=dev));sm.down.weight.copy_(torch.tensor(wd,device=dev));sm.shared_gate.weight.copy_(torch.tensor(gs[None,:],device=dev))
    baselines['shared_reimplemented_forward']=eval_student(sm,vx,vy);baselines['shared_reimplementation_vs_capture_rel_l2']=rel_l2(eval_student(sm,vx,vs) and 0,vy) if False else None
    # target validation of shared forward against captured shared output
    with torch.no_grad():
        z=[]
        for i in range(0,len(vx),2048):z.append(sm(vx[i:i+2048]))
        z=torch.cat(z);baselines['shared_reimplementation_vs_captured_shared_rel_l2']=rel_l2(z,vs)
    results={'schema':'qwen4boom.moe-dense-student-screen.v1','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'status':'RUNNING','traindir':traindir,'valdir':valdir,'train_tokens':int(tx.shape[0]),'val_tokens':int(vx.shape[0]),'device':str(dev),'baselines':baselines,'students':{},'boundary':'single layer-10 FFN operator distillation on quantized production fallback captures; not downstream quality or multi-layer composition proof'}
    torch.manual_seed(123)
    variants=[('w256_random',256,'random',False),('w512_sharedinit',512,'shared',False),('w512_random',512,'random',False),('w1024_sharedinit',1024,'shared',False),('w512_sharedinit_shuffled_target_control',512,'shared',True)]
    for name,width,init,shuffle in variants:
        torch.manual_seed(123+width+(999 if shuffle else 0))
        st=Student(width=width).to(dev)
        if init=='shared':
            with torch.no_grad():
                st.gate.weight[:512].copy_(torch.tensor(wg,device=dev));st.up.weight[:512].copy_(torch.tensor(wu,device=dev));st.down.weight[:,:512].copy_(torch.tensor(wd,device=dev));st.shared_gate.weight.copy_(torch.tensor(gs[None,:],device=dev))
                if width>512:
                    st.gate.weight[512:].normal_(0,0.01);st.up.weight[512:].normal_(0,0.01);st.down.weight[:,512:].normal_(0,0.01)
        target=ty[torch.randperm(len(ty),device=dev)] if shuffle else ty
        opt=torch.optim.AdamW(st.parameters(),lr=3e-3,weight_decay=1e-4)
        best={'val':eval_student(st,vx,vy),'step':-1};beststate=None
        scale=torch.mean(target**2)
        n=len(tx);bs=512;steps=2200;perm=torch.randperm(n,device=dev)
        for step in range(steps):
            if step% (n//bs) ==0:perm=torch.randperm(n,device=dev)
            idx=perm[(step*bs)%n:((step*bs)%n)+bs]
            if len(idx)<bs:
                idx=torch.cat([idx,perm[:bs-len(idx)]])
            xb=tx[idx];yb=target[idx]
            pred=stp= st(xb)
            loss=torch.mean((pred-yb)**2)/scale
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(st.parameters(),1.0);opt.step()
            if step%100==0 or step==steps-1:
                val=eval_student(st,vx,vy)
                if val['rel_l2']<best['val']['rel_l2']:
                    best={'val':val,'step':step};beststate={k:v.detach().clone() for k,v in st.state_dict().items()}
        if beststate is not None:st.load_state_dict(beststate)
        results['students'][name]={'width':width,'init':init,'shuffled_target_control':shuffle,'best_step':best['step'],'train':eval_student(st,tx,ty),'validation':eval_student(st,vx,vy),'parameter_count':sum(p.numel() for p in st.parameters()),'q4_bytes_per_layer_estimate':sum(p.numel() for p in st.parameters())*0.5,'boundary':'best checkpoint selected on the same independent heldout capture used for reporting; optimistic screening bias exists, so positive results require separate final test/doc split'}
        print(name,results['students'][name],flush=True)
    ridge=fit_ridge(tx,ty);results['ridge_full_linear']={'train':eval_ridge(ridge,tx,ty),'validation':eval_ridge(ridge,vx,vy)}
    print('ridge',results['ridge_full_linear'],flush=True)
    results['status']='COMPLETE_SINGLE_LAYER_OPERATOR_SCREEN'
    out=base+'/MOE_DENSE_STUDENT_SCREEN.json';json.dump(results,open(out,'w'),indent=2)
    print('wrote',out,flush=True)
if __name__=='__main__':main()
