#!/usr/bin/env python3
"""Small damping sensitivity check for the output-aware pilot."""
import csv,json,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,'/home/ubuntu/repos/llama.cpp/gguf-py')
from gguf import GGUFReader
from gguf.quants import dequantize
sys.path.insert(0,'experiments/phase3')
from qmoe_official_core import batch_gptq_qmoe
ROOT=Path(__file__).resolve().parents[2];DUMP=Path('/home/ubuntu/data/phase3_activation_dump');OUT=ROOT/'results/phase3/gpu'
CORE=Path('/home/ubuntu/models/qwen4-ista/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf')

def load_chunk(p):
    lines=p.with_suffix('.csv').read_text().splitlines();ne0,ne1,nb0,nb1=map(int,lines[1].split(','))
    raw=np.fromfile(p,dtype=np.uint8);out=np.empty((ne1,ne0),dtype=np.int32)
    for row in range(ne1):
        for idx in range(ne0):out[row,idx]=np.frombuffer(raw[row*nb1+idx*nb0:row*nb1+idx*nb0+4],dtype=np.int32)[0]
    return out

def cov(x,w=None):
    return (x.T@x) if w is None else ((x*w.reshape(-1,1)).T@x)

def out(x,g,u,d):
    h=torch.nn.functional.silu(x@g.T)*(x@u.T);return h@d.T

def main():
    torch.set_grad_enabled(False);dev='cuda';reader=GGUFReader(str(CORE));tm={t.name:t for t in reader.tensors}
    routing=json.load(open(ROOT/'results/parallel/agent4/routing_analysis.json'))
    pos=[]
    for z in routing['token_ranges']:
        pos += [(p,z['split']) for p in range(z['content_start'],min(z['content_end'],7680))]
    calrows=np.array([p for p,s in pos if s=='calibration'],dtype=np.int64);valrows=np.array([p for p,s in pos if s=='heldout'],dtype=np.int64)
    rowsout=[]
    for layer,experts in [(10,[216,126,212]),(39,[175,24,3])]:
        pre=f'blk.{layer}.'
        xall=torch.tensor(np.array(np.memmap(DUMP/f'blk_{layer}_ffn_gate_exps_weight.bin',dtype=np.float32,mode='r').reshape(-1,2048)),device=dev)
        idsnp=np.concatenate([load_chunk(DUMP/f'blk_{layer}_ffn_gate_exps_weight_ids_chunk{i}.bin') for i in range(16)],0)
        idsall=torch.tensor(idsnp,device=dev,dtype=torch.long)
        router=torch.tensor(np.array(tm[pre+'ffn_gate_inp.weight'].data),device=dev,dtype=torch.float32)
        z=xall@router.T;z=z-z.max(dim=1,keepdim=True).values;sm=torch.exp(z);sm=sm/sm.sum(dim=1,keepdim=True)
        probs=torch.gather(sm,1,idsall);probs=probs/probs.sum(dim=1,keepdim=True)
        xcal=xall[calrows];xval=xall[valrows];idscal=idsall[calrows];idsval=idsall[valrows];probcal=probs[calrows];probval=probs[valrows]
        for e in experts:
            t=tm[pre+'ffn_gate_exps.weight'];gate=torch.tensor(dequantize(np.array(t.data[e]),t.tensor_type).astype(np.float32),device=dev)
            t=tm[pre+'ffn_up_exps.weight'];up=torch.tensor(dequantize(np.array(t.data[e]),t.tensor_type).astype(np.float32),device=dev)
            t=tm[pre+'ffn_down_exps.weight'];down=torch.tensor(dequantize(np.array(t.data[e]),t.tensor_type).astype(np.float32),device=dev)
            mc=(idscal==e);mr=mc.any(1);xc=xcal[mr];gcoeff=(probcal.float()*mc.float()).sum(1)[mr]
            mv=(idsval==e);vr=mv.any(1);xv=xval[vr]
            gg=xc@gate.T;uu=xc@up.T;hc=torch.nn.functional.silu(gg)*uu
            yref=out(xv,gate,up,down)
            Hxu=cov(xc);Hxg=cov(xc,gcoeff*gcoeff);Hdu=cov(hc);Hdg=cov(hc,gcoeff*gcoeff)
            for method,Hx,Hd in [('qmoe_unweighted',Hxu,Hdu),('g2_weighted',Hxg,Hdg)]:
                for damp in [0.1,0.01]:
                    Wg=gate.unsqueeze(0);Wu=up.unsqueeze(0);Wd=down.unsqueeze(0)
                    qg,_,_,_=batch_gptq_qmoe(Wg,Hx.unsqueeze(0),'ternary',percdamp=damp,groupsize=128)
                    qu,_,_,_=batch_gptq_qmoe(Wu,Hx.unsqueeze(0),'ternary',percdamp=damp,groupsize=128)
                    qd,_,_,_=batch_gptq_qmoe(Wd,Hd.unsqueeze(0),'ternary',percdamp=damp,groupsize=128)
                    yq=out(xv,qg[0],qu[0],qd[0]);rel=((yq-yref).norm(dim=1)/(yref.norm(dim=1)+1e-20))
                    rowsout.append({'layer':layer,'expert':e,'method':method,'damping':damp,'bits':'ternary','group_size':128,'expert_output_error_mean':float(rel.mean()),'expert_output_error_p99':float(rel.quantile(.99))})
                    del qg,qu,qd,Wg,Wu,Wd,yq,rel
                    torch.cuda.empty_cache()
            del gate,up,down,xc,hc,xv,yref,Hxu,Hxg,Hdu,Hdg
        del xall,idsall,router,z,sm,probs,xcal,xval,idscal,idsval,probcal,probval
        torch.cuda.empty_cache()
    path=OUT/'damping_sensitivity.csv'
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rowsout[0].keys()));w.writeheader();w.writerows(rowsout)
    print(json.dumps({'rows':len(rowsout),'path':str(path)}))
if __name__=='__main__':main()
