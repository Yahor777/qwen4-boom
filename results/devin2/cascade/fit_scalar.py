import sys,json,struct,numpy as np,torch,time,os
sys.path.insert(0,'/home/ubuntu/repos/qwen4-boom/runtime/boom_final/tools')
from devin2_parse_capture import parse_xfile
import gguf

LAYERS=[int(x) for x in sys.argv[1].split(',')] if len(sys.argv)>1 and sys.argv[1]!='auto' else list(range(40))
MAXSTEPS=int(sys.argv[2]) if len(sys.argv)>2 else 300
torch.manual_seed(42); np.random.seed(42)
dev='cuda'

CAPT='/home/ubuntu/work/devin2/capT'
CAPS='/home/ubuntu/work/devin2/capS'
sel=json.load(open('/tmp/reap_sel.json'))

def parse_logits(path):
    arrs=[]
    raw=open(path,'rb').read()
    pos=0
    while pos+64<=len(raw):
        nexp,ntok=struct.unpack_from('<2q',raw,pos)
        body=raw[pos+64:pos+64+ntok*nexp*4]
        if len(body)<ntok*nexp*4: break
        arrs.append(np.frombuffer(body,dtype=np.float32).reshape(ntok,nexp).copy())
        pos+=64+ntok*nexp*4
    return np.concatenate(arrs) if arrs else None

def load_cap(d,layer):
    xs=parse_xfile(f'{d}/x_blk_{layer}_ffn_gate_exps_weight.bin')
    X=[];IDS=[]
    for rows,idrows,typ,ne0,nids in xs:
        X.extend(rows); IDS.extend(idrows)
    X=np.stack(X).astype(np.float32); IDS=np.stack(IDS)
    LG=parse_logits(f'{d}/t_ffn_moe_logits-{layer}.bin')
    T=min(len(X),len(LG))
    return X[:T],IDS[:T],LG[:T]

# load anik prior once
print("loading anik prior...",flush=True)
r=gguf.GGUFReader('/home/ubuntu/models/reap/adapter.gguf')
prior={}
for t in r.tensors:
    prior[t.name]=gguf.dequantize(t.data,t.tensor_type).astype(np.float32)

rt=gguf.GGUFReader('/home/ubuntu/models/tablefree/wolle-one-checkpoint-Q3_K_XL.gguf')
def gett(name):
    for tt in rt.tensors:
        if tt.name==name: return gguf.dequantize(tt.data,tt.tensor_type).astype(np.float32)
    raise KeyError(name)

results={}
for LAYER in LAYERS:
    t0=time.time()
    Xs,IDSs,LGs=load_cap(CAPS,LAYER)
    Xt_,IDSsT,LGt=load_cap(CAPT,LAYER)
    T=min(len(Xs),len(Xt_))
    Xs,IDSs,LGs=Xs[:T],IDSs[:T],LGs[:T]
    Xt_,IDSsT,LGt=Xt_[:T],IDSsT[:T],LGt[:T]
    print(f"layer{LAYER} tokens {T}",flush=True)

    row=sel['layers'][str(LAYER)]
    kept=list(row['kept'])+list(row.get('restored',[]))

    gate=np.ascontiguousarray(gett(f'blk.{LAYER}.ffn_gate_exps.weight'))
    up=np.ascontiguousarray(gett(f'blk.{LAYER}.ffn_up_exps.weight'))
    down=np.ascontiguousarray(gett(f'blk.{LAYER}.ffn_down_exps.weight'))

    # ---- teacher targets on GPU fp32, flattened pairs, teacher inputs/routing
    gt=torch.tensor(gate,dtype=torch.float16,device=dev)
    ut=torch.tensor(up,dtype=torch.float16,device=dev)
    dtk=torch.tensor(down,dtype=torch.float16,device=dev)
    Xtt=torch.tensor(Xt_,device=dev,dtype=torch.float16)
    IDtt=torch.tensor(IDSsT,device=dev,dtype=torch.long)
    LGtt=torch.tensor(LGt,device=dev)
    lg8=torch.gather(LGtt,1,IDtt)
    w8=torch.softmax(lg8,dim=1)  # (T,8)
    # flatten pairs
    flat_e=IDtt.reshape(-1)          # (T*8,)
    flat_x=Xtt.unsqueeze(1).expand(-1,8,-1).reshape(-1,2048)  # (T*8,2048)
    Yflat=torch.zeros(T*8,2048,device=dev)
    with torch.no_grad():
        for e in torch.unique(flat_e):
            m=flat_e==e
            xe=flat_x[m].unsqueeze(2)   # (k,2048,1)
            ei=int(e)
            hg=torch.matmul(gt[ei],xe).squeeze(2)
            hu=torch.matmul(ut[ei],xe).squeeze(2)
            h=torch.nn.functional.silu(hg.float())*hu.float()
            out=torch.matmul(dtk[ei],h.half().unsqueeze(2)).squeeze(2).float()
            Yflat[m]=out
    Y=(Yflat.reshape(T,8,2048)*w8.unsqueeze(2)).sum(1)  # (T,2048) fp32
    del gt,ut,dtk
    torch.cuda.empty_cache()
    print(f"teacher targets done {time.time()-t0:.0f}s",flush=True)

    # ---- student inputs/routing; ids already positions in kept (0..65)
    Xst=torch.tensor(Xs,device=dev)
    IDst=torch.tensor(IDSs,device=dev,dtype=torch.long)
    LGst=torch.tensor(LGs,device=dev)
    lg8s=torch.gather(LGst,1,IDst)
    ws=torch.softmax(lg8s,dim=1)
    # IMPORTANT: are student ids positions or original expert ids? check max
    print("student ids max/min:",int(IDst.max()),int(IDst.min()),flush=True)

    # kept expert weights
    gk=torch.tensor(np.ascontiguousarray(gate[kept]),dtype=torch.float16,device=dev)
    uk=torch.tensor(np.ascontiguousarray(up[kept]),dtype=torch.float16,device=dev)
    dk=torch.tensor(np.ascontiguousarray(down[kept]),dtype=torch.float16,device=dev)
    del gate,up,down

    # flattened student pairs
    flat_pos=IDst.reshape(-1)
    flat_xs=Xst.unsqueeze(1).expand(-1,8,-1).reshape(-1,2048)
    flat_w=ws.reshape(-1)
    pair_token=torch.arange(T,device=dev).unsqueeze(1).expand(-1,8).reshape(-1)

    # ---- params init from anik prior
    gn=f'blk.{LAYER}.ffn_gate_exps.weight'
    un=f'blk.{LAYER}.ffn_up_exps.weight'
    dn=f'blk.{LAYER}.ffn_down_exps.weight'
    Ag=torch.tensor(prior[gn+'.lora_a'].copy(),device=dev)
    Bg=torch.tensor(prior[gn+'.lora_b'].copy(),device=dev)
    Au=torch.tensor(prior[un+'.lora_a'].copy(),device=dev)
    Bu=torch.tensor(prior[un+'.lora_b'].copy(),device=dev)
    Ad=torch.tensor(prior[dn+'.lora_a'].copy(),device=dev)
    Bd=torch.tensor(prior[dn+'.lora_b'].copy(),device=dev)
    sg=torch.tensor(1.0,device=dev,requires_grad=True)
    su=torch.tensor(1.0,device=dev,requires_grad=True)
    sd=torch.tensor(1.0,device=dev,requires_grad=True)
    params=[sg,su,sd]
    opt=torch.optim.Adam(params,lr=float(__import__('os').environ.get('LR','3e-2')))

    # train/heldout split by token
    idx=torch.randperm(T,device=dev)
    ntr=int(T*0.8)
    tri,hli=idx[:ntr],idx[ntr:]
    trmask=torch.isin(pair_token,tri)
    hlmask=torch.isin(pair_token,hli)

    def forward_pairs(xmask):
        x=flat_xs[xmask]; pp=flat_pos[xmask]
        out=torch.zeros(x.shape[0],2048,device=dev)
        xh=x.half().unsqueeze(2)
        for e in range(66):
            m=pp==e
            if not m.any(): continue
            xe=xh[m]
            g0=torch.matmul(xe.squeeze(2).float(),gk[e].float().t())
            xa=torch.matmul(xe.squeeze(2),Ag[e].half().t())
            cg=torch.matmul(xa,Bg[e].half().t()).float()*sg
            u0=torch.matmul(xe.squeeze(2).float(),uk[e].float().t())
            xau=torch.matmul(xe.squeeze(2),Au[e].half().t())
            cu=torch.matmul(xau,Bu[e].half().t()).float()*su
            h=torch.nn.functional.silu(g0+cg)*(u0+cu)
            hin=h.half().unsqueeze(2)
            d0=torch.matmul(hin.squeeze(2).float(),dk[e].float().t())
            xd=torch.matmul(hin.squeeze(2),Ad[e].half().t())
            cd=torch.matmul(xd,Bd[e].half().t()).float()*sd
            idxe=m.nonzero(as_tuple=True)[0]
            out=out.index_add(0,idxe,(d0+cd))
        # regroup by token and weight
        wt=flat_w[xmask]
        tok=pair_token[xmask]
        Yh=torch.zeros(T,2048,device=dev)
        Yh=Yh.index_add(0,tok,out*wt.unsqueeze(1))
        return Yh

    def relerr(mask,tokidx):
        with torch.no_grad():
            Yh=forward_pairs(mask)
            return ((Yh[tokidx]-Yt0[tokidx]).pow(2).sum(1)/Yt0[tokidx].pow(2).sum(1).clamp_min(1e-9)).mean().item()

    Yt0=Y
    # baseline with zero correction? measure by zeroing params temporarily — instead just record initial
    base=relerr(hlmask,hli)
    print(f"layer{LAYER} initial(prior) heldout relL2 {base:.4f}",flush=True)
    best=base; beststate=[p.detach().clone() for p in params]; beststep=-1
    curve=[]
    patience=0
    for step in range(MAXSTEPS):
        opt.zero_grad()
        Yh=forward_pairs(trmask)
        loss=(Yh[tri]-Yt0[tri]).pow(2).sum(1).mean()
        loss.backward()
        opt.step()
        if step%25==0 or step==MAXSTEPS-1:
            hl=relerr(hlmask,hli)
            curve.append((step,hl))
            print(f"L{LAYER} step{step} train {loss.item():.4f} heldout {hl:.4f}",flush=True)
            if hl<best-1e-4:
                best=hl; beststate=[p.detach().clone() for p in params]; beststep=step; patience=0
            else:
                patience+=1
            if patience>=int(__import__('os').environ.get('PATIENCE','4')): print(f"L{LAYER} early stop at {step}",flush=True); break
    torch.save({'sg':beststate[0].cpu(),'su':beststate[1].cpu(),'sd':beststate[2].cpu()},f'/home/ubuntu/work/devin2/fitscalar_L{LAYER}_best.pt')
    results[LAYER]={"scales":[round(float(beststate[0]),4),round(float(beststate[1]),4),round(float(beststate[2]),4)],"init_heldout":base,"best_heldout":best,"beststep":beststep,"curve":curve,"time_s":time.time()-t0,"tokens":T}
    print(f"L{LAYER} DONE init {base:.4f} best {best:.4f}@{beststep} time {time.time()-t0:.0f}s",flush=True)
    del gk,uk,dk,Xst,IDst,LGst,Xtt,IDtt,LGtt,Yflat,Y,Yt0
    torch.cuda.empty_cache()
    json.dump(results,open('/home/ubuntu/work/devin2/fitscalar_results.json','w'),indent=1)
print("ALL DONE")
json.dump(results,open('/home/ubuntu/work/devin2/fitscalar_results.json','w'),indent=1)
