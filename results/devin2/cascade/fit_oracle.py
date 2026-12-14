import sys,json,struct,numpy as np,torch,time
sys.path.insert(0,'/home/ubuntu/repos/qwen4-boom/runtime/boom_final/tools')
from devin2_parse_capture import parse_xfile
import gguf

LAYER=int(sys.argv[1]) if len(sys.argv)>1 else 10
STEPS=int(sys.argv[2]) if len(sys.argv)>2 else 400
torch.manual_seed(42); np.random.seed(42)
dev='cuda'
t0=time.time()

xs=parse_xfile(f'/home/ubuntu/work/devin2/cap_tf/doc001/x_blk_{LAYER}_ffn_gate_exps_weight.bin')
X=[];IDS=[]
for rows,idrows,typ,ne0,nids in xs:
    X.extend(rows); IDS.extend(idrows)
X=np.stack(X).astype(np.float32); IDS=np.stack(IDS)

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
    return np.concatenate(arrs)
LG=parse_logits(f'/home/ubuntu/work/devin2/cap_tf/doc001/t_ffn_moe_logits-{LAYER}.bin')
T=min(len(X),len(LG))
X=X[:T];IDS=IDS[:T];LG=LG[:T]
print(f"layer{LAYER} tokens:{T}",flush=True)

sel=json.load(open('/tmp/reap_sel.json'))
row=sel['layers'][str(LAYER)]
kept=list(row['kept'])+list(row.get('restored',[]))
keptset=set(kept)

r=gguf.GGUFReader('/home/ubuntu/models/tablefree/wolle-one-checkpoint-Q3_K_XL.gguf')
def gett(name):
    for tt in r.tensors:
        if tt.name==name: return gguf.dequantize(tt.data,tt.tensor_type).astype(np.float32)
    raise KeyError(name)
gate=np.ascontiguousarray(gett(f'blk.{LAYER}.ffn_gate_exps.weight'))
up=np.ascontiguousarray(gett(f'blk.{LAYER}.ffn_up_exps.weight'))
down=np.ascontiguousarray(gett(f'blk.{LAYER}.ffn_down_exps.weight'))
print("weights loaded",flush=True)

# torch tensors fp16 for memory, compute fp32 accumulate
# ---- teacher targets on CPU numpy (memory-light)
def np_expert_out(x,g,u,d):
    hg=x@g.T; hu=x@u.T
    h=hg/(1+np.exp(-hg))*hu
    return h@d.T
w8n=[]
for t in range(T):
    lg8=LG[t][IDS[t]]
    e=np.exp(lg8-lg8.max()); w8n.append(e/e.sum())
w8n=np.stack(w8n).astype(np.float32)
Y=np.zeros_like(X)
for i in range(8):
    for e in np.unique(IDS[:,i]):
        selx=IDS[:,i]==e
        if not selx.any(): continue
        out=np_expert_out(X[selx],gate[e],up[e],down[e])
        Y[selx]+=w8n[selx,i:i+1]*out
print("teacher targets computed (cpu)",flush=True)
# keep only kept experts, move to GPU fp16
gk_np=np.ascontiguousarray(gate[kept]); uk_np=np.ascontiguousarray(up[kept]); dk_np=np.ascontiguousarray(down[kept])
del gate,up,down
gk=torch.tensor(gk_np,dtype=torch.float16,device=dev)
uk=torch.tensor(uk_np,dtype=torch.float16,device=dev)
dk=torch.tensor(dk_np,dtype=torch.float16,device=dev)
del gk_np,uk_np,dk_np

Xt=torch.tensor(X,device=dev)          # (T,2048)
IDt=torch.tensor(IDS,device=dev,dtype=torch.long)       # (T,8)
Lt=torch.tensor(LG,device=dev)         # (T,256)
Yt=torch.tensor(Y,device=dev)          # teacher targets

def expert_forward(x,g,u,d):
    x=x.half();g=g.half();u=u.half();d=d.half()
    xin=x.unsqueeze(1)                      # (B,1,2048)
    hgate=torch.bmm(xin,g.transpose(1,2))   # (B,1,512)
    hup=torch.bmm(xin,u.transpose(1,2))
    h=torch.nn.functional.silu(hgate)*hup
    return torch.bmm(h,d.transpose(1,2)).squeeze(1)  # (B,2048)

# ---- pruned model routing: mask logits to kept, take top8 among kept, renorm
mask=torch.full((256,),-1e30,device=dev)
kid=torch.tensor(kept,device=dev)
mask[kid]=0.0
LGp=Lt+mask
topv,topi=torch.topk(LGp,8,dim=1)            # ids among 256-space
valid=topv>-1e29                             # some tokens may have <8 valid? no — 66 kept, fine
wp=torch.softmax(topv,dim=1)

torch.cuda.empty_cache()
# map: expert position in kept array per token
posmap=torch.full((256,),-1,device=dev,dtype=torch.long)
posmap[kid]=torch.arange(len(kept),device=dev)
toppos=posmap[topi]                          # (T,8) positions in kept tensors

# ---- baseline: pruned mixture without adapter
with torch.no_grad():
    Yb=torch.zeros_like(Xt)
    for i in range(8):
        pp=toppos[:,i]
        ge=gk[pp]; ue=uk[pp]; de=dk[pp]
        out=expert_forward(Xt,ge,ue,de)
        Yb+=wp[:,i:i+1]*out
base_err=((Yb-Yt).pow(2).sum(1)/Yt.pow(2).sum(1)).mean().item()
print(f"BASELINE pruned no-adapter relL2: {base_err:.4f}",flush=True)

# ---- LoRA params rank8 per kept expert per matrix, init zeros
r8=8
def mk(shape):
    t=torch.zeros(shape,device=dev,dtype=torch.float32,requires_grad=True)
    return t
# a: (66,rank,in) b: (66,rank,out) -- standard lora: W' = W + (B^T A^T) scaled; implement x@(A@B)^T form
Ag=mk((66,r8,2048)); Bg=mk((66,r8,512))
Au=mk((66,r8,2048)); Bu=mk((66,r8,512))
Ad=mk((66,r8,512));  Bd=mk((66,r8,2048))
# init A small random like lora, B zero -> zero initial correction
for A in (Ag,Au,Ad):
    with torch.no_grad(): A.normal_(0,0.02)
params=[Ag,Bg,Au,Bu,Ad,Bd]
opt=torch.optim.Adam(params,lr=3e-3)

def forward_with_lora(x,toppos_sub,wp_sub):
    # memory-efficient: loop over kept experts, no per-token weight gathers
    n=x.shape[0]
    Yh=torch.zeros_like(x)
    xh=x.half().unsqueeze(2)          # (n,2048,1)
    for i in range(8):
        pp=toppos_sub[:,i]
        acc=torch.zeros(n,2048,device=dev)
        for e in range(66):
            m=pp==e
            if not m.any(): continue
            xe=xh[m]                              # (k,2048,1)
            g0=torch.matmul(gk[e],xe).squeeze(2).float()
            xa=torch.matmul(Ag[e].half(),xe)
            cg=torch.matmul(Bg[e].half().t(),xa).squeeze(2).float()
            u0=torch.matmul(uk[e],xe).squeeze(2).float()
            xau=torch.matmul(Au[e].half(),xe)
            cu=torch.matmul(Bu[e].half().t(),xau).squeeze(2).float()
            h=torch.nn.functional.silu(g0+cg)*(u0+cu)
            hin=h.half().unsqueeze(2)
            d0=torch.matmul(dk[e],hin).squeeze(2).float()
            xd=torch.matmul(Ad[e].half(),hin)
            cd=torch.matmul(Bd[e].half().t(),xd).squeeze(2).float()
            idxe=m.nonzero(as_tuple=True)[0]
            acc=acc.index_add(0,idxe,(d0+cd))
        Yh=Yh+wp_sub[:,i:i+1]*acc
    return Yh

# split train/heldout
idx=torch.randperm(T,device=dev)
ntr=int(T*0.8)
tri,hli=idx[:ntr],idx[ntr:]

losses=[]
for step in range(STEPS):
    opt.zero_grad()
    Yh=forward_with_lora(Xt[tri],toppos[tri],wp[tri])
    loss=(Yh-Yt[tri]).pow(2).sum(1).mean()
    loss.backward()
    opt.step()
    if step%100==0 or step==STEPS-1:
        with torch.no_grad():
            Yh2=forward_with_lora(Xt[hli],toppos[hli],wp[hli])
            hl=((Yh2-Yt[hli]).pow(2).sum(1)/Yt[hli].pow(2).sum(1)).mean().item()
        print(f"step{step} train {loss.item():.4f} heldout relL2 {hl:.4f}",flush=True)
        losses.append((step,hl))

print(f"FINAL layer{LAYER}: baseline {base_err:.4f} -> fitted heldout {losses[-1][1]:.4f} improvement {(1-losses[-1][1]/base_err)*100:.1f}% time {time.time()-t0:.0f}s")
res={"layer":LAYER,"baseline_relL2":base_err,"fitted_relL2":losses[-1][1],"improvement_pct":(1-losses[-1][1]/base_err)*100,"steps":STEPS,"tokens":T,"time_s":time.time()-t0,"curve":losses}
json.dump(res,open(f'/home/ubuntu/work/devin2/prooffit_L{LAYER}.json','w'),indent=1)
torch.save({'Ag':Ag.cpu(),'Bg':Bg.cpu(),'Au':Au.cpu(),'Bu':Bu.cpu(),'Ad':Ad.cpu(),'Bd':Bd.cpu()},f'/home/ubuntu/work/devin2/prooffit_L{LAYER}_lora.pt')
