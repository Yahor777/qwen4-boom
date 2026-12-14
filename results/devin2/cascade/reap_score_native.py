# TableFree-native REAP importance scores from teacher captures (capT)
# score(e) = mean over routed tokens of renormalized_router_weight(e) * ||expert_out_e(x)||_2
import sys,json,struct,numpy as np,torch,time
sys.path.insert(0,'/home/ubuntu/repos/qwen4-boom/runtime/boom_final/tools')
from devin2_parse_capture import parse_xfile
import gguf
dev='cuda'
CAPT='/home/ubuntu/work/devin2/capT'
rt=gguf.GGUFReader('/home/ubuntu/models/tablefree/wolle-one-checkpoint-Q3_K_XL.gguf')
def gett(name):
    for tt in rt.tensors:
        if tt.name==name: return gguf.dequantize(tt.data,tt.tensor_type).astype(np.float32)
    raise KeyError(name)
def parse_logits(path):
    arrs=[];raw=open(path,'rb').read();pos=0
    while pos+64<=len(raw):
        nexp,ntok=struct.unpack_from('<2q',raw,pos)
        body=raw[pos+64:pos+64+ntok*nexp*4]
        if len(body)<ntok*nexp*4: break
        arrs=np.concatenate([arrs,np.frombuffer(body,dtype=np.float32).reshape(ntok,nexp).copy()]) if len(arrs) else np.frombuffer(body,dtype=np.float32).reshape(ntok,nexp).copy()
        pos+=64+ntok*nexp*4
    return arrs
scores={}
t0=time.time()
for LAYER in range(40):
    xs=parse_xfile(f'{CAPT}/x_blk_{LAYER}_ffn_gate_exps_weight.bin')
    X=[];IDS=[]
    for rows,idrows,typ,ne0,nids in xs:
        X.extend(rows);IDS.extend(idrows)
    X=np.stack(X).astype(np.float32);IDS=np.stack(IDS)
    LG=parse_logits(f'{CAPT}/t_ffn_moe_logits-{LAYER}.bin')
    T=min(len(X),len(LG));X,IDS,LG=X[:T],IDS[:T],LG[:T]
    gate=np.ascontiguousarray(gett(f'blk.{LAYER}.ffn_gate_exps.weight'))
    up=np.ascontiguousarray(gett(f'blk.{LAYER}.ffn_up_exps.weight'))
    down=np.ascontiguousarray(gett(f'blk.{LAYER}.ffn_down_exps.weight'))
    gt=torch.tensor(gate,dtype=torch.float16,device=dev)
    ut=torch.tensor(up,dtype=torch.float16,device=dev)
    dt=torch.tensor(down,dtype=torch.float16,device=dev)
    Xtt=torch.tensor(X,device=dev,dtype=torch.float16)
    IDtt=torch.tensor(IDS,device=dev,dtype=torch.long)
    LGtt=torch.tensor(LG,device=dev)
    lg8=torch.gather(LGtt,1,IDtt)
    w8=torch.softmax(lg8,dim=1)  # renormalized router weights over selected
    flat_e=IDtt.reshape(-1)
    flat_x=Xtt.unsqueeze(1).expand(-1,8,-1).reshape(-1,2048)
    flat_w=w8.reshape(-1)
    sc=torch.zeros(256,device=dev);cnt=torch.zeros(256,device=dev)
    with torch.no_grad():
        for e in torch.unique(flat_e):
            m=flat_e==e
            xe=flat_x[m].unsqueeze(2)
            ei=int(e)
            hg=torch.matmul(gt[ei],xe).squeeze(2)
            hu=torch.matmul(ut[ei],xe).squeeze(2)
            h=torch.nn.functional.silu(hg.float())*hu.float()
            out=torch.matmul(dt[ei],h.half().unsqueeze(2)).squeeze(2).float()
            nrm=out.norm(dim=1)
            sc[ei]+= (nrm*flat_w[m]).sum()
            cnt[ei]+= m.sum()
    s=(sc/cnt.clamp_min(1)).cpu().numpy()
    scores[str(LAYER)]={'scores':s.tolist(),'counts':cnt.cpu().numpy().tolist(),'tokens':T}
    del gt,ut,dt,Xtt,IDtt,LGtt
    torch.cuda.empty_cache()
    print(f"L{LAYER} done {time.time()-t0:.0f}s top8={np.argsort(s)[-8:][::-1].tolist()}",flush=True)
json.dump(scores,open('/home/ubuntu/work/devin2/reap_native_scores.json','w'))
print("ALL DONE",time.time()-t0)
