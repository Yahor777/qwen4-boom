#!/usr/bin/env python3
import sys,os,json,time,mmap,ctypes,hashlib
import numpy as np
import torch
sys.path.insert(0,'/home/ubuntu/repos/qwen4-boom/runtime/boom_final/tools')
sys.path.insert(0,'/home/ubuntu/repos/llama.cpp/gguf-py')
from make_hybrid_ple_gguf import parse
from gguf.quants import dequantize,GGMLQuantizationType

def tensor_bytes_info(model):
    *_,ts,ds=parse(model);return {t['name']:t for t in ts},ds

def read_tensor(mm,ds,t):
    raw=np.frombuffer(mm[ds+t['offset']:ds+t['offset']+t['bytes']],dtype=np.uint8)
    return dequantize(raw,GGMLQuantizationType(t['type'])).reshape(tuple(reversed(t['dims']))).astype(np.float32)

def quantize_q3k(arr):
    arr=np.ascontiguousarray(arr.reshape(-1),dtype=np.float32)
    n=arr.size;out=np.zeros((n//256)*110,dtype=np.uint8)
    lib=ctypes.CDLL('/home/ubuntu/build-llama-qwen4-cpu/bin/libggml-cpu.so')
    lib.quantize_row_q3_K.argtypes=[ctypes.POINTER(ctypes.c_float),ctypes.c_void_p,ctypes.c_int64]
    lib.quantize_row_q3_K(arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),out.ctypes.data,n)
    return out

def sha_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<24),b''):h.update(b)
    return h.hexdigest()

def main():
    model=sys.argv[1];ckpt=sys.argv[2];outjson=sys.argv[3]
    layer=int(sys.argv[4]) if len(sys.argv)>4 else 10
    z=torch.load(ckpt,map_location='cpu',weights_only=False);state={k:v.float().numpy() for k,v in z['state_fp16'].items()};sel=z['selected_experts'].astype(int);nexp=len(sel);width=state['gate'].shape[1];hidden_indices=z.get('hidden_indices')
    mp,ds=tensor_bytes_info(model)
    names={k:f'blk.{layer}.{k}' for k in ['ffn_gate_up_exps.weight','ffn_down_exps.weight','ffn_gate_inp.weight']}
    f=open(model,'r+b');mm=mmap.mmap(f.fileno(),0)
    print('reading expert tensors',flush=True)
    gu=read_tensor(mm,ds,mp[names['ffn_gate_up_exps.weight']])
    dn=read_tensor(mm,ds,mp[names['ffn_down_exps.weight']])
    print('read shapes',gu.shape,dn.shape,flush=True)
    assert gu.shape==(256,1024,2048) and dn.shape==(256,2048,512)
    gu_new=np.zeros_like(gu);dn_new=np.zeros_like(dn)
    # zero-pad reduced-width student experts into first positions of the original width-512 layout
    for i,e in enumerate(sel):
        idx=hidden_indices[i,:width] if hidden_indices is not None else np.arange(width,dtype=np.int32)
        gu_new[e,idx]=state['gate'][i]
        gu_new[e,512+idx]=state['up'][i]
        dn_new[e][:,idx]=state['down'][i]
    print('quantizing patched experts',flush=True)
    st=time.time();gu_q=quantize_q3k(gu_new);dn_q=quantize_q3k(dn_new);print('quant seconds',time.time()-st,flush=True)
    for name,q in [(names['ffn_gate_up_exps.weight'],gu_q),(names['ffn_down_exps.weight'],dn_q)]:
        t=mp[name]
        if len(q)!=t['bytes']:raise RuntimeError((name,len(q),t['bytes']))
        mm[ds+t['offset']:ds+t['offset']+t['bytes']]=q.tobytes()
    print('patching router',flush=True)
    rt=mp[names['ffn_gate_inp.weight']]
    rw=np.frombuffer(mm[ds+rt['offset']:ds+rt['offset']+rt['bytes']],dtype=np.float32).reshape(256,2048).copy()
    # keep original unselected router rows: zeroed unselected experts act as rare-mass dropout if selected;
    # trained selected rows dominate original unselected rows on most validation inputs.
    rw[sel]=state['router.weight']
    unselected=np.array([i for i in range(256) if i not in set(sel.tolist())],dtype=np.int32)
    rw[unselected]*=4.0
    rb=np.ascontiguousarray(rw.reshape(-1),dtype=np.float32).tobytes()
    assert len(rb)==rt['bytes'];mm[ds+rt['offset']:ds+rt['offset']+rt['bytes']]=rb
    mm.flush();f.close()
    sha=sha_file(model)
    res={'schema':'qwen4boom.layer10-moe-subset-patch.v1','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'model':model,'sha256_after':sha,'checkpoint':ckpt,'layer':layer,'nexp':int(nexp),'width':int(width),'selected_experts':sel.tolist(),'method':'same-shape surgical GGUF patch for downstream operator-effect screening only: selected distilled experts zero-padded into original width-512 Q3_K fused tensors, unselected expert weights zeroed, router rows for selected experts replaced and unselected original rows scaled by 4 as same-shape suppression; package size/architecture unchanged, so this is not a compression artifact','boundary':'measures downstream sensitivity of one distilled layer; not a deployable reduced-expert model or quality claim'}
    json.dump(res,open(outjson,'w'),indent=2);print(json.dumps(res,indent=2),flush=True)
if __name__=='__main__':main()
