import sys,torch,numpy as np,time
sys.path.insert(0,'/home/ubuntu/repos/llama.cpp/gguf-py')
from gguf.gguf_reader import GGUFReader
SRC='/home/ubuntu/models/Qwen4-35B-A3B-bf16-unfused-noNextn.gguf'
OLD='/home/ubuntu/models/layer10_dynamic_t4_bundle_r8192.pt'
OUT='/home/ubuntu/models/layer10_full256_bundle_r8192.pt'
old=torch.load(OLD,map_location='cpu',weights_only=False)
r=GGUFReader(SRC)
res={'schema':'qwen4boom.layer10-full256-real-activations-bundle.v1','layer':10,'x':old['x'],'ids':old['ids'],'router':old['router'],'note':'BF16 all256 expert tensors and real teacher activations; research bundle, no full model'}
t0=time.time()
for kind in ['gate','up','down']:
 name=f'blk.10.ffn_{kind}_exps.weight'
 t=next(x for x in r.tensors if x.name==name)
 # checkpoint/GGUF byte order is [expert, row, col] in row-major bytes despite reversed ggml logical shape
 if kind in ('gate','up'):
  arr=t.data.reshape(256,512,4096).view(np.uint16).reshape(256,512,2048)
 else:
  arr=t.data.reshape(256,2048,1024).view(np.uint16).reshape(256,2048,512)
 experts={}
 for e in range(256):
  experts[f'{e}_{kind}']=torch.from_numpy(arr[e].copy()).view(torch.bfloat16)
 res['experts_' + kind]=experts
 print(kind,'done',time.time()-t0,flush=True)
# compatibility check with old bundle top64
for e in [236,216,176,12]:
 for kind in ['gate','up','down']:
  a=res['experts_'+kind][f'{e}_{kind}'];b=old['experts'][f'{e}_{kind}']
  assert torch.equal(a,b),(e,kind)
print('compat ok',flush=True)
torch.save(res,OUT)
print('saved',OUT,time.time()-t0,flush=True)
