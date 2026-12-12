import torch,numpy as np,os,subprocess,concurrent.futures,time
B='/home/ubuntu/models/layer10_full256_bundle_r8192.pt';D='/home/ubuntu/models/mrca_l10_exact';os.makedirs(D,exist_ok=True)
b=torch.load(B,map_location='cpu',weights_only=False)
# combine expert dicts
E={}
for kind in ['gate','up','down']:E.update(b['experts_'+kind])
# write all-expert f32 matrices in row-major rows x cols layout used by quant tool
specs={
 'gate':(torch.stack([E[f'{e}_gate'].float() for e in range(256)],0),(256,512,2048)),
 'up':(torch.stack([E[f'{e}_up'].float() for e in range(256)],0),(256,512,2048)),
 'down':(torch.stack([E[f'{e}_down'].float() for e in range(256)],0),(256,2048,512)),
}
for kind,(w,shape) in specs.items():
 path=f'{D}/{kind}_all.f32'
 if not os.path.exists(path) or os.path.getsize(path)!=w.numel()*4:
  w.numpy().astype(np.float32).tofile(path)
 print(kind,shape,w.shape,flush=True)
jobs=[]
for typ in ['q2_K','q3_K','q4_K']:
 for kind,(w,shape) in specs.items():
  ne,nr,nc=shape
  out=f'{D}/{kind}_{typ}.dequant.f32';packed=f'{D}/{kind}_{typ}.packed'
  if os.path.exists(out) and os.path.getsize(out)==w.numel()*4:continue
  jobs.append((typ,kind,nr*ne,nc,f'{D}/{kind}_all.f32',packed,out))
def run(j):
 typ,kind,nr,nc,inp,packed,out=j
 cmd=['/home/ubuntu/models/quant_roundtrip_tool',typ,str(nr),str(nc),inp,packed,out]
 t=time.time();r=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
 return {'job':j,'rc':r.returncode,'stdout':r.stdout,'stderr':r.stderr[-1000:],'sec':time.time()-t}
print('jobs',len(jobs),flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
 for z in ex.map(run,jobs):print(z,flush=True)
