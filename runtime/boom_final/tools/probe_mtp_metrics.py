import subprocess,time,urllib.request,json,os,re,sys
BIN='/home/ubuntu/build-llama-qwen4/bin/llama-server';MODEL='/home/ubuntu/models/Qwen4-Boom-fused-q3kexperts-denseq6-attnqkvq3-pleq1-bfimatrix-integrated.gguf'
nmax=sys.argv[1] if len(sys.argv)>1 else '1';port=18141
cmd=[BIN,'-m',MODEL,'--host','127.0.0.1','--port',str(port),'-c','1024','-t','8','-ngl','0','--no-webui','--log-disable','--metrics','--spec-type','draft-mtp','--spec-draft-n-max',nmax,'--spec-draft-n-min','1']
p=subprocess.Popen(cmd,stdout=open(f'/home/ubuntu/models/mtp_metrics_{nmax}.log','w'),stderr=subprocess.STDOUT)
def get(path):
 return urllib.request.urlopen(f'http://127.0.0.1:{port}{path}',timeout=5).read().decode()
for z in range(300):
 try:get('/health');break
 except:time.sleep(1)
else:raise SystemExit('not ready')
def metrics():
 txt=get('/metrics');out={}
 for line in txt.splitlines():
  if line.startswith('#') or not line.strip():continue
  k=line.split()[0];v=float(line.split()[-1])
  if 'spec' in k or 'decode' in k or 'tokens' in k or 'requests' in k:out[k]=v
 return out
m0=metrics()
payload={'prompt':'Write Python code for a function that returns the nth Fibonacci number.','n_predict':128,'temperature':0,'top_k':1,'seed':1001,'cache_prompt':False,'return_tokens':True}
data=json.dumps(payload).encode();req=urllib.request.Request(f'http://127.0.0.1:{port}/completion',data=data,headers={'Content-Type':'application/json'})
t=time.time();resp=json.loads(urllib.request.urlopen(req,timeout=600).read().decode());wall=time.time()-t
m1=metrics()
res={'nmax':nmax,'wall':wall,'timings':resp.get('timings'),'m0':m0,'m1':m1,'diff':{k:m1.get(k,0)-m0.get(k,0) for k in set(m0)|set(m1)}}
json.dump(res,open(f'/home/ubuntu/models/mtp_metrics_nmax{nmax}.json','w'),indent=2)
print(json.dumps(res,indent=2))
p.terminate();p.wait(10)
