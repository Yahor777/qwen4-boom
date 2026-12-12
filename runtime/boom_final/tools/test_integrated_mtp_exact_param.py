import subprocess,time,urllib.request,json,os,signal,sys,hashlib
BIN='/home/ubuntu/build-llama-qwen4/bin/llama-server'
MODEL='/home/ubuntu/models/Qwen4-Boom-fused-q3kexperts-denseq6-attnqkvq3-pleq1-bfimatrix-integrated.gguf'
OUT=os.environ.get('OUT','/home/ubuntu/models/integrated_mtp_exact_1207.json')
prompts=['What is 17 times 23? Answer with only the final number.','Write Python code for a function that returns the nth Fibonacci number.','Ответь по-русски: чем перплексия отличается от точности?']

def post(port,payload):
 data=json.dumps(payload).encode();req=urllib.request.Request(f'http://127.0.0.1:{port}/completion',data=data,headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=600) as r:return json.loads(r.read().decode())

def run(label,spec):
 port=18131 if not spec else 18132
 cmd=[BIN,'-m',MODEL,'--host','127.0.0.1','--port',str(port),'-c','1024','-t','8','-ngl','0','--no-webui','--log-disable']
 if spec:cmd+=['--spec-type','draft-mtp','--spec-draft-n-max',os.environ.get('NMAX','5'),'--spec-draft-n-min',os.environ.get('NMIN','2'),'--spec-draft-p-min',os.environ.get('PMIN','0.0')]
 log=open(f'/home/ubuntu/models/mtp_exact_{label}.log','w')
 p=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
 deadline=time.time()+300
 while time.time()<deadline:
  if p.poll() is not None:raise RuntimeError('server exited')
  try:
   urllib.request.urlopen(f'http://127.0.0.1:{port}/health',timeout=1).read();break
  except Exception:time.sleep(1)
 else:raise RuntimeError('not ready')
 rows=[]
 for i,pr in enumerate(prompts):
  t=time.time();body=post(port,{'prompt':pr,'n_predict':64,'temperature':0,'top_k':1,'seed':1000+i,'cache_prompt':False,'return_tokens':True});dt=time.time()-t
  rows.append({'prompt_index':i,'wall_seconds':dt,'tokens':body.get('tokens'), 'tokens_sha256':hashlib.sha256(json.dumps(body.get('tokens'),separators=(',',':')).encode()).hexdigest(),'content_sha256':hashlib.sha256((body.get('content') or '').encode()).hexdigest(),'timings':body.get('timings'),'content':body.get('content')})
 p.terminate()
 try:p.wait(15)
 except: p.kill()
 log.close()
 return rows
res={'model':MODEL,'nmax':os.environ.get('NMAX','5'),'nmin':os.environ.get('NMIN','2'),'pmin':os.environ.get('PMIN','0.0'),'status':'SMALL_CPU_EXACTNESS_NOT_RX570_SPEED_PROOF','base':run('base',False),'mtp':run('mtp',True)}
res['exact_tokens_all']=[res['base'][i]['tokens']==res['mtp'][i]['tokens'] for i in range(len(prompts))]
res['exact_content_all']=[res['base'][i]['content']==res['mtp'][i]['content'] for i in range(len(prompts))]
json.dump(res,open(OUT,'w'),indent=2)
print(json.dumps({'exact_tokens_all':res['exact_tokens_all'],'exact_content_all':res['exact_content_all'],'base_wall':[r['wall_seconds'] for r in res['base']],'mtp_wall':[r['wall_seconds'] for r in res['mtp']],'base_hashes':[r['tokens_sha256'] for r in res['base']],'mtp_hashes':[r['tokens_sha256'] for r in res['mtp']]},indent=2))
