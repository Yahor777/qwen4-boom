import subprocess,time,urllib.request,json,os,sys,hashlib

BIN=os.environ.get('BIN','/home/ubuntu/build-llama-qwen4/bin/llama-server')
MODEL=os.environ.get('MODEL','/home/ubuntu/models/Qwen4-Boom-fused-q3kexperts-denseq6-attnqkvq3-pleq1-bfimatrix-integrated.gguf')
OUT=os.environ.get('OUT','/home/ubuntu/models/integrated_mtp_exact_1207.json')
prompts=['What is 17 times 23? Answer with only the final number.','Write Python code for a function that returns the nth Fibonacci number.','Ответь по-русски: чем перплексия отличается от точности?']

def file_sha256(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
 return h.hexdigest()

def request(port,path,payload=None,timeout=600):
 data=None if payload is None else json.dumps(payload).encode()
 headers={'Content-Type':'application/json'} if payload is not None else {}
 req=urllib.request.Request(f'http://127.0.0.1:{port}{path}',data=data,headers=headers)
 with urllib.request.urlopen(req,timeout=timeout) as r:return r.read().decode()

def post(port,path,payload):
 return json.loads(request(port,path,payload))

def metrics(port):
 out={}
 try:txt=request(port,'/metrics',timeout=10)
 except Exception:return out
 for line in txt.splitlines():
  if line.startswith('#') or not line.strip():continue
  parts=line.split()
  try:v=float(parts[-1])
  except Exception:continue
  k=parts[0]
  if 'spec' in k or 'decode' in k or 'tokens' in k or 'requests' in k:out[k]=v
 return out

def run(label,spec):
 port=18131 if not spec else 18132
 threads=os.environ.get('QWEN_TEST_THREADS','8')
 cmd=[BIN,'-m',MODEL,'--host','127.0.0.1','--port',str(port),'-c',os.environ.get('CTX','1024'),'-t',threads,'-ngl','0','--no-webui','--log-disable','--metrics']
 if spec:
  cmd+=['--spec-type','draft-mtp','--spec-draft-n-max',os.environ.get('NMAX','5'),'--spec-draft-n-min',os.environ.get('NMIN','2'),'--spec-draft-p-min',os.environ.get('PMIN','0.0')]
  if os.environ.get('DRAFT'):cmd+=['--spec-draft-model',os.environ['DRAFT']]
 log_path=os.path.join(os.path.dirname(OUT),f'mtp_exact_{label}.log')
 os.makedirs(os.path.dirname(OUT),exist_ok=True)
 log=open(log_path,'w')
 env=dict(os.environ)
 p=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env)
 deadline=time.time()+300
 while time.time()<deadline:
  if p.poll() is not None:raise RuntimeError('server exited')
  try:
   request(port,'/health',timeout=1);break
  except Exception:time.sleep(1)
 else:raise RuntimeError('not ready')
 rows=[]
 try:
  for i,pr in enumerate(prompts):
   tok=post(port,'/tokenize',{'content':pr,'add_special':True})
   prompt_tokens=tok.get('tokens') or tok.get('data',{}).get('tokens')
   m0=metrics(port)
   t=time.time();body=post(port,'/completion',{'prompt':pr,'n_predict':int(os.environ.get('N_PREDICT','64')),'temperature':0,'top_k':1,'seed':1000+i,'cache_prompt':False,'return_tokens':True});dt=time.time()-t
   m1=metrics(port)
   rows.append({'prompt_index':i,'prompt':pr,'prompt_token_ids':prompt_tokens,'wall_seconds':dt,'tokens':body.get('tokens'),'tokens_sha256':hashlib.sha256(json.dumps(body.get('tokens'),separators=(',',':')).encode()).hexdigest(),'content_sha256':hashlib.sha256((body.get('content') or '').encode()).hexdigest(),'timings':body.get('timings'),'content':body.get('content'),'metrics_before':m0,'metrics_after':m1,'metrics_diff':{k:m1.get(k,0)-m0.get(k,0) for k in set(m0)|set(m1)}})
 finally:
  p.terminate()
  try:p.wait(15)
  except Exception:p.kill()
  log.close()
 return {'label':label,'spec':spec,'server_cmd':cmd,'log_path':log_path,'rows':rows}

model_sha256=os.environ.get('QWEN_TEST_MODEL_SHA256') or file_sha256(MODEL)
draft=os.environ.get('DRAFT')
draft_sha256=(os.environ.get('QWEN_TEST_DRAFT_SHA256') or file_sha256(draft)) if draft else None
components=[]
for name in ['libggml-cpu.so','libggml.so','libllama.so','libllama-common.so','libllama-server-impl.so']:
 path=os.path.join(os.path.dirname(BIN),name)
 if os.path.exists(path):components.append({'path':path,'sha256':file_sha256(path),'size_bytes':os.path.getsize(path)})
res={'schema':'qwen4boom.integrated-mtp-exactness.v1','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'model':MODEL,'model_sha256':model_sha256,'model_size_bytes':os.path.getsize(MODEL),'draft':draft,'draft_sha256':draft_sha256,'draft_size_bytes':os.path.getsize(draft) if draft else None,'binary':BIN,'binary_sha256':file_sha256(BIN),'binary_components':components,'env_controls':{k:v for k,v in sorted(os.environ.items()) if k.startswith('GGML_CPU_')},'threads':os.environ.get('QWEN_TEST_THREADS','8'),'ctx':os.environ.get('CTX','1024'),'n_predict':int(os.environ.get('N_PREDICT','64')),'nmax':os.environ.get('NMAX','5'),'nmin':os.environ.get('NMIN','2'),'pmin':os.environ.get('PMIN','0.0'),'status':'SMALL_CPU_EXACTNESS_NOT_RX570_SPEED_PROOF','base':run('base',False),'mtp':run('mtp',True)}
res['exact_tokens_all']=[res['base']['rows'][i]['tokens']==res['mtp']['rows'][i]['tokens'] for i in range(len(prompts))]
res['exact_content_all']=[res['base']['rows'][i]['content']==res['mtp']['rows'][i]['content'] for i in range(len(prompts))]
json.dump(res,open(OUT,'w'),indent=2)
print(json.dumps({'out':OUT,'exact_tokens_all':res['exact_tokens_all'],'exact_content_all':res['exact_content_all'],'base_wall':[r['wall_seconds'] for r in res['base']['rows']],'mtp_wall':[r['wall_seconds'] for r in res['mtp']['rows']],'base_hashes':[r['tokens_sha256'] for r in res['base']['rows']],'mtp_hashes':[r['tokens_sha256'] for r in res['mtp']['rows']]},indent=2))
