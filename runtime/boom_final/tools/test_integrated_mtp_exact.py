import subprocess,time,urllib.request,json,os,signal,sys,hashlib
BIN='/home/ubuntu/build-llama-qwen4/bin/llama-server'
MODEL='/home/ubuntu/models/Qwen4-Boom-fused-q3kexperts-denseq6-attnqkvq3-pleq1-bfimatrix-integrated.gguf'
OUT='/home/ubuntu/models/integrated_mtp_exact_1207.json'

def file_sha256(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
 return h.hexdigest()
prompts=['What is 17 times 23? Answer with only the final number.','Write Python code for a function that returns the nth Fibonacci number.','Ответь по-русски: чем перплексия отличается от точности?']

def post(port,payload,path='/completion'):
 data=json.dumps(payload).encode();req=urllib.request.Request(f'http://127.0.0.1:{port}{path}',data=data,headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=600) as r:return json.loads(r.read().decode())

def run(label,spec):
 port=18131 if not spec else 18132
 cmd=[BIN,'-m',MODEL,'--host','127.0.0.1','--port',str(port),'-c','1024','-t','8','-ngl','0','--no-webui','--log-disable']
 if spec:cmd+=['--spec-type','draft-mtp','--spec-draft-n-max','5','--spec-draft-n-min','2']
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
  tok=post(port,{'content':pr,'add_special':True},'/tokenize')
  prompt_ids=tok.get('tokens') or tok.get('data',{}).get('tokens')
  t=time.time();body=post(port,{'prompt':pr,'n_predict':64,'temperature':0,'top_k':1,'seed':1000+i,'cache_prompt':False,'return_tokens':True});dt=time.time()-t
  rows.append({'prompt_index':i,'prompt_token_ids':prompt_ids,'wall_seconds':dt,'tokens':body.get('tokens'), 'tokens_sha256':hashlib.sha256(json.dumps(body.get('tokens'),separators=(',',':')).encode()).hexdigest(),'content_sha256':hashlib.sha256((body.get('content') or '').encode()).hexdigest(),'timings':body.get('timings'),'content':body.get('content')})
 p.terminate()
 try:p.wait(15)
 except: p.kill()
 log.close()
 return {'rows':rows,'server_cmd':cmd,'env_controls':{k:os.environ.get(k) for k in sorted(os.environ) if k.startswith('GGML_CPU_')}}
res={'model':MODEL,'model_sha256':os.environ.get('QWEN_TEST_MODEL_SHA256'),'binary':BIN,'binary_sha256':file_sha256(BIN),'status':'SMALL_CPU_EXACTNESS_NOT_RX570_SPEED_PROOF','base':run('base',False),'mtp':run('mtp',True)}
res['exact_tokens_all']=[res['base']['rows'][i]['tokens']==res['mtp']['rows'][i]['tokens'] for i in range(len(prompts))]
res['exact_content_all']=[res['base']['rows'][i]['content']==res['mtp']['rows'][i]['content'] for i in range(len(prompts))]
json.dump(res,open(OUT,'w'),indent=2)
print(json.dumps({'exact_tokens_all':res['exact_tokens_all'],'exact_content_all':res['exact_content_all'],'base_wall':[r['wall_seconds'] for r in res['base']['rows']],'mtp_wall':[r['wall_seconds'] for r in res['mtp']['rows']],'base_hashes':[r['tokens_sha256'] for r in res['base']['rows']],'mtp_hashes':[r['tokens_sha256'] for r in res['mtp']['rows']]},indent=2))
