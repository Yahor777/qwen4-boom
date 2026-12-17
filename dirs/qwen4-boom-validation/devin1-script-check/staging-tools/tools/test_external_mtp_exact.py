import subprocess,time,urllib.request,json,os,hashlib
BIN='/home/ubuntu/build-llama-qwen4/bin/llama-server'
MODEL=os.environ.get('MODEL','/home/ubuntu/models/Qwen4-Boom-q3d6-pleq1-bfimatrix-noNextn-finalcandidate.gguf')
DRAFT=os.environ.get('DRAFT','/home/ubuntu/models/qwen4-mtp-rv32k-q2k-outiq1-embq2k-draft.gguf')
OUT=os.environ.get('OUT','/home/ubuntu/models/external_rv32_mtp_exact.json')
prompts=['What is 17 times 23? Answer with only the final number.','Write Python code for a function that returns the nth Fibonacci number.','Ответь по-русски: чем перплексия отличается от точности?']
def post(port,payload):
 data=json.dumps(payload).encode();req=urllib.request.Request(f'http://127.0.0.1:{port}/completion',data=data,headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=600) as r:return json.loads(r.read().decode())
def run(label,spec):
 port=18231 if not spec else 18232
 cmd=[BIN,'-m',MODEL,'--host','127.0.0.1','--port',str(port),'-c','1024','-t','8','-ngl','0','--no-webui','--log-disable']
 if spec:cmd+=['--spec-type','draft-mtp','--spec-draft-model',DRAFT,'--spec-draft-n-max',os.environ.get('NMAX','3'),'--spec-draft-n-min',os.environ.get('NMIN','1'),'--spec-draft-p-min',os.environ.get('PMIN','0.8')]
 log=open(f'/home/ubuntu/models/mtp_ext_{label}.log','w')
 p=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
 deadline=time.time()+300
 while time.time()<deadline:
  if p.poll() is not None:raise RuntimeError('server exited '+label)
  try:urllib.request.urlopen(f'http://127.0.0.1:{port}/health',timeout=1).read();break
  except Exception:time.sleep(1)
 else:raise RuntimeError('not ready')
 rows=[]
 for i,pr in enumerate(prompts):
  body=post(port,{'prompt':pr,'n_predict':64,'temperature':0,'top_k':1,'seed':1000+i,'cache_prompt':False,'return_tokens':True})
  rows.append({'prompt_index':i,'tokens':body.get('tokens'),'tokens_sha256':hashlib.sha256(json.dumps(body.get('tokens'),separators=(',',':')).encode()).hexdigest(),'content_sha256':hashlib.sha256((body.get('content') or '').encode()).hexdigest(),'timings':body.get('timings'),'content':body.get('content')})
 p.terminate()
 try:p.wait(15)
 except:p.kill()
 log.close();return rows
res={'model':MODEL,'draft':DRAFT,'nmax':os.environ.get('NMAX','3'),'nmin':os.environ.get('NMIN','1'),'pmin':os.environ.get('PMIN','0.8'),'status':'SMALL_CPU_EXACTNESS_NOT_RX570_SPEED_PROOF','base':run('base',False),'mtp':run('mtp',True)}
res['exact_tokens_all']=[res['base'][i]['tokens']==res['mtp'][i]['tokens'] for i in range(len(prompts))]
res['exact_content_all']=[res['base'][i]['content']==res['mtp'][i]['content'] for i in range(len(prompts))]
json.dump(res,open(OUT,'w'),indent=2)
print(json.dumps({'exact_tokens_all':res['exact_tokens_all'],'exact_content_all':res['exact_content_all'],'base_hashes':[r['tokens_sha256'] for r in res['base']],'mtp_hashes':[r['tokens_sha256'] for r in res['mtp']]},indent=2))
