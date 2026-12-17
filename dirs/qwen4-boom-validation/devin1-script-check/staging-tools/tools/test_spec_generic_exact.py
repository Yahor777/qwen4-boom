import subprocess,time,urllib.request,json,hashlib,os,sys
BIN='/home/ubuntu/build-llama-qwen4/bin/llama-server';MODEL=os.environ.get('MODEL','/home/ubuntu/models/Qwen4-Boom-fused-q3kexperts-denseq6-attnqkvq3-pleq1-bfimatrix-integrated.gguf');OUT=os.environ.get('OUT','/home/ubuntu/models/spec_generic_exact.json')
SPECTYPE=os.environ.get('SPECTYPE','ngram-simple');EXTRA=os.environ.get('EXTRA','').split() if os.environ.get('EXTRA') else []
prompts=['What is 17 times 23? Answer with only the final number.','Write Python code for a function that returns the nth Fibonacci number.','Ответь по-русски: чем перплексия отличается от точности?']
def post(port,payload):
 data=json.dumps(payload).encode();req=urllib.request.Request(f'http://127.0.0.1:{port}/completion',data=data,headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=600) as r:return json.loads(r.read().decode())
def start(port,spec):
 cmd=[BIN,'-m',MODEL,'--host','127.0.0.1','--port',str(port),'-c','1024','-t','8','-ngl','0','--no-webui','--log-disable']
 if spec:cmd += ['--spec-type',SPECTYPE,'--spec-draft-n-max','3','--spec-draft-n-min','1']+EXTRA
 p=subprocess.Popen(cmd,stdout=open(f'/home/ubuntu/models/specgen_{port}.log','w'),stderr=subprocess.STDOUT)
 for z in range(300):
  if p.poll() is not None:raise RuntimeError('server exited')
  try:urllib.request.urlopen(f'http://127.0.0.1:{port}/health',timeout=1).read();break
  except Exception:time.sleep(1)
 else:raise RuntimeError('not ready')
 return p
def run(port,spec):
 p=start(port,spec);rows=[]
 try:
  for i,pr in enumerate(prompts):
   t0=time.time();body=post(port,{'prompt':pr,'n_predict':64,'temperature':0,'top_k':1,'seed':1000+i,'cache_prompt':False,'return_tokens':True});wall=time.time()-t0
   rows.append({'tokens':body.get('tokens'),'content':body.get('content'),'timings':body.get('timings'),'wall':wall,'hash':hashlib.sha256(json.dumps(body.get('tokens'),separators=(',',':')).encode()).hexdigest()})
 finally:
  p.terminate()
  try:p.wait(15)
  except:p.kill()
 return rows
res={'model':MODEL,'spectype':SPECTYPE,'extra':EXTRA,'base':run(18251,False),'spec':run(18252,True)}
res['exact_tokens_all']=[a['tokens']==b['tokens'] for a,b in zip(res['base'],res['spec'])]
res['exact_content_all']=[a['content']==b['content'] for a,b in zip(res['base'],res['spec'])]
res['firstdiff']=[]
for a,b in zip(res['base'],res['spec']):
 ta=a['tokens'];tb=b['tokens'];res['firstdiff'].append(next((j for j,(x,y) in enumerate(zip(ta,tb)) if x!=y),min(len(ta),len(tb))))
json.dump(res,open(OUT,'w'),indent=2)
print(json.dumps({'exact_tokens_all':res['exact_tokens_all'],'firstdiff':res['firstdiff'],'base_hashes':[x['hash'] for x in res['base']],'spec_hashes':[x['hash'] for x in res['spec']]},indent=2))
