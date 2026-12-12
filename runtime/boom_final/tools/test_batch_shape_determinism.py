import subprocess,time,urllib.request,json,hashlib,os
BIN='/home/ubuntu/build-llama-qwen4/bin/llama-server';MODEL='/home/ubuntu/models/Qwen4-Boom-q3d6-pleq1-bfimatrix-noNextn-finalcandidate.gguf';OUT='/home/ubuntu/models/q3d6_batch_shape_determinism.json'
prompts=['What is 17 times 23? Answer with only the final number.','Write Python code for a function that returns the nth Fibonacci number.','Ответь по-русски: чем перплексия отличается от точности?']
def post(port,payload):
 data=json.dumps(payload).encode();req=urllib.request.Request(f'http://127.0.0.1:{port}/completion',data=data,headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=600) as r:return json.loads(r.read().decode())
def run(label,batch,ubatch,port):
 cmd=[BIN,'-m',MODEL,'--host','127.0.0.1','--port',str(port),'-c','1024','-t','8','-ngl','0','--no-webui','--log-disable','-b',str(batch),'-ub',str(ubatch)]
 p=subprocess.Popen(cmd,stdout=open(f'/home/ubuntu/models/batchshape_{label}.log','w'),stderr=subprocess.STDOUT)
 for z in range(300):
  if p.poll() is not None:raise RuntimeError('server exited '+label)
  try:urllib.request.urlopen(f'http://127.0.0.1:{port}/health',timeout=1).read();break
  except Exception:time.sleep(1)
 else:raise RuntimeError('not ready')
 rows=[]
 for i,pr in enumerate(prompts):
  body=post(port,{'prompt':pr,'n_predict':32,'temperature':0,'top_k':1,'seed':1000+i,'cache_prompt':False,'return_tokens':True})
  rows.append({'tokens':body.get('tokens'),'hash':hashlib.sha256(json.dumps(body.get('tokens'),separators=(',',':')).encode()).hexdigest(),'content':body.get('content')})
 p.terminate()
 try:p.wait(15)
 except:p.kill()
 return rows
res={'model':MODEL,'default_b2048_ub512':run('default',2048,512,18241),'small_b64_ub64':run('small64',64,64,18242)}
res['exact']=[a['tokens']==b['tokens'] for a,b in zip(res['default_b2048_ub512'],res['small_b64_ub64'])]
res['firstdiff']=[]
for a,b in zip(res['default_b2048_ub512'],res['small_b64_ub64']):
 ta=a['tokens'];tb=b['tokens'];res['firstdiff'].append(next((j for j,(x,y) in enumerate(zip(ta,tb)) if x!=y),min(len(ta),len(tb))))
json.dump(res,open(OUT,'w'),indent=2)
print(json.dumps({'exact':res['exact'],'firstdiff':res['firstdiff'],'hashes_default':[x['hash'] for x in res['default_b2048_ub512']],'hashes_small':[x['hash'] for x in res['small_b64_ub64']]},indent=2))
