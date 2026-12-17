import subprocess,time,urllib.request,json,hashlib
BIN='/home/ubuntu/build-llama-qwen4/bin/llama-server';MODEL='/home/ubuntu/models/Qwen4-Boom-fused-q3kexperts-denseq6-attnqkvq3-pleq1-bfimatrix-integrated.gguf';OUT='/home/ubuntu/models/incremental_vs_prefill.json'
src=json.load(open('/home/ubuntu/models/ngram_spec_exact.json'))
prompts=['What is 17 times 23? Answer with only the final number.','Write Python code for a function that returns the nth Fibonacci number.','Ответь по-русски: чем перплексия отличается от точности?']
port=18261
p=subprocess.Popen([BIN,'-m',MODEL,'--host','127.0.0.1','--port',str(port),'-c','1024','-t','8','-ngl','0','--no-webui','--log-disable'],stdout=open('/home/ubuntu/models/incpre_server.log','w'),stderr=subprocess.STDOUT)
def post(path,payload):
 data=json.dumps(payload).encode();req=urllib.request.Request(f'http://127.0.0.1:{port}{path}',data=data,headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=600) as r:return json.loads(r.read().decode())
for z in range(300):
 try:urllib.request.urlopen(f'http://127.0.0.1:{port}/health',timeout=1).read();break
 except Exception:time.sleep(1)
rows=[]
try:
 for i,pr in enumerate(prompts):
  tok=post('/tokenize',{'content':pr,'add_special':True})
  pt=tok.get('tokens') or tok.get('data',{}).get('tokens')
  if not pt:raise RuntimeError('no tokens '+json.dumps(tok)[:200])
  base=src['base'][i]['tokens']
  prefix=pt+base[:32]
  body=post('/completion',{'prompt':prefix,'n_predict':32,'temperature':0,'top_k':1,'seed':1000+i,'cache_prompt':False,'return_tokens':True})
  out=body.get('tokens')
  rows.append({'prompt_ntok':len(pt),'prefix_ntok':len(prefix),'expected':base[32:64],'actual':out,'exact':out==base[32:64],'firstdiff':next((j for j,(x,y) in enumerate(zip(base[32:64],out)) if x!=y),min(32,len(out or []))),'hash_expected':hashlib.sha256(json.dumps(base[32:64],separators=(',',':')).encode()).hexdigest(),'hash_actual':hashlib.sha256(json.dumps(out,separators=(',',':')).encode()).hexdigest(),'content':body.get('content')})
finally:
 p.terminate()
 try:p.wait(15)
 except:p.kill()
res={'model':MODEL,'status':'ENDTOEND_INCREMENTAL_VS_PREFILL_NUMERICS_CONTROL','rows':rows,'exact':[x['exact'] for x in rows]}
json.dump(res,open(OUT,'w'),indent=2)
print(json.dumps({'exact':res['exact'],'firstdiff':[x['firstdiff'] for x in rows],'he':[x['hash_expected'] for x in rows],'ha':[x['hash_actual'] for x in rows]},indent=2))
