import subprocess,time,urllib.request,json,hashlib,os,sys
BIN=os.environ.get('BIN','/home/ubuntu/build-llama-qwen4/bin/llama-server')
MODEL=os.environ.get('MODEL','/home/ubuntu/models/Qwen4-Boom-fused-q3kexperts-denseq6-attnqkvq3-pleq1-bfimatrix-integrated.gguf')
tag=sys.argv[1] if len(sys.argv)>1 else 'default'

def file_sha256(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
 return h.hexdigest()

extra=sys.argv[2:] if len(sys.argv)>2 else []
OUT=os.environ.get('OUT',f'/home/ubuntu/models/incremental_vs_prefill_fresh_{tag}.json')
prompts=['What is 17 times 23? Answer with only the final number.','Write Python code for a function that returns the nth Fibonacci number.','Ответь по-русски: чем перплексия отличается от точности?']
port=18264 + (sum(tag.encode()) % 200)
env=dict(os.environ)
if tag=='useref':env['GGML_CPU_USE_REF']='1'
cmd=[BIN,'-m',MODEL,'--host','127.0.0.1','--port',str(port),'-c','1024','-t',os.environ.get('QWEN_TEST_THREADS','8'),'-ngl','0','--parallel','1','--no-webui','--log-disable']+extra
p=subprocess.Popen(cmd,stdout=open(f'/home/ubuntu/models/incpre_fresh_{tag}.log','w'),stderr=subprocess.STDOUT,env=env)
def post(path,payload):
 data=json.dumps(payload).encode();req=urllib.request.Request(f'http://127.0.0.1:{port}{path}',data=data,headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=600) as r:return json.loads(r.read().decode())
for z in range(300):
 try:urllib.request.urlopen(f'http://127.0.0.1:{port}/health',timeout=1).read();break
 except Exception:time.sleep(1)
rows=[]
try:
 for i,pr in enumerate(prompts):
  common={'n_predict':64,'temperature':0,'top_k':1,'seed':1000+i,'cache_prompt':False,'return_tokens':True}
  t0=time.time();base_body=post('/completion',dict(common,prompt=pr));wall_base=time.time()-t0
  base=base_body.get('tokens')
  tok=post('/tokenize',{'content':pr,'add_special':True})
  pt=tok.get('tokens') or tok.get('data',{}).get('tokens')
  prefix=pt+base[:32]
  t0=time.time();cont_body=post('/completion',dict(common,prompt=prefix));wall_cont=time.time()-t0
  cont=cont_body.get('tokens')
  exp=base[32:64];act=cont[:32]
  rows.append({'prompt_ntok':len(pt),'prompt_token_ids':pt,'prefix_token_ids':prefix,'base':base,'continuation':cont,'expected':exp,'actual':act,'exact':act==exp,'firstdiff':next((j for j,(x,y) in enumerate(zip(exp,act)) if x!=y),min(len(exp),len(act or []))),'wall_base':wall_base,'wall_cont':wall_cont,'base_content':base_body.get('content'),'continuation_content':cont_body.get('content')})
finally:
 p.terminate()
 try:p.wait(15)
 except:p.kill()
env_controls={k:env.get(k) for k in sorted(env) if k.startswith('GGML_CPU_')}
res={'model':MODEL,'model_sha256':os.environ.get('QWEN_TEST_MODEL_SHA256'),'binary':BIN,'binary_sha256':file_sha256(BIN),'server_cmd':cmd,'env_controls':env_controls,'tag':tag,'extra':extra,'status':'FRESH_INCREMENTAL_VS_PREFILL_NUMERICS_CONTROL','rows':rows,'exact':[x['exact'] for x in rows]}
json.dump(res,open(OUT,'w'),indent=2)
print(json.dumps({'tag':tag,'exact':res['exact'],'firstdiff':[x['firstdiff'] for x in rows]},indent=2))
