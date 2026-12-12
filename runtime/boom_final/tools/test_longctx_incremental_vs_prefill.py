import subprocess,time,urllib.request,json,hashlib,os,sys
BIN=os.environ.get('BIN','/home/ubuntu/build-llama-qwen4/bin/llama-server')
MODEL=os.environ.get('MODEL','/home/ubuntu/models/release-20261212-a/Qwen4-Boom-q3d6-pleq1-bfimatrix-noNextn-finalcandidate.gguf')
tag=sys.argv[1] if len(sys.argv)>1 else 'default'

def file_sha256(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
 return h.hexdigest()

OUT=os.environ.get('OUT',f'/home/ubuntu/models/longctx_incremental_vs_prefill_{tag}.json')
port=18464+(sum(tag.encode())%200)
env=dict(os.environ)
threads=os.environ.get('QWEN_TEST_THREADS','8')
cmd=[BIN,'-m',MODEL,'--host','127.0.0.1','--port',str(port),'-c','1536','-t',threads,'-ngl','0','--parallel','1','--no-webui','--log-disable']
log_path=os.path.join(os.path.dirname(OUT),f'longctx_incpre_{tag}.log')
os.makedirs(os.path.dirname(OUT),exist_ok=True)
p=subprocess.Popen(cmd,stdout=open(log_path,'w'),stderr=subprocess.STDOUT,env=env)
def post(path,payload):
 data=json.dumps(payload).encode();req=urllib.request.Request(f'http://127.0.0.1:{port}{path}',data=data,headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=900) as r:return json.loads(r.read().decode())
for z in range(300):
 try:urllib.request.urlopen(f'http://127.0.0.1:{port}/health',timeout=1).read();break
 except Exception:time.sleep(1)
else:raise RuntimeError('not ready')
source_text=open('/home/ubuntu/repos/qwen4-boom/runtime/boom_final/eval/mixed_activation_heldout.txt').read()
prompts=[source_text[0:2200],source_text[2200:4400]]
rows=[]
try:
 for i,pr in enumerate(prompts):
  common={'n_predict':64,'temperature':0,'top_k':1,'seed':2000+i,'cache_prompt':False,'return_tokens':True}
  t0=time.time();base_body=post('/completion',dict(common,prompt=pr));wall_base=time.time()-t0
  base=base_body.get('tokens')
  pt=(post('/tokenize',{'content':pr,'add_special':True})).get('tokens')
  prefix=pt+base[:32]
  t0=time.time();cont_body=post('/completion',dict(common,prompt=prefix));wall_cont=time.time()-t0
  cont=cont_body.get('tokens')
  exp=base[32:64];act=cont[:32]
  rows.append({'prompt_ntok':len(pt),'prompt_token_ids':pt,'prefix_token_ids':prefix,'exact':act==exp,'firstdiff':next((j for j,(x,y) in enumerate(zip(exp,act)) if x!=y),min(len(exp),len(act or []))),'wall_base':wall_base,'wall_cont':wall_cont,'expected':exp,'actual':act})
finally:
 p.terminate()
 try:p.wait(15)
 except:p.kill()
env_controls={k:env.get(k) for k in sorted(env) if k.startswith('GGML_CPU_')}
res={'model':MODEL,'model_sha256':os.environ.get('QWEN_TEST_MODEL_SHA256'),'binary':BIN,'binary_sha256':file_sha256(BIN),'server_cmd':cmd,'env_controls':env_controls,'tag':tag,'status':'LONGCTX_INCREMENTAL_VS_PREFILL_NUMERICS_CONTROL','rows':rows,'exact':[x['exact'] for x in rows]}
json.dump(res,open(OUT,'w'),indent=2)
print(json.dumps({'tag':tag,'prompt_ntok':[x['prompt_ntok'] for x in rows],'exact':res['exact'],'firstdiff':[x['firstdiff'] for x in rows]},indent=2))
