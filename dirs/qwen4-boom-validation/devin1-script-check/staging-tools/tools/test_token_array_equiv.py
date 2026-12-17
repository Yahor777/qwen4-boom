import subprocess,time,urllib.request,json,hashlib
BIN='/home/ubuntu/build-llama-qwen4/bin/llama-server';MODEL='/home/ubuntu/models/Qwen4-Boom-fused-q3kexperts-denseq6-attnqkvq3-pleq1-bfimatrix-integrated.gguf';OUT='/home/ubuntu/models/token_array_equiv.json'
prompts=['What is 17 times 23? Answer with only the final number.','Write Python code for a function that returns the nth Fibonacci number.','Ответь по-русски: чем перплексия отличается от точности?']
port=18263
p=subprocess.Popen([BIN,'-m',MODEL,'--host','127.0.0.1','--port',str(port),'-c','1024','-t','8','-ngl','0','--no-webui','--log-disable'],stdout=open('/home/ubuntu/models/tokarr_server.log','w'),stderr=subprocess.STDOUT)
def post(path,payload):
 data=json.dumps(payload).encode();req=urllib.request.Request(f'http://127.0.0.1:{port}{path}',data=data,headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=600) as r:return json.loads(r.read().decode())
for z in range(300):
 try:urllib.request.urlopen(f'http://127.0.0.1:{port}/health',timeout=1).read();break
 except Exception:time.sleep(1)
rows=[]
try:
 for i,pr in enumerate(prompts):
  tok=post('/tokenize',{'content':pr,'add_special':True});pt=tok.get('tokens') or tok.get('data',{}).get('tokens')
  a=post('/completion',{'prompt':pr,'n_predict':16,'temperature':0,'top_k':1,'seed':1000+i,'cache_prompt':False,'return_tokens':True})
  b=post('/completion',{'prompt':pt,'n_predict':16,'temperature':0,'top_k':1,'seed':1000+i,'cache_prompt':False,'return_tokens':True,'add_special':False})
  c=post('/completion',{'prompt':pt,'n_predict':16,'temperature':0,'top_k':1,'seed':1000+i,'cache_prompt':False,'return_tokens':True})
  rows.append({'prompt_tokens':pt,'string_tokens':a.get('tokens'),'array_noadd_tokens':b.get('tokens'),'array_default_tokens':c.get('tokens'),'exact_noadd':a.get('tokens')==b.get('tokens'),'exact_default':a.get('tokens')==c.get('tokens')})
finally:
 p.terminate();
 try:p.wait(15)
 except:p.kill()
json.dump({'rows':rows,'exact_noadd':[x['exact_noadd'] for x in rows],'exact_default':[x['exact_default'] for x in rows]},open(OUT,'w'),indent=2)
print(json.dumps({'exact_noadd':[x['exact_noadd'] for x in rows],'exact_default':[x['exact_default'] for x in rows]},indent=2))
