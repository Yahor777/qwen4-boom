#!/usr/bin/env python3
"""Frozen small task suite for Qwen4-Boom candidate diagnostics.

This is a reproducible functional/task control with fixed prompts, deterministic
decoding and automatic reference checks. It is not a broad benchmark and does
not replace paired BF16 teacher-logit evaluation.
"""
import argparse,hashlib,json,os,re,subprocess,time,urllib.request

TASKS=[
 {'id':'math_multiply','kind':'math','lang':'en','prompt':'What is 17 times 23? Answer with only the final number.','check':{'type':'exact_number','value':'391'},'reference':'391'},
 {'id':'math_train_speed','kind':'math','lang':'en','prompt':'A train travels 180 kilometers in 3 hours. What is its average speed in km/h? Answer with only the number.','check':{'type':'exact_number','value':'60'},'reference':'60'},
 {'id':'math_algebra','kind':'math','lang':'en','prompt':'Solve for x: 2x + 7 = 25. Answer with only the final number.','check':{'type':'exact_number','value':'9'},'reference':'9'},
 {'id':'code_python_fib','kind':'code','lang':'en','prompt':'Write a Python function named fib that returns the nth Fibonacci number. Return only code.','check':{'type':'regex_all','patterns':[r'def\s+fib\s*\(',r'return']},'reference':'function definition returning Fibonacci number'},
 {'id':'code_js_reverse','kind':'code','lang':'en','prompt':'Write a JavaScript function that reverses a string. Return only code.','check':{'type':'regex_any','patterns':[r'function\s+\w+\s*\(',r'=>',r'\.split\s*\(',r'for\s*\(']},'reference':'JavaScript string reversal function'},
 {'id':'code_sql_recent','kind':'code','lang':'en','prompt':'Write SQL to select the ten most recent rows from table events ordered by created_at descending. Return only SQL.','check':{'type':'regex_all','patterns':[r'(?i)select',r'(?i)from\s+events',r'(?i)order\s+by\s+created_at\s+desc',r'(?i)limit\s+10']},'reference':'SELECT ... FROM events ORDER BY created_at DESC LIMIT 10'},
 {'id':'ru_perplexity','kind':'multilingual','lang':'ru','prompt':'Ответь по-русски: чем перплексия отличается от точности?','check':{'type':'regex_all','patterns':[r'(?i)перплекс',r'(?i)точност']},'reference':'Russian explanation contrasting perplexity and accuracy'},
 {'id':'pl_perplexity','kind':'multilingual','lang':'pl','prompt':'Odpowiedz po polsku: czym różni się perplexity od accuracy?','check':{'type':'regex_any','patterns':[r'(?i)perplex',r'(?i)dokładn',r'(?i)trafn']},'reference':'Polish explanation contrasting perplexity and accuracy'},
 {'id':'zh_perplexity','kind':'multilingual','lang':'zh','prompt':'请用中文回答：混淆度和准确率有什么区别？','check':{'type':'regex_all','patterns':[r'混淆|困惑',r'准确率|准确性']},'reference':'Chinese explanation contrasting perplexity and accuracy'},
]

def sha256_file(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
 return h.hexdigest()

def post(port,path,payload,timeout=900):
 data=json.dumps(payload).encode()
 req=urllib.request.Request(f'http://127.0.0.1:{port}{path}',data=data,headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=timeout) as r:return json.loads(r.read().decode())

def wait_ready(port,proc,seconds=300):
 end=time.time()+seconds
 while time.time()<end:
  if proc.poll() is not None:raise RuntimeError('server exited before readiness')
  try:
   urllib.request.urlopen(f'http://127.0.0.1:{port}/health',timeout=1).read();return
  except Exception:time.sleep(1)
 raise RuntimeError('server not ready')

def strip_think(text):
 return re.sub(r'<think>.*?</think>','',text or '',flags=re.S).strip()

def check_task(spec,text):
 t=strip_think(text)
 c=spec['check']
 if c['type']=='exact_number':
  nums=re.findall(r'(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])',t)
  return bool(nums and nums[0].rstrip('.')==c['value'])
 pats=[re.compile(p) for p in c['patterns']]
 if c['type']=='regex_all':return all(p.search(t) for p in pats)
 if c['type']=='regex_any':return any(p.search(t) for p in pats)
 raise ValueError(c['type'])

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--model',required=True)
 ap.add_argument('--tag',required=True)
 ap.add_argument('--model-sha256')
 ap.add_argument('--bin',default='/home/ubuntu/build-llama-qwen4/bin/llama-server')
 ap.add_argument('--out',required=True)
 ap.add_argument('--port',type=int,default=18641)
 ap.add_argument('--ctx',type=int,default=2048)
 ap.add_argument('--threads',type=int,default=16)
 ap.add_argument('--n-predict',type=int,default=256)
 ap.add_argument('--repeats',type=int,default=2)
 ap.add_argument('--extra',nargs=argparse.REMAINDER,default=[])
 args=ap.parse_args()
 env=dict(os.environ)
 cmd=[args.bin,'-m',args.model,'--host','127.0.0.1','--port',str(args.port),'-c',str(args.ctx),'-t',str(args.threads),'-ngl','0','--parallel','1','--no-webui','--log-disable']+args.extra
 log_path=args.out+'.server.log'
 log=open(log_path,'w')
 proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env)
 rows=[]
 try:
  wait_ready(args.port,proc)
  for rep in range(args.repeats):
   for i,spec in enumerate(TASKS):
    payload={'prompt':spec['prompt'],'n_predict':args.n_predict,'temperature':0,'top_k':1,'seed':4100+i,'cache_prompt':False,'return_tokens':True}
    t0=time.time();body=post(args.port,'/completion',payload);wall=time.time()-t0
    content=body.get('content') or ''
    passed=check_task(spec,content)
    rows.append({'repeat':rep,'id':spec['id'],'kind':spec['kind'],'lang':spec['lang'],'prompt':spec['prompt'],'reference':spec['reference'],'pass':passed,'wall_seconds':wall,'completion_tokens':len(body.get('tokens') or []),'token_sha256':hashlib.sha256(json.dumps(body.get('tokens'),separators=(',',':')).encode()).hexdigest(),'content':content,'stripped_content':strip_think(content),'timings':body.get('timings')})
 finally:
  proc.terminate()
  try:proc.wait(15)
  except Exception:proc.kill()
  log.close()
 total=len(rows);passed=sum(r['pass'] for r in rows)
 bykind={}
 for r in rows:
  x=bykind.setdefault(r['kind'],{'pass':0,'total':0});x['total']+=1;x['pass']+=bool(r['pass'])
 deterministic=True
 for spec in TASKS:
  reps=[r for r in rows if r['id']==spec['id']]
  if len({r['token_sha256'] for r in reps})>1:deterministic=False
 components=[]
 for name in ['libggml-cpu.so','libggml.so','libllama.so','libllama-common.so','libllama-server-impl.so']:
  path=os.path.join(os.path.dirname(args.bin),name)
  if os.path.exists(path):components.append({'path':path,'sha256':sha256_file(path),'size_bytes':os.path.getsize(path)})
 doc={'schema':'qwen4boom.frozen-task-suite-eval.v1','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'status':'PASS' if passed==total else 'FAIL','passed':passed,'total':total,'pass_rate':passed/total if total else 0,'by_kind':bykind,'deterministic_repeat_token_hashes':deterministic,'boundary':'small frozen functional task control only; automatic validators are lower-bound/reference checks, not broad quality or BF16 noninferiority proof; pair with canonical teacher-logit and controlled vision artifacts','model':args.model,'model_sha256':args.model_sha256,'binary':args.bin,'binary_sha256':sha256_file(args.bin),'binary_components':components,'server_cmd':cmd,'env_controls':{k:env.get(k) for k in sorted(env) if k.startswith('GGML_CPU_')},'tag':args.tag,'suite_sha256':hashlib.sha256(json.dumps(TASKS,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),'tasks':TASKS,'rows':rows,'server_log':log_path}
 json.dump(doc,open(args.out,'w'),indent=2,ensure_ascii=False)
 print(json.dumps({'tag':args.tag,'status':doc['status'],'passed':passed,'total':total,'by_kind':bykind,'deterministic':deterministic},indent=2))
 return 0 if passed==total else 1
if __name__=='__main__':raise SystemExit(main())
