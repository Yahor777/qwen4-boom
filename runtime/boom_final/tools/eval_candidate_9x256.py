#!/usr/bin/env python3
import argparse,hashlib,json,os,subprocess,sys,time,urllib.request

PROMPTS=[
 {'id':'math_multiply','lang':'en','kind':'math','prompt':'What is 17 times 23? Answer with only the final number.'},
 {'id':'math_word','lang':'en','kind':'math','prompt':'A train travels 180 kilometers in 3 hours. What is its average speed in km/h? Answer with only the number.'},
 {'id':'math_algebra','lang':'en','kind':'math','prompt':'Solve for x: 2x + 7 = 25. Answer with only the final number.'},
 {'id':'code_python','lang':'en','kind':'code','prompt':'Write a Python function that returns the nth Fibonacci number. Return only code.'},
 {'id':'code_js','lang':'en','kind':'code','prompt':'Write a JavaScript function that reverses a string. Return only code.'},
 {'id':'code_sql','lang':'en','kind':'code','prompt':'Write SQL to select the ten most recent rows from table events ordered by created_at descending. Return only SQL.'},
 {'id':'ru_answer','lang':'ru','kind':'multilingual','prompt':'Ответь по-русски: чем перплексия отличается от точности?'},
 {'id':'pl_answer','lang':'pl','kind':'multilingual','prompt':'Odpowiedz po polsku: czym różni się perplexity od accuracy?'},
 {'id':'zh_answer','lang':'zh','kind':'multilingual','prompt':'请用中文回答：混淆度和准确率有什么区别？'}
]

def sha256_file(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
 return h.hexdigest()

def post(port,path,payload,timeout=900):
 data=json.dumps(payload).encode();req=urllib.request.Request(f'http://127.0.0.1:{port}{path}',data=data,headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=timeout) as r:return json.loads(r.read().decode())

def wait_ready(port,proc,seconds=300):
 end=time.time()+seconds
 while time.time()<end:
  if proc.poll() is not None:raise RuntimeError('server exited before readiness')
  try:urllib.request.urlopen(f'http://127.0.0.1:{port}/health',timeout=1).read();return
  except Exception:time.sleep(1)
 raise RuntimeError('server not ready')

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--model',required=True)
 ap.add_argument('--tag',required=True)
 ap.add_argument('--model-sha256')
 ap.add_argument('--bin',default='/home/ubuntu/build-llama-qwen4/bin/llama-server')
 ap.add_argument('--out',required=True)
 ap.add_argument('--port',type=int,default=18640)
 ap.add_argument('--ctx',type=int,default=2048)
 ap.add_argument('--threads',type=int,default=8)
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
  for rep in (0,1):
   for i,spec in enumerate(PROMPTS):
    payload={'prompt':spec['prompt'],'n_predict':256,'temperature':0,'top_k':1,'seed':3000+i,'cache_prompt':False,'return_tokens':True}
    t0=time.time();body=post(args.port,'/completion',payload);wall=time.time()-t0
    toks=body.get('tokens')
    rows.append({'repeat':rep,**{k:spec[k] for k in ('id','lang','kind')},'wall_seconds':wall,'completion_tokens':len(toks or []),'token_ids':toks,'token_sha256':hashlib.sha256(json.dumps(toks,separators=(',',':')).encode()).hexdigest(),'content':body.get('content'),'timings':body.get('timings')})
 finally:
  proc.terminate()
  try:proc.wait(15)
  except Exception:proc.kill()
  log.close()
 components=[]
 for name in ['libggml-cpu.so','libggml.so','libllama.so','libllama-common.so','libllama-server-impl.so']:
  path=os.path.join(os.path.dirname(args.bin),name)
  if os.path.exists(path):components.append({'path':path,'sha256':sha256_file(path),'size_bytes':os.path.getsize(path)})
 res={'schema':'qwen4boom.candidate-9x256-eval.v1','status':'MEASURED_SINGLE_REQUEST_CLOUD_OR_HOST_NOT_RX570_UNLESS_HOST_IS_RX570','model':args.model,'model_sha256':args.model_sha256,'binary':args.bin,'binary_sha256':sha256_file(args.bin),'binary_components':components,'server_cmd':cmd,'env_controls':{k:env.get(k) for k in sorted(env) if k.startswith('GGML_CPU_')},'tag':args.tag,'rows':rows,'server_log':log_path}
 json.dump(res,open(args.out,'w'),indent=2)
 print(json.dumps({'tag':args.tag,'rows':len(rows),'token_hashes':{r['id']+':r'+str(r['repeat']):r['token_sha256'] for r in rows}},indent=2))

if __name__=='__main__':main()
