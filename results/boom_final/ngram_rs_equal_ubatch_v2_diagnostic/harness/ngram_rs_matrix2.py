import subprocess,os,time,urllib.request,json,hashlib,re
from pathlib import Path
EXE='/home/ubuntu/llama-pr65-check/build-vulkan/bin/llama-server'
MODEL='/home/ubuntu/models/boom-final-20261212-c/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf'
BASE_ENV={'LLAMA_BOOM_STREAM_EXPERTS':'1','LLAMA_BOOM_IO_FAIL_CLOSED':'1','LLAMA_BOOM_EXPERT_STREAM_PIPELINE':'1','GGML_VK_DISABLE_INTEGER_DOT_PRODUCT':'1','GGML_VK_DISABLE_COOPMAT':'1','GGML_VK_DISABLE_COOPMAT2':'1','GGML_VK_DISABLE_BFLOAT16':'1','GGML_VK_DISABLE_F16':'1','LLAMA_SERVER_SPEC_ADAPTIVE':'0','LLAMA_BOOM_SPEC_DIAG':'1'}
def wait(port,p):
 t=time.time()
 while time.time()-t<90:
  if p.poll() is not None: raise RuntimeError('server exit '+str(p.returncode))
  try:
   x=urllib.request.urlopen(f'http://127.0.0.1:{port}/health',timeout=1)
   if x.status==200:return time.time()-t
  except Exception:time.sleep(.3)
 raise RuntimeError('timeout')
def comp(port,prompt,n):
 payload={'prompt':prompt,'n_predict':n,'temperature':0,'top_k':1,'seed':123,'return_tokens':True,'cache_prompt':False}
 req=urllib.request.Request(f'http://127.0.0.1:{port}/completion',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
 t=time.perf_counter();obj=json.load(urllib.request.urlopen(req,timeout=180));wall=time.perf_counter()-t
 toks=obj.get('tokens') or []
 return {'wall_seconds':wall,'tokens':toks,'tokens_sha256':hashlib.sha256(json.dumps(toks,separators=(',',':')).encode()).hexdigest(),'content_sha256':hashlib.sha256((obj.get('content') or '').encode()).hexdigest(),'content':obj.get('content') or '','timings':obj.get('timings'),'tokens_predicted':obj.get('tokens_predicted'),'stop_type':obj.get('stop_type')}
def log_analysis(txt):
 pairs=re.findall(r'\(\s*(\d+) accepted /\s*(\d+) generated\)',txt)
 saves=[float(x) for x in re.findall(r'spec diag checkpoint save: ([0-9.]+) ms',txt)]
 loads=[float(x) for x in re.findall(r'spec diag checkpoint load: ([0-9.]+) ms',txt)]
 return {
  'created_spec_ckpt':txt.count('created speculative checkpoint'),
  'restored_spec_ckpt':txt.count('restoring speculative checkpoint'),
  'nonckpt_rollback_events':txt.count('spec diag non-checkpoint rollback'),
  'ckpt_fallback_events':txt.count('spec diag checkpoint load:'),
  'checkpoint_size_bytes':sorted(set(map(int,re.findall(r'size = (\d+), cumulative_save',txt)))) or sorted(set(map(int,re.findall(r'restoring speculative checkpoint \(pos_min = [^,]+, pos_max = [^,]+, size = (\d+)\)',txt)))),
  'checkpoint_save_ms_values':saves,'checkpoint_load_ms_values':loads,
  'checkpoint_save_ms_mean':sum(saves)/len(saves) if saves else None,
  'checkpoint_load_ms_mean':sum(loads)/len(loads) if loads else None,
  'n_rs_seq':(re.findall(r'n_rs_seq\s+= (\d+)',txt) or [None])[-1],
  'rs_replay':(re.findall(r'rs_replay\s+= (\w+)',txt) or [None])[-1],
  'rs_size_mib':(re.findall(r'llama_memory_recurrent: size =\s+([0-9.]+) MiB',txt) or [None])[-1],
  'draft_acc':sum(int(a) for a,g in pairs),'draft_gen':sum(int(g) for a,g in pairs),
 }
def run_cfg(name,spec_args,extra_env,port,ub,prompts,n=32,repeats=2,parallel='1'):
 cmd=[EXE,'-m',MODEL,'-c','512','-b',str(ub),'-ub',str(ub),'-ngl','all','-t','4','--host','127.0.0.1','--port',str(port),'--parallel',parallel,'--cont-batching','--lazy-mode','on','--load-mode','dio','-cmoe','--moe-cache-mib','1024','--moe-cache-cpu-share','0.0','--fit','off','--reasoning','off','--ctx-checkpoints','0','-v']+spec_args
 env=os.environ.copy();env.update(BASE_ENV);env.update(extra_env)
 logp=Path(f'/tmp/{name}.server.log');f=open(logp,'wb');p=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=env)
 out={'name':name,'server_cmd':cmd,'env_extra':extra_env,'port':port,'ubatch':ub}
 try:
  out['startup_seconds']=wait(port,p)
  comp(port,'Warmup. Answer briefly.',4)
  rows=[]
  for pname,prompt in prompts:
   for rep in range(repeats):
    r=comp(port,prompt,n);r.update({'prompt_name':pname,'repeat':rep});rows.append(r)
  out['rows']=rows
 finally:
  if p.poll() is None:
   p.terminate()
   try:p.wait(7)
   except subprocess.TimeoutExpired:p.kill();p.wait()
  f.close()
 txt=logp.read_text(errors='replace')
 out['log_analysis']=log_analysis(txt)
 Path(f'/tmp/{name}.json').write_text(json.dumps(out,indent=2)+'\n')
 print(name,json.dumps(out['log_analysis']),flush=True)
 for r in rows: print(name,r['prompt_name'],r['repeat'],r['wall_seconds'],r['tokens_sha256'],r['timings'],flush=True)
if __name__=='__main__':
 repetitive=[('repeat_banana','banana banana banana banana banana banana banana banana banana banana')]
 simple=['--spec-type','ngram-simple','--spec-ngram-simple-size-n','2','--spec-ngram-simple-size-m','4']
 simple_reject=simple+['--spec-synth-rates','0,0,0,0']
 cache=['--spec-type','ngram-cache']
 # forced-reject bitwise rollback control at draft depth 4, ubatch 8
 run_cfg('simple_reject_ckpt',simple_reject,{},9991,8,repetitive,n=24,repeats=1)
 run_cfg('simple_reject_rs',simple_reject,{'LLAMA_BOOM_SPEC_NGRAM_RS':'1'},9992,8,repetitive,n=24,repeats=1)
 # real ngram-cache best-case depth 8, ubatch 16 so verification batch 9 fits
 run_cfg('cache_real_ckpt',cache,{},9993,16,repetitive,n=48,repeats=2)
 run_cfg('cache_real_rs',cache,{'LLAMA_BOOM_SPEC_NGRAM_RS':'1'},9994,16,repetitive,n=48,repeats=2)
 run_cfg('cache_real_none',[],{},9995,16,repetitive,n=48,repeats=2)
