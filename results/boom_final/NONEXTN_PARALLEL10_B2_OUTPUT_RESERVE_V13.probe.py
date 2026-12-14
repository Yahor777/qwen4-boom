import json, os, subprocess, threading, time, urllib.request
from pathlib import Path
import psutil
out=Path('/home/ubuntu/repos/qwen4-boom/results/boom_final/NONEXTN_PARALLEL10_B2_OUTPUT_RESERVE_V13.json')
log=open('/home/ubuntu/repos/qwen4-boom/results/boom_final/NONEXTN_PARALLEL10_B2_OUTPUT_RESERVE_V13.server.log','wb')
cmd=['/tmp/build-v13-vulkan/bin/llama-server','-m','/home/ubuntu/models/Qwen4-Boom-denseC-splithead-noNextn.gguf','-c','4096','--host','127.0.0.1','--port','18450','--parallel','10','--cont-batching','--jinja','-t','2','-ngl','all','--lazy-mode','on','--load-mode','dio','--reasoning','off','-b','2','-ub','2','-ctk','q8_0','-ctv','f16','--fit','off','--no-webui','-cmoe','--metrics','--no-warmup','--moe-cache-mib','1024','--moe-cache-cpu-share','0.0']
env=os.environ.copy();env.update({'GGML_VK_BATCH_INVARIANT_MM':'1','GGML_VK_FORCE_MUL_MAT_VEC_ID':'1','GGML_VK_FA_FIXED_SPLIT_K':'4','LLAMA_BOOM_STREAM_EXPERTS':'1','LLAMA_BOOM_IO_FAIL_CLOSED':'1','LLAMA_BOOM_EXPERT_STREAM_PIPELINE':'1','LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ':'1','LLAMA_BOOM_IO_MAX_BPS':'1400000000'})
proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env)
base='http://127.0.0.1:18450'
start=time.perf_counter();startup=None;err=None;rows=[];peak={'rss':0,'vram':0}
def vram(pid):
 try:
  r=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=2)
  return max([int(x.split(',')[1]) for x in r.stdout.strip().splitlines() if x.strip() and int(x.split(',')[0])==pid] or [0])
 except Exception:return 0
def sample():
 global peak
 try:
  p=psutil.Process(proc.pid);peak['rss']=max(peak['rss'],p.memory_info().rss);peak['vram']=max(peak['vram'],vram(proc.pid))
 except Exception:pass
try:
 while time.perf_counter()-start<180:
  sample()
  if proc.poll() is not None: raise RuntimeError('server exited rc=%s'%proc.returncode)
  try:
   urllib.request.urlopen(base+'/health',timeout=1).read();startup=time.perf_counter()-start;break
  except Exception:time.sleep(.5)
 if startup is None: raise TimeoutError('startup timeout')
 questions=['capital of France','12+7','one primary color','language in Poland','one Python keyword','capital of Japan','largest planet','5*6','hello in Russian','capital of Germany']
 def one(i,q):
  t0=time.perf_counter()
  payload={'messages':[{'role':'user','content':f'Answer briefly: {q}'}],'max_tokens':16,'temperature':0,'top_k':1,'stream':False,'cache_prompt':False,'chat_template_kwargs':{'enable_thinking':False}}
  try:
   req=urllib.request.Request(base+'/v1/chat/completions',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
   data=json.loads(urllib.request.urlopen(req,timeout=180).read().decode())
   rows.append({'i':i,'q':q,'wall':time.perf_counter()-t0,'content':data.get('choices',[{}])[0].get('message',{}).get('content'),'usage':data.get('usage'),'error':None})
  except Exception as e:rows.append({'i':i,'q':q,'wall':time.perf_counter()-t0,'error':repr(e)})
 t0=time.perf_counter();ths=[threading.Thread(target=one,args=(i,q)) for i,q in enumerate(questions)]
 [t.start() for t in ths]
 while any(t.is_alive() for t in ths):
  sample();time.sleep(.2)
 [t.join() for t in ths]
 wall=time.perf_counter()-t0
 status='PASS_STARTUP_AND_REQUESTS' if all(r.get('content') for r in rows) else 'STARTUP_PASS_REQUEST_INCOMPLETE'
except Exception as e:
 err=repr(e);wall=None;status='FAIL_STARTUP' if startup is None else 'FAIL_REQUEST'
sample()
result={'schema':'qwen4boom.nonextn-parallel10-b2-output-reserve-probe.v1','status':status,'error':err,'startup_seconds':startup,'wall_seconds':wall,'command':cmd,'rows':sorted(rows,key=lambda x:x['i']),'peak':peak,'boundary':'Linux/T4 v13 diagnostic only; strict owner shape b2/ub2/parallel10/cache1024 but short n16 requests; not RX570 proof'}
out.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
print(json.dumps({'status':status,'error':err,'startup':startup,'wall':wall,'completed':sum(bool(r.get('content')) for r in rows),'peak':peak},indent=2))
if proc.poll() is None:
 proc.terminate()
 try:proc.wait(timeout=8)
 except subprocess.TimeoutExpired:proc.kill();proc.wait()
log.close()
