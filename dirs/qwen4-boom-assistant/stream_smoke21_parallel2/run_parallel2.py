import json, os, subprocess, sys, time, urllib.request, threading, importlib.util
import psutil
spec=importlib.util.spec_from_file_location('wrg', r'E:\qwen4-boom-assistant\windows_resource_guard.py')
wrg=importlib.util.module_from_spec(spec); spec.loader.exec_module(wrg)
outdir=r'E:\qwen4-boom-assistant\stream_smoke21_parallel2'; label='parallel2_b2_cache1024'; port=18993
server_exe='E:/qwen4-boom-llama.cpp-build-stream-avx2/bin/Release/llama-server.exe'
model='E:/qwen4-boom-models/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf'
env=os.environ.copy(); env.update({'LLAMA_BOOM_STREAM_EXPERTS':'1','LLAMA_BOOM_IO_LEDGER':outdir+'/io_ledger.json','LLAMA_BOOM_STREAM_STATS':'1','LLAMA_BOOM_STREAM_EXPERT_STAGE_MIB':'64','GGML_CPU_REPACK_BATCH_INVARIANT':'1','GGML_CPU_DISABLE_TILED_MM':'1','GGML_CPU_DISABLE_TILED_MMID':'1','GGML_CPU_DISABLE_LLAMAFILE':'1','GGML_CPU_FA_FIXED_SPLIT':'1'})
cmd=[r'E:\qwen4-boom-assistant\windows_resource_guard.py','--output-dir',outdir,'--label',label,'--estimated-rss-bytes',str(2*1024**3),'--max-rss-bytes',str(2*1024**3),'--use-windows-job','--windows-job-memory-bytes',str(8*1024**3),'--min-system-available-bytes',str(5*1024**3),'--min-disk-free-bytes',str(40*1024**3),'--physical-disk-instance','2 E:','--max-physical-disk-bps',str(3*1024**3),'--wall-limit-s','180','--affinity','0,1,2,3','--keep-created-files','--',server_exe,'-m',model,'--host','127.0.0.1','--port',str(port),'-c','1024','-b','2','-ub','2','-t','4','-ngl','all','--fit','off','--load-mode','dio','--lazy-mode','on','--moe-cache-mib','1024','--parallel','2','--no-webui']
def post(payload):
 data=json.dumps(payload).encode(); req=urllib.request.Request(f'http://127.0.0.1:{port}/completion',data=data,headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=120) as r:return json.loads(r.read().decode())
def find_server():
 for p in psutil.process_iter(['pid','cmdline']):
  try:
   cl=' '.join(p.info.get('cmdline') or [])
   if server_exe.lower() in cl.lower() and f'--port {port}' in cl.lower():return p
  except Exception:pass
 return None
pdh=wrg.WinPdhDisk('2 E:'); samples=[]; stop={'x':False}
def sampler():
 t0=time.time()
 while not stop['x']:
  x=pdh.sample();x['t']=time.time()-t0;samples.append(x);time.sleep(.05)
th=threading.Thread(target=sampler,daemon=True);th.start()
res={'schema':'qwen4boom.windows-stream-parallel2-diagnostic.v1','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'pdh_supported':pdh.supported,'pdh_error':pdh.error,'errors':[]}
proc=subprocess.Popen([sys.executable]+cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
server=None
try:
 deadline=time.time()+70;ready=False
 while time.time()<deadline:
  if proc.poll() is not None:raise RuntimeError(f'guard exited before readiness rc={proc.returncode}')
  try:urllib.request.urlopen(f'http://127.0.0.1:{port}/health',timeout=1).read();ready=True;break
  except Exception:time.sleep(.5)
 if not ready:raise RuntimeError('not ready')
 time.sleep(1);server=find_server()
 if server is None:raise RuntimeError('server process not found')
 res['server_pid']=server.pid
 io0=psutil.Process(server.pid).io_counters().read_bytes;s0=len(samples);t0=time.time()
 bodies=[None,None];errs=[]
 def worker(i,prompt,seed):
  try:bodies[i]=post({'prompt':prompt,'n_predict':24,'temperature':0,'top_k':1,'seed':seed,'cache_prompt':False,'return_tokens':True})
  except Exception as e:errs.append((i,repr(e)))
 threads=[threading.Thread(target=worker,args=(0,'Write one concise sentence about entropy.',201)),threading.Thread(target=worker,args=(1,'Write one concise sentence about gravity.',202))]
 for t in threads:t.start()
 for t in threads:t.join()
 wall=time.time()-t0;time.sleep(.12);s1=len(samples);io1=psutil.Process(server.pid).io_counters().read_bytes
 seg=samples[s0:s1];ri=wi=0.0
 for a,b in zip(seg,seg[1:]):
  dt=max(0,b['t']-a['t']);ri+=a.get('read_bps',0)*dt;wi+=a.get('write_bps',0)*dt
 rows=[]
 for i,b in enumerate(bodies):
  if b:
   rows.append({'index':i,'n_tokens':len(b.get('tokens') or []),'token_hash':__import__('hashlib').sha256(json.dumps(b.get('tokens'),separators=(',',':')).encode()).hexdigest(),'timings':b.get('timings'),'content':b.get('content')})
 res.update({'concurrent_wall_seconds':wall,'total_output_tokens':sum(r['n_tokens'] for r in rows),'aggregate_output_tokens_per_second':sum(r['n_tokens'] for r in rows)/wall if wall else 0,'process_read_delta_bytes':io1-io0,'process_read_bytes_per_output_token':(io1-io0)/max(1,sum(r['n_tokens'] for r in rows)),'physical_read_integral_bytes_approx':int(ri),'physical_write_integral_bytes_approx':int(wi),'physical_peak_read_bps':max([x.get('read_bps',0) for x in seg] or [0]),'requests':rows,'worker_errors':errs})
finally:
 stop['x']=True
 if server is not None and server.is_running():
  try:server.terminate()
  except Exception:pass
  try:server.wait(8)
  except Exception:
   try:server.kill()
   except Exception:pass
 try:out,err=proc.communicate(timeout=12)
 except subprocess.TimeoutExpired:
  proc.terminate()
  try:out,err=proc.communicate(timeout=8)
  except Exception:out,err='',''
 res['guard_stdout']=out;res['guard_stderr']=err;res['guard_returncode']=proc.returncode
with open(outdir+'/parallel2_results.json','w') as f:json.dump(res,f,indent=2)
print(json.dumps({k:res.get(k) for k in ['concurrent_wall_seconds','total_output_tokens','aggregate_output_tokens_per_second','process_read_delta_bytes','process_read_bytes_per_output_token','physical_read_integral_bytes_approx','physical_peak_read_bps','worker_errors','guard_returncode']},indent=2))
