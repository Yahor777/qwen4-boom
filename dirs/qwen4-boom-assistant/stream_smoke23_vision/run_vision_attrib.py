import base64,json,os,subprocess,sys,time,urllib.request
from io import BytesIO
import psutil
from PIL import Image,ImageDraw
sys.path.insert(0,r'E:\qwen4-boom-assistant')
import windows_file_backed_attribution as w
outdir=r'E:\qwen4-boom-assistant\stream_smoke23_vision'; label='vision_b2_cache1024'; port=18995
server_exe='E:/qwen4-boom-llama.cpp-build-stream-avx2/bin/Release/llama-server.exe'
model='E:/qwen4-boom-models/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf'
mmproj='E:/qwen4-boom-models/mmproj-Qwen4-35B-A3B-Q8_0.gguf'
img=Image.new('RGB',(384,384),'white');d=ImageDraw.Draw(img);d.rectangle((112,112,272,272),fill='red')
bio=BytesIO();img.save(bio,format='PNG');b64=base64.b64encode(bio.getvalue()).decode()
env=os.environ.copy();env.update({'LLAMA_BOOM_STREAM_EXPERTS':'1','LLAMA_BOOM_IO_LEDGER':outdir+'/io_ledger.json','LLAMA_BOOM_STREAM_STATS':'1','LLAMA_BOOM_STREAM_EXPERT_STAGE_MIB':'64','GGML_CPU_REPACK_BATCH_INVARIANT':'1','GGML_CPU_DISABLE_TILED_MM':'1','GGML_CPU_DISABLE_TILED_MMID':'1','GGML_CPU_DISABLE_LLAMAFILE':'1','GGML_CPU_FA_FIXED_SPLIT':'1'})
cmd=[r'E:\qwen4-boom-assistant\windows_resource_guard.py','--output-dir',outdir,'--label',label,'--estimated-rss-bytes',str(2*1024**3),'--max-rss-bytes',str(2*1024**3),'--use-windows-job','--windows-job-memory-bytes',str(8*1024**3),'--min-system-available-bytes',str(5*1024**3),'--min-disk-free-bytes',str(40*1024**3),'--physical-disk-instance','2 E:','--max-physical-disk-bps',str(3*1024**3),'--wall-limit-s','240','--affinity','0,1,2,3','--keep-created-files','--',server_exe,'-m',model,'--mmproj',mmproj,'--host','127.0.0.1','--port',str(port),'-c','512','-b','2','-ub','2','-t','4','-ngl','all','--fit','off','--load-mode','dio','--lazy-mode','on','--moe-cache-mib','1024','--parallel','1','--no-webui']
def post(payload):
 data=json.dumps(payload).encode();req=urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions',data=data,headers={'Content-Type':'application/json'})
 with urllib.request.urlopen(req,timeout=180) as r:return json.loads(r.read().decode())
def find_server():
 for p in psutil.process_iter(['pid','cmdline']):
  try:
   cl=' '.join(p.info.get('cmdline') or [])
   if server_exe.lower() in cl.lower() and f'--port {port}' in cl.lower() and p.exe().lower().endswith('llama-server.exe'):return p
  except Exception:pass
 return None
res={'schema':'qwen4boom.windows-live-vision-fileattrib.v1','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'model':model,'mmproj':mmproj,'errors':[]}
proc=subprocess.Popen([sys.executable]+cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
server=None
try:
 deadline=time.time()+90;ready=False
 while time.time()<deadline:
  if proc.poll() is not None:raise RuntimeError(f'guard exited before readiness rc={proc.returncode}')
  try:urllib.request.urlopen(f'http://127.0.0.1:{port}/health',timeout=1).read();ready=True;break
  except Exception:time.sleep(.5)
 if not ready:raise RuntimeError('not ready')
 time.sleep(1);server=find_server()
 if server is None:raise RuntimeError('server not found')
 res['server_pid']=server.pid
 def snap(name):
  mi=psutil.Process(server.pid).memory_info()
  return {'name':name,'rss_bytes':mi.rss,'vms_bytes':mi.vms,'model_attribution':w.scan_process_memory_fast(server.pid,max_regions=30000,target_path=model),'mmproj_attribution':w.scan_process_memory_fast(server.pid,max_regions=30000,target_path=mmproj)}
 res['scan_after_load']=snap('after_load')
 payload={'model':'local','messages':[{'role':'user','content':[{'type':'text','text':'What color is the square? Answer with one word.'},{'type':'image_url','image_url':{'url':'data:image/png;base64,'+b64}}]}],'temperature':0,'top_k':1,'max_tokens':8,'stream':False,'chat_template_kwargs':{'enable_thinking':False}}
 t0=time.perf_counter();body=post(payload);wall=time.perf_counter()-t0
 msg=(body.get('choices') or [{}])[0].get('message') or {}
 res['request']={'wall_seconds':wall,'content':msg.get('content'),'usage':body.get('usage'),'timings':body.get('timings'),'pass':'red' in (msg.get('content') or '').lower()}
 res['scan_after_request']=snap('after_request')
except Exception as e:
 res['errors'].append(repr(e))
finally:
 if server is not None and server.is_running():
  try:server.terminate()
  except Exception:pass
  try:server.wait(8)
  except Exception:
   try:server.kill()
   except Exception:pass
 try:out,err=proc.communicate(timeout=10)
 except subprocess.TimeoutExpired:
  proc.terminate()
  try:out,err=proc.communicate(timeout=6)
  except Exception:out,err='',''
 res['guard_stdout']=out;res['guard_stderr']=err;res['guard_returncode']=proc.returncode
open(outdir+'/live_vision_fileattrib.json','w').write(json.dumps(res,indent=2)+'\n')
print(json.dumps({'pid':res.get('server_pid'),'request':res.get('request'),'errors':res.get('errors'),'after_load':res.get('scan_after_load'),'after_request':res.get('scan_after_request')},indent=2)[:10000])
