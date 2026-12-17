"""Bounded local cache experiment. Existing model, no weight changes, no network except loopback."""
import ctypes as c, ctypes.wintypes as w, time, sys, os, json, shutil, socket, threading, urllib.request, importlib.util, hashlib
from pathlib import Path
import psutil, secrets
OUT=Path(__file__).parent
G=2**30
spec=importlib.util.spec_from_file_location("wrg",r"E:\qwen4-boom-assistant\windows_resource_guard.py")
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
pdh=c.WinDLL("pdh")
def bind(n,at):
 f=getattr(pdh,n);f.argtypes=at;f.restype=w.DWORD;return f
Popen=bind("PdhOpenQueryW",[w.LPCWSTR,c.c_size_t,c.POINTER(c.c_void_p)])
Padd=bind("PdhAddEnglishCounterW",[c.c_void_p,w.LPCWSTR,c.c_size_t,c.POINTER(c.c_void_p)])
Pcollect=bind("PdhCollectQueryData",[c.c_void_p])
class V(c.Structure):_fields_=[("status",w.DWORD),("value",c.c_longlong)]
Pvalue=bind("PdhGetFormattedCounterValue",[c.c_void_p,w.DWORD,c.POINTER(w.DWORD),c.POINTER(V)])
Pclose=bind("PdhCloseQuery",[c.c_void_p])
def check(rc):
 if rc:raise RuntimeError("PDH error "+hex(rc))
q=c.c_void_p();check(Popen(None,0,c.byref(q))); counters={}
paths={"read":r"\PhysicalDisk(2 E:)\Disk Read Bytes/sec","write":r"\PhysicalDisk(2 E:)\Disk Write Bytes/sec","gpu":r"\GPU Adapter Memory(luid_0x00000000_0x00010EE9_phys_0)\Dedicated Usage","shared":r"\GPU Adapter Memory(luid_0x00000000_0x00010EE9_phys_0)\Shared Usage"}
for n,p in paths.items():
 x=c.c_void_p();check(Padd(q,p,0,c.byref(x)));counters[n]=x
check(Pcollect(q));time.sleep(.35)
def rates():
 check(Pcollect(q));out={}
 for n,x in counters.items():
  v=V();check(Pvalue(x,0x400,None,c.byref(v)))
  if v.status not in (0,1) or v.value<0:raise RuntimeError("invalid PDH value "+n)
  out[n]=v.value
 return out
base=rates();base["cache"]=mod.system_cache_bytes()
parent=psutil.Process();parent.cpu_affinity([0,1,2,3])
if set(parent.cpu_affinity())!={0,1,2,3}:raise RuntimeError("parent affinity")
def preflight():
 if psutil.virtual_memory().available<=6*G:raise RuntimeError("system RAM insufficient")
 if shutil.disk_usage(OUT).free<40*G:raise RuntimeError("disk free")
 if base["gpu"]>2*G or base["read"]+base["write"]>100e6:raise RuntimeError("GPU or SSD busy")
 if any(p.info["name"] in ("llama-server.exe","llama-cli.exe") and p.info["status"]!="stopped" for p in psutil.process_iter(["name","status"])):raise RuntimeError("other active inference process")
preflight()
print("preflight",json.dumps(base),flush=True)
if len(sys.argv)<2:
 Pclose(q);sys.exit(0)
cache=int(sys.argv[1])
if cache not in (512,1024):raise RuntimeError("unknown tested cache")
label=f"v134_fallback_cache{cache}_commit55"
if (OUT/(label+"_report.json")).exists():raise RuntimeError("report already exists")
port=19058
key=secrets.token_urlsafe(24)
with socket.socket() as s:s.bind(("127.0.0.1",port))
exe="E:/qwen4-boom-v134/runtime/llama-server.exe"
model="E:/qwen4-boom-models/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf"
if Path(model).stat().st_size!=19147716088:raise RuntimeError("wrong weights")
os.environ.update({"LLAMA_BOOM_IO_MAX_BPS":"800000000","LLAMA_BOOM_IO_STAGE_BYTES":"8388608","LLAMA_BOOM_EXPERT_STREAM_PIPELINE":"1","LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ":"1","GGML_VK_BATCH_INVARIANT_MM":"1","GGML_VK_FORCE_MUL_MAT_VEC_ID":"1","GGML_VK_FA_FIXED_SPLIT_K":"4","LLAMA_SERVER_SPEC_ADAPTIVE":"0","LLAMA_BOOM_IO_FAIL_CLOSED":"1","LLAMA_BOOM_STREAM_EXPERTS":"1","LLAMA_BOOM_IO_RATE_LEDGER":str(OUT/(label+"_io.json")),"LLAMA_BOOM_STREAM_STATS":"0","LLAMA_BOOM_STREAM_EXPERT_STAGE_MIB":"64","GGML_CPU_REPACK_BATCH_INVARIANT":"1","GGML_CPU_DISABLE_TILED_MM":"1","GGML_CPU_DISABLE_TILED_MMID":"1","GGML_CPU_DISABLE_LLAMAFILE":"1","GGML_CPU_FA_FIXED_SPLIT":"1"})
cmd=[exe,"-m",model,"--host","127.0.0.1","--port",str(port),"-c","512","-b","2","-ub","2","-t","4","-tb","4","-ngl","all","--fit","off","--load-mode","dio","--moe-cache-cpu-share","0.0","--moe-cache-mib",str(cache),"--parallel","1","-ctk","q8_0","-ctv","f16","--no-webui","--no-warmup","--api-key",key]
if cache == 512:cmd.insert(-2,"--no-host")
report={"status":"INCOMPLETE","command":cmd[:-1]+["[redacted]"],"baseline":base,"requests":[],"samples":[],"boundary":"diagnostic only; 5.5 GiB private commit separate from 2 GiB physical RSS+positive shared+global file cache delta; sampled proxy not strict attribution; no vision, short context, no release proof"}
child=None;job=None;thread=None;stop=threading.Event();err=[]
start=time.perf_counter()
def sample():
 while not stop.is_set():
  try:
   if child.poll() is not None:break
   if any(p.pid!=child.pid and p.info["name"] in ("llama-cli.exe","llama-server.exe") and p.info["status"]!="stopped" for p in psutil.process_iter(["name","status"])):raise RuntimeError("other inference resumed")
   v=rates();m=proc.memory_info();v.update(t=time.perf_counter()-start,rss=m.rss,private=getattr(m,"private",0),available=psutil.virtual_memory().available,cache=mod.system_cache_bytes())
   report["samples"].append(v)
   if v["available"]<=5*G or v["rss"]>int(1.8*G) or v["private"]>int(5.5*G) or v["gpu"]>7.5*G or v["gpu"]-base["gpu"]>6*G or max(0,v["shared"]-base["shared"])+max(0,v["cache"]-base["cache"])+v["rss"]>2*G or v["read"]+v["write"]>1.4e9 or v["t"]>40 or shutil.disk_usage(OUT).free<40*G:
    raise RuntimeError("guard limit: "+json.dumps(v))
  except Exception as e:
   err.append(str(e));job.terminate();stop.set();break
  stop.wait(.15)
try:
 job=mod.WinJob(int(5.5*G))
 if not job.handle:raise RuntimeError("job unavailable")
 with (OUT/(label+"_stdout.log")).open("w") as so,(OUT/(label+"_stderr.log")).open("w") as se:
  child=mod.WinSuspendedProcess(cmd,str(OUT),so,se)
  proc=psutil.Process(child.pid)
  if not job.assign_handle(child._process_handle):raise RuntimeError("job assignment")
  proc.cpu_affinity([0,1,2,3])
  if set(proc.cpu_affinity())!={0,1,2,3}:raise RuntimeError("child affinity")
  report["pid"]=child.pid;child.resume()
  thread=threading.Thread(target=sample,daemon=True);thread.start()
  ready=False
  while time.perf_counter()-start<28 and not stop.is_set() and child.poll() is None:
   try:
    with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/health",headers={"Authorization":"Bearer "+key}),timeout=.7) as rr:
     ready=rr.status==200
    if ready:break
   except Exception:time.sleep(.25)
  if not ready:raise RuntimeError("server not ready")
  for prompt in ("The capital of France is",):
   if stop.is_set():break
   req={"prompt":prompt,"n_predict":6,"temperature":0,"top_k":1,"seed":101,"cache_prompt":False,"return_tokens":True}
   t0=time.perf_counter();i0=len(report["samples"])
   with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/completion",data=json.dumps(req).encode(),headers={"Content-Type":"application/json","Authorization":"Bearer "+key}),timeout=12) as resp:
    body=json.loads(resp.read())
   tokens=body.get("tokens") or []
   report["requests"].append({"prompt":prompt,"wall_s":time.perf_counter()-t0,"sample_start":i0,"sample_end":len(report["samples"]),"content":body.get("content"),"tokens":tokens,"token_count":len(tokens),"timings":body.get("timings"),"stopped_limit":body.get("stopped_limit")})
   print("request",json.dumps(report["requests"][-1]),flush=True)
  report["status"]="DIAGNOSTIC_COMPLETE" if len(report["requests"])==1 and all(r["token_count"]>0 for r in report["requests"]) and not err else "INCOMPLETE"
except Exception as e:err.append(str(e))
finally:
 stop.set()
 if thread:thread.join(timeout=3)
 if child:
  if child.poll() is None:
   if not job or not job.terminate():child.terminate()
  child.wait(timeout=5);report["child_rc"]=child.poll();child.close_handles()
 if job and job.handle:job._k32.CloseHandle(job.handle);job.handle=None
 Pclose(q)
 report["errors"]=err
 if err:report["status"]="GUARD_STOP_OR_ERROR"
 if report["samples"]:
  report["peaks"]={key:max(x[key] for x in report["samples"]) for key in ("rss","private","gpu","shared","read","write")}
  report["peaks"]["disk_total"]=max(x["read"]+x["write"] for x in report["samples"])
  report["minimum_available"]=min(x["available"] for x in report["samples"])
 (OUT/(label+"_report.json")).write_text(json.dumps(report,indent=2))
 print(json.dumps({k:v for k,v in report.items() if k!="samples"},indent=2),flush=True)
sys.exit(0 if report["status"]=="DIAGNOSTIC_COMPLETE" else 1)
