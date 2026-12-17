"""Bounded incremental compile, isolated new build only. No inference."""
import importlib.util, pathlib, os, sys, shutil, time, psutil, json, datetime, subprocess
P=pathlib.Path
root=P("E:/qwen4-boom-assistant")
spec=importlib.util.spec_from_file_location("wrg",root/"windows_resource_guard.py")
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
build=P("E:/qwen4-boom-build-paced-v9")
source=P("E:/qwen4-boom-llama.cpp-paced-v9")
assert build.is_dir() and source.is_dir()
assert psutil.virtual_memory().available>6*2**30 and shutil.disk_usage(build).free>40*2**30
assert not any(p.info["name"] in ("llama-server.exe","llama-cli.exe","MSBuild.exe","cl.exe","cmake.exe","glslc.exe") and p.info["status"]!="stopped" for p in psutil.process_iter(["name","status"]))
target=sys.argv[1]
assert target in ("ggml-base","ggml-cpu","ggml-vulkan","llama","llama-server","llama-cli","llama-quantize","llama-speculative-simple","llama-mtmd-cli","llama-completion")
seconds=min(36,max(5,int(sys.argv[2])))
stamp=datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
log=build/("compile_"+target+"_"+stamp+".log")
report=log.with_suffix(".json")
cmd=[shutil.which("cmake"),"--build",str(build),"--config","Release","--parallel","2","--target",target]
assert cmd[0]
psutil.Process().cpu_affinity([0,1,2,3])
os.environ["MSBUILDDISABLENODEREUSE"]="1"
job=mod.WinJob(4*2**30)
assert job.handle,job.error
child=None;begin=time.monotonic();state="ERROR";error=None;rc=None;peak=0
try:
 with log.open("x",encoding="utf-8") as f:
  child=mod.WinSuspendedProcess(cmd,str(build),f,f)
  assert job.assign_handle(child._process_handle),job.error
  p=psutil.Process(child.pid);p.cpu_affinity([0,1,2,3]);assert set(p.cpu_affinity())=={0,1,2,3}
  child.resume()
  while child.poll() is None:
   try: peak=max(peak,sum(x.memory_info().rss for x in [p]+p.children(recursive=True) if x.is_running()))
   except (psutil.NoSuchProcess,psutil.AccessDenied): pass
   if psutil.virtual_memory().available<5*2**30 or peak>3*2**30: state="RESOURCE_STOP";break
   if time.monotonic()-begin>seconds:state="BOUNDED_TIME_SLICE";break
   time.sleep(.2)
  else: state="COMPLETE" if child.poll()==0 else "FAILED"
  rc=child.poll()
except Exception as exc:error=str(exc)
finally:
 if child and child.poll() is None:
  job.terminate();child.wait(2)
 if child:child.close_handles()
 job._k32.CloseHandle(job.handle)
 result={"state":state,"target":target,"returncode":rc,"elapsed_s":time.monotonic()-begin,"peak_tree_rss_bytes":peak,"log":str(log),"command":cmd,"error":error,"boundary":"compile only, not inference resources or model validation"}
 report.write_text(json.dumps(result,indent=2))
 print(json.dumps(result));print(log.read_text(encoding="utf-8",errors="replace")[-3500:])
