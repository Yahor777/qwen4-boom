"""v13.4 isolated *startup only* diagnostic. No generation; never a release pass.
Run from an empty dedicated directory beside the reviewed guard_gate.py.
No operation by default except checks. Use --startup only after QA review.
"""
import ctypes as c, ctypes.wintypes as w, time, sys, os, json, shutil, socket
import threading, hashlib, zipfile, re, http.client, secrets, types
from pathlib import Path
G=2**30
OUT=Path(__file__).resolve().parent
RUNTIME=Path("E:/qwen4-boom-v134/runtime")
MODEL=Path("E:/qwen4-boom-models/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf")
EXPECTED_GATE="0bf5adfa1cdf29e1a4df592794e23bffcbb97e7fe748dfc47a8c6462f38a18be"
EXE_SHA="30728c5ddd7674b7d16a1ff9c933352f8e8bf5acb6f01e79cedd9e8ebf9d803a"
ZIP_SHA="991411f2d1b7a004ebd6986e5f25f75cb9c6f61123d96e7497d3c61f48942e66"
META_SHA="ccbffe31b9c71724c698b49cd971b42de8249bb1caf47d83671f227cbe30db11"
EXPECTED_WRG="2ca0314ee9e19d812d46664f4684d9b836cf2ab81397aed582158aaa07223295"
MODEL_SHA="1eeb047f7adc29e99b0aa609996904bfe68800c837455e2fa9290c3f5c6e60e1"
LABEL="v134_fallback_lazy_on_ctx512_cache1024_startup"
def need(ok,name):
    if not ok: raise RuntimeError(name)
def verify_safety(v,base):
    need(type(v["proc_vram"]) is int and 0<=v["proc_vram"]<=6*G,"process VRAM unavailable/excess")
    need(type(v["proc_shared"]) is int and 0<=v["proc_shared"]<=2*G,"process shared unavailable/excess")
    # Include the monitor; use the larger of process-shared usage and adapter growth.
    proxy=(v["peak_wset"]+v["monitor_rss"]+max(v["proc_shared"],v["shared"]-base["shared"])
           +max(0,v["cache"]-base["cache"]))
    need(proxy<=2*G,"attributable RAM proxy >2 GiB")
    v["combined_proxy"]=proxy
def verify_evidence(log,ld,rate,rows,alloc):
    need(re.search(r"tensor per_layer_token_embd\.packed \(size = 3082 MiB\) lazy read enabled",log),"missing PLE lazy read evidence")
    need("Radeon RX 570" in log,"wrong device")
    need("CPU_Mapped" in log and re.search(r"CPU_Mapped model buffer size\s*=\s*3082\.",log),"wrong mapping")
    need(ld.get("schema")=="qwen4boom.bounded-io-ledger.v1" and ld.get("use_direct_io") is True
         and ld.get("use_mmap") is False,"DIO mode")
    need(ld["external_deferred_tensor_bytes"]==13_841_203_200 and ld["tensor_logical_bytes"]==5_295_510_872,"wrong tensor census")
    t=ld["total"]
    need(ld["configured_io_stage_bytes"]==8*1024**2 and 0 <= t["file_stage_allocated_peak_bytes"]<=8*1024**2,"wrong stage")
    need(0<=ld["loader_staging_peak_bytes"]<=4*(8*1024**2+2*65536),"unbounded loader stage")
    need(2_060_000_000<=t["logical_read_bytes"]<=2_090_000_000 and
         2_060_000_000<=t["direct_read_bytes"]<=2_100_000_000,"unexpected eager bytes")
    need(rate.get("schema")=="qwen4boom.runtime-io-rate-ledger.v2" and rate["configured_rate_bps"]==800_000_000
         and rate["metadata_gguf_header_bytes_included"] is True and rate["paced_read_requests"]>0
         and rate["paced_read_bytes"]>0 and rate["gguf_read_syscalls"]>0,"pacing missing")
    for item in (t,rate):
        need(type(item["fallback_events"]) is int and item["fallback_events"]==0 and
             type(item["buffered_read_bytes"]) is int and item["buffered_read_bytes"]==0,"buffered IO")
    need(len(rows)>=3 and rows[-1]["proc_vram"]>2*G and rows[-1]["proc_shared"]>0,"missing process GPU metrics")
    live={}; sizes=[0,0]; peaks=[0,0]
    for e in alloc:
        need(e["schema"]=="qwen4boom.vk-alloc-ledger.v1" and not e["error"],"VK alloc error")
        i=e["allocation_id"]; dev=int(bool(e["memory_property_flags"]&1)); n=e["allocation_size_bytes"]
        need(type(i) is int and i>0 and type(n) is int and n>0,"VK alloc data")
        if e["event"]=="allocate_success":
            need(i not in live,"duplicate allocation")
            live[i]=(dev,n); sizes[dev]+=n
        else:
            need(e["event"]=="deallocate" and live.pop(i,None)==(dev,n),"VK event missing/unsupported")
            sizes[dev]-=n
        peaks[dev]=max(peaks[dev],sizes[dev])
    need(0<peaks[0]<=2*G and 2*G<peaks[1]<=6*G,"VK host/device allocation peaks")
    return dict(vk_device_peak=peaks[1],vk_host_peak=peaks[0],vk_events=len(alloc),direct_bytes=t["direct_read_bytes"],
                file_stage_peak=t["file_stage_allocated_peak_bytes"],loader_stage_peak=ld["loader_staging_peak_bytes"])
def digest(f):
    h=hashlib.sha256()
    while True:
        chunk=f.read(512*1024)
        if not chunk: return h.hexdigest()
        h.update(chunk); time.sleep(.004)
def identity():
    s=MODEL.stat()
    need(s.st_ino>0 and s.st_size==19_147_716_088,"missing unique file ID or wrong size")
    return dict(dev=s.st_dev,ino=s.st_ino,size=s.st_size,mtime_ns=s.st_mtime_ns)
def verify_attestation(a,now):
    need(a.get("schema")=="boom-fallback-sha-v1" and a.get("result")=="MATCH" and
         a.get("sha256")==MODEL_SHA and a.get("unbuffered") is True and a.get("path")==MODEL.as_posix()
         and a.get("identity")==identity(),"no matching GGUF attestation")
    need(type(a.get("end_ns")) is int and 0<=now-a["end_ns"]<=1800*10**9,"stale/future attestation")
    need(type(a.get("bytes")) is int and a["bytes"]==19_147_716_088,"incomplete attestation")
    need(type(a.get("max_gap_seconds")) in (int,float) and 0<a["max_gap_seconds"]<=.100 and
         type(a.get("peak_disk_Bps")) is int and 0<a["peak_disk_Bps"]<=1_400_000_000 and
         type(a.get("peak_proxy_bytes")) is int and 0<a["peak_proxy_bytes"]<=G,"unchecked attestation")
    need(type(a.get("issued_bytes")) is int and a["issued_bytes"]==((a["bytes"]+4095)//4096)*4096 and
         type(a.get("read_calls")) is int and a["read_calls"]==(a["bytes"]+4194303)//4194304 and
         a.get("rate_Bps")==320_000_000 and type(a.get("elapsed_s")) in (int,float) and
         (a["issued_bytes"]-4194304)/320_000_000<=a["elapsed_s"]<=150,"invalid DIO run")
    return a["identity"]
def verify_runtime():
    need(MODEL.stat().st_size==19_147_716_088,"unexpected model length")
    zpath=RUNTIME.parent/"runtime.zip"
    with zpath.open("rb") as f: need(digest(f)==ZIP_SHA,"runtime zip")
    with zipfile.ZipFile(zpath) as z:
        records={}
        for zi in z.infolist():
            name=Path(zi.filename).name.lower()
            if name.endswith((".dll",".exe")):
                need(name not in records,"duplicate runtime component")
                with z.open(zi) as f: records[name]=digest(f)
        need(records["llama-server.exe"]==EXE_SHA and set(records)==
             {p.name.lower() for p in RUNTIME.iterdir() if p.suffix.lower() in (".dll",".exe")},"runtime set")
        for name,expected in records.items():
            with (RUNTIME/name).open("rb") as f: need(digest(f)==expected,"runtime digest "+name)
    with (RUNTIME/"qwen4-boom-build-info.json").open("rb") as f: need(digest(f)==META_SHA,"sidecar")
def load_module(name,p,expected):
    # Compile ONLY the exact bytes just validated. Ignore stale local .pyc files.
    src=p.read_bytes().replace(b"\r\n",b"\n")
    if not src.endswith(b"\n"):src+=b"\n"
    need(hashlib.sha256(src).hexdigest()==expected,"unexpected source "+name)
    mod=types.ModuleType(name); mod.__file__=str(p); sys.modules[name]=mod
    exec(compile(src,str(p),"exec"),mod.__dict__)
    return mod
def peak(m,preferred,old):
    return getattr(m,preferred) if hasattr(m,preferred) else getattr(m,old)
class Adapter:
    """D3DKMT process-local and nonlocal usage, plus separate PDH adapter totals."""
    class Open(c.Structure):
        _fields_=[("low",c.c_uint32),("high",c.c_int32),("adapter",c.c_uint32)]
    class Info(c.Structure):
        _fields_=[("process",c.c_void_p),("adapter",c.c_uint32),("group",c.c_uint32),
                  ("budget",c.c_uint64),("used",c.c_uint64),("reservation",c.c_uint64),
                  ("available",c.c_uint64),("index",c.c_uint32)]
    def __init__(self):
        need(c.sizeof(self.Info)==56 and self.Info.used.offset==24,"D3DKMT ABI")
        dll=c.WinDLL("gdi32")
        self.get=dll.D3DKMTQueryVideoMemoryInfo
        self.get.argtypes=[c.POINTER(self.Info)]; self.get.restype=c.c_int32
        self.release=dll.D3DKMTCloseAdapter
        self.release.argtypes=[c.POINTER(c.c_uint32)]; self.release.restype=c.c_int32
        op=dll.D3DKMTOpenAdapterFromLuid
        op.argtypes=[c.POINTER(self.Open)]; op.restype=c.c_int32
        a=self.Open(0x10ee9,0)
        need(op(c.byref(a))==0 and a.adapter!=0,"adapter LUID not available")
        self.handle=c.c_uint32(a.adapter)
    def usage(self,handle,group):
        x=self.Info(handle,self.handle.value,group)
        rc=self.get(c.byref(x)); need(rc==0,"D3DKMT unavailable "+hex(rc&0xffffffff))
        return x.used
    def close(self):
        need(self.release(c.byref(self.handle))==0,"adapter close")

check=need
def wait_ns(previous_start_ns,current_ns):
    """20 ms start-to-start target, without an extra wait after slow probes."""
    check(current_ns>=previous_start_ns,"clock reversal")
    return max(0,20_000_000-(current_ns-previous_start_ns))
def targets_idle(find,process,own=None):
    for pid in find():
        if pid!=own:check(process(pid).status()=="stopped","other inference active")
def find_targets():
    """Toolhelp process names only; never read unrelated process handles/status."""
    class Entry(c.Structure):
        _fields_=[("size",c.c_uint32),("cnt",c.c_uint32),("pid",c.c_uint32),
                  ("heap",c.c_size_t),("mid",c.c_uint32),("nthreads",c.c_uint32),
                  ("parent",c.c_uint32),("pri",c.c_int32),("flags",c.c_uint32),
                  ("exe",c.c_wchar*260)]
    check(c.sizeof(Entry)==568 and Entry.exe.offset==44,"PROCESSENTRY32W ABI")
    k=c.WinDLL("kernel32",use_last_error=True)
    snap=k.CreateToolhelp32Snapshot
    snap.argtypes=[c.c_uint32,c.c_uint32];snap.restype=c.c_void_p
    first=k.Process32FirstW; nxt=k.Process32NextW
    for func in (first,nxt):
        func.argtypes=[c.c_void_p,c.POINTER(Entry)];func.restype=c.c_int32
    close=k.CloseHandle;close.argtypes=[c.c_void_p];close.restype=c.c_int32
    h=snap(2,0);check(h not in (0,None,c.c_void_p(-1).value),"Toolhelp failed")
    ids=[]
    try:
        x=Entry();x.size=c.sizeof(x)
        check(first(h,c.byref(x)),"Process32First failed")
        while True:
            if x.exe.lower() in ("llama-cli.exe","llama-server.exe"):ids.append(x.pid)
            if not nxt(h,c.byref(x)):
                check(c.get_last_error()==18,"Process32Next failed");break
    finally:check(close(h),"Toolhelp close failed")
    return ids


def main():
    need(sys.platform=="win32" and c.sizeof(c.c_void_p)==8,"Windows x64 only")
    need(sys.argv[1:] in ([],["--startup"]),"expected --startup")
    import psutil
    parent=psutil.Process(); parent.cpu_affinity([0,1,2,3])
    need(set(parent.cpu_affinity())=={0,1,2,3},"parent affinity")
    sys.dont_write_bytecode=True
    WatchdogGate=load_module("guard_gate",OUT/"guard_gate.py",EXPECTED_GATE).WatchdogGate
    mod=load_module("wrg",Path(r"E:\qwen4-boom-assistant\windows_resource_guard.py"),EXPECTED_WRG)
    def idle(other=None):
        need(shutil.disk_usage(OUT).free>=40*G,"disk free")
        targets_idle(find_targets,psutil.Process,other)
    idle()
    need(psutil.virtual_memory().available>6*G,"insufficient available RAM")
    verify_runtime()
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
    base=rates(); base["cache"]=mod.system_cache_bytes()
    gate=WatchdogGate(base)
    adapter=Adapter()
    if not sys.argv[1:]:
        adapter.close(); check(Pclose(q)); print(json.dumps({"preflight":base,"launched":False})); return 0
    attestation=json.loads((OUT/"attestation.json").read_text(encoding="utf-8"))
    expected_identity=verify_attestation(attestation,time.time_ns())
    run=OUT/LABEL
    run.mkdir(exist_ok=False)
    for k in list(os.environ):
        if k.startswith(("LLAMA_","GGML_")): os.environ.pop(k)
    paths_out={k:run/k for k in ("loader.json","rate.json","vk.jsonl","stdout.log","stderr.log","report.json")}
    port=19058; key=secrets.token_urlsafe(24)
    with socket.socket() as sock: sock.bind(("127.0.0.1",port))
    os.environ.update({"LLAMA_BOOM_IO_MAX_BPS":"800000000","LLAMA_BOOM_IO_STAGE_BYTES":"8388608","LLAMA_BOOM_EXPERT_STREAM_PIPELINE":"1","LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ":"1","GGML_VK_BATCH_INVARIANT_MM":"1","GGML_VK_FORCE_MUL_MAT_VEC_ID":"1","GGML_VK_FA_FIXED_SPLIT_K":"4","LLAMA_SERVER_SPEC_ADAPTIVE":"0","LLAMA_BOOM_IO_FAIL_CLOSED":"1","LLAMA_BOOM_STREAM_EXPERTS":"1","LLAMA_BOOM_IO_RATE_LEDGER":str(paths_out["rate.json"]),
                       "LLAMA_BOOM_IO_LEDGER":str(paths_out["loader.json"]),
                       "GGML_VK_ALLOC_LEDGER":str(paths_out["vk.jsonl"]),
                       "LLAMA_BOOM_EXPERT_STREAM_STAGE_BYTES":"1048576",
                       "LLAMA_API_KEY":key,"GGML_CPU_REPACK_BATCH_INVARIANT":"1","GGML_CPU_DISABLE_TILED_MM":"1","GGML_CPU_DISABLE_TILED_MMID":"1","GGML_CPU_DISABLE_LLAMAFILE":"1","GGML_CPU_FA_FIXED_SPLIT":"1"})
    cmd=[str(RUNTIME/"llama-server.exe"),"-m",MODEL.as_posix(),"--host","127.0.0.1","--port",str(port),
         "-c","512","-b","2","-ub","2","-t","4","-tb","4","-ngl","all","--fit","off",
         "--load-mode","dio","--lazy-mode","on","--moe-cache-cpu-share","0.0","--moe-cache-mib","1024",
         "--parallel","1","-ctk","q8_0","-ctv","f16","--no-webui","--no-warmup","--log-verbosity","4"]
    rows=[]; err=[]; threads=[]; child=job=None; assigned=False
    report={"status":"INCOMPLETE","command":cmd,"baseline":base,"samples":rows,"errors":err,
            "release_go":False,"generation":False,"model_sha256":MODEL_SHA,"hash_end_ns":attestation["end_ns"],"model_id":expected_identity,
            "boundary":"Sampled diagnostic only. System cache and WDDM nonlocal may double count; mmap/PAGE IO not charged in application ledger."}
    stop=threading.Event(); started=threading.Event()
    def terminate():
        if child is None: return
        if not assigned or not job.terminate(): child.terminate()
    def problem(ex):
        err.append(str(ex).replace(key,"[redacted]")); stop.set(); terminate()
    def elapsed(): return time.perf_counter()-start
    def probe():
        v=rates(); m=proc.memory_info()
        v.update(rss=m.rss,private=m.private,peak_wset=peak(m,"peak_rss","peak_wset"),peak_pagefile=peak(m,"peak_vms","peak_pagefile"),
                 available=psutil.virtual_memory().available,cache=mod.system_cache_bytes(),
                 monitor_rss=parent.memory_info().rss,
                 proc_vram=adapter.usage(child._process_handle,0),proc_shared=adapter.usage(child._process_handle,1))
        if stop.is_set():return
        v["t"]=elapsed()
        rows.append(v); gate.sample(v); verify_safety(v,base); started.set()
    def safe_loop(fn,dt):
        try:
            if dt==.15 and stop.wait(dt): return  # pre-resume idle() was just checked
            while not stop.is_set():
                previous=time.perf_counter_ns()
                fn()
                if dt==.020:
                    ns=wait_ns(previous,time.perf_counter_ns())
                    if ns:stop.wait(ns/1e9)
                else:stop.wait(dt)
        except Exception as exc:
            if not stop.is_set(): problem(exc)
    def health():
        conn=http.client.HTTPConnection("127.0.0.1",port,timeout=.25)
        try:
            conn.request("GET","/health")
            response=conn.getresponse()
            return response.status==200 and json.loads(response.read(4096)).get("status")=="ok"
        except (OSError,http.client.HTTPException): return False
        finally: conn.close()
    try:
        job=mod.WinJob(int(5.5*G)); need(job.handle,"job unavailable")
        with paths_out["stdout.log"].open("x") as so, paths_out["stderr.log"].open("x") as se:
            child=mod.WinSuspendedProcess(cmd,str(run),so,se)
            os.environ.pop("LLAMA_API_KEY",None)
            assigned=job.assign_handle(child._process_handle); need(assigned,"job assignment")
            proc=psutil.Process(child.pid); proc.cpu_affinity([0,1,2,3])
            need(set(proc.cpu_affinity())=={0,1,2,3},"child affinity")
            report["pid"]=child.pid
            idle(child.pid); need(psutil.virtual_memory().available>6*G,"pre-resume RAM")
            need(identity()==expected_identity,"GGUF identity changed before resume")
            start=time.perf_counter()
            for fn,dt in ((lambda:gate.heartbeat(elapsed()),.010),(probe,.020),(lambda:idle(child.pid),.15)):
                worker=threading.Thread(target=safe_loop,args=(fn,dt),daemon=True); worker.start(); threads.append(worker)
            need(started.wait(.1) and not stop.is_set(),"no positive pre-resume sample")
            gate.heartbeat(elapsed())
            child.resume()
            while elapsed()<28 and not stop.is_set() and child.poll() is None:
                if health(): break
                stop.wait(.15)
            else: raise RuntimeError("no healthy server")
            report["health_t"]=elapsed()
            stop.wait(.15)
            gate.heartbeat(elapsed())
            need(not stop.is_set() and child.poll() is None and rows[-1]["t"]>=report["health_t"],"no live sample after ready")
            def read(name): return paths_out[name].read_text(encoding="utf-8")
            report["evidence"]=verify_evidence(read("stderr.log"),json.loads(read("loader.json")),
                json.loads(read("rate.json")),rows,[json.loads(line) for line in read("vk.jsonl").splitlines()])
            gate.heartbeat(elapsed())
            need(not stop.is_set() and child.poll() is None,"exited during checks")
            need(identity()==expected_identity,"GGUF identity changed during startup")
            report["status"]="STARTUP_DIAGNOSTIC_ONLY"
    except Exception as ex: problem(ex)
    finally:
        stop.set()
        if child is not None:
            if child.poll() is None: terminate()
            child.wait(timeout=2)
            if child.poll() is None: child.terminate(); child.wait(timeout=2)
            report["child_rc"]=child.poll()
            if report["child_rc"] is None: err.append("child stop unconfirmed")
        for th in threads:
            th.join(timeout=.5)
            if th.is_alive(): err.append("watchdog not joined")
        if job and job.handle:
            if not job._k32.CloseHandle(job.handle): err.append("job close")
            job.handle=None
        if not any(th.is_alive() for th in threads):
            if child is not None: child.close_handles()
            try: adapter.close(); check(Pclose(q))
            except Exception as ex: err.append(str(ex))
        if err: report["status"]="GUARD_STOP_OR_ERROR"
        if rows:
            report["peaks"]={k:max(v[k] for v in rows if k in v) for k in rows[0]}
            report["peaks"]["disk_total"]=max(x["read"]+x["write"] for x in rows)
            report["minimum_available"]=min(x["available"] for x in rows)
            report["max_gap"]=max(b["t"]-a["t"] for a,b in zip([{"t":0}]+rows,rows))
        paths_out["report.json"].write_text(json.dumps(report,indent=2),encoding="utf-8")
        print(json.dumps({k:v for k,v in report.items() if k not in ("samples","command")}))
    return int(report["status"]!="STARTUP_DIAGNOSTIC_ONLY")
if __name__=="__main__": sys.exit(main())
