"""Independent, Windows-only, bounded non-buffered SHA-256 attestation (no inference).
No automatic chaining. --topology, --calibrate (~9s, zero GGUF), --calibrate-full (zero GGUF), --attest.
The receipt is valid for one local model identity and 30 min; never a model quality result.
"""
import ctypes as c, ctypes.wintypes as w, hashlib, json, os, sys, time, threading
import types, shutil, struct, math, collections
from pathlib import Path
OUT=Path(__file__).resolve().parent
GUARD_SHA="21154838744071465f72f66f912b2aa28d6321153377c6d715f12adb0030b14a"
G=2**30
BLOCK=4*1024**2
BPS=320_000_000
TIMEOUT=150.0
def need(ok,name):
    if not ok: raise RuntimeError(name)
def guard():
    path=OUT/"v134_lazy_guarded_v2.py"
    src=path.read_bytes().replace(b"\r\n",b"\n")
    if not src.endswith(b"\n"):src+=b"\n"
    need(hashlib.sha256(src).hexdigest()==GUARD_SHA,"unexpected startup file")
    mod=types.ModuleType("startup");mod.__file__=str(path)
    exec(compile(src,str(path),"exec"),mod.__dict__)
    return mod
def hash_source(reader,size,clock=time.perf_counter,wait=time.sleep):
    """No catch-up. At most one outstanding read; a fresh delay from each issuance."""
    h=hashlib.sha256(); off=0; calls=0; requested=0
    start=due=clock()
    while off<size:
        while clock()<due:wait(max(0,due-clock()))
        n=min(BLOCK,((size-off+4095)//4096)*4096)
        issued=clock()
        need(issued-start<TIMEOUT,"hash timeout")
        due=issued+n/BPS
        view=reader(n)
        need(len(view)==min(n,size-off),"short or excessive DIO read")
        h.update(view);off+=len(view);calls+=1;requested+=n
    return dict(sha256=h.hexdigest(),bytes=off,read_calls=calls,issued_bytes=requested)
def fn(dll,name,restype,*args):
    f=getattr(dll,name); f.argtypes=list(args); f.restype=restype
    return f
def do_hash(g):
    k=c.WinDLL("kernel32",use_last_error=True)
    in_job=fn(k,"IsProcessInJob",w.BOOL,w.HANDLE,w.HANDLE,c.POINTER(w.BOOL))
    job=w.BOOL()
    need(in_job(w.HANDLE(-1),None,c.byref(job)) and job.value,"no job")
    op=fn(k,"CreateFileW",w.HANDLE,w.LPCWSTR,w.DWORD,w.DWORD,c.c_void_p,w.DWORD,w.DWORD,w.HANDLE)
    close=fn(k,"CloseHandle",w.BOOL,w.HANDLE)
    read=fn(k,"ReadFile",w.BOOL,w.HANDLE,c.c_void_p,w.DWORD,c.POINTER(w.DWORD),c.c_void_p)
    alloc=fn(k,"VirtualAlloc",c.c_void_p,c.c_void_p,c.c_size_t,w.DWORD,w.DWORD)
    release=fn(k,"VirtualFree",w.BOOL,c.c_void_p,c.c_size_t,w.DWORD)
    # GENERIC_READ, FILE_SHARE_READ only, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING (never fallback)
    h=op(str(g.MODEL),0x80000000,1,None,3,0x20000000,None)
    need(h not in (0,None,c.c_void_p(-1).value),"DIO open failed")
    try:
        ident=g.identity()
        ptr=alloc(None,BLOCK,0x3000,0x04)
        need(ptr is not None,"VirtualAlloc failed")
        try:
            need(ptr%4096==0,"unaligned buffer")
            view=memoryview((c.c_ubyte*BLOCK).from_address(ptr)).cast("B")
            def reader(n):
                got=w.DWORD()
                need(read(h,ptr,n,c.byref(got),None),"ReadFile failed; no buffered fallback")
                return view[:got.value]
            result=hash_source(reader,ident["size"])
            need(g.identity()==ident,"identity changed")
            return dict(result,identity=ident)
        finally:need(release(ptr,0,0x8000),"VirtualFree failed")
    finally:need(close(h),"CloseHandle failed")
class V(c.Structure):_fields_=[("status",w.DWORD),("value",c.c_longlong)]
class PhysicalDisk:
    def __init__(self):
        dll=c.WinDLL("pdh")
        H=c.c_void_p;PTR=c.POINTER
        self.q=H();self.handles=[]
        op=fn(dll,"PdhOpenQueryW",w.DWORD,w.LPCWSTR,c.c_size_t,PTR(H))
        add=fn(dll,"PdhAddEnglishCounterW",w.DWORD,H,w.LPCWSTR,c.c_size_t,PTR(H))
        self.collect=fn(dll,"PdhCollectQueryData",w.DWORD,H)
        self.value=fn(dll,"PdhGetFormattedCounterValue",w.DWORD,H,w.DWORD,c.c_void_p,c.c_void_p)
        self.close_query=fn(dll,"PdhCloseQuery",w.DWORD,H)
        need(op(None,0,c.byref(self.q))==0,"PDH open")
        for what in ("Read","Write"):
            handle=H()
            path=rf"\PhysicalDisk(2 E:)\Disk {what} Bytes/sec"
            need(add(self.q,path,0,c.byref(handle))==0,"PDH add")
            self.handles.append(handle)
        need(self.collect(self.q)==0,"PDH init");time.sleep(.35)
    def rate(self):
        need(self.collect(self.q)==0,"PDH collect")
        total=0
        for h in self.handles:
            v=V()
            need(self.value(h,0x400,None,c.byref(v))==0 and v.status in (0,1) and v.value>=0,"PDH read")
            total+=v.value
        return total
    def close(self):need(self.close_query(self.q)==0,"PDH close")
def account(m,now,bps,proxy,available):
    gap=now-m["last"]
    need(0<gap<=.100 and now-m["start"]<TIMEOUT,"stale sampling or hard deadline")
    need(type(bps) is int and 0<=bps<=1_400_000_000,"physical disk threshold")
    need(type(proxy) is int and 0<proxy<=G and available>5*G,"DIO RAM guard")
    m.update(last=now,max_gap_seconds=max(gap,m["max_gap_seconds"]),
             peak_disk_Bps=max(bps,m["peak_disk_Bps"]),peak_proxy_bytes=max(proxy,m["peak_proxy_bytes"]))
def core_sets(data):
    """x64 SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, RelationProcessorCore=0."""
    rows=[]; seen=0; pos=0
    while pos<len(data):
        need(pos+48<=len(data),"truncated processor record")
        relation,size=struct.unpack_from("<II",data,pos)
        groups,mask,group=struct.unpack_from("<HQH",data,pos+30)
        need(relation==0 and size==48 and groups==1 and group==0,"unsupported processor layout")
        need(mask and not seen&mask,"overlap/empty processor mask")
        rows.append(tuple(j for j in range(64) if mask>>j&1));seen|=mask;pos+=size
    need(len(rows)>=2 and pos==len(data),"need two physical cores")
    return sorted(rows)
def topology():
    k=c.WinDLL("kernel32",use_last_error=True)
    get=fn(k,"GetLogicalProcessorInformationEx",w.BOOL,c.c_int32,c.c_void_p,c.POINTER(w.DWORD))
    n=w.DWORD()
    need(not get(0,None,c.byref(n)) and c.get_last_error()==122 and 96<=n.value<=65536,"processor size")
    buf=c.create_string_buffer(n.value)
    need(get(0,buf,c.byref(n)) and n.value==len(buf),"processor map changed")
    return core_sets(buf.raw)
def plan(cores,allowed):
    # Stay within inherited CPU permissions. Never assume consecutive SMT siblings.
    usable=[list(core) for core in cores if set(core).issubset(allowed)]
    need(len(usable)>=2,"two permitted physical cores required")
    # Keep away from core 0 when possible. Worker and monitor cannot share an SMT pair.
    return dict(group=0,monitor=usable[-2],reader=usable[-1],cores_total=len(cores))
def restrict(p,mask):
    p.cpu_affinity(list(mask));need(set(p.cpu_affinity())==set(mask),"affinity mismatch")
def synthetic(size):
    k=c.WinDLL("kernel32",use_last_error=True)
    in_job=fn(k,"IsProcessInJob",w.BOOL,w.HANDLE,w.HANDLE,c.POINTER(w.BOOL))
    job=w.BOOL()
    need(in_job(w.HANDLE(-1),None,c.byref(job)) and job.value,"no calibration job")
    data=memoryview(bytes(BLOCK));remaining=size
    def provide(n):
        nonlocal remaining
        count=min(n,remaining);remaining-=count
        return data[:count]
    return dict(hash_source(provide,size),synthetic=True)
def watchdog_error(now,m,timeout):
    if now-m["last"]>.100:return "independent sample gap"
    if now-m["start"]>=timeout:return "independent hard deadline"
    return None
def ms(seconds):return round(1000*seconds,4)
class Timing:
    def __init__(self,start):
        self.t0=self.last=self.since=start
        self.stage="thread_start";self.durations={};self.peaks={};self.gaps=[]
        self.recent=collections.deque(maxlen=5)
        self.at_trip=None;self.max_targets=0.;self.max_heartbeat=0.
    def mark(self,stage):
        now=time.perf_counter();dt=now-self.since
        self.durations[self.stage]=ms(dt)
        self.peaks[self.stage]=max(ms(dt),self.peaks.get(self.stage,0))
        self.stage=stage;self.since=now
    def snapshot(self,now):
        return dict(elapsed_s=round(now-self.t0,6),age_ms=ms(now-self.last),
                    active=self.stage,active_ms=ms(now-self.since),cost_ms=self.durations.copy())
    def accepted(self,now,bps,proxy):
        gap=ms(now-self.last);self.gaps.append(gap)
        self.recent.append(dict(gap_ms=gap,elapsed_s=round(now-self.t0,6),bps=bps,proxy=proxy,cost_ms=self.durations.copy()))
        self.durations.clear();self.last=now
    def trip(self):
        if self.at_trip is None:self.at_trip=self.snapshot(time.perf_counter())
    def summary(self):
        gs=sorted(self.gaps)
        return dict(count=len(gs),max_ms=max(gs,default=None),p95_ms=gs[math.ceil(.95*len(gs))-1] if gs else None,
                    max_targets_ms=ms(self.max_targets),max_heartbeat_ms=ms(self.max_heartbeat),
                    worst_stage_ms=self.peaks,trip=self.at_trip,last=list(self.recent))
def main():
    if not sys.argv[1:]:print("No work: explicit mode required");return 0
    need(sys.platform=="win32" and c.sizeof(c.c_void_p)==8 and sys.version_info>=(3,11),"Windows x64 Python >=3.11 only")
    import psutil
    modes={"--calibrate":640*BLOCK,"--calibrate-full":19_147_716_088,"--attest":None}
    proc_self=psutil.Process()
    cores=topology()
    if sys.argv[1:2]==["--worker"]:
        need(len(sys.argv)==3 and sys.argv[2] in modes and
             os.environ.pop("V134_HASH_PARENT","")==str(os.getppid()),"no supervisor")
        mask=tuple(sorted(proc_self.cpu_affinity()))
        need(mask in cores and list(mask)==json.loads(os.environ.pop("V134_HASH_CPU","[]")),"worker CPU mismatch")
        size=modes[sys.argv[2]]
        result=synthetic(size) if size else do_hash(guard())
        print(json.dumps(result),flush=True);return 0
    need(len(sys.argv)==2 and sys.argv[1] in (*modes,"--topology"),"unsupported invocation")
    mask=plan(cores,set(proc_self.cpu_affinity()))
    if sys.argv[1]=="--topology":
        print(json.dumps(dict(plan=mask,launched=False,model_reads=0)));return 0
    mode=sys.argv[1];synthetic_size=modes[mode]
    timeout=20. if mode=="--calibrate" else TIMEOUT
    parent=proc_self; restrict(parent,mask["monitor"])
    g=guard()
    receipt=OUT/"attestation.json"
    if synthetic_size is None:need(not receipt.exists(),"previous attestation present")
    def idle():
        need(shutil.disk_usage(OUT).free>=40*G,"low disk space")
        g.targets_idle(g.find_targets,psutil.Process)
    idle()
    need(psutil.virtual_memory().available>6*G,"low RAM")
    mod=g.load_module("wrg",Path(r"E:\qwen4-boom-assistant\windows_resource_guard.py"),g.EXPECTED_WRG)
    ident=None if synthetic_size else g.identity()
    monitor=PhysicalDisk()
    base=mod.system_cache_bytes()
    need(base>0 and monitor.rate()<=100_000_000,"busy or no cache telemetry")
    job=mod.WinJob(G//2)
    need(job.handle,"job unavailable")
    run=OUT/("checked-hash-v3-"+mode[2:]);run.mkdir(exist_ok=False)
    child=None;assigned=False;errors=[];done=threading.Event()
    diag=dict(mode=mode[2:],plan=mask,inference=False,release_go=False,status="BLOCKED",errors=errors)
    if synthetic_size:diag.update(model_reads=0,synthetic_bytes=synthetic_size)
    hist=None
    def halt():
        if child is None:return
        if not assigned or not job.terminate():child.terminate()
    def abort(msg):
        if hist is not None:hist.trip()
        errors.append(msg);done.set();halt()
    def watchdog():
        previous=t0
        while not done.is_set():
            time.sleep(.007)
            if done.is_set():return
            now=time.perf_counter()
            hist.max_heartbeat=max(hist.max_heartbeat,now-previous);previous=now
            why=watchdog_error(now,m,timeout)
            if why:abort(why);return
    def others():
        while not done.wait(.25):
            try:
                begin=time.perf_counter();idle()
                hist.max_targets=max(hist.max_targets,time.perf_counter()-begin)
                need(set(parent.cpu_affinity())==set(mask["monitor"]),"monitor affinity changed")
                if child.poll() is None:
                    try:need(set(proc.cpu_affinity())==set(mask["reader"]),"reader affinity changed")
                    except psutil.NoSuchProcess:
                        if child.poll() is None:raise
            except Exception:
                abort("inference, CPU or insufficient disk");return
    threads=[]
    try:
        with (run/"result.json").open("x") as so,(run/"stderr.log").open("x") as se:
            cmd=[sys.executable,"-I","-B",str(Path(__file__).resolve()),"--worker",mode]
            os.environ["V134_HASH_PARENT"]=str(os.getpid());os.environ["V134_HASH_CPU"]=json.dumps(mask["reader"])
            try:child=mod.WinSuspendedProcess(cmd,str(run),so,se)
            finally:os.environ.pop("V134_HASH_PARENT",None);os.environ.pop("V134_HASH_CPU",None)
            assigned=job.assign_handle(child._process_handle);need(assigned,"job assignment")
            proc=psutil.Process(child.pid);restrict(proc,mask["reader"])
            idle()
            t0=time.perf_counter();hist=Timing(t0)
            m=dict(start=t0,last=t0,max_gap_seconds=0,peak_disk_Bps=0,peak_proxy_bytes=0)
            for func in (watchdog,others):
                th=threading.Thread(target=func,daemon=True); th.start();threads.append(th)
            last_peak=0
            def sample(tail=False):
                nonlocal last_peak
                hist.mark("pdh")
                bps=monitor.rate()
                need(type(bps) is int and 0<=bps<=1_400_000_000,"physical disk threshold")
                if not tail:
                    hist.mark("worker_memory")
                    try:
                        mem=proc.memory_info()
                        peak=g.peak(mem,"peak_rss","peak_wset")
                        need(peak>0 and 0<g.peak(mem,"peak_vms","peak_pagefile")<=G//2,"invalid child memory")
                        last_peak=max(last_peak,peak)
                    except psutil.NoSuchProcess:
                        if child.poll() is None:raise
                need(last_peak>0,"missing prior peak")
                hist.mark("cache");cache=mod.system_cache_bytes()
                need(cache>0,"missing cache counter")
                hist.mark("monitor_memory");proxy=last_peak+parent.memory_info().rss+max(0,cache-base)
                hist.mark("available");available=psutil.virtual_memory().available
                hist.mark("account");now=time.perf_counter()
                need(now-t0<timeout,"profile deadline")
                account(m,now,bps,proxy,available)
                hist.accepted(now,bps,proxy)
            previous=time.perf_counter_ns()
            sample();need(not errors,"no safe sample")
            hist.mark("resume");child.resume()
            while not errors:
                hist.mark("wait");ns=g.wait_ns(previous,time.perf_counter_ns())
                if ns:time.sleep(ns/1e9) # Python 3.11+ waitable timer, no global timer-resolution change
                if done.is_set():break
                previous=time.perf_counter_ns();hist.mark("poll")
                if child.poll() is not None:break
                sample()
            need(child.poll()==0 and not errors,"hash worker failed")
            sample(tail=True)
            need(time.perf_counter()-m["last"]<=.100 and not errors,"unmeasured tail")
    except Exception as ex:
        abort(str(ex) if type(ex) is RuntimeError else type(ex).__name__)
    finally:
        done.set()
        if hist is not None:diag["elapsed_s"]=time.perf_counter()-t0
        if child is not None:
            if child.poll() is None:halt()
            child.wait(timeout=2)
            if child.poll() is None:child.terminate(); child.wait(timeout=2)
            if child.poll() is None:errors.append("stop not confirmed")
            diag.update(child_exit=child.poll(),child_stopped=child.poll() is not None)
        for th in threads:
            th.join(timeout=3)
            if th.is_alive():errors.append("thread not joined")
        if job.handle:
            if not job._k32.CloseHandle(job.handle):errors.append("job close")
            job.handle=None
        if child is not None and not any(th.is_alive() for th in threads):child.close_handles()
        try:monitor.close()
        except Exception:errors.append("PDH close")
        if hist is not None:
            diag.update(hist.summary(),peak_disk_Bps=m["peak_disk_Bps"],peak_proxy_bytes=m["peak_proxy_bytes"])
    try:
        if not errors:
            result=json.loads((run/"result.json").read_text(encoding="utf-8"))
            if synthetic_size:
                need(result.get("synthetic") is True and result["bytes"]==synthetic_size and
                     result["read_calls"]==(synthetic_size+BLOCK-1)//BLOCK and
                     result["issued_bytes"]==((synthetic_size+4095)//4096)*4096 and
                     (result["issued_bytes"]-BLOCK)/BPS<=diag["elapsed_s"]<=timeout and
                     len(result["sha256"])==64,"incomplete calibration")
                diag.update(status="CALIBRATION_ONLY",chunks=result["read_calls"])
            else:
                need(result.get("sha256")==g.MODEL_SHA and result.get("identity")==ident==g.identity(),"unexpected model")
                a=dict(result,result="MATCH",schema="boom-fallback-sha-v1",end_ns=time.time_ns(),path=g.MODEL.as_posix(),
                       unbuffered=True,max_gap_seconds=m["max_gap_seconds"],peak_disk_Bps=m["peak_disk_Bps"],
                       peak_proxy_bytes=m["peak_proxy_bytes"],elapsed_s=diag["elapsed_s"],rate_Bps=BPS)
                g.verify_attestation(a,time.time_ns())
                with receipt.open("x",encoding="utf-8") as f:json.dump(a,f,indent=2)
                diag.update(status="HASH_MATCH_ONLY",sha256=a["sha256"],chunks=a["read_calls"])
    except Exception as ex:errors.append(str(ex) if type(ex) is RuntimeError else type(ex).__name__)
    print(json.dumps(diag),flush=True)
    with (run/"summary.json").open("x",encoding="utf-8") as f:json.dump(diag,f,indent=2)
    return int(bool(errors))
if __name__=="__main__":sys.exit(main())
