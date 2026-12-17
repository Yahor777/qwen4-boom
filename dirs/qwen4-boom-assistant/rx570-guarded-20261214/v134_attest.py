"""Independent, Windows-only, bounded non-buffered SHA-256 attestation (no inference).
No arguments: no work. Parent launches only its own suspended, capped child with --attest.
The receipt is valid for one local model identity and 30 min; never a model quality result.
"""
import ctypes as c, ctypes.wintypes as w, hashlib, json, os, sys, time, threading
import types, shutil
from pathlib import Path
OUT=Path(__file__).resolve().parent
GUARD_SHA="6af0a2a305fff21c46fea9ae84c2da2acd484ae6e18ba838f18a06fc719bf585"
G=2**30
BLOCK=4*1024**2
BPS=320_000_000
TIMEOUT=150.0
def need(ok,name):
    if not ok: raise RuntimeError(name)
def guard():
    path=OUT/"v134_lazy_guarded.py"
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
        class V(c.Structure):_fields_=[("status",w.DWORD),("value",c.c_longlong)]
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
def main():
    if not sys.argv[1:]:print("No work: --attest required");return 0
    need(sys.platform=="win32" and c.sizeof(c.c_void_p)==8,"Windows x64 only")
    import psutil
    parent=psutil.Process();parent.cpu_affinity([0,1])
    need(set(parent.cpu_affinity())=={0,1},"affinity")
    g=guard()
    if sys.argv[1:]==["--worker"]:
        need(os.environ.pop("V134_HASH_PARENT","")==str(os.getppid()),"no supervisor")
        print(json.dumps(do_hash(g)),flush=True);return 0
    need(sys.argv[1:]==["--attest"],"unsupported invocation")
    receipt=OUT/"attestation.json"
    need(not receipt.exists(),"previous attestation present")
    def idle():
        need(shutil.disk_usage(OUT).free>=40*G,"low disk space")
        for p in psutil.process_iter(["name","status"]):
            if (p.info["name"] or "").lower() in ("llama-cli.exe","llama-server.exe"):
                need(p.info["status"]=="stopped","other active inference")
    idle()
    need(psutil.virtual_memory().available>6*G,"low RAM")
    mod=g.load_module("wrg",Path(r"E:\qwen4-boom-assistant\windows_resource_guard.py"),g.EXPECTED_WRG)
    ident=g.identity()
    monitor=PhysicalDisk()
    base=mod.system_cache_bytes()
    need(base>0 and monitor.rate()<=100_000_000,"busy or no cache telemetry")
    job=mod.WinJob(G//2)
    need(job.handle,"job unavailable")
    run=OUT/"checked-hash"; run.mkdir(exist_ok=False)
    child=None;assigned=False;errors=[];done=threading.Event()
    def halt():
        if child is None:return
        if not assigned or not job.terminate():child.terminate()
    def watchdog():
        while not done.wait(.01):
            now=time.perf_counter()
            if now-m["last"]>.100 or now-m["start"]>=TIMEOUT:
                errors.append("independent deadline/gap");halt();done.set();return
    def others():
        while not done.wait(.25):
            try:idle()
            except Exception:
                errors.append("inference or insufficient disk");halt();done.set();return
    threads=[]
    try:
        with (run/"result.json").open("x") as so,(run/"stderr.log").open("x") as se:
            cmd=[sys.executable,"-I","-B",str(Path(__file__).resolve()),"--worker"]
            os.environ["V134_HASH_PARENT"]=str(os.getpid())
            child=mod.WinSuspendedProcess(cmd,str(run),so,se)
            os.environ.pop("V134_HASH_PARENT",None)
            assigned=job.assign_handle(child._process_handle);need(assigned,"job assignment")
            proc=psutil.Process(child.pid);proc.cpu_affinity([0,1])
            need(set(proc.cpu_affinity())=={0,1},"worker affinity")
            idle()
            t0=time.perf_counter()
            m=dict(start=t0,last=t0,max_gap_seconds=0,peak_disk_Bps=0,peak_proxy_bytes=0)
            for func in (watchdog,others):
                th=threading.Thread(target=func,daemon=True); th.start();threads.append(th)
            last_peak=0
            def sample(tail=False):
                nonlocal last_peak
                bps=monitor.rate()
                need(type(bps) is int and 0<=bps<=1_400_000_000,"physical disk threshold")
                if not tail:
                    try:
                        mem=proc.memory_info()
                        peak=g.peak(mem,"peak_rss","peak_wset")
                        need(peak>0 and 0<g.peak(mem,"peak_vms","peak_pagefile")<=G//2,"invalid child memory")
                        last_peak=max(last_peak,peak)
                    except psutil.NoSuchProcess:
                        if child.poll() is None:raise
                need(last_peak>0,"missing prior peak")
                cache=mod.system_cache_bytes()
                need(cache>0,"missing cache counter")
                proxy=last_peak+parent.memory_info().rss+max(0,cache-base)
                available=psutil.virtual_memory().available
                account(m,time.perf_counter(),bps,proxy,available)
            sample();need(not errors,"no safe sample")
            child.resume()
            while child.poll() is None and not errors:
                if done.wait(.020):break
                if child.poll() is None:sample()
            need(child.poll()==0 and not errors,"hash worker failed: "+str(errors))
            # Include the observed final interval, even if the child already exited.
            time.sleep(.015)
            sample(tail=True)
            need(time.perf_counter()-m["last"]<=.100 and not errors,"unmeasured tail")
    finally:
        done.set()
        if child is not None:
            if child.poll() is None:halt()
            child.wait(timeout=2)
            if child.poll() is None:child.terminate(); child.wait(timeout=2)
            if child.poll() is None:errors.append("stop not confirmed")
        for th in threads:
            th.join(timeout=3)
            if th.is_alive():errors.append("thread not joined")
        if job.handle:
            if not job._k32.CloseHandle(job.handle):errors.append("job close")
            job.handle=None
        if child is not None and not any(th.is_alive() for th in threads):child.close_handles()
        monitor.close()
    need(not errors,"watchdog rejected")
    result=json.loads((run/"result.json").read_text(encoding="utf-8"))
    need(result.get("sha256")==g.MODEL_SHA and result.get("identity")==ident==g.identity(),"unexpected model")
    a=dict(result,result="MATCH",schema="boom-fallback-sha-v1",end_ns=time.time_ns(),path=g.MODEL.as_posix(),
           unbuffered=True,max_gap_seconds=m["max_gap_seconds"],peak_disk_Bps=m["peak_disk_Bps"],
           peak_proxy_bytes=m["peak_proxy_bytes"],elapsed_s=time.perf_counter()-t0,rate_Bps=BPS)
    g.verify_attestation(a,time.time_ns())
    with receipt.open("x",encoding="utf-8") as f:json.dump(a,f,indent=2)
    print(json.dumps(a));return 0
if __name__=="__main__":sys.exit(main())
