"""Vulkan CLI timing barrier: --probe only, zero GGUF opens, no server socket.
Pinned Qwen4-Boom client, command ends at argument parsing (--list-devices).
This does not authorize or implement a model load, inference, or fallback.
"""
import ctypes as c, hashlib, json, os, sys, time, threading, types, zipfile, re, secrets, shutil
from pathlib import Path
OUT=Path(__file__).resolve().parent
G=2**30
P=c.c_void_p
U=c.c_uint32
I=c.c_int32
V3_SHA="efff537c0677a1bb7aed91685be72a09d1af56866ed046b6f2042992e3459a64"
def check(ok,why):
    if not ok: raise RuntimeError(why)
def helpers():
    path=OUT/"v134_attest_v3.py"
    src=path.read_bytes().replace(b"\r\n",b"\n")
    if not src.endswith(b"\n"):src+=b"\n"
    check(hashlib.sha256(src).hexdigest()==V3_SHA,"source changed")
    a=types.ModuleType("att");a.__file__=str(path)
    exec(compile(src,str(path),"exec"),a.__dict__)
    g=a.guard()
    return a,g,g.load_module("wrg",Path(r"E:\qwen4-boom-assistant\windows_resource_guard.py"),g.EXPECTED_WRG)
def runtime_only(g):
    RUNTIME=g.RUNTIME;need=check;digest=g.digest;ZIP_SHA=g.ZIP_SHA;EXE_SHA=g.EXE_SHA;META_SHA=g.META_SHA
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
def fn(dll,name,restype,*args):
    f=getattr(dll,name);f.restype=restype;f.argtypes=list(args);return f
def status(rc):
    return "0x%08x"%(int(rc)&0xffffffff)
def query(adapter,handle):
    out=[]
    for group in (0,1):
        info=adapter.Info(handle,adapter.handle.value,group)
        rc=adapter.get(c.byref(info))
        out.append({"code":status(rc),"usage":int(info.used) if rc==0 else None})
    return out
def open_process(pid):
    k=c.WinDLL("kernel32",winmode=0x800,use_last_error=True)
    op=fn(k,"OpenProcess",P,U,I,U)
    handle=op(0x0400,0,pid) # PROCESS_QUERY_INFORMATION, exactly the documented access
    check(handle,"OpenProcess failed")
    return handle
def close_process(h):
    if h:check(fn(c.WinDLL("kernel32",winmode=0x800),"CloseHandle",I,P)(h),"CloseHandle")
def disk_gpu(mon,a):
    dll=c.WinDLL("pdh",winmode=0x800)
    add=a.fn(dll,"PdhAddEnglishCounterW",U,P,c.c_wchar_p,c.c_size_t,c.POINTER(P))
    for field in ("Dedicated","Shared"):
        handle=P()
        path=rf"\GPU Adapter Memory(luid_0x00000000_0x00010EE9_phys_0)\{field} Usage"
        check(add(mon.q,path,0,c.byref(handle))==0,"PDH GPU init")
        mon.handles.append(handle)
    check(mon.collect(mon.q)==0,"PDH warmup");time.sleep(.35)
    class V(c.Structure):_fields_=[("status",U),("value",c.c_longlong)]
    def rates():
        check(mon.collect(mon.q)==0,"PDH collect")
        vals=[]
        for h in mon.handles:
            v=V()
            check(mon.value(h,0x400,None,c.byref(v))==0 and v.status in (0,1) and v.value>=0,"PDH counter")
            vals.append(v.value)
        return vals[0]+vals[1],vals[2],vals[3]
    return rates
INVALID=(0,None,P(-1).value)
def kernel():
    return c.WinDLL("kernel32",winmode=0x800,use_last_error=True)
class LocalPipe:
    """One anonymous-by-entropy outbound rendezvous. No bytes are ever written."""
    def __init__(self):
        k=kernel()
        create=fn(k,"CreateNamedPipeW",P,c.c_wchar_p,U,U,U,U,U,U,P)
        self.connect=fn(k,"ConnectNamedPipe",I,P,P)
        self.client=fn(k,"GetNamedPipeClientProcessId",I,P,c.POINTER(U))
        self.handle=None;self.established=False
        self.name=r"\\.\pipe\boom-vk-"+secrets.token_hex(24)
        # FIRST_PIPE_INSTANCE | OUTBOUND, NOWAIT (server only) | REJECT_REMOTE_CLIENTS.
        h=create(self.name,0x00080002,0x09,1,4096,4096,300,None)
        check(h not in INVALID,"pipe create")
        self.handle=h
        if not self.connect(h,None) and c.get_last_error()!=536:
            self.close();raise RuntimeError("pipe not listening")
    def ready(self,pid):
        check(self.handle not in INVALID,"invalid pipe")
        if not self.established:
            if not self.connect(self.handle,None):
                code=c.get_last_error()
                if code==536:return False # ERROR_PIPE_LISTENING
                check(code==535,"unexpected pipe state") # ERROR_PIPE_CONNECTED
        actual=U()
        check(self.client(self.handle,c.byref(actual)) and actual.value==pid and pid>0,"incorrect pipe client")
        self.established=True
        return True
    def close(self):
        if self.handle is not None:
            close_process(self.handle);self.handle=None
class ReaderLock:
    """A kernel share exclusion, independently tested by a conflicting second open."""
    def __init__(self,path):
        self.open_file=fn(kernel(),"CreateFileW",P,c.c_wchar_p,U,U,P,U,U,P)
        self.path=str(path)
        # GENERIC_READ, exclusive share, OPEN_EXISTING; no ReadFile.
        self.handle=self.open_file(self.path,0x80000000,0,None,3,0,None)
        check(self.handle not in INVALID,"cannot hold file exclusively")
    def prove(self):
        check(self.handle not in INVALID,"invalid lock")
        probe=self.open_file(self.path,0x80000000,7,None,3,0,None)
        if probe not in INVALID:
            close_process(probe);raise RuntimeError("second read open succeeded")
        check(probe==P(-1).value and c.get_last_error()==32,"expected sharing violation")
    def close(self):
        if self.handle is not None:
            close_process(self.handle);self.handle=None
def command(exe,pipe):
    # ggml-org/llama.cpp 59b7165 common/arg.cpp 229,845,2733,3572,4199.
    # Parse a no-match override in the *inactive* draft namespace, forcing Vulkan
    # device creation before the line reader blocks. No data or keys in the pipe.
    return [str(exe),"--spec-draft-override-tensor","^$=Vulkan0","--api-key-file",pipe,"--list-devices"]
def verify_listing(raw):
    check(len(raw)<16384,"oversized device list")
    lines=raw.decode("utf-8","replace").splitlines()
    check(lines.count("Available devices:")==1,"missing device list")
    dev=[l.strip() for l in lines[lines.index("Available devices:")+1:] if l.strip()]
    check(len(dev)==1 and re.search(r"^Vulkan0: .*Radeon.*RX\s*570\b",dev[0],re.I),"expected RX570 only")
class Attribution:
    def __init__(self):
        self.first=None;self.last=None;self.count=0;self.unknown=0;self.ready_since=None
    def observe(self,pairs,connected,now):
        check(len(pairs)==2 and all(len(p)==2 for p in pairs),"KMT pairs")
        values=[]
        for pair in pairs:
            for j,item in enumerate(pair):
                if item["code"]=="0xc000000d" and item["usage"] is None:
                    check(not connected and self.first is None,"KMT missing at/after handshake")
                    values.append(None)
                else:
                    n=item["usage"]
                    check(item["code"]=="0x00000000" and type(n) is int and 0<=n<=G,"KMT error or excess")
                    values.append(n)
        if None in values:
            self.unknown+=1
            return False
        if self.first is None:self.first=now
        if not connected:return False
        if self.ready_since is None:self.ready_since=now
        self.count+=1;self.last=values
        return self.count>=5 and now-self.ready_since>=.080
class ChildConfig:
    """Private, fresh configuration roots; no global or persistent environment writes."""
    def __init__(self,run):
        # llama.cpp@59b7165 common/arg.cpp:746-796 and common/common.cpp:980-1015.
        self.paths={"PROGRAMDATA":run/"cfg-system","APPDATA":run/"cfg-user","LOCALAPPDATA":run/"cache"}
        for path in self.paths.values():path.mkdir(exist_ok=False)
        self.verify()
    def verify(self):
        for path in self.paths.values():
            check(path.is_absolute() and str(path).isascii() and path.resolve(strict=True)==path and
                  not (getattr(path.lstat(),"st_file_attributes",0)&0x400) and
                  not any(path.iterdir()),"configuration root not empty/local")
    def __enter__(self):
        self.verify()
        # The supervisor has no other threads until this context exits.
        self.old={k:v for k,v in os.environ.items() if k.upper().startswith(
            ("LLAMA_","GGML_","HF_","HUGGINGFACE_","OPENAI_","ANTHROPIC_","VK_"))
            or k.upper() in (*self.paths,"MTMD_BACKEND_DEVICE","MODEL_ENDPOINT")}
        try:
            for k in self.old:os.environ.pop(k)
            os.environ.update({k:str(v) for k,v in self.paths.items()})
            return self
        except BaseException:
            self.__exit__();raise
    def __exit__(self,*args):
        for name in self.paths:os.environ.pop(name,None)
        os.environ.update(self.old);self.old.clear()
def main():
    if not sys.argv[1:]:print("No work: explicit --probe required");return 0
    check(sys.argv[1:]==["--probe"] and sys.platform=="win32" and c.sizeof(P)==8 and sys.version_info>=(3,11),"expected Windows x64 --probe")
    import psutil
    a,g,wrg=helpers()
    parent=psutil.Process();mask=a.plan(a.topology(),set(parent.cpu_affinity()))
    a.restrict(parent,mask["monitor"])
    def idle(own=None):
        check(shutil.disk_usage(OUT).free>=40*G,"low disk space")
        g.targets_idle(g.find_targets,psutil.Process,own)
    idle();check(psutil.virtual_memory().available>6*G,"low RAM")
    runtime_only(g)
    run=OUT/"vk-cli-no-model";run.mkdir(exist_ok=False)
    fixture=run/"one-byte-fixture.bin"
    with fixture.open("xb") as f:f.write(b"x")
    config=ChildConfig(run)
    out=dict(inference=False,model_reads=0,server_mode=False,release_go=False,plan=mask)
    job=child=monitor=kmt=ph=lock=pipe=None;assigned=False;released=False
    errors=[];samples=[];gaps=[];threads=[];done=threading.Event()
    auth=Attribution()
    peak=proxy_max=disk_max=gpu_max=0
    def halt():
        if child is None:return
        if not assigned or not job.terminate():child.terminate()
    def abort(msg):
        errors.append(str(msg));done.set();halt()
    def watchdog():
        while not done.is_set():
            time.sleep(.007)
            if done.is_set():return
            now=time.perf_counter()
            if now-last>.100 or now-start>=12:
                abort("watchdog gap/deadline");return
    def others():
        while not done.wait(.25):
            try:idle(child.pid)
            except Exception:abort("target check failed");return
    try:
        monitor=a.PhysicalDisk()
        rates=disk_gpu(monitor,a)
        disk0,gpu0,shared0=rates();cache0=wrg.system_cache_bytes()
        check(cache0>0 and disk0<=100_000_000 and 0<gpu0<=2*G,"busy/invalid baseline")
        kmt=g.Adapter();job=wrg.WinJob(G)
        check(job.handle,"job unavailable")
        pipe=LocalPipe();lock=ReaderLock(fixture);lock.prove()
        cmd=command(g.RUNTIME/"llama-server.exe",pipe.name)
        with config,(run/"devices.log").open("x") as so,(run/"stderr.log").open("x") as se:
            child=wrg.WinSuspendedProcess(cmd,str(run),so,se)
        assigned=job.assign_handle(child._process_handle);check(assigned,"job assignment")
        ph=open_process(child.pid)
        proc=psutil.Process(child.pid);a.restrict(proc,mask["reader"])
        idle(child.pid);check(not pipe.ready(child.pid),"premature connection")
        last=start=time.perf_counter()
        for f in (watchdog,others):
            th=threading.Thread(target=f,daemon=True);th.start();threads.append(th)
        prev=None
        while not errors:
            if prev is not None:
                ns=g.wait_ns(prev,time.perf_counter_ns())
                if ns:time.sleep(ns/1e9)
            if done.is_set():break
            prev=time.perf_counter_ns()
            tail=child.poll() is not None
            bps,gpu,shared=rates()
            check(bps<=1_400_000_000 and 0<gpu<=4*G and gpu-gpu0<=G,"disk/adapter budget")
            disk_max=max(disk_max,bps);gpu_max=max(gpu_max,gpu)
            if not tail:
                try:
                    mi=proc.memory_info()
                    peak=max(peak,g.peak(mi,"peak_rss","peak_wset"))
                    check(0<g.peak(mi,"peak_vms","peak_pagefile")<=G,"commit cap")
                except psutil.NoSuchProcess:
                    if child.poll() is None:raise
                    tail=True
            cache=wrg.system_cache_bytes()
            # Before context registration charge the entire adapter shared allocation.
            # Missing KMT remains unknown; not accepted as a zero reading.
            proxy=peak+parent.memory_info().rss+max(0,cache-cache0)+shared
            proxy_max=max(proxy_max,proxy)
            check(cache>0 and peak>0 and proxy<=2*G and psutil.virtual_memory().available>5*G,"RAM budget")
            can_release=False
            if not released and not tail:
                connected=pipe.ready(child.pid)
                pairs=[query(kmt,child._process_handle),query(kmt,ph)]
                if not samples:out["pre_resume"]=pairs
                samples.append(pairs)
                can_release=auth.observe(pairs,connected,time.perf_counter())
            end=time.perf_counter()
            gaps.append(end-last);check(0<end-last<=.100 and end-start<12,"sample gap/deadline");last=end
            check(not done.is_set(),"watchdog stopped")
            if tail:break
            if len(samples)==1 and not released:
                config.verify();lock.prove();child.resume()
            if can_release:
                lock.prove()
                check(not done.is_set() and pipe.ready(child.pid) and child.poll() is None and
                      time.perf_counter()-last<.050,"stale/rejected barrier")
                lock.close()
                with fixture.open("rb") as f:check(f.read(2)==b"x","fixture read failed")
                check(not done.is_set() and pipe.ready(child.pid) and child.poll() is None and
                      time.perf_counter()-last<.050,"stale/rejected release")
                out["fixture_access_test"]=True
                pipe.close();released=True
                out["released_s"]=round(time.perf_counter()-start,6)
        check(not errors and released and child.poll()==0,"no confirmed device-list exit")
        done.set()
        with (run/"devices.log").open("rb") as f:verify_listing(f.read(16384))
        out["identified_only_vulkan0_rx570"]=True
    except Exception as e:abort(str(e) if type(e) is RuntimeError else type(e).__name__)
    finally:
        done.set()
        if child is not None:
            if child.poll() is None:halt()
            child.wait(timeout=2)
            if child.poll() is None:child.terminate();child.wait(timeout=1)
            if child.poll() is None:errors.append("probe stop unconfirmed")
            out.update(probe_stopped=child.poll() is not None,child_exit=child.poll())
        for th in threads:
            th.join(timeout=3)
            if th.is_alive():errors.append("thread did not stop")
        if job and job.handle:
            if not job._k32.CloseHandle(job.handle):errors.append("job close failed")
            job.handle=None
        if not any(th.is_alive() for th in threads):
            if child:child.close_handles()
            if ph:close_process(ph)
        if pipe:pipe.close()
        if lock:lock.close()
        if kmt:kmt.close()
        if monitor:monitor.close()
        out.update(status="CLI_VULKAN_BARRIER_ONLY" if not errors else "BLOCKED",errors=errors,
                   samples=len(gaps),max_gap_ms=round(max(gaps)*1e3,4) if gaps else None,
                   peak_host_proxy=proxy_max,peak_adapter_total=gpu_max,peak_disk_Bps=disk_max,
                   unknown_before_context=auth.unknown,valid_while_held=auth.count,
                   last_kmt_created_then_opened=auth.last,last_raw=samples[-1] if samples else None)
        print(json.dumps(out),flush=True)
        with (run/"summary.json").open("x") as f:json.dump(out,f,indent=2)
    return int(bool(errors))
if __name__=="__main__":sys.exit(main())
