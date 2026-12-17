"""Isolated Windows D3D11 telemetry diagnostic, no model access, no rendering.
Use --probe only. Only a new capped child owns one empty D3D11 device; no swap chain,
textures, draws, registration, driver changes, server, or networking. Not Vulkan proof.
ABI: microsoft/win32metadata 596d09275e1779884a29c3305397cb1d717eb13c,
shared/{dxgi,dxgi1_4,d3dkmthk}.h and um/d3d11.h.
"""
import ctypes as c, hashlib, json, os, sys, time, threading, types, uuid
from pathlib import Path
OUT=Path(__file__).resolve().parent
PROBE_SHA="205cca449f15c22986ffdfbdad4e51dbe9b9cfb3dfbe3f463fe848cb1abfcdfb"
G=2**30
P=c.c_void_p
U=c.c_uint32
I=c.c_int32
Q=c.c_uint64
LUID=(0x10ee9,0)
def check(ok,why):
    if not ok: raise RuntimeError(why)
def helpers():
    path=OUT/"telemetry_probe_v2.py"
    src=path.read_bytes().replace(b"\r\n",b"\n")
    if not src.endswith(b"\n"):src+=b"\n"
    check(hashlib.sha256(src).hexdigest()==PROBE_SHA,"probe source changed")
    t=types.ModuleType("probe");t.__file__=str(path)
    exec(compile(src,str(path),"exec"),t.__dict__)
    a,g,wrg=t.get_helpers()
    return t,a,g,wrg
def fn(dll,name,restype,*args):
    f=getattr(dll,name);f.restype=restype;f.argtypes=list(args);return f
class Desc(c.Structure):
    _fields_=[("label",c.c_uint16*128),("vendor",U),("device",U),("subsys",U),("rev",U),
              ("dedicated",c.c_size_t),("system",c.c_size_t),("shared",c.c_size_t),
              ("low",U),("high",I),("flags",U)]
class Budget(c.Structure):
    _fields_=[("budget",Q),("usage",Q),("reserve",Q),("available",Q)]
def guid(value):
    return (U*4).from_buffer_copy(uuid.UUID(value).bytes_le)
def entry(ptr,slot,restype,*args):
    check(ptr.value,"null COM pointer")
    table=c.cast(ptr,c.POINTER(c.POINTER(P)))[0]
    check(table[slot],"null COM method")
    return c.WINFUNCTYPE(restype,P,*args)(table[slot])
def release(ptr):
    if ptr.value:entry(ptr,2,U)(ptr);ptr.value=None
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
def sample_self(adapter,h,dxgi3=None):
    info=dict(current=query(adapter,None),pseudo=query(adapter,P(-1).value),real=query(adapter,h))
    if dxgi3 is not None:
        res=[]
        for group in (0,1):
            x=Budget()
            rc=entry(dxgi3,14,I,U,U,c.POINTER(Budget))(dxgi3,0,group,c.byref(x))
            res.append(dict(code=status(rc),usage=int(x.usage) if rc==0 else None))
        info["dxgi"]=res
    return info
def select_adapter(factory):
    for idx in range(16):
        obj=P()
        rc=entry(factory,12,I,U,c.POINTER(P))(factory,idx,c.byref(obj))
        if (rc&0xffffffff)==0x887a0002:break
        check(rc==0 and obj.value,"EnumAdapters1")
        keep=False
        try:
            d=Desc()
            check(entry(obj,10,I,c.POINTER(Desc))(obj,c.byref(d))==0,"GetDesc1")
            if (d.low,d.high)!=LUID:continue
            label=bytes(d.label).decode("utf-16-le").split("\0",1)[0]
            check(d.vendor==0x1002 and not (d.flags&2) and "RX 570" in label,"not intended RX 570")
            keep=True
            return obj
        finally:
            if not keep:release(obj)
    raise RuntimeError("no matching adapter LUID")
def worker(g):
    check(os.environ.pop("V134_DEVICE_PARENT","")==str(os.getppid()),"no supervisor")
    k=c.WinDLL("kernel32",winmode=0x800)
    test_job=fn(k,"IsProcessInJob",I,P,P,c.POINTER(I))
    job=I()
    check(test_job(P(-1),None,c.byref(job)) and job.value,"no job")
    check(c.sizeof(Desc)==312 and Desc.low.offset==296 and c.sizeof(Budget)==32,"DXGI ABI")
    kmt=g.Adapter(); ph=None; result={}
    fac,adapter,dxgi3,dev=P(),P(),P(),P()
    try:
        ph=open_process(os.getpid())
        result["cold"]=sample_self(kmt,ph)
        dx=c.WinDLL("dxgi",winmode=0x800)
        make=fn(dx,"CreateDXGIFactory1",I,P,c.POINTER(P))
        iid=guid("770aae78-f26f-4dba-a829-253c83d1b387")
        check(make(c.byref(iid),c.byref(fac))==0 and fac.value,"DXGI factory")
        adapter=select_adapter(fac)
        iid3=guid("645967a4-1392-4310-a798-8053ce3e93fd")
        check(entry(adapter,0,I,P,c.POINTER(P))(adapter,c.byref(iid3),c.byref(dxgi3))==0 and dxgi3.value,"IDXGIAdapter3")
        result["enum"]=sample_self(kmt,ph,dxgi3)
        dll=c.WinDLL("d3d11",winmode=0x800)
        create=fn(dll,"D3D11CreateDevice",I,P,U,P,U,P,U,U,c.POINTER(P),c.POINTER(U),P)
        level=U()
        # D3D_DRIVER_TYPE_UNKNOWN for an explicitly selected physical adapter;
        # default feature levels; SDK 7; no swapchain or immediate context output.
        rc=create(adapter,0,None,0,None,0,7,c.byref(dev),c.byref(level),None)
        check(rc==0 and dev.value,"D3D11CreateDevice "+status(rc))
        result["ready_ns"]=time.perf_counter_ns()
        result["active"]=sample_self(kmt,ph,dxgi3)
        time.sleep(.32)
        result["last_ns"]=time.perf_counter_ns()
        result["feature_level"]=level.value
    finally:
        for obj in (dev,dxgi3,adapter,fac):release(obj)
        close_process(ph);kmt.close()
    result["release_calls_done"]=True
    result["matched_rx570_luid"]=True
    print(json.dumps(result),flush=True);return 0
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
def cross_summary(rows,child_data):
    check(child_data.get("release_calls_done") is True and child_data.get("matched_rx570_luid") is True,"unconfirmed device release/identity")
    # Only observations fully within the confirmed device lifetime count.
    live=[r for r in rows if child_data["ready_ns"]<r["before"]<=r["after"]<child_data["last_ns"]]
    check(len(live)>=2,"insufficient during-device samples")
    out={}
    for key in ("created","opened"):
        same=[r[key] for r in live]
        ok=[all(x["code"]=="0x00000000" and type(x["usage"]) is int for x in pair) for pair in same]
        out[key]=dict(valid=sum(ok),total=len(live),first=same[0],last=same[-1])
    return out
def main():
    if not sys.argv[1:]:print("No work: explicit --probe required");return 0
    check(sys.platform=="win32" and c.sizeof(P)==8,"Windows x64 only")
    sys.dont_write_bytecode=True
    t,a,g,wrg=helpers()
    if sys.argv[1:]==["--device-worker"]:
        try:return worker(g)
        except Exception as e:
            print(json.dumps({"error":str(e)[:280]}),flush=True);return 1
    check(sys.argv[1:]==["--probe"],"unrecognized mode")
    import psutil
    parent=psutil.Process();parent.cpu_affinity([0,1])
    check(set(parent.cpu_affinity())=={0,1},"affinity")
    def idle():t.targets_idle(t.find_targets,psutil.Process)
    idle();check(psutil.virtual_memory().available>6*G,"low RAM")
    out=dict(inference=False,model_reads=0,release_go=False,vulkan_test=False,early_kmt_required_for_model=True)
    job=child=monitor=kmt=ph=rp=None;assigned=False
    errors=[];samples=[];gaps=[];threads=[];done=threading.Event()
    def halt():
        if child is None:return
        if not assigned or not job.terminate():child.terminate()
    def abort(msg):
        errors.append(str(msg));done.set();halt()
    def watchdog():
        while not done.wait(.01):
            now=time.perf_counter_ns()
            if now-last>100_000_000 or now-start>6_000_000_000:
                abort("watchdog gap/deadline");return
    def others():
        while not done.wait(.25):
            try:idle()
            except Exception:abort("target check failed");return
    try:
        monitor=a.PhysicalDisk()
        rates=disk_gpu(monitor,a)
        disk0,gpu0,shared0=rates();cache0=wrg.system_cache_bytes()
        check(cache0>0 and disk0<=100_000_000 and 0<gpu0<=2*G,"busy/invalid baseline")
        kmt=g.Adapter();job=wrg.WinJob(G//2)
        check(job.handle,"job unavailable")
        cmd=[sys.executable,"-I","-B",str(Path(__file__).resolve()),"--device-worker"]
        rp,wp=os.pipe()
        with os.fdopen(wp,"w") as data,open(os.devnull,"w") as nul:
            os.environ["V134_DEVICE_PARENT"]=str(os.getpid())
            child=wrg.WinSuspendedProcess(cmd,str(OUT),data,nul)
            os.environ.pop("V134_DEVICE_PARENT",None)
        assigned=job.assign_handle(child._process_handle);check(assigned,"job assignment")
        ph=open_process(child.pid)
        proc=psutil.Process(child.pid);proc.cpu_affinity([0,1])
        check(set(proc.cpu_affinity())=={0,1},"child affinity")
        idle()
        last=start=time.perf_counter_ns()
        for f in (watchdog,others):
            th=threading.Thread(target=f,daemon=True);th.start();threads.append(th)
        prev=None;peak=0;proxy_max=0;disk_max=0;gpu_max=0
        while not errors:
            if prev is not None:
                ns=t.wait_ns(prev,time.perf_counter_ns())
                if ns and done.wait(ns/1e9):break
            prev=time.perf_counter_ns()
            tail=child.poll() is not None
            bps,gpu,shared=rates()
            check(bps<=1_400_000_000 and 0<gpu<=4*G and gpu-gpu0<=G,"disk/adapter budget")
            disk_max=max(disk_max,bps);gpu_max=max(gpu_max,gpu)
            if not tail:
                try:
                    mi=proc.memory_info()
                    peak=max(peak,g.peak(mi,"peak_rss","peak_wset"))
                    check(0<g.peak(mi,"peak_vms","peak_pagefile")<=G//2,"commit cap")
                except psutil.NoSuchProcess:
                    if child.poll() is None:raise
                    tail=True
            cache=wrg.system_cache_bytes()
            # This diagnostic deliberately tests whether KMT can report a non-graphics process.
            # The entire adapter's shared usage is charged; failed per-process KMT stays null.
            proxy=peak+parent.memory_info().rss+max(0,cache-cache0)+shared
            proxy_max=max(proxy_max,proxy)
            check(cache>0 and peak>0 and proxy<=G and psutil.virtual_memory().available>5*G,"RAM budget")
            if not tail:
                before=time.perf_counter_ns()
                r=dict(before=before,created=query(kmt,child._process_handle),opened=query(kmt,ph))
                r["after"]=time.perf_counter_ns()
                samples.append(r)
            end=time.perf_counter_ns()
            gaps.append(end-last);t.limit(end-last);last=end
            check(not done.is_set(),"watchdog stopped")
            if tail:break
            if len(samples)==1:child.resume()
        check(not errors and child.poll() is not None,"diagnostic did not finish")
        done.set()
        raw=os.read(rp,4096)
        check(raw and len(raw)<4096,"worker returned no/oversize data")
        data=json.loads(raw)
        check(child.poll()==0,data.get("error","worker failed"))
        out.update(self_queries=data,pre_resume=samples[0],during=cross_summary(samples,data),
            peak_host_proxy=proxy_max,peak_adapter_total=gpu_max,peak_disk_Bps=disk_max)
    except Exception as e:abort(type(e).__name__+": "+str(e))
    finally:
        done.set()
        if child is not None:
            if child.poll() is None:halt()
            child.wait(timeout=2)
            if child.poll() is None:child.terminate();child.wait(timeout=1)
            if child.poll() is None:errors.append("probe stop unconfirmed")
            out["probe_stopped"]=child.poll() is not None
        for th in threads:
            th.join(timeout=3)
            if th.is_alive():errors.append("thread did not stop")
        if job and job.handle:
            if not job._k32.CloseHandle(job.handle):errors.append("job close failed")
            job.handle=None
        if not any(th.is_alive() for th in threads):
            if child:child.close_handles()
            if ph:close_process(ph)
        if rp is not None:os.close(rp)
        if kmt:kmt.close()
        if monitor:monitor.close()
        out.update(status="D3D11_OBSERVATION_ONLY" if not errors else "BLOCKED",errors=errors,
                   samples=len(samples),max_gap_ms=max(gaps)/1e6 if gaps else None)
        print(json.dumps(out),flush=True)
    return int(bool(errors))
if __name__=="__main__":sys.exit(main())
