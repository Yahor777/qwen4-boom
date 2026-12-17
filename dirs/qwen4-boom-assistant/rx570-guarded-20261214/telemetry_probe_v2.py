"""Zero-model-IO diagnostic: stdout only. No weights, server, prompts or result files.
Default: current process only. --bridge: a new capped suspended Python sleeper only.
--wddm adds the original two GPU PDH counters and D3DKMT local/nonlocal queries.
Requires these previously reviewed files, not attestation.json or any runtime/model.
"""
import ctypes as c, hashlib, json, os, sys, time, threading, types, math
from pathlib import Path
OUT=Path(__file__).resolve().parent
ATTEST_SHA="f5e5ace8afabc10a31102362e297cb4d460330c8ca0885e35260dcff0c623580"
LIMIT=100_000_000
G=2**30
now=time.perf_counter_ns
def check(ok,why):
    if not ok: raise RuntimeError(why)
def get_helpers():
    path=OUT/"v134_attest.py"
    src=path.read_bytes().replace(b"\r\n",b"\n")
    if not src.endswith(b"\n"):src+=b"\n"
    check(hashlib.sha256(src).hexdigest()==ATTEST_SHA,"attestation helpers changed")
    a=types.ModuleType("pinned");a.__file__=str(path)
    exec(compile(src,str(path),"exec"),a.__dict__)
    g=a.guard()
    wrg=g.load_module("wrg",Path(r"E:\qwen4-boom-assistant\windows_resource_guard.py"),g.EXPECTED_WRG)
    return a,g,wrg
def statistics(values):
    nums=sorted(values)
    return {"n":len(nums),"first_ms":round(values[0]/1e6,3),
            "p95_ms":round(nums[math.ceil(.95*len(nums))-1]/1e6,3),
            "max_ms":round(nums[-1]/1e6,3)}
def mark(timings,k,f):
    t=now()
    try: return f()
    finally:timings.setdefault(k,[]).append(now()-t)
def limit(delta):
    check(0<delta<=LIMIT,"sample gap >100ms or stale")
class Timed:
    def __init__(self,obj,attr,values,key):
        self.obj,self.attr,self.values,self.key=obj,attr,values,key
        self.orig=getattr(obj,attr)
    def install(self):
        def measured(*args):
            return mark(self.values,self.key,lambda:self.orig(*args))
        setattr(self.obj,self.attr,measured)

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

def main(bridge,wddm=False):
    check(sys.platform=="win32" and c.sizeof(c.c_void_p)==8,"Windows x64 only")
    sys.dont_write_bytecode=True
    import psutil
    parent=psutil.Process()
    parent.cpu_affinity([0,1]);check(set(parent.cpu_affinity())=={0,1},"parent affinity")
    a,g,wrg=get_helpers()
    result={"scope":"sleep-bridge" if bridge else "self only","inference":False,
            "model_reads":0,"new_receipt":False,"release_go":False}
    startup={}; timing={}; idle_t={}; errors=[]; gaps=[]; summaries=[]; watchdog=[]
    child=job=mon=adapter=None;assigned=False
    result["wddm"]=wddm;result["cadence"]="deadline 20ms; hard ceiling 100ms; native snapshot"
    done=threading.Event(); threads=[]
    def idle():
        targets_idle(find_targets,psutil.Process)
    def halt():
        if child is None:return
        if not assigned or not job.terminate():child.terminate()
    def abort(msg):
        errors.append(str(msg))
        done.set();halt()
    def heartbeat():
        last=now()
        while not done.wait(.01):
            t=now();watchdog.append(t-last);last=t
            if t-recent>LIMIT or t-t0>5_000_000_000:
                abort("watchdog gap/deadline");return
    def busy_check():
        while not done.wait(.25):
            try:mark(idle_t,"thread_target_snapshot",idle)
            except Exception:abort("thread process enumeration failed");return
    try:
        mark(startup,"target_snapshot",idle)
        check(mark(startup,"available",lambda:psutil.virtual_memory().available)>6*G,"low RAM")
        mon=mark(startup,"PDH_init_includes_350ms_warmup",a.PhysicalDisk)
        if wddm:
            adapter=mark(startup,"KMT_open",g.Adapter)
            dll=c.WinDLL("pdh")
            add=a.fn(dll,"PdhAddEnglishCounterW",c.c_uint32,c.c_void_p,c.c_wchar_p,c.c_size_t,c.POINTER(c.c_void_p))
            for field in ("Dedicated","Shared"):
                handle=c.c_void_p()
                path=rf"\GPU Adapter Memory(luid_0x00000000_0x00010EE9_phys_0)\{field} Usage"
                check(add(mon.q,path,0,c.byref(handle))==0,"PDH GPU init")
                mon.handles.append(handle)
            check(mon.collect(mon.q)==0,"PDH GPU warmup");time.sleep(.35)
            def full_rate():
                check(mon.collect(mon.q)==0,"PDH collect")
                vals=[]
                class V(c.Structure):_fields_=[("status",c.c_uint32),("value",c.c_longlong)]
                for h in mon.handles:
                    v=V()
                    check(mon.value(h,0x400,None,c.byref(v))==0 and v.status in (0,1) and v.value>=0,"PDH counter")
                    vals.append(v.value)
                check(vals[2]>0 and vals[2]<=15*G//2,"adapter dedicated")
                if not gpu_base:
                    check(vals[2]<=2*G,"adapter busy");gpu_base.extend(vals[2:])
                check(vals[2]-gpu_base[0]<=6*G,"adapter increase")
                gpu_delta[0]=max(0,vals[3]-gpu_base[1])
                return vals[0]+vals[1]
            gpu_base=[];gpu_delta=[0]
            mon.rate=full_rate
        base=mark(startup,"cache",wrg.system_cache_bytes)
        check(base>0 and mark(startup,"PDH_baseline",mon.rate)<=100_000_000,"baseline disk/cache")
        Timed(mon,"collect",timing,"PDH_collect").install()
        Timed(mon,"value",timing,"PDH_counter").install()
        if bridge:
            job=mark(startup,"job",lambda:wrg.WinJob(G//2));check(job.handle,"job failed")
            cmd=[sys.executable,"-I","-B","-S","-c","import time;time.sleep(6)"]
            with open(os.devnull,"w") as nul:
                child=mark(startup,"create_suspended",lambda:wrg.WinSuspendedProcess(cmd,str(OUT),nul,nul))
            assigned=mark(startup,"assign_job",lambda:job.assign_handle(child._process_handle))
            check(assigned,"job assignment")
            proc=psutil.Process(child.pid);proc.cpu_affinity([0,1])
            check(set(proc.cpu_affinity())=={0,1},"child affinity")
        else:proc=parent
        mark(startup,"target_snapshot",idle)
        t0=recent=now()
        for func in (heartbeat,busy_check):
            th=threading.Thread(target=func,daemon=True);mark(timing,"thread_start",th.start);threads.append(th)
        previous_start=None
        for i in range(65):
            if i:
                ns=wait_ns(previous_start,now())
                timing.setdefault("wait_requested",[]).append(ns)
                if ns:mark(timing,"wait_actual",lambda:done.wait(ns/1e9))
                else:timing.setdefault("wait_actual",[]).append(0)
                if done.is_set():break
            previous_start=now()
            if child is not None:check(mark(timing,"poll",child.poll) is None,"sleeper exited")
            bps=mark(timing,"PDH_total",mon.rate)
            check(type(bps) is int and 0<=bps<=1_400_000_000,"physical disk threshold")
            mi=mark(timing,"child_RSS" if bridge else "self_RSS",proc.memory_info)
            cache=mark(timing,"cache",wrg.system_cache_bytes)
            rss=mark(timing,"parent_RSS",parent.memory_info).rss
            avail=mark(timing,"available",lambda:psutil.virtual_memory().available)
            peak=g.peak(mi,"peak_rss","peak_wset")
            check(cache>0 and peak>0 and 0<g.peak(mi,"peak_vms","peak_pagefile")<=G//2,"invalid process/cache counters")
            proxy=peak+(rss if bridge else 0)+max(0,cache-base)
            if wddm:
                handle=child._process_handle if bridge else c.c_void_p(-1).value
                local=mark(timing,"KMT_local",lambda:adapter.usage(handle,0))
                host=mark(timing,"KMT_nonlocal",lambda:adapter.usage(handle,1))
                check(type(local) is int and 0<=local<=6*G and type(host) is int and host>=0,"WDDM metrics")
                proxy+=max(host,gpu_delta[0])
            check(proxy<=G and avail>5*G,"RAM budget")
            end=now();gap=end-recent;gaps.append(gap)
            costs=sum(timing[k][-1] for k in ("poll","PDH_total","child_RSS","self_RSS","cache","parent_RSS","available","KMT_local","KMT_nonlocal") if k in timing)
            waiting=timing["wait_actual"][-1] if i else 0
            before=sum(timing.get("thread_start",[])) if not i else (timing["resume"][-1] if bridge and i==1 else 0)
            timing.setdefault("sensor_calls",[]).append(costs)
            timing.setdefault("outside_calls",[]).append(max(0,gap-costs-waiting-before))
            if i:timing.setdefault("wait_excess",[]).append(max(0,waiting-ns))
            summaries.append(dict(index=i,gap_ms=round(gap/1e6,3),sensor_ms=round(costs/1e6,3),
                         waiting_ms=round(waiting/1e6,3),before_ms=round(before/1e6,3)))
            limit(gap);recent=end
            check(not done.is_set(),"watchdog stopped")
            if bridge and not i:mark(timing,"resume",child.resume)
        check(len(gaps)==65,"incomplete observation")
        limit(now()-recent)
    except Exception as e:abort(type(e).__name__+": "+str(e))
    finally:
        done.set()
        if child is not None:
            if child.poll() is None:halt()
            child.wait(timeout=2)
            if child.poll() is None:child.terminate(); child.wait(timeout=1)
            if child.poll() is None:errors.append("sleeper stop unconfirmed")
            result["sleeper_stopped"]=child.poll() is not None
        for th in threads:
            th.join(timeout=3)
            if th.is_alive():errors.append("thread did not stop")
        if job and job.handle:
            if not job._k32.CloseHandle(job.handle):errors.append("job close failed")
            job.handle=None
        if child and not any(th.is_alive() for th in threads):child.close_handles()
        if adapter:
            try:adapter.close()
            except Exception:errors.append("KMT close")
        if mon:
            try:mon.close()
            except Exception:errors.append("PDH close")
        if watchdog:timing["heartbeat_period"]=watchdog
        if gaps:timing["sample_gap"]=gaps
        result.update(status="TELEMETRY_ONLY_OK" if not errors else "BLOCKED",errors=errors,
          setup={k:statistics(v) for k,v in startup.items() if v},
          loop={k:statistics(v) for k,v in {**timing,**idle_t}.items() if v},
          worst_samples=sorted(summaries,key=lambda x:-x["gap_ms"])[:3],samples=len(gaps),
          wall_seconds=round((now()-t0)/1e9,3) if "t0" in locals() else None)
        print(json.dumps(result),flush=True)
    return int(bool(errors))
if __name__=="__main__":
    check(set(sys.argv[1:])<={"--bridge","--wddm"},"expected --bridge and/or --wddm")
    sys.exit(main("--bridge" in sys.argv,"--wddm" in sys.argv))
