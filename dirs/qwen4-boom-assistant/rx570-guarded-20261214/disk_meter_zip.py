"""One bounded runtime ZIP read, not a model or Vulkan loader reproduction.
The meter compares formats from the SAME PDH provider; process counters are
separate logical I/O, not physical attribution and not complete paging traffic.
No arguments: no work. --study is independent and writes a new diagnostic only.
"""
import ctypes as c, hashlib, json, os, sys, time, threading, types, shutil, math
from pathlib import Path
OUT=Path(__file__).resolve().parent
VK_SHA="ea4b16429906bd307802e61aeb870e5ce66bcc68b07166bfeb21b2ef0464bb07"
G=2**30
P=c.c_void_p
U=c.c_uint32
I=c.c_int32
Q=c.c_int64
CAP=1_400_000_000
TIMEOUT=8.
BPS=320_000_000
BLOCK=4*1024**2
BULK=0x10410500
def need(ok,msg):
    if not ok:raise RuntimeError(msg)
def helpers():
    p=OUT/"vulkan_cli_probe.py"
    src=p.read_bytes().replace(b"\r\n",b"\n")
    if not src.endswith(b"\n"):src+=b"\n"
    need(hashlib.sha256(src).hexdigest()==VK_SHA,"unreviewed helpers")
    vk=types.ModuleType("vkbar");vk.__file__=str(p)
    exec(compile(src,str(p),"exec"),vk.__dict__)
    a,g,wrg=vk.helpers()
    return vk,a,g,wrg
def zip_view(g):
    path=g.RUNTIME.parent/"runtime.zip"
    def identity():
        s=path.stat()
        need(s.st_ino>0 and s.st_size==22_226_537,"unexpected ZIP")
        return dict(dev=s.st_dev,ino=s.st_ino,size=s.st_size,mtime_ns=s.st_mtime_ns)
    return types.SimpleNamespace(MODEL=path,identity=identity)
def summarize(result,rows,expected_digest):
    need(result.get("sha256")==expected_digest,"unexpected ZIP")
    n=22_226_537
    need(result.get("bytes")==n and result.get("issued_bytes")==((n+4095)//4096)*4096
         and result.get("read_calls")==6,"wrong DIO amount")
    start=result["begin"];end=result["end"]
    need(rows[0][0]<start<end<rows[-1][0] and end-start>=5*BLOCK/BPS,"invalid study time")
    during=[r for r in rows if start<=r[0]<=end]
    after=[r for r in rows if end<r[0]]
    need(during and len(after)>=2,"missing study data")
    return dict(observed_ms=round((end-start)*1000,3),during=len(during),after=len(after),
              first_post_ms=round((after[0][0]-end)*1000,3),
              peak_during_gap_ms=round(max(r[1] for r in during)*1000,3),
              peak_post_gap_ms=round(max(r[1] for r in after)*1000,3),
              peak_post_pdh_ms=round(max(r[2] for r in after)*1000,3))

class Raw(c.Structure):
    _fields_=[("status",U),("lo",U),("hi",U),("first",Q),("second",Q),("multi",U)]
class Formatted(c.Structure):_fields_=[("status",U),("value",Q)]
def valid(v):
    return type(v) is int and v>=0
def check_row(row):
    # Never use an agreement check to discard a high measurement.
    a,b=row["first"],row["repeat"]
    need(len(a)==len(b)==2 and all(valid(x) for x in a+b),"invalid format")
    need(sum(a)<=CAP and sum(b)<=CAP,"formatted threshold exceeded")
    need(a==b,"repeated PDH format disagreement")
    if "delta" in row:
        n=row["recalculated"];ds=row["delta"]
        need(len(ds)==len(n)==2 and all(valid(x) for x in n),"invalid recalculation")
        need(sum(n)<=CAP,"recalculated threshold exceeded")
        need(n==a,"PDH raw and formatted disagreement")
        total=0
        for j,(count,ticks,freq,stamp) in enumerate(ds):
            need(valid(count) and valid(freq) and freq>0 and valid(ticks) and ticks>0 and stamp>0,
                 "nonmonotone raw clock or byte counter")
            direct=count*freq
            total+=(direct+ticks-1)//ticks
            need(abs(a[j]*ticks-direct)<=ticks,"PDH type/clock scaling disagreement")
        need(total<=CAP,"raw rate threshold exceeded")
    need(0<row["gpu"]<=4*G and valid(row["shared"]),"adapter counter")
class Meter:
    def __init__(self,vk,a,mon):
        need(c.sizeof(Raw)==40 and Raw.first.offset==16 and Raw.second.offset==24 and Raw.multi.offset==32
             and c.sizeof(Formatted)==16 and Formatted.value.offset==8,"PDH x64 ABI")
        self.mon=mon;self.prev=None;self.childprev=None;self.rows=[];self.last=None
        dll=c.WinDLL("pdh",winmode=0x800)
        fn=vk.fn
        self.raw=fn(dll,"PdhGetRawCounterValue",I,P,c.POINTER(U),c.POINTER(Raw))
        self.calc=fn(dll,"PdhCalculateCounterFromRawValue",I,P,U,c.POINTER(Raw),c.POINTER(Raw),c.POINTER(Formatted))
        freq=fn(dll,"PdhGetCounterTimeBase",I,P,c.POINTER(Q))
        self.io=fn(vk.kernel(),"GetProcessIoCounters",I,P,P)
        self.rates=vk.disk_gpu(mon,a)
        self.freq=[]
        for h in mon.handles[:2]:
            hz=Q()
            need(freq(h,c.byref(hz))==0 and hz.value>0,"invalid timebase")
            self.freq.append(hz.value)
        # Intercept nothing outside this diagnostic's private Python object. Retain
        # the individual original PDH values from vk.disk_gpu's R,W,D,S collection.
        self.format=mon.value;self.first=[]
        def record(h,fmt,typ,v):
            rc=self.format(h,fmt,typ,v)
            self.first.append((int(rc),v._obj.status,v._obj.value))
            return rc
        mon.value=record
    def measure(self,handle=None):
        row={"first":[],"repeat":[]};self.rows.append(row);self.first=[]
        now=time.perf_counter()
        if self.last is not None:row["qpc_delta_ms"]=round((now-self.last)*1000,4)
        self.last=now
        try:bps,gpu,shared=self.rates()
        finally:
            row["first"]=[e[2] for e in self.first[:2]]
            row["first_status"]=[list(e[:2]) for e in self.first[:2]]
        row.update(gpu=gpu,shared=shared)
        need(len(self.first)==4 and bps==sum(row["first"]),"missing initial format")
        row["repeat_status"]=[]
        for h in self.mon.handles[:2]:
            v=Formatted();rc=self.format(h,0x400,None,c.byref(v))
            row["repeat_status"].append([int(rc),v.status])
            row["repeat"].append(v.value)
            need(rc==0 and v.status in (0,1) and v.value>=0,"invalid repeated format")
        # No additional sample or slow I/O before checking a known excess.
        check_row(row)
        fresh=[];delta=[];rates=[];row["raw_status"]=[];row["computed_status"]=[]
        for j,h in enumerate(self.mon.handles[:2]):
            val=Raw();typ=U()
            rc=self.raw(h,c.byref(typ),c.byref(val))
            row["raw_status"].append([int(rc),val.status,typ.value])
            need(rc==0 and val.status in (0,1) and typ.value==BULK and
                 val.first>=0 and val.second>0,"PDH raw status/type")
            fresh.append(val)
            if self.prev is not None:
                old=self.prev[j]
                delta.append([val.first-old.first,val.second-old.second,self.freq[j],
                              ((val.hi<<32)|val.lo)-((old.hi<<32)|old.lo)])
                fmt=Formatted()
                # Microsoft specifies rawValue2 is the *older* value.
                rc=self.calc(h,0x400,c.byref(val),c.byref(old),c.byref(fmt))
                row["computed_status"].append([int(rc),fmt.status])
                need(rc==0 and fmt.status in (0,1) and fmt.value>=0,"PDH raw calculation")
                rates.append(fmt.value)
        if self.prev is not None:row.update(delta=delta,recalculated=rates)
        check_row(row)
        self.prev=fresh
        if handle is not None:
            data=(c.c_uint64*6)()
            need(self.io(handle,c.byref(data)),"worker I/O counters")
            totals=(data[3],data[4])
            if self.childprev is not None:
                diff=[n-p for p,n in zip(self.childprev,totals)]
                row["child_delta"]=diff
                need(all(valid(x) for x in diff),"worker I/O went backward")
            self.childprev=totals
        return bps,gpu,shared
def main():
    if not sys.argv[1:]:print("No work: explicit --study only");return 0
    need(sys.platform=="win32" and c.sizeof(P)==8 and sys.version_info>=(3,11),"Windows x64 Python >=3.11")
    import psutil
    vk,a,g,wrg=helpers()
    need(a.BLOCK==BLOCK and a.BPS==BPS,"wrong pacing")
    parent=psutil.Process();cores=a.topology()
    target=zip_view(g)
    if sys.argv[1:]==["--worker"]:
        need(os.environ.pop("V134_ZIP_PARENT","")==str(os.getppid()),"no supervisor")
        cpu=tuple(sorted(parent.cpu_affinity()))
        need(cpu in cores and list(cpu)==json.loads(os.environ.pop("V134_ZIP_CPU","[]")),"worker CPU mismatch")
        time.sleep(.15)
        begin=time.perf_counter(); result=a.do_hash(target); end=time.perf_counter()
        need(result["sha256"]==g.ZIP_SHA,"ZIP mismatch")
        print(json.dumps(dict(result,begin=begin,end=end)),flush=True)
        time.sleep(.35);return 0
    need(sys.argv[1:]==["--study"],"unsupported invocation")
    plan=a.plan(cores,set(parent.cpu_affinity()));a.restrict(parent,plan["monitor"])
    def idle():
        need(shutil.disk_usage(OUT).free>=40*G,"low disk space")
        g.targets_idle(g.find_targets,psutil.Process)
    idle();need(psutil.virtual_memory().available>6*G,"low RAM")
    ident=target.identity()
    run=OUT/"disk-meter-zip-only"
    need(not run.exists(),"existing diagnostic")
    job=monitor=meter=child=rp=None;assigned=False
    errors=[];samples=[];done=threading.Event();threads=[]
    detail=dict(status="BLOCKED",model_reads=0,inference=False,release_go=False,plan=plan,
                errors=errors,scope="One ZIP only. Same PDH provider; worker logical reads do not attribute physical I/O.")
    def halt():
        if child is None:return
        if not assigned or not job.terminate():child.terminate()
    def abort(msg):
        errors.append(str(msg));done.set();halt()
    def watchdog():
        while not done.is_set():
            time.sleep(.007)
            if done.is_set():return
            why=a.watchdog_error(time.perf_counter(),m,TIMEOUT)
            if why:abort(why);return
    def others():
        while not done.wait(.25):
            try:
                idle()
                need(set(parent.cpu_affinity())==set(plan["monitor"]),"CPU mismatch")
                if child.poll() is None:
                    try:need(set(proc.cpu_affinity())==set(plan["reader"]),"worker CPU mismatch")
                    except psutil.NoSuchProcess:
                        if child.poll() is None:raise
            except Exception:
                if not done.is_set():abort("target or affinity")
                return
    try:
        monitor=a.PhysicalDisk()
        meter=Meter(vk,a,monitor)
        disk0,gpu0,shared0=meter.measure()
        base=wrg.system_cache_bytes()
        need(0<gpu0<=2*G and base>0 and disk0<=100_000_000,"busy or no cache telemetry")
        job=wrg.WinJob(G//2)
        need(job.handle,"job unavailable")
        cmd=[sys.executable,"-I","-B",str(Path(__file__).resolve()),"--worker"]
        rp,wp=os.pipe()
        with os.fdopen(wp,"w") as data,open(os.devnull,"w") as nul:
            os.environ["V134_ZIP_PARENT"]=str(os.getpid());os.environ["V134_ZIP_CPU"]=json.dumps(plan["reader"])
            try:child=wrg.WinSuspendedProcess(cmd,str(OUT),data,nul)
            finally:os.environ.pop("V134_ZIP_PARENT",None);os.environ.pop("V134_ZIP_CPU",None)
        assigned=job.assign_handle(child._process_handle);need(assigned,"job assignment")
        proc=psutil.Process(child.pid);a.restrict(proc,plan["reader"])
        idle()
        # Separate the baseline sample from the first child observation.
        time.sleep(.025)
        t0=time.perf_counter()
        m=dict(start=t0,last=t0,max_gap_seconds=0,peak_disk_Bps=0,peak_proxy_bytes=0)
        for func in (watchdog,others):
            th=threading.Thread(target=func,daemon=True); th.start();threads.append(th)
        last_peak=0
        def sample(tail=False):
            nonlocal last_peak
            p0=time.perf_counter()
            bps,gpu,shared=meter.measure(None if tail else child._process_handle)
            pdh=time.perf_counter()-p0
            need(gpu-gpu0<=G,"dedicated excess")
            if not tail:
                try:
                    mem=proc.memory_info()
                    peak=g.peak(mem,"peak_rss","peak_wset")
                    need(peak>0 and 0<g.peak(mem,"peak_vms","peak_pagefile")<=G//2,"invalid child memory")
                    last_peak=max(last_peak,peak)
                except psutil.NoSuchProcess:
                    if child.poll() is None:raise
            need(last_peak>0,"missing prior peak")
            cache=wrg.system_cache_bytes()
            need(cache>0,"missing cache counter")
            proxy=last_peak+parent.memory_info().rss+max(0,cache-base)+shared
            available=psutil.virtual_memory().available
            end=time.perf_counter()
            samples.append((end,end-m["last"],pdh))
            need(end-t0<TIMEOUT,"time limit")
            a.account(m,end,bps,proxy,available)
        previous=time.perf_counter_ns()
        sample();need(not errors,"no safe sample")
        child.resume()
        while not errors:
            ns=g.wait_ns(previous,time.perf_counter_ns())
            if ns:time.sleep(ns/1e9)
            if done.is_set():break
            previous=time.perf_counter_ns()
            if child.poll() is not None:break
            sample()
        need(child.poll()==0 and not errors,"worker failed")
        sample(tail=True)
        need(time.perf_counter()-m["last"]<=.100 and not errors,"unmeasured tail")
        done.set()
        raw=os.read(rp,4096)
        need(raw and len(raw)<4096,"worker missing/oversize")
        result=json.loads(raw)
        need(result.get("identity")==ident==target.identity(),"changed ZIP")
        metrics=summarize(result,samples,g.ZIP_SHA)
        rows=meter.rows[1:]
        observed=sum(row["delta"][0][0] for row in rows)
        logical=sum(row.get("child_delta",[0,0])[0] for row in rows)
        need(m["peak_disk_Bps"]>0 and observed>0 and logical>=result["bytes"],"insufficient read telemetry")
        detail.update(status="ZIP_METER_ONLY",sha256=result["sha256"],bytes=result["bytes"],samples=len(samples),
            max_gap_ms=round(m["max_gap_seconds"]*1000,4),peak_disk_Bps=m["peak_disk_Bps"],
            peak_proxy_bytes=m["peak_proxy_bytes"],timings=metrics,
            repeated_equal=len(rows),calculated_equal=len(rows),delta_read_E=observed,child_logical_read=logical,
            busiest=max(rows,key=lambda r:sum(r["first"])))
    except Exception as e:abort(str(e) if type(e) is RuntimeError else type(e).__name__)
    finally:
        done.set()
        if child is not None:
            if child.poll() is None:halt()
            child.wait(timeout=2)
            if child.poll() is None:child.terminate();child.wait(timeout=1)
            if child.poll() is None:errors.append("stop not confirmed")
            detail.update(child_stopped=child.poll() is not None,child_exit=child.poll())
        for th in threads:
            th.join(timeout=3)
            if th.is_alive():errors.append("thread did not stop")
        if job and job.handle:
            if not job._k32.CloseHandle(job.handle):errors.append("job close failed")
            job.handle=None
        if child and not any(th.is_alive() for th in threads):child.close_handles()
        if rp is not None:os.close(rp)
        if monitor:monitor.close()
        if errors:
            detail["status"]="BLOCKED"
            if meter and meter.rows:detail["last_attempt"]=meter.rows[-1]
        print(json.dumps(detail),flush=True)
        # No diagnostic disk writes until after confirmed worker exit.
        if detail.get("child_stopped") is True and not any(th.is_alive() for th in threads):
            run.mkdir(exist_ok=False)
            with (run/"summary.json").open("x") as f:json.dump(detail,f,indent=2)
            with (run/"rows.json").open("x") as f:json.dump(meter.rows,f)
    return int(bool(errors))
if __name__=="__main__":sys.exit(main())
