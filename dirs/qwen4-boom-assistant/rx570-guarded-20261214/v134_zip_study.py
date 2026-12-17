"""One explicitly requested 22 MB ZIP read; no model, no inference, no GGUF receipt."""
import ctypes as c, ctypes.wintypes as w, hashlib, json, os, sys, time, threading
import types, shutil, math
from pathlib import Path
OUT=Path(__file__).resolve().parent
PROBE_SHA="205cca449f15c22986ffdfbdad4e51dbe9b9cfb3dfbe3f463fe848cb1abfcdfb"
G=2**30
BLOCK=4*1024**2
BPS=320_000_000
TIMEOUT=8.0
def need(ok,name):
    if not ok: raise RuntimeError(name)
def helpers():
    path=OUT/"telemetry_probe_v2.py"
    src=path.read_bytes().replace(b"\r\n",b"\n")
    if not src.endswith(b"\n"):src+=b"\n"
    need(hashlib.sha256(src).hexdigest()==PROBE_SHA,"unexpected probe source")
    t=types.ModuleType("probe");t.__file__=str(path)
    exec(compile(src,str(path),"exec"),t.__dict__)
    a,g,wrg=t.get_helpers()
    return t,a,g,wrg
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
def account(m,now,bps,proxy,available):
    gap=now-m["last"]
    need(0<gap<=.100 and now-m["start"]<TIMEOUT,"stale sampling or hard deadline")
    need(type(bps) is int and 0<=bps<=1_400_000_000,"physical disk threshold")
    need(type(proxy) is int and 0<proxy<=G and available>5*G,"DIO RAM guard")
    m.update(last=now,max_gap_seconds=max(gap,m["max_gap_seconds"]),
             peak_disk_Bps=max(bps,m["peak_disk_Bps"]),peak_proxy_bytes=max(proxy,m["peak_proxy_bytes"]))
def main():
    if not sys.argv[1:]:print("No work: --study required");return 0
    need(sys.platform=="win32" and c.sizeof(c.c_void_p)==8,"Windows x64 only")
    import psutil
    parent=psutil.Process();parent.cpu_affinity([0,1])
    need(set(parent.cpu_affinity())=={0,1},"affinity")
    t,a,g,mod=helpers()
    target=zip_view(g)
    if sys.argv[1:]==["--worker"]:
        need(os.environ.pop("V134_HASH_PARENT","")==str(os.getppid()),"no supervisor")
        time.sleep(.15)
        begin=time.perf_counter(); result=a.do_hash(target); end=time.perf_counter()
        need(result["sha256"]==g.ZIP_SHA,"ZIP digest mismatch")
        print(json.dumps(dict(result,begin=begin,end=end)),flush=True)
        time.sleep(.35);return 0
    need(sys.argv[1:]==["--study"],"unsupported invocation")
    samples=[]
    def idle():
        need(shutil.disk_usage(OUT).free>=40*G,"low disk space")
        t.targets_idle(t.find_targets,psutil.Process)
    idle()
    need(psutil.virtual_memory().available>6*G,"low RAM")
    ident=target.identity()
    monitor=a.PhysicalDisk()
    base=mod.system_cache_bytes()
    need(base>0 and monitor.rate()<=100_000_000,"busy or no cache telemetry")
    job=mod.WinJob(G//2)
    need(job.handle,"job unavailable")
    run=OUT/"zip-study"; run.mkdir(exist_ok=False)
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
                p0=time.perf_counter()
                bps=monitor.rate(); pdh=time.perf_counter()-p0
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
                end=time.perf_counter()
                samples.append((end,end-m["last"],pdh))
                account(m,end,bps,proxy,available)
            previous=time.perf_counter_ns()
            sample();need(not errors,"no safe sample")
            child.resume()
            while not errors:
                ns=t.wait_ns(previous,time.perf_counter_ns())
                if ns and done.wait(ns/1e9):break
                previous=time.perf_counter_ns()
                if child.poll() is not None:break
                sample()
            need(child.poll()==0 and not errors,"hash worker failed: "+str(errors))
            # Include the observed final interval, even if the child already exited.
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
    need(result.get("identity")==ident==target.identity(),"changed ZIP")
    metrics=summarize(result,samples,g.ZIP_SHA)
    need(m["peak_disk_Bps"]>0,"physical disk not observed")
    print(json.dumps(dict(status="ZIP_STUDY_ONLY",model_reads=0,bytes=result["bytes"],samples=len(samples),
          max_gap_seconds=m["max_gap_seconds"],peak_disk_Bps=m["peak_disk_Bps"],peak_proxy_bytes=m["peak_proxy_bytes"],
          timings=metrics,release_go=False)));return 0
if __name__=="__main__":sys.exit(main())
