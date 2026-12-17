"""V13.4 fallback text-only boot measurement, no generation. Explicit --startup only.
Requires exact reviewed siblings and three prior, separate successful diagnostics.
Never treats pre-context unavailability as a numeric GPU sample. Before handoff, the
GGUF is held via exclusive Win32 share exclusion and the CLI is stopped by an empty
local parser rendezvous. The ordinary runtime binary is never modified.
"""
import ctypes as c, hashlib, http.client, json, math, os, secrets, shutil, socket
import sys, threading, time, types
from pathlib import Path
OUT=Path(__file__).resolve().parent
VK_SHA="ea4b16429906bd307802e61aeb870e5ce66bcc68b07166bfeb21b2ef0464bb07"
G=2**30
P=c.c_void_p
U=c.c_uint32
I=c.c_int32
SIZE=19_147_716_088
LABEL="v134-lazy-locked-ctx512-cache1024"
PORT=19058
HOST="127.0.0.1"
def need(ok,msg):
    if not ok:raise RuntimeError(msg)
def helpers():
    p=OUT/"vulkan_cli_probe.py"
    src=p.read_bytes().replace(b"\r\n",b"\n")
    if not src.endswith(b"\n"):src+=b"\n"
    need(hashlib.sha256(src).hexdigest()==VK_SHA,"unreviewed barrier code")
    vk=types.ModuleType("vkbar");vk.__file__=str(p)
    exec(compile(src,str(p),"exec"),vk.__dict__)
    a,g,wrg=vk.helpers()
    gate=g.load_module("guard_gate",OUT/"guard_gate.py",g.EXPECTED_GATE)
    return vk,a,g,wrg,gate.WatchdogGate
def raw(path,limit):
    with path.open("rb") as f:buf=f.read(limit+1)
    need(0<len(buf)<=limit,"empty or excessive evidence")
    return buf
def obj(path,limit=32768):
    def unique(kvs):
        d=dict(kvs);need(len(d)==len(kvs),"duplicate receipt key");return d
    def deny(_):raise RuntimeError("nonfinite receipt value")
    v=json.loads(raw(path,limit),object_pairs_hook=unique,parse_constant=deny)
    need(type(v) is dict,"missing JSON object")
    return v
def number(x,lo,hi):
    return type(x) in (float,int) and math.isfinite(x) and lo<=x<=hi
def integer(x,lo,hi):
    return type(x) is int and lo<=x<=hi
def earlier(g,plan,read=obj):
    v=read(OUT/"vk-cli-no-model"/"summary.json")
    cal=read(OUT/"checked-hash-v3-calibrate-full"/"summary.json")
    att=read(OUT/"checked-hash-v3-attest"/"summary.json")
    receipt=read(OUT/"attestation.json")
    for d in (v,cal,att):
        need(d["plan"]==plan and d["errors"]==[] and d["release_go"] is False and
             d["inference"] is False and integer(d["child_exit"],0,0) and
             integer(d["peak_disk_Bps"],0,1_400_000_000),"prior diagnostic mismatch")
    need(v["status"]=="CLI_VULKAN_BARRIER_ONLY" and v["probe_stopped"] is True and
         v["server_mode"] is False and integer(v["model_reads"],0,0) and
         v["fixture_access_test"] is True and v["identified_only_vulkan0_rx570"] is True and
         integer(v["valid_while_held"],5,1000) and number(v["max_gap_ms"],.0001,100) and
         integer(v["peak_host_proxy"],1,2*G) and integer(v["peak_adapter_total"],1,4*G) and
         len(v["last_kmt_created_then_opened"])==4 and
         all(integer(n,1,G) for n in v["last_kmt_created_then_opened"]),"missing Vulkan proof")
    for d,mode,status in ((cal,"calibrate-full","CALIBRATION_ONLY"),(att,"attest","HASH_MATCH_ONLY")):
        need(d["status"]==status and d["mode"]==mode and d["child_stopped"] is True and
             number(d["max_ms"],.0001,100) and integer(d["count"],590,10000) and
             integer(d["peak_proxy_bytes"],1,G) and number(d["elapsed_s"],59.82,150) and
             integer(d["chunks"],4566,4566) and d["trip"] is None,"previous timing/attestation failed")
    need(integer(cal["model_reads"],0,0) and cal["synthetic_bytes"]==SIZE and
         att["sha256"]==g.MODEL_SHA and att["peak_proxy_bytes"]==receipt["peak_proxy_bytes"] and
         att["peak_disk_Bps"]==receipt["peak_disk_Bps"] and att["elapsed_s"]==receipt["elapsed_s"] and
         att["max_ms"]==round(receipt["max_gap_seconds"]*1000,4),"receipt mismatch")
    expected=g.verify_attestation(receipt,time.time_ns())
    need(set(expected)=={"dev","ino","size","mtime_ns"} and
         all(type(x) is int and x>0 for x in receipt["identity"].values()),"invalid file identifiers")
    return receipt,expected
def compare_id(words,idbytes,vol,expected):
    need(len(words)==13 and len(idbytes)==24 and words[7]==vol and not words[0]&0x400,"wrong filesystem or reparse")
    size=(words[8]<<32)|words[9]
    mtime_ns=(((words[6]<<32)|words[5])-116444736000000000)*100
    legacy=(words[7],(words[11]<<32)|words[12])
    full=(int.from_bytes(idbytes[:8],"little"),int.from_bytes(idbytes[8:],"little"))
    need(expected["size"]==size==SIZE and mtime_ns==expected["mtime_ns"] and
         (expected["dev"],expected["ino"]) in (legacy,full),"volume/file/size/mtime changed")
def verify_handle(vk,h,expected):
    # BY_HANDLE_FILE_INFORMATION + FileIdInfo, CPython 3.11 legacy and >=3.12 128-bit IDs.
    k=vk.kernel();fn=vk.fn
    volume=fn(k,"GetVolumeInformationW",I,c.c_wchar_p,P,U,c.POINTER(U),P,P,P,U)
    info=fn(k,"GetFileInformationByHandle",I,P,P)
    ext=fn(k,"GetFileInformationByHandleEx",I,P,I,P,U)
    vol=U();words=(U*13)()
    class FileId(c.Structure):_fields_=[("dev",c.c_uint64),("ino",c.c_ubyte*16)]
    fid=FileId()
    need(h not in vk.INVALID and c.sizeof(fid)==24 and volume("E:\\",None,0,c.byref(vol),None,None,None,0)
         and info(h,c.byref(words)) and ext(h,18,c.byref(fid),24),"file identity API")
    compare_id(words,bytes(fid),vol.value,expected)
class ProtectedModel:
    def __init__(self,vk,g,expected):
        self.vk=vk;self.g=g;self.expected=expected;self.read_handle=None
        p=g.MODEL
        need(p.drive.upper()=="E:" and p.resolve(strict=True)==p and
             not any(x.lstat().st_file_attributes&0x400 for x in [p,*p.parents]),"expected literal E: path")
        self.blocker=vk.ReaderLock(p)
        try:self.prove()
        except BaseException:self.close();raise
    def prove(self):
        self.blocker.prove()
        verify_handle(self.vk,self.blocker.handle,self.expected)
    def allow_reader(self):
        # The parser pipe must stay held. Reopen with read sharing only, rejecting
        # writes/deletes. Fail closed on races: check both handle identity and path.
        self.prove()
        self.blocker.close()
        h=self.blocker.open_file(self.blocker.path,0x80000000,1,None,3,0,None)
        need(h not in self.vk.INVALID,"read keeper denied")
        self.read_handle=h;self.check()
    def check(self):
        verify_handle(self.vk,self.read_handle,self.expected)
        need(self.g.identity()==self.expected,"GGUF path changed")
    def close(self):
        self.blocker.close()
        if self.read_handle is not None:
            self.vk.close_process(self.read_handle);self.read_handle=None
def options(vk,g,pipe,n,run,key):
    paths_out={k:run/k for k in ("loader.json","rate.json","vk.jsonl","stdout.log","stderr.log","report.json")}
    env={"LLAMA_BOOM_IO_MAX_BPS":"800000000","LLAMA_BOOM_IO_STAGE_BYTES":"8388608","LLAMA_BOOM_EXPERT_STREAM_PIPELINE":"1","LLAMA_BOOM_EXPERT_STREAM_PARALLEL_READ":"1","GGML_VK_BATCH_INVARIANT_MM":"1","GGML_VK_FORCE_MUL_MAT_VEC_ID":"1","GGML_VK_FA_FIXED_SPLIT_K":"4","LLAMA_SERVER_SPEC_ADAPTIVE":"0","LLAMA_BOOM_IO_FAIL_CLOSED":"1","LLAMA_BOOM_STREAM_EXPERTS":"1","LLAMA_BOOM_IO_RATE_LEDGER":str(paths_out["rate.json"]),
                       "LLAMA_BOOM_IO_LEDGER":str(paths_out["loader.json"]),
                       "GGML_VK_ALLOC_LEDGER":str(paths_out["vk.jsonl"]),
                       "LLAMA_BOOM_EXPERT_STREAM_STAGE_BYTES":"1048576",
                       "LLAMA_API_KEY":key,"GGML_CPU_REPACK_BATCH_INVARIANT":"1","GGML_CPU_DISABLE_TILED_MM":"1","GGML_CPU_DISABLE_TILED_MMID":"1","GGML_CPU_DISABLE_LLAMAFILE":"1","GGML_CPU_FA_FIXED_SPLIT":"1"}
    cmd=vk.command(g.RUNTIME/"llama-server.exe",pipe.name)[:-1]+["-m",g.MODEL.as_posix(),"--host","127.0.0.1","--port",str(PORT),
         "-c","512","-b","2","-ub","2","-t",str(n),"-tb",str(n),"-ngl","all","--fit","off",
         "--load-mode","dio","--lazy-mode","on","--moe-cache-cpu-share","0.0","--moe-cache-mib","1024",
         "--parallel","1","-ctk","q8_0","-ctv","f16","--no-webui","--no-warmup","--log-verbosity","4"]
    return env,cmd,paths_out
def process_pair(pairs,allow_early):
    need(len(pairs)==2 and all(len(a)==2 for a in pairs),"KMT structure")
    uses=[[],[]]
    for pair in pairs:
        for i,x in enumerate(pair):
            if allow_early and x["code"]=="0xc000000d" and x["usage"] is None:continue
            need(x["code"]=="0x00000000" and integer(x["usage"],0,(6 if i==0 else 2)*G),"KMT invalid or excess")
            uses[i].append(x["usage"])
    # The two handles are sampled sequentially: use the maximum, not the sum.
    return tuple(max(v) if len(v)==2 else None for v in uses)
def charge(v):
    # Entire shared adapter allocation conservatively charged, also during bootstrap.
    need(integer(v["monitor_rss"],1,G),"monitor RAM counter")
    proxy=v["peak_wset"]+v["monitor_rss"]+max(v["shared"],v["proc_shared"] if v["proc_shared"] is not None else v["shared"])+v["positive_cache"]
    need(0<proxy<=2*G,"host proxy over limit")
    v["host_proxy"]=proxy
def listeners(proc):
    get=proc.net_connections if hasattr(proc,"net_connections") else proc.connections
    rows=get(kind="inet")
    found=[]
    for x in rows:
        if x.status=="LISTEN":found.append(tuple(x.laddr))
        if x.raddr:need(x.raddr[0]==HOST,"unexpected remote endpoint")
    need(not found or found==[(HOST,PORT)],"unapproved listener")
    return bool(found)
def health():
    conn=http.client.HTTPConnection(HOST,PORT,timeout=.25)
    try:
        conn.request("GET","/health")
        response=conn.getresponse()
        return response.status==200 and json.loads(response.read(4096)).get("status")=="ok"
    except (OSError,http.client.HTTPException):return False
    finally:conn.close()
def evidence(g,run,rows):
    log=raw(run/"stderr.log",4*1024**2).decode("utf-8","replace")
    rate=obj(run/"rate.json",262144);ld=obj(run/"loader.json",1048576)
    alloc=[json.loads(line) for line in raw(run/"vk.jsonl",4*1024**2).splitlines()]
    return g.verify_evidence(log,ld,rate,rows,alloc)
def main():
    if not sys.argv[1:]:print("No work: explicit --validate or --startup required");return 0
    need(sys.argv[1:] in (["--validate"],["--startup"]) and sys.platform=="win32" and
         c.sizeof(P)==8 and sys.version_info>=(3,11),"expected Windows x64 --validate or --startup")
    import psutil
    vk,a,g,wrg,WatchdogGate=helpers()
    parent=psutil.Process();plan=a.plan(a.topology(),set(parent.cpu_affinity()))
    a.restrict(parent,plan["monitor"])
    def idle(own=None):
        need(shutil.disk_usage(OUT).free>=40*G,"low disk space")
        g.targets_idle(g.find_targets,psutil.Process,own)
    idle();need(psutil.virtual_memory().available>6*G,"low RAM")
    att,expected=earlier(g,plan)
    if sys.argv[1:]==["--validate"]:
        print(json.dumps({"receipts":"consistent","plan":plan,"model_payload_reads":0,"launched":False}));return 0
    vk.runtime_only(g)
    run=OUT/LABEL;run.mkdir(exist_ok=False)
    config=vk.ChildConfig(run)
    report=dict(generation=False,release_go=False,plan=plan,model_sha=g.MODEL_SHA,attested_ns=att["end_ns"],
                host=HOST,port=PORT,profile="ctx512-cache1024-text-only-no-warmup",status="BLOCKED",
                scope="Sampled boot diagnostic, not continuous bounds or quality/speed proof. No generation.")
    job=child=monitor=kmt=ph=lock=pipe=None;assigned=False
    errors=[];samples=[];threads=[];done=threading.Event();released=threading.Event()
    auth=vk.Attribution();ready=[];hist=None;confirmed=False
    def halt():
        if child is None:return
        if not assigned or not job.terminate():child.terminate()
    def abort(msg):
        if hist is not None:hist.trip()
        errors.append(str(msg));done.set();halt()
    def elapsed():return time.perf_counter()-start
    def watchdog():
        previous=start
        try:
            while not done.is_set():
                time.sleep(.007)
                if done.is_set():return
                now=time.perf_counter()
                hist.max_heartbeat=max(hist.max_heartbeat,now-previous);previous=now
                gate.heartbeat(now-start)
                need(now-start<28,"startup deadline")
        except Exception as e:abort(str(e) if type(e) is RuntimeError else "watchdog failure")
    def others():
        while not done.wait(.20):
            try:
                begin=time.perf_counter();idle(child.pid)
                hist.max_targets=max(hist.max_targets,time.perf_counter()-begin)
                need(set(parent.cpu_affinity())==set(plan["monitor"]),"monitor CPU")
                try:need(set(proc.cpu_affinity())==set(plan["reader"]),"reader CPU")
                except psutil.NoSuchProcess:
                    if not confirmed or child.poll() is None:raise
            except Exception:
                if not done.is_set():abort("target or affinity")
                return
    def healthcheck():
        try:
            while not done.wait(.08):
                if not released.is_set():continue
                if listeners(proc) and not done.is_set() and health():
                    need(listeners(proc),"listener disappeared")
                    ready.append(elapsed());return
        except Exception:
            if not done.is_set():abort("listener or health failure")
    def counters():
        bps,gpu,shared=rates()
        # disk_gpu returns aggregate R+W only. Recover individual values from the same
        # PDH sample, no second PdhCollectQueryData call, cross-check the sum.
        pair=[]
        for h in monitor.handles[:2]:
            v=a.V()
            need(monitor.value(h,0x400,None,c.byref(v))==0 and v.status in (0,1) and v.value>=0,"PDH value")
            pair.append(v.value)
        need(pair[0]+pair[1]==bps and bps<=1_400_000_000,"physical disk threshold")
        return dict(read=pair[0],write=pair[1],gpu=gpu,shared=shared)
    try:
        # No user process is stopped or modified; no non-loopback socket.
        with socket.socket() as test:
            test.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
            test.bind((HOST,PORT))
        monitor=a.PhysicalDisk()
        rates=vk.disk_gpu(monitor,a)
        base=counters();base["cache"]=wrg.system_cache_bytes()
        gate=WatchdogGate(base);report["base"]=base
        kmt=g.Adapter();job=wrg.WinJob(11*G//2)
        need(job.handle,"job unavailable")
        pipe=vk.LocalPipe()
        lock=ProtectedModel(vk,g,expected)
        env,cmd,paths=options(vk,g,pipe,len(plan["reader"]),run,secrets.token_urlsafe(24))
        with config,paths["stdout.log"].open("x") as so,paths["stderr.log"].open("x") as se:
            os.environ.update(env)
            try:child=wrg.WinSuspendedProcess(cmd,str(run),so,se)
            finally:
                for k in env:os.environ.pop(k,None)
                env.clear()
        assigned=job.assign_handle(child._process_handle);need(assigned,"job assignment")
        ph=vk.open_process(child.pid);proc=psutil.Process(child.pid);a.restrict(proc,plan["reader"])
        idle(child.pid);need(not pipe.ready(child.pid),"premature connection")
        need(psutil.virtual_memory().available>6*G,"insufficient available RAM")
        start=time.perf_counter();hist=a.Timing(start)
        for f in (watchdog,others,healthcheck):
            th=threading.Thread(target=f,daemon=True);th.start();threads.append(th)
        prev=None
        while not done.is_set():
            if prev is not None:
                hist.mark("wait");ns=g.wait_ns(prev,time.perf_counter_ns())
                if ns:time.sleep(ns/1e9)
            if done.is_set():break
            prev=time.perf_counter_ns()
            hist.mark("poll");need(child.poll() is None,"child exited")
            hist.mark("pdh");v=counters()
            hist.mark("memory");mi=proc.memory_info()
            v.update(rss=mi.rss,private=mi.private,peak_wset=g.peak(mi,"peak_rss","peak_wset"),
                     peak_pagefile=g.peak(mi,"peak_vms","peak_pagefile"),monitor_rss=parent.memory_info().rss,
                     available=psutil.virtual_memory().available)
            hist.mark("cache");v["cache"]=wrg.system_cache_bytes()
            v["positive_cache"]=max(0,v["cache"]-base["cache"])
            hist.mark("kmt");live=released.is_set()
            held=not live and pipe.ready(child.pid)
            pairs=[vk.query(kmt,child._process_handle),vk.query(kmt,ph)]
            if not samples:report["pre_resume"]=pairs
            allow=not live and auth.observe(pairs,held,time.perf_counter())
            local,shared=process_pair(pairs,not live and not held and auth.first is None)
            v.update(proc_vram=local,proc_shared=shared,state="loading" if live else "held" if held else "closed")
            if not live:
                need(v["gpu"]<=4*G and v["gpu"]-base["gpu"]<=G,"bootstrap GPU ceiling")
                need(elapsed()<12,"barrier deadline")
            if live or held:need(local>0 and shared>0,"positive process GPU counters missing")
            if local is not None and shared is not None:g.verify_safety(v,base)
            charge(v)
            hist.mark("account");now=time.perf_counter();v["t"]=now-start
            gate.sample(v);samples.append(v)
            hist.accepted(now,v["read"]+v["write"],v["host_proxy"])
            need(not done.is_set(),"watchdog stopped")
            if len(samples)==1:
                hist.mark("resume");config.verify();lock.prove();gate.heartbeat(elapsed())
                need(not done.is_set() and elapsed()-v["t"]<.050,"stale pre-resume sample")
                child.resume()
            if allow:
                hist.mark("handoff")
                need(not done.is_set() and pipe.ready(child.pid) and child.poll() is None and
                     elapsed()-v["t"]<.050 and 0<=time.time_ns()-att["end_ns"]<=1800*10**9,"stale or rejected handoff")
                lock.allow_reader()
                gate.heartbeat(elapsed())
                need(not done.is_set() and pipe.ready(child.pid) and child.poll() is None and
                     elapsed()-v["t"]<.050,"stale or rejected release")
                pipe.close();released.set();report["release_s"]=elapsed()
            if live and ready and v["t"]>=ready[0]+.15:
                hist.mark("identity");lock.check();gate.heartbeat(elapsed())
                need(not done.is_set() and child.poll() is None,"exited during checks")
                report["health_s"]=ready[0]
                confirmed=True;break
        need(confirmed and not errors,"no confirmed health")
        hist.mark("stop")
        halt()
        child.wait(timeout=.040)
        if child.poll() is None:child.terminate();child.wait(timeout=.025)
        need(child.poll() is not None,"slow child shutdown")
        # No fake per-process query after exit; charge final PDH/cache interval separately.
        hist.mark("tail");tail=counters();tail["cache"]=wrg.system_cache_bytes()
        tail["available"]=psutil.virtual_memory().available;tail["monitor_rss"]=parent.memory_info().rss
        tail["positive_cache"]=max(0,tail["cache"]-base["cache"])
        tail["peak_wset"]=samples[-1]["peak_wset"];tail["proc_shared"]=samples[-1]["proc_shared"]
        charge(tail)
        need(0<tail["gpu"]<=15*G//2 and tail["gpu"]-base["gpu"]<=6*G and tail["cache"]>0 and
             tail["available"]>5*G,"terminal host/GPU threshold")
        tail["t"]=elapsed();gate.heartbeat(tail["t"])
        need(not errors and not done.is_set(),"watchdog failed during shutdown")
        done.set();report["tail"]=tail
        lock.check()
        report["evidence"]=evidence(g,run,samples)
        report["status"]="STARTUP_DIAGNOSTIC_ONLY"
    except Exception as e:abort(str(e) if type(e) is RuntimeError else type(e).__name__)
    finally:
        done.set()
        if child is not None:
            if child.poll() is None:halt()
            child.wait(timeout=2)
            if child.poll() is None:child.terminate();child.wait(timeout=1)
            if child.poll() is None:errors.append("stop not confirmed")
            report.update(child_stopped=child.poll() is not None,child_exit=child.poll())
        for th in threads:
            th.join(timeout=3)
            if th.is_alive():errors.append("thread did not stop")
        if job and job.handle:
            if not job._k32.CloseHandle(job.handle):errors.append("job close failed")
            job.handle=None
        if not any(th.is_alive() for th in threads):
            if child:child.close_handles()
            if ph:vk.close_process(ph)
        if pipe:pipe.close()
        if lock:lock.close()
        if kmt:kmt.close()
        if monitor:monitor.close()
        if errors:report["status"]="BLOCKED"
        report.update(errors=errors,valid_while_held=auth.count,missing_before_context=auth.unknown)
        if hist is not None:report["timing"]=hist.summary()
        if samples:
            report["peaks"]={key:max((v[key] for v in samples if v[key] is not None),default=None) for key in
                ("rss","private","peak_wset","peak_pagefile","monitor_rss","proc_vram","proc_shared","host_proxy","positive_cache","gpu","shared")}
            report["peaks"]["disk_total"]=max(v["read"]+v["write"] for v in samples)
            report["available_min"]=min(v["available"] for v in samples)
        print(json.dumps(report),flush=True)
        with (run/"summary.json").open("x") as f:json.dump(report,f,indent=2)
        with (run/"samples.json").open("x") as f:json.dump(samples,f)
    return int(report["status"]!="STARTUP_DIAGNOSTIC_ONLY")
if __name__=="__main__":sys.exit(main())
