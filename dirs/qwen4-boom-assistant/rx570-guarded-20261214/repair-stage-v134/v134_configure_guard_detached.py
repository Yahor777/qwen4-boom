"""Independent bounded Windows job canary OR explicit CMake CONFIGURE ONLY.
No build target, install, app/server/model run, network setup or package retrieval.
This is not a kernel network sandbox or proof about unobserved short-lived children.
"""
import argparse, ctypes as C, hashlib, json, os, re, shutil, subprocess
import sys, threading, time, types
from pathlib import Path
HERE=Path(__file__).absolute().parent
AUDIT_SHA="ca747d701466024ebbb4233390c684de742567586db6e8fd777909faf6ea94b8"
SMOKE=HERE/"configure-job-canary-detached-v134"
P=C.c_void_p
D=C.c_uint32
I=C.c_int32
Z=C.c_size_t
ACTIVE=16
FLAGS=0x2000|0x100|0x200|0x10|0x08
M=1<<20
G=1<<30
JOB_CAP=1280*M
MAX_DISK=1_400_000_000


def need(ok,msg):
    if not ok:raise RuntimeError(msg)


def ensure(cond,msg):
    if not cond:raise OSError(msg)


def audit_module():
    path=HERE/"v134_configure_audit.py"
    need(not path.is_symlink() and path.stat().st_size==12650,"audit path")
    data=path.read_bytes()
    need(hashlib.sha256(data).hexdigest()==AUDIT_SHA,"audit SHA")
    mod=types.ModuleType("auditv134")
    mod.__file__=str(path)
    exec(compile(data,str(path),"exec"),mod.__dict__)
    return mod


class PIDList(C.Structure):
    _fields_=[("assigned",D),("count",D),("pid",Z*ACTIVE)]


class Account(C.Structure):
    _fields_=[("times",C.c_int64*4),("faults",D),("total",D),("active",D),("terminated",D)]


class Memory(C.Structure):
    _fields_=[("cb",D),("faults",D),("peak",Z),("rss",Z),("rest",Z*7)]


def fn(dll,name,ret,*args):
    f=getattr(dll,name);f.restype=ret;f.argtypes=args
    return f


def configure_limits(info,bit):
    b=info.BasicLimitInformation
    b.LimitFlags=FLAGS;b.Affinity=bit;b.ActiveProcessLimit=ACTIVE
    info.ProcessMemoryLimit=JOB_CAP;info.JobMemoryLimit=JOB_CAP


def readback(info,bit):
    b=info.BasicLimitInformation
    need(bit>0 and bit&(bit-1)==0 and b.LimitFlags==FLAGS and b.Affinity==bit and
         b.ActiveProcessLimit==ACTIVE and info.JobMemoryLimit==info.ProcessMemoryLimit==JOB_CAP,
         "job limit readback")
    need(0<=info.PeakJobMemoryUsed<=JOB_CAP and 0<=info.PeakProcessMemoryUsed<=JOB_CAP,
         "job commit breach")


class Kernel:
    def __init__(self,job,bit):
        self.job,self.bit=job,bit
        k=C.WinDLL("kernel32",use_last_error=True,winmode=0x800)
        self.get=fn(k,"QueryInformationJobObject",I,P,I,P,D,P)
        self.in_job=fn(k,"IsProcessInJob",I,P,P,P)
        self.openproc=fn(k,"OpenProcess",P,D,I,D)
        self.close=fn(k,"CloseHandle",I,P)
        self.aff=fn(k,"GetProcessAffinityMask",I,P,P,P)
        self.img=fn(k,"QueryFullProcessImageNameW",I,P,D,P,P)
        self.mem=fn(k,"K32GetProcessMemoryInfo",I,P,P,D)
        self.open_thread=fn(k,"OpenThread",P,D,I,D)
        self.get_owner=fn(k,"GetProcessIdOfThread",D,P)
        self.resume=fn(k,"ResumeThread",D,P)
        read=job._extended_type()
        need(C.sizeof(read)==144 and C.sizeof(Memory)==80 and C.sizeof(PIDList)==136
             and C.sizeof(Account)==48,"x64 Job ABI")
        configure_limits(read,bit)
        need(job._k32.SetInformationJobObject(job.handle,9,C.byref(read),C.sizeof(read)),"Job edit")
        self.limits()
    def info(self,what,cls):
        x=cls()
        need(self.get(self.job.handle,what,C.byref(x),C.sizeof(x),None),"Job query")
        return x
    def limits(self):
        x=self.info(9,self.job._extended_type)
        readback(x,self.bit)
        return x
    def member(self,ph):
        belongs=I()
        ensure(self.in_job(ph,self.job.handle,C.byref(belongs)),"membership query")
        return belongs.value==1
    def pids(self):
        a=self.info(3,PIDList)
        need(a.assigned==a.count and a.count<=ACTIVE,"Job PID list")
        return list(a.pid[:a.count])
    def resume_one(self,child,proc):
        need(self.member(int(child._handle)) and self.pids()==[child.pid],"child containment")
        threads=proc.threads()
        need(len(threads)==1,"initial thread count")
        t=self.open_thread(0x802,False,threads[0].id) # QUERY_LIMITED_INFORMATION + SUSPEND_RESUME
        need(t,"OpenThread")
        try:
            need(self.get_owner(t)==child.pid,"foreign thread")
            need(self.resume(t)==1,"unexpected suspend count")
        finally:need(self.close(t),"close thread")
    def resident(self,allow,seen):
        rss=0
        for pid in self.pids():
            ph=self.openproc(0x410,False,pid) # QUERY_INFORMATION | VM_READ
            try:
                ensure(ph and self.member(ph),"process unavailable")
                a,b=Z(),Z()
                ensure(self.aff(ph,C.byref(a),C.byref(b)),"affinity query")
                need(a.value==self.bit,"descendant affinity")
                n=D(32768);path=C.create_unicode_buffer(n.value)
                ensure(self.img(ph,0,path,C.byref(n)),"image query")
                exe=Path(path.value)
                need(exe in allow,"unreviewed child: "+(exe.name if re.fullmatch(r"[a-zA-Z0-9._-]{1,48}",exe.name) else "unknown"))
                seen[pid]=exe.name
                mi=Memory();mi.cb=C.sizeof(mi)
                ensure(self.mem(ph,C.byref(mi),mi.cb),"working-set query")
                rss+=mi.rss
            except OSError:
                # A child which disappeared between snapshots has no present RSS.
                # A surviving child without telemetry is never accepted.
                need(pid not in self.pids(),"live child lacks telemetry")
            finally:
                if ph:need(self.close(ph),"process handle close")
        return rss


class ExtraDisk:
    """All physical drives, in addition to the pre-existing E: raw/cooked monitor."""
    def __init__(self,monitor,meter):
        self.monitor,self.meter=monitor,meter
        pdh=C.WinDLL("pdh",winmode=0x800)
        add=fn(pdh,"PdhAddEnglishCounterW",I,P,C.c_wchar_p,Z,P)
        self.extra=[];self.last=[]
        for label in ("Read","Write"):
            x=P()
            need(add(monitor.q,rf"\PhysicalDisk(_Total)\Disk {label} Bytes/sec",0,C.byref(x))==0,
                 "all-disk counter")
            self.extra.append(x)
        need(monitor.collect(monitor.q)==0,"all-disk warmup");time.sleep(.35)
    def rate(self):
        class V(C.Structure):
            _fields_=[("status",D),("v",C.c_int64)]
        self.last=[]
        for h in self.extra:
            x=V()
            rc=self.meter.format(h,0x400,None,C.byref(x))
            self.last.append([int(rc),x.status,x.v])
            need(rc==0 and x.status in (0,1) and 0<=x.v<=MAX_DISK,"all-disk invalid or over cap")
        v=sum(z[2] for z in self.last)
        need(v<=MAX_DISK,"all-disk cap")
        return v


def accept_sample(state,now,vals):
    dt=now-state["last"]
    need(0<dt<=.100 and now-state["start"]<state["budget"],"sampling deadline")
    need(all(type(v) is int and v>=0 for v in vals.values()),"bad telemetry")
    need(max(vals["E"],vals["all_disk"])<=MAX_DISK,"disk cap")
    need(0<vals["commit"]<=JOB_CAP and vals["available"]>5*G,"host memory")
    need(0<vals["gpu"]<=4*G and vals["gpu"]<=state["gpu0"]+G,"GPU excess")
    need(0<vals["proxy"]<=2*G,"sampled RAM proxy")
    state["last"]=now
    state["max_gap"]=max(state["max_gap"],dt)
    state["n"]+=1
    for k,v in vals.items():
        state["peaks"][k]=max(state["peaks"].get(k,0),v)


def check_options(cmd):
    need(len(cmd)>14 and cmd[1]=="-S" and cmd[3]=="-B" and cmd[5]=="-G","nonconfigure invocation")
    need(not any(x in cmd for x in ("--build","--install","--workflow","--preset","-P","-C","--target")),
         "unapproved phase")
    for key in ("LLAMA_BUILD_UI","LLAMA_USE_PREBUILT_UI","GGML_OPENMP_FETCH","GGML_CCACHE",
                "LLAMA_LLGUIDANCE","LLAMA_CONNECT","LLAMA_SUBPROCESS","GGML_BLAS",
                "CMAKE_FIND_USE_PACKAGE_REGISTRY","CMAKE_FIND_USE_SYSTEM_PACKAGE_REGISTRY",
                "GGML_CPU_KLEIDIAI","GGML_OPENMP"):
        need(cmd.count("-D"+key+"=OFF")==1,"offline controls")


def parent_files(run):
    need(not os.path.lexists(run),"fresh test directory")
    run.mkdir(mode=0o700)
    for p in (run/"temp",run/"isolated-user",run/"isolated-user/Local",run/"isolated-user/Roaming"):
        p.mkdir()


def smoke_commands(run,env,py):
    # Two isolated Python interpreters, no filesystem input or model weights.
    for k in ("TEMP","TMP","HOME","APPDATA","LOCALAPPDATA","USERPROFILE"):
        env[k]=str(run/("temp" if k in ("TEMP","TMP") else "isolated-user"))
    # CREATE_NO_WINDOW can start conhost even for a hidden console. Do not mix it
    # with DETACHED_PROCESS. Both interpreters require no console and use redirected files.
    quiet=("import ctypes,sys,time;"
           "k=ctypes.WinDLL('kernel32',winmode=0x800);"
           "k.GetConsoleWindow.restype=ctypes.c_void_p;"
           "sys.exit(45) if k.GetConsoleCP()!=0 or k.GetConsoleWindow() is not None else None;")
    nested=quiet+"print('nested-detached',flush=True);time.sleep(.80)"
    code=(quiet+"import subprocess;print('root-detached',flush=True);time.sleep(.20);"
          "r=subprocess.run([sys.executable,'-I','-B','-S','-c',"+repr(nested)+"],"
          "shell=False,close_fds=True,stdin=subprocess.DEVNULL,stdout=sys.stdout,stderr=sys.stderr,"
          "creationflags=0x00000008,timeout=3);time.sleep(.20);sys.exit(r.returncode)")
    return [str(py),"-I","-B","-S","-c",code]



def additional(cfg):
    return {
        cfg.SYS/"cmd.exe":"ccd79a7568ea9240ccd6fe124807b9d3e4dbc3a4cf92954299ac3029f4a91d02",
        cfg.MSC/"c1.dll":"2ced26f549c974b73e3aae74561a56dee030226dc636f945c2f01c1c24e8b660",
        cfg.MSC/"c1xx.dll":"a069fa19cf2df2b34f76d7a81c94c462b6d833bfb674a119f13c51e88e05962f",
        cfg.MSC/"c2.dll":"40511f8285bfdbf4cd159b6352f2aed44a09202e41a457b5c557c1b32c9ac2f2",
        cfg.MSC/"cvtres.exe":"822575509e35a8ddd3a2a9997b4cd68f20967264412b55d2f5249bcad12ca6a7",
        cfg.MSC/"mspdbsrv.exe":"2596a42aca02724648f685fdd29260fa65fc1f0dac2aea9e6458711a39f2f843",
        cfg.VK/"Include/spirv/unified1/spirv.hpp":"a5ad3d235a39710093d8538c72179655a08f3510c06b806dc71c526387dc6f11",
        cfg.KIT/"Include"/cfg.SDK/"um/Psapi.h":"4166fbce43622f469aa46cd1cea27a73171353df8101643c2e850124622d5ef9",
        cfg.KIT/"Lib"/cfg.SDK/"um/x64/Psapi.Lib":"6a03d32e47651c9ef9806d1bb18c96baebe30bc1fd4dd9e3183eae02150f8be4",
    }


def extra_check(cfg):
    for path,sha in additional(cfg).items():
        cfg.check_sha(path,sha)


def system_paths(cfg,cmake):
    return {cmake,*(p for p in [*cfg.TOOLS,*additional(cfg)] if p.suffix.lower()==".exe")}


def check_detached(cfg):
    marker=cfg.raw(SMOKE/"configure.log",256).replace(b"\r\n",b"\n")
    need(marker==b"root-detached\nnested-detached\n","detached marker mismatch")


def gate_canary(cfg,script_hash):
    check_detached(cfg)
    raw=cfg.raw(SMOKE/"summary.json",65536)
    rec=json.loads(raw)
    need(rec["status"]=="JOB_CANARY_ONLY" and rec["child_count"]==rec["seen_count"]==2
         and rec["script"]==script_hash and rec["source"]==cfg.SOURCE_SHA
         and rec["audit"]==AUDIT_SHA and rec["stopped"] is True and not rec["errors"]
         and rec["exit"]==0 and 0<rec["gap_ms"]<=100 and rec["samples"]>8,
         "missing successful matching job canary")


def postcheck(cfg,cmake,command):
    data=cfg.raw(cfg.BIN/"CMakeCache.txt",4*M).decode("utf-8-sig")
    cache={}
    for line in data.splitlines():
        if line.startswith(("#","//")) or not line.strip():continue
        match=re.fullmatch(r"([^:=]+):[^=]+=(.*)",line)
        if not match:continue
        key,value=match.groups()
        need(key not in cache,"duplicate cache setting")
        cache[key]=value
    for target,expected in (("CMAKE_HOME_DIRECTORY",cfg.SRC),("CMAKE_COMMAND",cmake),
                            ("CMAKE_GENERATOR_INSTANCE",cfg.VS),("GIT_EXECUTABLE",cfg.GIT),
                            ("GIT_EXE",cfg.GIT),("Vulkan_LIBRARY",cfg.VK/"Lib/vulkan-1.lib"),
                            ("Vulkan_GLSLC_EXECUTABLE",cfg.VK/"Bin/glslc.exe"),
                            ("SPIRV-Headers_DIR",cfg.SPI)):
        need(Path(cache.get(target,""))==expected,"cache path mismatch: "+target)
    for k,expected in (("CMAKE_GENERATOR","Visual Studio 17 2022"),("CMAKE_BUILD_TYPE","Release"),
                       ("CMAKE_GENERATOR_PLATFORM","x64,version="+cfg.SDK),
                       ("CMAKE_GENERATOR_TOOLSET","v143,host=x64,version=14.43.34808")):
        need(cache.get(k)==expected,"cache generator mismatch: "+k)
    for opt in command:
        if opt.startswith("-D") and opt.endswith(("=ON","=OFF")):
            key,value=opt[2:].split("=",1)
            need(cache.get(key)==value,"cache boolean mismatch: "+key)
    for key in ("CMAKE_PROJECT_TOP_LEVEL_INCLUDES","CMAKE_PROJECT_INCLUDE_BEFORE",
                "CMAKE_PROJECT_INCLUDE","CMAKE_TOOLCHAIN_FILE","CMAKE_C_COMPILER_LAUNCHER",
                "CMAKE_CXX_COMPILER_LAUNCHER","CMAKE_USER_MAKE_RULES_OVERRIDE"):
        need(not cache.get(key),"unexpected project override")
    for folder,dirs,files in os.walk(cfg.BIN,followlinks=False):
        for d in dirs:cfg.sf(Path(folder)/d,True)
        for file in files:
            name=file.lower()
            need(not (name in ("vulkan-shaders-gen.exe","llama-server.exe","llama-cli.exe")
                      or name.endswith((".gguf",".spv")) or
                      (name.startswith(("llama","ggml")) and name.endswith(".dll"))),
                 "unexpected target product")
    log=cfg.raw(cfg.RUN/"configure.log",8*M)
    need(b"Configuring done" in log and b"Generating done" in log and
         b"MSVC 19.43" in log and b"1.4.363" in log,"incomplete CMake result")
    need(not any(x in log.lower() for x in
       (b"downloading ",b"git clone",b"running npm ",b"cmake error",b"fetching boring",
        b"fetching libressl",b"provisioning ui assets",b"generating vulkan shaders")),"unapproved phase marker")
    return cfg.digest(data.encode())


def execute(cfg,cmake,canary):
    import psutil
    own_hash=cfg.digest(cfg.raw(Path(__file__).absolute(),128*1024))
    cfg.audit(cmake)
    extra_check(cfg)
    meter_api=cfg.checked_module(cfg.BASE/"disk_meter_zip.py",cfg.METER_SHA)
    vk,a,g,wrg=meter_api.helpers()
    parent=psutil.Process()
    plan=a.plan(a.topology(),set(parent.cpu_affinity()))
    a.restrict(parent,plan["monitor"])
    reader=plan["reader"][0]
    bit=1<<reader
    def idle():
        need(shutil.disk_usage(HERE).free>40*G,"low disk space")
        g.targets_idle(g.find_targets,psutil.Process)
        need(set(parent.cpu_affinity())==set(plan["monitor"]),"monitor CPU")
    idle()
    need(psutil.virtual_memory().available>6*G,"busy host")
    env=cfg.environment(cmake)
    if canary:
        run=SMOKE;py=Path(sys.executable)
        cfg.sf(py)
        command=smoke_commands(run,env,py)
        allow={py}
    else:
        gate_canary(cfg,own_hash)
        cfg.exact_source()
        cfg.audit(cmake)
        extra_check(cfg)
        command=cfg.options(cmake)+["-DGGML_OPENMP=OFF","-DGGML_CPU_KLEIDIAI=OFF"]
        check_options(command)
        run=cfg.RUN
        allow=system_paths(cfg,cmake)
    parent_files(run)
    errors=[];seen={};jobs=[];last={}
    done=threading.Event()
    job=monitor=meter=extra=child=kernel=None
    assigned=False;stopped=False;processes=0
    detail={"status":"BLOCKED","script":own_hash,"source":cfg.SOURCE_SHA,"audit":AUDIT_SHA,
            "canary":canary,"build":False,"runtime":False,"release":False,"plan":plan,
            "job_mask":bit,"job_cap":JOB_CAP,"process_cap":ACTIVE,"errors":errors,
            "network_policy":"vetted flags and isolated child environment; not a network sandbox"}
    def stop():
        if child is None:return
        if assigned and job is not None and job.handle and job.terminate():return
        if child.poll() is None:child.terminate()
    def abort(msg):
        errors.append(msg);done.set();stop()
    def watchdog():
        while not done.wait(.007):
            if done.is_set():return
            now=time.perf_counter()
            why=a.watchdog_error(now,state,state["budget"])
            if why:abort(why);return
    def idle_thread():
        while not done.wait(.25):
            try:idle()
            except Exception:
                if not done.is_set():abort("other workload or disk condition")
                return
    try:
        monitor=a.PhysicalDisk()
        meter=meter_api.Meter(vk,a,monitor)
        extra=ExtraDisk(monitor,meter)
        disk0,gpu0,shared0=meter.measure()
        all0=extra.rate()
        base=wrg.system_cache_bytes()
        need(base>0 and 0<gpu0<=2*G and max(disk0,all0)<=100_000_000,"busy baseline")
        job=wrg.WinJob(JOB_CAP)
        need(job.handle,"no Job")
        kernel=Kernel(job,bit)
        idle()
        with (run/"configure.log").open("xb") as log:
            child=subprocess.Popen(command,executable=command[0],cwd=run,env=env,shell=False,
                close_fds=True,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                creationflags=0x00000004|0x00000008) # CREATE_SUSPENDED | DETACHED_PROCESS; never breakaway
        proc=psutil.Process(child.pid)
        a.restrict(proc,[reader])
        initial=g.peak(proc.memory_info(),"peak_vms","peak_pagefile")
        need(0<initial<128*M,"initial private commit")
        assigned=job.assign_handle(int(child._handle))
        need(assigned and kernel.member(int(child._handle)),"cannot assign suspended child")
        detail["initial_private"]=initial
        time.sleep(.025)
        t0=time.perf_counter()
        state={"start":t0,"last":t0,"gpu0":gpu0,"max_gap":0,"peaks":{},"n":0,
               "budget":8.0 if canary else 90.0}
        for target in (watchdog,idle_thread):
            th=threading.Thread(target=target,daemon=True);th.start();jobs.append(th)
        def sample():
            last.clear()
            e,dedicated,shared=meter.measure()
            total=extra.rate()
            peak=kernel.limits().PeakJobMemoryUsed
            rss=kernel.resident(allow,seen)
            cache=wrg.system_cache_bytes()
            need(cache>0,"cache unavailable")
            used=max(0,cache-base)
            control=parent.memory_info().rss
            vm=psutil.virtual_memory().available
            proxy=max(rss,peak+initial)+control+used+shared
            last.update(E=e,all_disk=total,gpu=dedicated,shared=shared,cache_delta=used,
                        rss=rss,initial=initial,supervisor=control,raw_job_peak=peak,
                        commit=max(initial,peak),proxy=proxy,available=vm)
            accept_sample(state,time.perf_counter(),last)
        previous=time.perf_counter_ns()
        sample()
        need(not errors and child.pid in seen,"bad suspended sample")
        kernel.resume_one(child,proc)
        while not done.is_set():
            wait=g.wait_ns(previous,time.perf_counter_ns())
            if wait and done.wait(wait/1e9):break
            previous=time.perf_counter_ns()
            if child.poll() is not None:break
            sample()
        need(not errors and child.poll()==0,"nonzero child result")
        need(not kernel.pids(),"descendants remain")
        sample()
        info=kernel.info(1,Account)
        processes=info.total
        need(info.active==0 and info.terminated==0 and processes>=len(seen),"Job accounting")
        need(state["peaks"]["raw_job_peak"]>0 and state["n"]>8,"insufficient Job evidence")
        if canary:
            need(processes==len(seen)==2,"canary descendants unverified")
        need(time.perf_counter()-state["last"]<=.100 and not errors,"unmeasured tail")
        done.set()
    except Exception as e:
        abort(str(e) if type(e) is RuntimeError else type(e).__name__)
    finally:
        done.set()
        if child is not None:
            try:
                if child.poll() is None or (kernel and kernel.pids()):stop()
                child.wait(timeout=2)
                until=time.perf_counter()+2
                while assigned and kernel.pids() and time.perf_counter()<until:
                    time.sleep(.01)
                stopped=child.poll() is not None and (not assigned or not kernel.pids())
            except Exception:errors.append("cleanup problem")
        for t in jobs:
            t.join(timeout=3)
            if t.is_alive():errors.append("watcher not stopped")
        if job and job.handle:
            if not job._k32.CloseHandle(job.handle):errors.append("job close failed")
            job.handle=None
        if monitor:monitor.close()
        if not stopped:errors.append("child stop not confirmed")
    detail.update(stopped=stopped,exit=child.returncode if child else None,child_count=processes,
                  seen_count=len(seen),seen_image_basenames=sorted(set(seen.values())))
    if "state" in locals():
        detail.update(samples=state["n"],gap_ms=round(state["max_gap"]*1000,4),
                      peaks=state["peaks"],duration=round(state["last"]-state["start"],4))
    if not errors:
        if canary:
            try:
                check_detached(cfg)
                detail["status"]="JOB_CANARY_ONLY"
            except Exception:errors.append("detached marker absent")
        else:
            try:
                detail["cmake_cache_utf8_sha256"]=postcheck(cfg,cmake,command)
                cfg.exact_source()
                cfg.check_toolset(cmake)
                extra_check(cfg)
                detail["status"]="CONFIGURED_ONLY_BUILD_NOT_AUTHORIZED"
                detail["children_not_individually_sampled"]=max(0,processes-len(seen))
            except Exception as e:
                errors.append(str(e) if type(e) is RuntimeError else type(e).__name__)
    if errors and stopped:
        detail.update(last=last,attempt=meter.rows[-1] if meter and meter.rows else {},
                      total_disk=extra.last if extra else [])
    if stopped:
        with (run/"summary.json").open("x",encoding="utf-8") as f:json.dump(detail,f,sort_keys=True)
    print(json.dumps(detail,sort_keys=True))
    return int(bool(errors))


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--job-test",action="store_true")
    mode.add_argument("--configure",action="store_true")
    parser.add_argument("--cmake",type=Path,required=True)
    args=parser.parse_args()
    try:
        need(os.name=="nt" and sys.flags.isolated and sys.flags.dont_write_bytecode,"Windows -I -B only")
        return execute(audit_module(),args.cmake,args.job_test)
    except Exception as e:
        print(json.dumps({"result":"BLOCKED","reason":str(e) if type(e) is RuntimeError else type(e).__name__}))
        return 1


if __name__=="__main__":
    sys.exit(main())
