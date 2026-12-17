"""Read-only, bounded, QD1 direct I/O on existing GGUF. No test data writes."""
import ctypes as c, ctypes.wintypes as w, os, time, random, json, statistics, math, sys
from pathlib import Path
k=c.WinDLL("kernel32",use_last_error=True)
def bind(n,rt,at):
 f=getattr(k,n);f.restype=rt;f.argtypes=at;return f
cur=bind("GetCurrentProcess",w.HANDLE,[])()
aff=bind("SetProcessAffinityMask",w.BOOL,[w.HANDLE,c.c_size_t])
if not aff(cur,15): raise c.WinError(c.get_last_error())
class Mem(c.Structure):
 _fields_=[("dwLength",w.DWORD),("dwMemoryLoad",w.DWORD)]+[(s,c.c_ulonglong) for s in ("ullTotalPhys","ullAvailPhys","ullTotalPageFile","ullAvailPageFile","ullTotalVirtual","ullAvailVirtual","ullAvailExtendedVirtual")]
mem=bind("GlobalMemoryStatusEx",w.BOOL,[c.POINTER(Mem)])
def avail():
 m=Mem();m.dwLength=c.sizeof(m)
 if not mem(c.byref(m)):raise c.WinError(c.get_last_error())
 return m.ullAvailPhys
if avail()<=6*2**30:raise RuntimeError("low system RAM before start")
openf=bind("CreateFileW",w.HANDLE,[w.LPCWSTR,w.DWORD,w.DWORD,c.c_void_p,w.DWORD,w.DWORD,w.HANDLE])
seek=bind("SetFilePointerEx",w.BOOL,[w.HANDLE,c.c_longlong,c.POINTER(c.c_longlong),w.DWORD])
read=bind("ReadFile",w.BOOL,[w.HANDLE,c.c_void_p,w.DWORD,c.POINTER(w.DWORD),c.c_void_p])
alloc=bind("VirtualAlloc",c.c_void_p,[c.c_void_p,c.c_size_t,w.DWORD,w.DWORD])
free=bind("VirtualFree",w.BOOL,[c.c_void_p,c.c_size_t,w.DWORD])
close=bind("CloseHandle",w.BOOL,[w.HANDLE])
pdh=c.WinDLL("pdh")
def pbind(n,at):
 f=getattr(pdh,n);f.argtypes=at;f.restype=w.DWORD;return f
Popen=pbind("PdhOpenQueryW",[w.LPCWSTR,c.c_size_t,c.POINTER(c.c_void_p)])
Padd=pbind("PdhAddEnglishCounterW",[c.c_void_p,w.LPCWSTR,c.c_size_t,c.POINTER(c.c_void_p)])
Pcollect=pbind("PdhCollectQueryData",[c.c_void_p])
class V(c.Structure):_fields_=[("status",w.DWORD),("value",c.c_longlong)]
Pvalue=pbind("PdhGetFormattedCounterValue",[c.c_void_p,w.DWORD,c.POINTER(w.DWORD),c.POINTER(V)])
Pclose=pbind("PdhCloseQuery",[c.c_void_p])
q=c.c_void_p()
def check(rc):
 if rc:raise RuntimeError("PDH error "+hex(rc))
check(Popen(None,0,c.byref(q))); counters=[]
for n in ("Disk Read Bytes/sec","Disk Write Bytes/sec"):
 x=c.c_void_p();check(Padd(q,"\\PhysicalDisk(2 E:)\\"+n,0,c.byref(x)));counters.append(x)
check(Pcollect(q)); time.sleep(.25)
def rates():
 check(Pcollect(q));out=[]
 for x in counters:
  v=V();check(Pvalue(x,0x400,None,c.byref(v)))
  if v.status not in (0,1) or v.value<0:raise RuntimeError("invalid PDH value")
  out.append(v.value)
 return out
baseline=rates()
if sum(baseline)>100_000_000:raise RuntimeError("SSD busy at baseline")

import threading, concurrent.futures
p=Path("E:/qwen4-boom-models/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf")
size=p.stat().st_size
results=[];peak=0;physical=[];stop=threading.Event()
CAP=1_150_000_000
for workers in (2,4):
 for name,n,count in [("random_4KiB",4096,4096),("random_64KiB",65536,2048),("expert_1351680B",1351680,512)]:
  rng=random.Random(20261213);offs=[rng.randrange((size-n)//4096)*4096 for _ in range(count)]
  lock=threading.Lock();start=time.perf_counter();due=[start]
  def worker(indices):
   h=openf(str(p),0x80000000,7,None,3,0x20000000|0x10000000,None)
   if h in (None,c.c_void_p(-1).value):raise c.WinError(c.get_last_error())
   b=alloc(None,2*2**20,0x3000,4)
   if not b:close(h);raise c.WinError(c.get_last_error())
   lat=[]
   try:
    for i in indices:
     if stop.is_set():break
     if avail()<=5*2**30:stop.set();raise RuntimeError("low RAM")
     with lock:
      now=time.perf_counter();slot=max(now,due[0]);due[0]=slot+n/CAP
     if stop.wait(max(0,slot-time.perf_counter())):break
     a=time.perf_counter()
     if not seek(h,offs[i],None,0):raise c.WinError(c.get_last_error())
     got=w.DWORD()
     if not read(h,b,n,c.byref(got),None) or got.value!=n:raise RuntimeError("read failed")
     lat.append(time.perf_counter()-a)
   finally:
    free(b,0,0x8000);close(h)
   return lat
  with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
   fs=[pool.submit(worker,range(i,count,workers)) for i in range(workers)]
   while not all(f.done() for f in fs):
    time.sleep(.2)
    x=rates();peak=max(peak,sum(x));physical.append(x)
    if sum(x)>1.4e9 or avail()<=5*2**30 or time.perf_counter()-start>10:
     stop.set();raise RuntimeError("guard stop "+str(x))
   lat=sorted(v for f in fs for v in f.result())
  elapsed=time.perf_counter()-start
  assert len(lat)==count
  row=dict(pattern=name,concurrent_readers=workers,bytes=count*n,wall_s=elapsed,wall_MB_s=count*n/elapsed/1e6,p50_us=statistics.median(lat)*1e6,p95_us=lat[math.ceil(.95*count)-1]*1e6)
  results.append(row);print(row,flush=True)
Pclose(q)
result=dict(status="bounded_concurrent_direct_read_complete",rate_cap_Bps=CAP,peak_sampled_whole_disk_Bps=peak,patterns=results,physical_samples=physical,available_RAM_after=avail(),note="wall includes monitor wait, rate limiter, worker startup; maximum uncapped bandwidth not tested; no writes to weights")
Path(__file__).with_name("ssd_concurrent_read_results.json").write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
