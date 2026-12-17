"""No-catchup pacing, bounded read-only direct I/O on actual GGUF; no weight modifications."""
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
p=Path("E:/qwen4-boom-models/Qwen4-Boom-q3d6-hybridpleoptq2p10freq-bfimatrix-noNextn.gguf")
size=p.stat().st_size
h=openf(str(p),0x80000000,7,None,3,0x20000000|0x10000000,None) # no buffering + random access
if h in (None,c.c_void_p(-1).value):raise c.WinError(c.get_last_error())
b=alloc(None,2*2**20,0x3000,4)
if not b:raise c.WinError(c.get_last_error())
rng=random.Random(20261213);out=[];total=0;last=0;peak=0;sample_log=[]
CAP=1_200_000_000
t0=time.perf_counter();last=t0
try:
 for name,n,count,seq in [("sequential_256KiB",262144,2048,True),("sequential_1MiB",1048576,512,True),("random_1MiB",1048576,512,False),("expert_1351680B",1351680,384,False)]:
  lat=[];start=time.perf_counter();readbytes=0;next_due=start
  for i in range(count):
   if avail()<=5*2**30:raise RuntimeError("RAM safety stop")
   offset=(i*n if seq else rng.randrange((size-n)//4096)*4096)
   a=time.perf_counter()
   if not seek(h,offset,None,0):raise c.WinError(c.get_last_error())
   got=w.DWORD()
   if not read(h,b,n,c.byref(got),None) or got.value!=n:raise RuntimeError("short read")
   lat.append(time.perf_counter()-a);readbytes+=n;total+=n
   # Deliberately cap the workload at 1.0 GB/s average rather than stress drive.
   target=start+readbytes/1e9
   if target>time.perf_counter():time.sleep(target-time.perf_counter())
   if time.perf_counter()-last>=.5:
    x=rates();peak=max(peak,sum(x));sample_log.append(x)
    if sum(x)>1.4e9:raise RuntimeError("whole-disk physical rate exceeds 1.4GB/s")
    last=time.perf_counter()
   if time.perf_counter()-t0>25:raise RuntimeError("time safety stop")
  elapsed=time.perf_counter()-start;lat.sort()
  out.append(dict(pattern=name,bytes=readbytes,requests=count,wall_s=elapsed,wall_MB_s=readbytes/elapsed/1e6,read_call_MB_s=readbytes/sum(lat)/1e6,p50_us=statistics.median(lat)*1e6,p95_us=lat[math.ceil(.95*len(lat))-1]*1e6))
finally:
 free(b,0,0x8000);close(h);Pclose(q)
result=dict(status="bounded_direct_read_only_complete",model_bytes=size,read_bytes=total,rate_cap_Bps=CAP,peak_whole_disk_Bps_sampled=peak,baseline_whole_disk_Bps=baseline,physical_samples=sample_log,patterns=out,available_RAM_after=avail(),note="QD1, no-buffering, no writes to model, no full saturation; rate capped; physical counter system-wide")
Path(__file__).with_name("ssd_paced_1200_results.json") .open("x").write(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
