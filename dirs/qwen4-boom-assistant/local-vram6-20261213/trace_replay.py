"""Optimistic full-expert cache replay on original Windows MCT1 route trace.
CPU-only, no weight access. Batched replay is hypothetical perfect accepted yield."""
import struct, collections, heapq, hashlib, json, math, sys
from pathlib import Path
import psutil
psutil.Process().cpu_affinity([0,1,2,3])
G=2**30
p=Path(sys.argv[1]) if len(sys.argv)>1 else Path("E:/qwen4-boom-traces/rx570_cache512_long256_2250.mct")
data=p.read_bytes()
pos=0
def read(fmt):
 global pos
 n=struct.calcsize("<"+fmt)
 if pos+n>len(data):raise ValueError("truncated")
 x=struct.unpack_from("<"+fmt,data,pos);pos+=n
 return x
assert read("4s")[0]==b"MCT1"
nl,top,ng=read("III")
assert nl==40 and top==8 and 0<ng<=40
sizes={};groups=[]
for _ in range(ng):
 dev,ne,n=read("III")
 assert ne==256 and 0<n<=40
 layers=read("I"*n);split,ss=read("dd");hb,dhb,align=read("QQQ");nt,=read("I")
 assert 0<nt<=10
 parts=read("Q"*nt)
 for l in layers:
  assert l<nl and l not in sizes
  sizes[l]=sum(parts)
 groups.append(dict(device=dev,layers=layers,parts=parts,alignment=align,expert_bytes=sum(parts)))
assert set(sizes)==set(range(nl))
unit=min(sizes.values()) # optimistic equal-sized cache relaxation for MIN; actual sizes for LRU and compulsory bound
print("layer_size_counts",dict(collections.Counter(sizes.values())),flush=True)
rec=[];truncated_tail=0
while pos<len(data):
 before=pos
 if len(data)-pos<12:truncated_tail=len(data)-before;break
 l,k,n=read("iii")
 assert l in sizes and k==top and 0<n<=ne*512 and n%k==0
 if len(data)-pos<4*n:truncated_tail=len(data)-before;break
 ids=read("i"*n);assert all(0<=x<256 for x in ids)
 rec.append((l,k,ids))
# Find longest contiguous run of complete 40-layer single-row-shaped forwards.
runs=[];run=[];i=0
while i+nl<=len(rec):
 a=rec[i:i+nl]
 if [x[0] for x in a]==list(range(nl)) and all(len(x[2])==top for x in a):
  run.append(a);i+=nl
 else:
  if run:runs.append(run);run=[]
  i+=1
if run:runs.append(run)
rounds=max(runs,key=len)
N=len(rounds);assert N>=10
original=[(l,e) for a in rounds for l,k,ids in a for e in ids]
assert len(original)==N*nl*top
U=sum(sizes[l] for l,e in set(original))
def batch_stream(width):
 # preserve all routed ids, batch within each layer, first occurrence order.
 out=[]
 for a in range(0,N,width):
  b=rounds[a:a+width]
  for l in range(nl):
   out.extend(dict.fromkeys((l,e) for row in b for e in row[l][2]))
 return out
def lru(seq,capacity):
 d=collections.OrderedDict();miss=0;resident=0
 for x in seq:
  if x in d:d.move_to_end(x)
  else:
   size=sizes[x[0]];miss+=size;d[x]=size;resident+=size
   while resident>capacity:
    _,old=d.popitem(last=False);resident-=old
 return miss
def belady(seq,slots,bypass=False):
 # exact item-sized offline MIN for sequential paging; bypass variant optimistic extra scratch.
 nxt=[len(seq)]*len(seq);last={}
 for i in range(len(seq)-1,-1,-1):
  x=seq[i];nxt[i]=last.get(x,len(seq));last[x]=i
 d={};h=[];miss=0
 for i,x in enumerate(seq):
  n=nxt[i]
  if x not in d:
   miss+=1
   if len(d)>=slots:
    while h and d.get(h[0][1])!=-h[0][0]:heapq.heappop(h)
    far,y=h[0]
    if bypass and n>=-far:continue
    heapq.heappop(h);del d[y]
  d[x]=n;heapq.heappush(h,(-n,x))
 return miss
rows=[]
for width in (1,4,8,16,32,64):
 seq=batch_stream(width);unique=set(seq);assert sum(sizes[l] for l,e in unique)==U
 for gib in (1,2,3,3.5,4,4.5,5,6):
  slots=int(gib*G)//unit
  ml=lru(seq,int(gib*G));mb=belady(seq,slots);mx=belady(seq,slots,True)
  assert mx<=mb and mx*unit<=ml and mx>=len(unique)
  comp=max(0,U-int(gib*G))/N
  row=dict(width=width,cache_GiB=gib,optimistic_slots=slots,unique_demands=len(seq),weighted_lru_MB_per_round=ml/N/1e6,optimistic_min_MB_per_round=mb*unit/N/1e6,optimistic_min_bypass_MB_per_round=mx*unit/N/1e6,compulsory_arbitrary_warm_MB_per_round=comp/1e6,qd1_read_only_tps_min_bypass=884.930835581324/(mx*unit/N/1e6))
  rows.append(row)
res=dict(trace=str(p),sha256=hashlib.sha256(data).hexdigest(),groups=groups,records=len(rec),truncated_tail_bytes=truncated_tail,run_lengths=[len(x) for x in runs],rounds=N,optimistic_min_expert_bytes=unit,layer_sizes=sizes,unique_experts=len(set(original)),unique_bytes=U,rows=rows,boundary="fixed trace, whole expert payload, flattened sequential lookups, optimistic global cache, no alignment/other traffic/compute; one forward-shaped row is not independently verified as accepted output; widths>1 assume perfect accepted batching and route union; MIN cold lower bound uses min item size for all experts and global cache; weighted LRU uses actual sizes; warm compulsory bound only")
Path(__file__).with_name("trace_"+p.stem+"_results.json").write_text(json.dumps(res,indent=2))
print(json.dumps({k:v for k,v in res.items() if k not in ("groups","rows")},indent=2))
# Replay the entire retained prefix including prefills. Explicitly classify complete
# consecutive single-row rounds, but do not claim independent accepted-token proof.
spans=[];start=None;i=0
while i+nl<=len(rec):
 a=rec[i:i+nl]
 if [x[0] for x in a]==list(range(nl)) and all(len(x[2])==top for x in a):
  if start is None:start=i
  i+=nl
 else:
  if start is not None:spans.append((start,i));start=None
  i+=1
if start is not None:spans.append((start,i))
labels={}
for j,(a,b) in enumerate(spans):
 for z in range(a,b):labels[z]=j
warm=[]
for gib in (1,2,3,3.5,4,4.5,5,6):
 capacity=int(gib*G);resident=0;d=collections.OrderedDict();cost=[0]*len(spans);all_miss=0;other=0
 for i,(l,k,ids) in enumerate(rec):
  # All selected experts must stay available for the simultaneous batch. Pin
  # its keys during allocation. Cache >= largest batch in this trace.
  keys=list(dict.fromkeys((l,e) for e in ids));selected=set(keys)
  assert sum(sizes[x[0]] for x in keys)<=capacity
  for x in keys:
   if x in d:d.move_to_end(x)
   else:
    size=sizes[x[0]]
    while resident+size>capacity:
     y=next(y for y in d if y not in selected)
     resident-=d.pop(y)
    d[x]=size;resident+=size;all_miss+=size
    if i in labels:cost[labels[i]]+=size
    else:other+=size
  assert resident<=capacity
 assert all_miss==sum(cost)+other
 warm.append(dict(cache_GiB=gib,complete_rounds=[(b-a)//nl for a,b in spans],warm_prefix_lru_MB_per_round=[v/((b-a)//nl)/1e6 for v,(a,b) in zip(cost,spans)],other_records_MB=other/1e6))
res["full_prefix_weighted_group_pin_lru"]=warm
Path(__file__).with_name("trace_"+p.stem+"_results.json").write_text(json.dumps(res,indent=2))
print("whole_prefix_LRU",json.dumps(warm,indent=2))
