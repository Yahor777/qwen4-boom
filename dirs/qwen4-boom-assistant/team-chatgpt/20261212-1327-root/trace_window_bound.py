import argparse, hashlib, itertools, json, sys, time
from pathlib import Path
sys.dont_write_bytecode=True

def bound(windows, weights, cap, max_span):
    # If complete expert blocks are placed in the combined cache, a window
    # requires all its distinct blocks. At most cap bytes can already be resident.
    n=len(windows)
    best=[0]*(n+1)
    prev=[None]*(n+1)
    for i in range(n):
        seen=set(); total=0
        for j in range(i,min(i+max_span,n)):
            for key in windows[j]:
                if key not in seen:
                    seen.add(key); total+=weights[key[0]]
            score=best[i]+max(0,total-cap)
            if prev[j+1] is None or score>best[j+1]:
                best[j+1]=score;prev[j+1]=i
    parts=[]; j=n
    while j:
        i=prev[j];parts.append(j-i);j=i
    return best[n],parts[::-1]

def selftest():
    w=[[(0,1),(1,3)],[(0,1),(1,4)],[(0,2)],[(1,3)]]
    costs={0:4,1:7}
    for cap, span in itertools.product(range(24),range(1,5)):
        scores=[]
        for mask in range(1<<(len(w)-1)):
            ends=[i for i in range(1,len(w)) if mask>>(i-1)&1]+[len(w)]
            starts=[0]+ends[:-1]
            if any(j-i>span for i,j in zip(starts,ends)): continue
            scores.append(sum(max(0,sum(costs[k[0]] for k in set().union(*w[i:j]))-cap) for i,j in zip(starts,ends)))
        assert bound(w,costs,cap,span)[0]==max(scores),(cap,span)
    assert bound([[(0,0)]]*5,{0:4},4,4)[0]==0
    assert bound([[(0,0)]]*5,{0:4},0,5)[0]==20

def extract(d):
    if d["trailing_bytes"]: raise ValueError("uneven trace record")
    rounds=[]; pending=[]
    for r in d["records"]:
        if len(set(r["ids"]))!=d["n_expert_used"] or r["n_ids"]!=d["n_expert_used"]:
            pending=[]; continue
        if r["layer"]==0: pending=[r]
        elif pending and r["layer"]==len(pending): pending.append(r)
        else: pending=[]
        if len(pending)==d["n_layers"]:
            rounds.append(tuple((e["layer"],v) for e in pending for v in e["ids"]))
            pending=[]
    return rounds

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--repo",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--span",type=int,default=32)
    a=p.parse_args()
    if not 1<=a.span<=64:raise ValueError("invalid span")
    started=time.perf_counter();selftest()
    sys.path.insert(0,str(a.repo/"runtime/boom_final/tools"))
    from parse_moe_cache_trace import parse
    paths=sorted((a.repo/"results/boom_final/routing_traces_t4").glob("held*.mct"))
    assert paths and len(paths)<=8
    rows=[]
    for path in paths:
        if path.stat().st_size>1048576:raise ValueError("trace exceeds guard")
        d=parse(path); rounds=extract(d)
        if not 0<len(rounds)<=512:raise ValueError("unexpected round count")
        costs={}
        for g in d["groups"]:
            for l in g["layers"]:
                assert l not in costs
                costs[l]=sum(g["expert_component_bytes"])
                assert costs[l]>0
        for mib in (2560,5120):
            miss,parts=bound(rounds,costs,mib*2**20,a.span)
            rows.append(dict(trace=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),rounds=len(rounds),capacity_mib=mib,forced_bytes=miss,mb_per_recorded_round=miss/len(rounds)/1e6,max_rounds_per_second_at_100mbs=100e6*len(rounds)/miss if miss else None,partition=parts,unique_blocks=len(set().union(*rounds))))
    result=dict(method="Max over disjoint consecutive windows of max(0, distinct recorded block bytes - expert cache capacity). Varying block bytes. Assumes complete recorded routing blocks are fetched from SSD or retained in memory, no new representation or speculative route change; optimistic all RAM+VRAM expert-only, no disk granularity/extra work. Recorded order inside a window irrelevant. Excludes GPU/CPU kernels, other tensors, no measured physical I/O. Trace-shaped rounds are not asserted to be accepted output tokens.", span=a.span, selftests=98,wall_seconds=time.perf_counter()-started, rows=rows)
    with a.out.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2);f.write("\n")
    print(json.dumps({**result,"rows":[{k:v for k,v in row.items() if k!="partition"} for row in rows]}))
if __name__=="__main__":main()
