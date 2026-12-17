"""Fixed chronological holdout, full expert bytes, no model access."""
import collections as C, struct, pathlib, hashlib, json, psutil, time
P=pathlib.Path
psutil.Process().cpu_affinity([0,1,2,3])
assert set(psutil.Process().cpu_affinity())=={0,1,2,3}
G=2**30
def parse(p):
    data=p.read_bytes(); off=0
    def rd(f):
        nonlocal off
        n=struct.calcsize("<"+f)
        if off+n>len(data): raise EOFError
        r=struct.unpack_from("<"+f,data,off);off+=n;return r
    assert rd("4s")[0]==b"MCT1"
    nl,k,ng=rd("III");assert (nl,k)==(40,8)
    sizes={}
    for _ in range(ng):
        dev,ne,n=rd("III");assert ne==256
        ls=rd("I"*n);rd("dd");rd("QQQ");nt,=rd("I");parts=rd("Q"*nt)
        for l in ls:
            assert l not in sizes
            sizes[l]=sum(parts)
    assert set(sizes)==set(range(40))
    records=[]
    while off<len(data):
        try:
            l,kk,n=rd("iii");assert l in sizes and kk==8 and 0<n<=131072 and n%8==0
            ids=rd("i"*n);assert all(0<=e<256 for e in ids)
            records.append((l,ids))
        except EOFError:break
    runs=[];run=[];i=0
    while i+40<=len(records):
        a=records[i:i+40]
        if all(l==j and len(es)==8 and len(set(es))==8 for j,(l,es) in enumerate(a)):
            run.append([tuple((l,e) for e in es) for l,es in a]);i+=40
        else:
            if run:runs.append(run);run=[]
            i+=1
    if run:runs.append(run)
    return sizes,max(runs,key=len),hashlib.sha256(data).hexdigest()
def simulate(train,test,sizes,capacity,fraction):
    freq=C.Counter(x for r in train for group in r for x in group)
    pins=set();pbytes=0
    for x,n in sorted(freq.items(),key=lambda z:(-z[1],z[0])):
        s=sizes[x[0]]
        if pbytes+s<=int(capacity*fraction):pins.add(x);pbytes+=s
    # Pins count initial load. Dynamic cache warmed only from training, never future.
    d=C.OrderedDict();resident=0;miss=0;maxresident=0
    def consume(rounds,measure):
        nonlocal resident,miss,maxresident
        for r in rounds:
            for group in r:
                keys=set(group)
                for x in group:
                    if x in pins:continue
                    if x in d:d.move_to_end(x);continue
                    s=sizes[x[0]]
                    if measure:miss+=s
                    while resident+s>capacity-pbytes:
                        y=next(y for y in d if y not in keys)
                        resident-=d.pop(y)
                    d[x]=s;resident+=s
                maxresident=max(maxresident,resident+pbytes)
                assert resident+pbytes<=capacity
    consume(train,False);consume(test,True)
    return dict(pinned_fraction=fraction,pinned_bytes=pbytes,peak_cache_bytes=maxresident,heldout_MB_per_round=miss/len(test)/1e6)
out=[]
for p in [P(r"E:/qwen4-boom-traces/rx570_cache512_long256_2250.mct"),P(r"E:/qwen4-boom-assistant/stream_smoke20_pdh/moe_cache_trace.mct")]:
    sizes,rounds,sha=parse(p);cut=len(rounds)//3;assert cut>=8
    rows=[]
    for gb in (2,3,4,5,6):
        for fraction in (0,.25,.5,.75,.9):
            r=simulate(rounds[:cut],rounds[cut:],sizes,int(gb*G),fraction)
            r["cache_GiB"]=gb;r["read_only_ceiling_at_1400_MBps"]=1400/r["heldout_MB_per_round"] if r["heldout_MB_per_round"] else None
            rows.append(r)
    out.append(dict(path=str(p),sha256=sha,train_rounds=cut,heldout_rounds=len(rounds)-cut,rows=rows))
report=dict(traces=out,notes="Chronological heldout, pins selected by train-only frequency; warm training prefix excluded from heldout bytes. Fixed full expert bytes, optimistic global cache, no I/O, compute, startup, other traffic or accepted-token proof. All cache capacities exclude other model/state bytes. No fraction selection on test for release.")
dest=P(__file__).with_name("heldout_cache_policy_results.json")
with dest.open("x") as f:json.dump(report,f,indent=2)
for t in out:
    print(t["path"],t["train_rounds"],t["heldout_rounds"])
    for gb in (2,3,4,5,6):
        print(gb,[(r["pinned_fraction"],round(r["heldout_MB_per_round"],2)) for r in t["rows"] if r["cache_GiB"]==gb])
