"""Optimistic equal-slot offline cache relaxation on existing MCT1 traces.
No model loading, network, GPU, or edits to Devin's project.
"""
from pathlib import Path
import sys, json, heapq, collections, math
sys.dont_write_bytecode=True
ROOT=Path("E:/qwen4-boom-final")
sys.path.insert(0,str(ROOT/"runtime/boom_final/tools"))
from parse_moe_cache_trace import parse

def complete_rounds(d):
    # Keep contiguous full layer rounds, discard partial/prefill records.
    rounds=[]; pending=[]
    for r in d["records"]:
        if r["n_ids"]!=d["n_expert_used"]:
            pending=[]; continue
        if r["layer"]==0: pending=[r]
        elif pending and r["layer"]==len(pending): pending.append(r)
        else: pending=[]
        if len(pending)==d["n_layers"]:
            rounds.append(pending); pending=[]
    return rounds

def min_cache_with_bypass(keys, slots):
    # Every item is artificially made the same minimum byte size.
    # A missed item can be used without admission; the next-use-farthest
    # among resident items and the requested item is discarded.
    n=len(keys); next_pos=[n]*n; last={}
    for i in range(n-1,-1,-1):
        next_pos[i]=last.get(keys[i],n); last[keys[i]]=i
    resident={}; heap=[]; misses=0
    for i,key in enumerate(keys):
        if key not in resident: misses+=1
        nxt=next_pos[i]; resident[key]=nxt
        heapq.heappush(heap,(-nxt,key))
        if len(resident)>slots:
            while heap:
                neg,k=heapq.heappop(heap)
                if resident.get(k)==-neg:
                    del resident[k]; break
    return misses

def main():
    p=ROOT/"results/boom_final"
    files=[p/"traces/rx570_cache512_long256_2250.mct",*sorted((p/"routing_traces_t4").glob("held*.mct"))]
    report={"method":"equal-minimum-size slots, offline next-use MIN with bypass, warm lower bound subtracts at most initial slot count, fixed recorded serial expert order; full 0..39 single-token-shaped rounds only. Excludes all dense, context, PLE, workspace, PCIe and I/O granularity. Trace-dependent relaxation, not model-independent impossibility theorem.","rows":[]}
    for path in files:
        d=parse(path); rounds=complete_rounds(d)
        costs={l:sum(g["expert_component_bytes"]) for g in d["groups"] for l in g["layers"]}
        unit=min(costs.values())
        keys=[(r["layer"],e) for group in rounds for r in group for e in dict.fromkeys(r["ids"])]
        if not rounds or not keys: continue
        demand=sum(costs[l] for l,e in keys)/len(rounds)
        for cap in (512,1536,2560,3072,5120):
            slots=cap*1048576//unit
            misses=min_cache_with_bypass(keys,slots)
            cold=misses*unit/len(rounds)
            warm=max(0,misses-slots)*unit/len(rounds)
            row={"trace":path.name,"complete_rounds":len(rounds),"unique_pairs":len(set(keys)),"cap_mib":cap,"min_expert_bytes":unit,"optimistic_slots":slots,"actual_demand_mb_per_round":round(demand/1e6,3),"optimistic_cold_miss_mb_per_round":round(cold/1e6,3),"optimistic_warm_lower_mb_per_round":round(warm/1e6,3),"ssd_only_upper_tps_from_warm_bound":round(1e8/warm,3) if warm>0 else None}
            report["rows"].append(row)
            print(json.dumps(row))
    print("All capacities are hypothetical entire expert caches, not actual usable RAM+VRAM; zero lower bound is inconclusive.")
    out=Path(__file__).with_name("trace_budget_results.json")
    out.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")

if __name__=="__main__":
    main()
