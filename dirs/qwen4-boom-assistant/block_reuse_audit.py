"""Offline perfect-acceptance block reuse, using existing recorded routes.
No model loading or execution. All model traffic estimates are conditional.
"""
import json, sys, math
from pathlib import Path
sys.dont_write_bytecode=True
from trace_budget import ROOT, parse, complete_rounds, min_cache_with_bypass

def analyze(path):
    d=parse(path); rounds=complete_rounds(d); L=d["n_layers"]; N=len(rounds)
    costs={l:sum(g["expert_component_bytes"]) for g in d["groups"] for l in g["layers"]}
    allkeys={(r["layer"],e) for row in rounds for r in row for e in r["ids"]}
    distinct=sum(costs[l] for l,e in allkeys); unit=min(costs.values())
    result={"trace":path.name,"rounds":N,"distinct_experts":len(allkeys),"distinct_MB":distinct/1e6,"rows":[]}
    for b in sorted(set([1,2,4,8,16,32,64,128,N])):
        if b>N: continue
        chunks=[rounds[i:i+b] for i in range(0,N,b)]
        # For each group, process layers in order, first-use order within layer.
        groups=[list(dict.fromkeys((l,e) for l in range(L) for row in chunk for e in row[l]["ids"])) for chunk in chunks]
        keys=[key for g in groups for key in g]
        demand=sum(costs[l] for l,e in keys)/N
        for cap in (1536,2560,3072,5120):
            C=cap*1048576; slots=C//unit
            misses=min_cache_with_bypass(keys,slots)
            # independent of ordering and replacement, assume arbitrary preloaded cache
            compulsory=max(0,distinct-C)/N
            block_floor=sum(max(0,sum(costs[l] for l,e in g)-C) for g in groups)/N
            # max of two valid necessary bounds (do not add overlapping lower bounds)
            floor=max(compulsory,block_floor)
            warm=max(0,misses-slots)*unit/N
            result["rows"].append({"block":b,"cap_mib":cap,"logical_MB_per_token":round(demand/1e6,4),"scheduled_min_equal_size_warm_lower_MB":round(warm/1e6,4),"order_independent_warm_floor_MB":round(floor/1e6,4),"ssd_only_upper_tps_from_compulsory":round(1e8/floor,3) if floor else None})
    return result

def main():
    p=ROOT/"results/boom_final"
    files=[p/"traces/rx570_cache512_long256_2250.mct",*sorted((p/"routing_traces_t4").glob("held*.mct"))]
    results=[analyze(f) for f in files]
    out={"limitations":"Existing KarLex recorded decode-shaped routes, NOT Boom routing; emitted token IDs and teacher-forcing status not established. Perfect acceptance, no draft cost, no discarded candidates, unlimited layer-batch compute, no dense/PLE/KV/PCIe overhead; arbitrary warm start, all memory as expert cache, full-expert indivisible bytes, no compression. Grouped order MIN simulation is only a schedule-specific relaxation. Compulsory floor is independent of within-layer ordering for these full expert reads; not a universal bound for partial/compressed/exact memoized execution. MCT1 rounds inferred by complete single-token-shaped records.","traces":results}
    Path(__file__).with_name("block_reuse_audit.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    for d in results:
        print(d["trace"],d["rounds"],"distinct MB",round(d["distinct_MB"],3))
        for r in d["rows"]:
            if r["cap_mib"] in (2560,5120) and r["block"] in (1,8,32,128,d["rounds"]):print(json.dumps(r))
if __name__=="__main__":main()
