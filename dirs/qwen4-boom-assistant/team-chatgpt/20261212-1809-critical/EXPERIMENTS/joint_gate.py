"""Conservative Qwen4-Boom ledger checker; does not collect or authenticate telemetry.
A gate PASS requires scope=target_joint, pinned same binding, a closed metric
packet, and explicit controls. This validates data claims, not provenance itself.
"""
from __future__ import annotations
import argparse, json, math, re
from collections import Counter
from pathlib import Path

GATES = ("identity","package","ram","vram","cpu","ssd","speed","context_128ki","context_1mi","parallel10","vision","quality","offline")
DOMAINS = frozenset(("ru","pl","general","code","math","reasoning","long_context","vision"))
PHASES = frozenset(("cold_start","warm_decode","128ki","1mi","parallel10","vision"))
HEX = re.compile(r"[0-9a-f]{64}\Z")
GiB = 2**30
BIND = ("model_sha256","vision_sha256","runtime_build_sha256","profile_sha256","protocol_sha256","suite_run_id")
def sha(s): return isinstance(s,str) and HEX.fullmatch(s) is not None
def valid_binding(b):
    return isinstance(b,dict) and set(b)==set(BIND) and all(sha(b[k]) for k in BIND[:-1]) and isinstance(b["suite_run_id"],str) and 1<=len(b["suite_run_id"])<=100
def nonnegative(x):
    return isinstance(x,(int,float)) and not isinstance(x,bool) and (not isinstance(x,float) or math.isfinite(x)) and x>=0
def integer(x): return type(x) is int and x>=0
def real(x): return isinstance(x,(int,float)) and not isinstance(x,bool) and (not isinstance(x,float) or math.isfinite(x))
def exact_int(x,n): return integer(x) and x==n
def pos(x): return nonnegative(x) and x>0
def require(flag, why):
    if not flag: raise ValueError(why)
def yes(m,*names):
    require(all(m.get(n) is True for n in names),"missing control: "+", ".join(n for n in names if m.get(n) is not True))
def n(m,k):
    x=m.get(k);require(integer(x),"missing/non-integral "+k);return x
def val(m,k):
    x=m.get(k); require(nonnegative(x),"missing/invalid "+k);return x
def full_provenance(e):
    require(sha(e.get("evidence_sha256")),"missing evidence hash")
    require(bool(e.get("evidence_ref")) and isinstance(e.get("evidence_ref"),str),"missing evidence ref")
def phase_complete(m):
    require(isinstance(m.get("phases"),list) and set(m["phases"])==PHASES and len(m["phases"])==len(PHASES),"resource measurements do not cover every prescribed phase")
def disk_intervals(m):
    phase_complete(m)
    yes(m,"physical_device_verified","start_end_aligned","ownership_or_conservative_total","no_counter_gap")
    rows=m.get("intervals"); require(isinstance(rows,list) and bool(rows),"missing physical I/O")
    extents=m.get("phase_extents_ns")
    require(isinstance(extents,dict) and set(extents)==PHASES,"missing attested phase extents")
    require(all(isinstance(x,list) and len(x)==2 and all(integer(v) for v in x) and x[1]>x[0] for x in extents.values()),"malformed attested phase extents")
    seen=set()
    by_phase={}
    over=False
    for row in rows:
        phase=row.get("phase"); require(phase in PHASES,"invalid phase")
        start=n(row,"start_ns"); end=n(row,"end_ns")
        require(end>start,"not a positive disk measurement interval")
        prev=by_phase.get(phase)
        require(start==(extents[phase][0] if prev is None else prev) and end<=extents[phase][1],"disk interval gap, overlap, or reuse")
        by_phase[phase]=end
        seen.add(phase)
        reads=n(row,"read_B"); writes=n(row,"write_B")
        rate_B_ns=(reads+writes)*10**9
        over |= rate_B_ns>100_000_000*(end-start)
    require(seen==PHASES and all(by_phase[p]==extents[p][1] for p in PHASES),"missing phase start/end or physical I/O phase samples")
    return not over, "measured aggregate exceeds 100,000,000 B/s" if over else "read and write counters, together <=100 MB/s on each measured interval"
def row_gate(g,m):
    if g=="identity":
        yes(m,"lineage_verified")
        return m.get("teacher_repo")=="Qwen/Qwen4-35B-A3B" and sha(m.get("teacher_sha256")),"verified BF16 lineage and pinned teacher bytes"
    if g=="package":
        yes(m,"inventory_complete","hashes_verified")
        files=m.get("files"); require(isinstance(files,list) and bool(files),"no file inventory")
        names=[f.get("path") for f in files]
        require(all(isinstance(x,str) and x for x in names) and len(set(names))==len(names),"unusable/duplicate file entries")
        require(all(sha(f.get("sha256")) and f.get("role") in ("model","vision","ple","mtp","dictionary","adapter","data","runtime") for f in files),"unclassified/unpinned artifact")
        require({"model","vision","runtime"}<={f["role"] for f in files},"model, vision and runtime inventory required")
        pbytes=sum(n(f,"size_B") for f in files if f["role"]!="runtime")
        i=pbytes+sum(n(f,"size_B") for f in files if f["role"]=="runtime")
        require(all(f["size_B"]>0 for f in files),"empty artifact")
        return pbytes<=20_000_000_000,f"model package={pbytes} B; installed incl runtime={i} B"
    if g in ("ram","vram","cpu"):
        phase_complete(m)
        if g=="ram":
            yes(m,"attributed_file_cache","process_tree","peak_no_counter_gap","physical_not_commit")
            v=n(m,"peak_B");require(v>0,"invalid RAM");return v<=2*GiB,f"physical RAM={v} B"
        if g=="vram":
            yes(m,"adapter_identity_verified","driver_allocations_attributed","dedicated_and_other_attributed","peak_no_counter_gap")
            v=n(m,"peak_B");require(v>0,"invalid VRAM");return v<=3*GiB,f"fully attributed VRAM={v} B"
        yes(m,"physical_topology_verified","affinity_all_threads","smt_reported")
        v=n(m,"peak_physical_cores");require(v>0,"invalid physical core count")
        return v<=2,f"peak={v} physical cores"
    if g=="ssd": return disk_intervals(m)
    if g=="speed":
        yes(m,"single_request","final_answer_emitted","ids_from_target_verifier","excludes_drafts","same_clock","no_hidden_work","cold_and_warm")
        require(exact_int(m.get("process_rc"),0),"server did not exit cleanly")
        v=n(m,"ttft_ns"); end=n(m,"last_output_ns"); total=n(m,"total_ns"); cold=n(m,"cold_total_ns")
        require(0<v<end<=total and cold>0,"invalid clocks")
        ids=m.get("accepted_token_ids")
        vocab=n(m,"vocab_size")
        require(0<vocab<=300_000 and isinstance(ids,list) and len(ids)>=2 and all(integer(t) and t<vocab for t in ids),"no actual valid target accepted token IDs")
        require(type(m.get("speculation")) is bool,"unknown speculation mode")
        if m["speculation"]: yes(m,"accelerator_exact_same_checkpoint","sampling_law_if_enabled")
        speed=(len(ids)-1)*1e9/(end-v)
        return (len(ids)-1)*1_000_000_000>=100*(end-v),f"decode={speed:.6g} tok/s; E2E={len(ids)*1e9/total:.6g}; TTFT={v/1e9:.6g} s; cold wall={cold/1e9:.6g} s"
    if g.startswith("context_"):
        yes(m,"actual_prefill","heldout_long_retrieval","predeclared_long_metric_pass","no_evidence_leakage","no_truncation")
        target=131072 if g=="context_128ki" else 1048576
        v=n(m,"actual_context_tokens");return v>=target,f"actual context={v}"
    if g=="parallel10":
        yes(m,"independent_prompts","isolated_outputs","no_error","latencies_measured","per_request_quality_scored","outputs_verified")
        v=n(m,"peak_active_overlap"); count=n(m,"completed"); require(v<=count,"overlap exceeds completed population");return v>=10 and count>=10,f"peak actual overlap={v}"
    if g=="vision":
        yes(m,"actual_image_input","independent_dataset","predeclared_metric_pass","rights_cleared","paired_bf16")
        return n(m,"test_items")>0,"independent paired vision quality"
    if g=="quality":
        yes(m,"locked_protocol_before_selection","independent_documents","paired_bf16","simultaneous_95pct_intervals","all_metrics_frozen","teacher_manifest_verified")
        rows=m.get("domains")
        require(isinstance(rows,list) and len(rows)==len(DOMAINS) and {x.get("domain") for x in rows}==DOMAINS,"missing/duplicate required domains")
        for r in rows:
            require(n(r,"documents")>0 and real(r.get("delta_lower95")),"no sample/CI")
        # Higher is better, utility definitions pre-registered. Strict zero-loss default.
        return all(r["delta_lower95"]>=0 for r in rows),"all preregistered domain paired utility lower bounds >=0"
    if g=="offline":
        yes(m,"full_product_test","network_blocked","no_external_inference","installed_inventory_verified")
        return True,"network-denied cold open + inference tested"
    raise ValueError("unknown gate")

def evaluate(doc):
    binding=doc.get("binding")
    diagnostic=doc.get("synthetic_fixture") is not False
    hw=doc.get("target_hardware")
    hardware_ok=isinstance(hw,dict) and all(hw.get(k)==v for k,v in (("os","Windows"),("cpu","Ryzen 5 5600"),("gpu","Radeon RX 570"),("drive","E:"))) and sha(hw.get("identity_sha256"))

    b_ok=valid_binding(binding)
    evidence=doc.get("evidence",[])
    require(isinstance(evidence,list) and all(isinstance(e,dict) for e in evidence) and all(e.get("gate") in GATES for e in evidence),"malformed evidence list or unknown gate")
    ct=Counter(e["gate"] for e in evidence); items={e["gate"]:e for e in evidence}
    gates={}
    for g in GATES:
        e=items.get(g)
        if e is None:
            gates[g]={"state":"UNKNOWN","reason":"no measurement packet"}; continue
        if ct[g]!=1:
            gates[g]={"state":"REJECTED","reason":"duplicate gate evidence"}; continue
        scope=e.get("scope")
        if scope!="target_joint":
            gates[g]={"state":"NOT_ACCEPTANCE_EVIDENCE","scope":scope,"reason":e.get("observation","diagnostic or analytical only")}; continue
        try:
            require(b_ok and binding==e.get("binding"),"wrong candidate/runtime/profile/protocol/suite")
            require(hardware_ok and e.get("hardware_sha256")==hw["identity_sha256"],"target machine is missing/mismatched")
            full_provenance(e)
            m=e["metrics"];require(isinstance(m,dict),"missing metrics")
            if g=="package":
                for role,key in (("model","model_sha256"),("vision","vision_sha256"),("runtime","runtime_build_sha256")):
                    require(any(f.get("role")==role and f.get("sha256")==binding[key] for f in m.get("files",[])), "inventory does not match joint "+role)
            ok,why=row_gate(g,m)
            gates[g]={"state":"PASS" if ok else "FAIL","reason":why}
        except (ValueError,TypeError,KeyError,AttributeError,OverflowError) as err:
            gates[g]={"state":"REJECTED","reason":str(err)}
    return {"schema":"joint-gate-result.v1","binding_pinned":b_ok,"synthetic_fixture":diagnostic,"gates":gates,"release_go":False,"eligible_for_independent_signoff":b_ok and hardware_ok and not diagnostic and all(g["state"]=="PASS" for g in gates.values()),"boundary":"Schema and arithmetic validator only. This program never grants release; authenticate raw telemetry and obtain independent sign-off."}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("ledger",type=Path);p.add_argument("--out",type=Path)
    a=p.parse_args()
    o=evaluate(json.loads(a.ledger.read_text(encoding="utf-8")))
    s=json.dumps(o,indent=2,ensure_ascii=False,allow_nan=False)+"\n"
    if a.out:a.out.write_text(s,encoding="utf-8")
    print(s,end="")
if __name__=="__main__": main()
