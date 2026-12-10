#!/usr/bin/env python3
"""Build Phase 9 execution-breakthrough ledgers, lower bounds and feasibility surfaces."""
import csv, json, math, random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/phase9/execution_breakthrough"
RESEARCH = ROOT / "research/phase9/execution_breakthrough"
OUT.mkdir(parents=True, exist_ok=True)
RESEARCH.mkdir(parents=True, exist_ok=True)

HIDDEN=2048
LAYERS=40
EXPERTS=256
TOPK=8
BLOCK=32
Q4_BLOCK_BYTES=18
WIDTHS=[96,112,128]
CORE_NO_MTP=1_855_525_376
PLE_BYTES=2_880_195_712
VISION_BYTES=902_822_144
METADATA_BYTES=11_006_560
MTP_OTHER_BYTES=33_807_360
LM_HEAD_BYTES=286_064_640
DENSE_ACTIVE_BYTES=1_569_460_736
GDN_ROLLBACK_CATCHUP_BYTES=125_829_120
GDN_STATE_BYTES=62_914_560
DFLASH2_BF16_BYTES=790_326_352
DFLASH2_PARAMS=395_158_784
DFLASH2_INT8_PROJECTED_BYTES=395_158_784
DFLASH2_INT4_PROJECTED_BYTES=197_579_392
DENSE_MATRIX_ELEMENTS=2_316_009_472
LM_HEAD_MATRIX_ELEMENTS=508_559_360
MTP_MATRIX_ELEMENTS=53_280_768
QMOE_EXPERT_BYTES_PER_LAYER=3653793520/(256*40)
QMOE_WIDTH512_ROUTE_FLOPS=2*(2*HIDDEN*512+HIDDEN*512)
QMOE_NO_MTP_MULTIMODAL_BYTES=9_303_343_312
DFLASH2_KV_BYTES_PER_TOKEN=5120
DFLASH2_WINDOW=2048
FULL_ATTN_LAYERS=10
MTP_ATTN_LAYERS=1
ATTN_KV_HEADS=2
ATTN_HEAD_DIM=256
INDEXER_HEAD_DIM=128
INDEXER_COMPRESS_RATIO=4
INDEXER_TOP_K=2048
CACHE_BYTES_PER_ATTN_LAYER_TOKEN_F16=2*2*256*2 + 2*128*2
INDEXER_POOLED_KEY_BYTES_CURRENT=INDEXER_HEAD_DIM*2 + INDEXER_HEAD_DIM*4 + INDEXER_HEAD_DIM*4
RX570_THEORETICAL_BW=224.0e9
RX570_ASSUMED_BW=145.6e9
RX570_FP32=2.55e12
RX570_FP32_THEORETICAL=5.1e12
CTX=8192

def ceil32(x): return (x+31)//32*32

def width_layout(w):
    padded=ceil32(w)
    gate_up=2*(HIDDEN//BLOCK)*Q4_BLOCK_BYTES*w
    down=HIDDEN*(padded//BLOCK)*Q4_BLOCK_BYTES
    per=gate_up+down
    return {
        "width":w,"down_padded_width":padded,"bytes_per_expert_layer":per,
        "experts_total_bytes":per*EXPERTS*LAYERS,
        "adaptive_mtp_bytes":MTP_OTHER_BYTES+per*EXPERTS,
        "padded_route_flops":2*(2*HIDDEN*w+HIDDEN*padded),
    }

def complete_bytes(w, vision=True):
    z=width_layout(w)
    return z["experts_total_bytes"]+CORE_NO_MTP+z["adaptive_mtp_bytes"]+METADATA_BYTES+PLE_BYTES+(VISION_BYTES if vision else 0)

def cache_bytes(ctx=CTX,drafter="native_mtp"):
    target=ctx*FULL_ATTN_LAYERS*CACHE_BYTES_PER_ATTN_LAYER_TOKEN_F16+GDN_STATE_BYTES
    if drafter=="native_mtp":
        return target+ctx*MTP_ATTN_LAYERS*CACHE_BYTES_PER_ATTN_LAYER_TOKEN_F16
    if drafter.startswith("dflash2"):
        return target+min(ctx,DFLASH2_WINDOW)*DFLASH2_KV_BYTES_PER_TOKEN
    return target

def qsa_parts(ctx,n):
    scan=((ctx+INDEXER_COMPRESS_RATIO-1)//INDEXER_COMPRESS_RATIO)*INDEXER_POOLED_KEY_BYTES_CURRENT
    selected=min(INDEXER_TOP_K+INDEXER_COMPRESS_RATIO-1,ctx)*2*ATTN_KV_HEADS*ATTN_HEAD_DIM*2
    tiles=(n+7)//8
    main=tiles*FULL_ATTN_LAYERS*scan+n*FULL_ATTN_LAYERS*selected
    draft=max(0,n-1)*(scan+selected)
    catchup=(tiles*scan+n*selected) if n>1 else 0
    return main,draft,catchup

def empirical_probs():
    data=json.loads((ROOT/"results/phase2/imatrix_routing_summary.json").read_text())["layers"]
    probs={}
    for layer,row in data.items():
        counts=[float(x) for x in row["counts"]]
        total=sum(counts)
        probs[int(layer)]=[x/total for x in counts] if total else [1.0/EXPERTS]*EXPERTS
    return probs

def expected_unique_uniform(n):
    return EXPERTS*(1-(1-TOPK/EXPERTS)**n)

def expected_unique_independent_probs(probs,n):
    # Positions are independent, but each position samples exactly TOPK distinct experts.
    # Inclusion-exclusion within a position makes a fully exact correlated-top8 expectation cumbersome;
    # this estimator uses the marginal activation frequencies from the measured aggregate capture.
    # counts are routed-slot frequencies. Multiplying by TOPK converts them to marginal
    # per-position activation probabilities because every position activates exactly TOPK experts.
    return sum(sum(1-(1-min(1.0,TOPK*p))**n for p in layer_probs) for layer_probs in probs.values())/len(probs)

def mc_unique_quantiles(probs,n,trials=2000,seed=907):
    # Monte Carlo over independent positions whose eight slots are drawn without replacement
    # from aggregate routed-slot frequencies. Quantiles are approximate model outputs, not measurements.
    rng=random.Random(seed+n)
    vals=[]
    experts=list(range(EXPERTS))
    for layer in sorted(probs):
        p=probs[layer]
        cum=[]; acc=0.0
        for x in p:
            acc+=x; cum.append(acc)
        layer_vals=[]
        for _ in range(trials):
            used=set()
            for _pos in range(n):
                chosen=set()
                while len(chosen)<TOPK:
                    x=rng.random()
                    lo,hi=0,EXPERTS-1
                    while lo<hi:
                        mid=(lo+hi)//2
                        if cum[mid]<x: lo=mid+1
                        else: hi=mid
                    chosen.add(lo)
                used.update(chosen)
            layer_vals.append(len(used))
        vals.extend(layer_vals)
    vals.sort()
    def q(x): return vals[min(len(vals)-1,int(x*len(vals)))]
    return q(.5),q(.9),q(.99),sum(vals)/len(vals)

def gpu_expert_step(z,unique_per_layer,positions,bw,fp32_rate=RX570_FP32):
    memory=unique_per_layer*LAYERS*z["bytes_per_expert_layer"]/bw
    padded_route_flops=z["padded_route_flops"]
    compute=positions*TOPK*LAYERS*padded_route_flops/fp32_rate
    return max(memory,compute),memory,compute

def step_seconds(width,n,bw,unique_per_layer,drafter,draft_cost_multiplier=1.0,rollback_multiplier=1.0,z_override=None,dflash_weight_bytes=None,dflash_acceptance_scale=1.0,fp32_rate=RX570_FP32):
    z=z_override or width_layout(width)
    expert,expert_mem,expert_comp=gpu_expert_step(z,unique_per_layer,n,bw,fp32_rate)
    main_attn,native_draft_attn,native_catchup_attn=qsa_parts(CTX,n)
    # Native MTP serial draft/catch-up scans are part of the target-side MTP route.
    # Replacement drafters do not execute that native draft pass; their own draft KV/weights
    # are charged separately below. Target verification still scans once per 8-wide tile.
    attn_bytes=sum((main_attn,native_draft_attn,native_catchup_attn)) if drafter=="native_mtp" else main_attn
    attn=attn_bytes/bw
    dense_memory=(DENSE_ACTIVE_BYTES+rollback_multiplier*GDN_ROLLBACK_CATCHUP_BYTES)/bw
    dense_compute=2*DENSE_MATRIX_ELEMENTS*n/fp32_rate
    dense_roofline=max(dense_memory,dense_compute)
    base=dense_roofline+attn+expert
    draft={}
    draft_mem_bytes=0
    draft_flops=0.0
    if drafter=="native_mtp" and n>1:
        draft_weight=(n-1)*(MTP_OTHER_BYTES+TOPK*z["bytes_per_expert_layer"]+LM_HEAD_BYTES)*draft_cost_multiplier
        catchup=MTP_OTHER_BYTES+unique_per_layer*z["bytes_per_expert_layer"]
        draft={"draft_weight_bytes":draft_weight,"draft_lm_head_bytes":(n-1)*LM_HEAD_BYTES,"drafter_weight_bytes":0,
               "draft_kv_bytes":0,"catchup_weight_bytes":catchup}
        mem=(draft_weight+catchup)/bw
        comp=(n-1)*2*(MTP_MATRIX_ELEMENTS+LM_HEAD_MATRIX_ELEMENTS+TOPK*z["padded_route_flops"]/2)/fp32_rate
        extra=max(mem,comp)
        draft_mem_bytes=draft_weight+catchup
        draft_flops=comp*fp32_rate
    elif drafter.startswith("dflash2"):
        weights=dflash_weight_bytes if dflash_weight_bytes is not None else DFLASH2_BF16_BYTES
        kv=DFLASH2_WINDOW*DFLASH2_KV_BYTES_PER_TOKEN+n*DFLASH2_KV_BYTES_PER_TOKEN
        # Published implementation borrows target embedding/head; candidate_topk projects draft hiddens through target head.
        draft={"draft_weight_bytes":weights,"draft_lm_head_bytes":LM_HEAD_BYTES,
               "draft_kv_bytes":kv,"catchup_weight_bytes":0}
        mem=(weights+LM_HEAD_BYTES+kv)/bw*draft_cost_multiplier
        comp=(2*DFLASH2_PARAMS*n+2*LM_HEAD_MATRIX_ELEMENTS*n)/fp32_rate
        extra=max(mem,comp)
        draft_mem_bytes=(weights+LM_HEAD_BYTES+kv)*draft_cost_multiplier
        draft_flops=comp*fp32_rate
    elif drafter=="suffix_cache_64mb":
        draft={"draft_weight_bytes":64_000_000,"draft_lm_head_bytes":0,"draft_kv_bytes":0,"catchup_weight_bytes":0}
        extra=64_000_000/bw*draft_cost_multiplier
        draft_mem_bytes=64_000_000*draft_cost_multiplier
    elif drafter=="none":
        draft={"draft_weight_bytes":0,"draft_lm_head_bytes":0,"draft_kv_bytes":0,"catchup_weight_bytes":0}
        extra=0.0
    else:
        raise ValueError(drafter)
    target_mem_bytes=(DENSE_ACTIVE_BYTES+rollback_multiplier*GDN_ROLLBACK_CATCHUP_BYTES)+attn_bytes+unique_per_layer*LAYERS*z["bytes_per_expert_layer"]
    target_flops=2*DENSE_MATRIX_ELEMENTS*n+n*TOPK*LAYERS*z["padded_route_flops"]
    total_mem_bytes=target_mem_bytes+draft_mem_bytes
    total_flops=target_flops+draft_flops
    optimistic_roofline=max(total_mem_bytes/bw,total_flops/fp32_rate)
    return base+extra,base,extra,expert_mem,expert_comp,draft,optimistic_roofline,total_mem_bytes,total_flops

def classification_tensor(row):
    comp=row["component"]; layer=row["layer"]; name=row["tensor"]
    if comp in ("main_routed_experts","mtp_routed_experts"): return None
    if comp.startswith("mtp") or layer=="40":
        access="mtp_draft_and_catchup"
        reads=3.0
        reuse="reread by two sequential native draft steps plus catch-up in baseline batch3 model"
    elif comp=="token_embedding":
        access="decode_input_lookup"
        reads=5.0
        reuse="one row per verification position plus two native draft rows; full tensor is not read"
    elif comp=="lm_head":
        access="target_verification_plus_native_draft_logits"
        reads=3.0 if name=="output.weight" else 1.0
        reuse="weight streaming is reused across batch positions; native sequential draft rereads output head"
    else:
        access="target_decode_verification"
        reads=1.0
        reuse="read once per verification step and reused across all verification positions"
    return access,reads,reuse

def build_dense_ledger():
    raw=list(csv.DictReader((ROOT/"results/phase5/global_optimization/gguf_tensor_allocation_raw.csv").open()))
    rows=[]
    batch_positions=3
    for r in raw:
        if r["model"]!="unsloth_UD-IQ1_S": continue
        cls=classification_tensor(r)
        if cls is None: continue
        access,reads,reuse=cls
        b=int(r["bytes"])
        if r["component"]=="token_embedding":
            row_bytes=b/248320
            read_bytes=row_bytes*reads
        else:
            read_bytes=b*reads
        elems=int(r["elements"])
        intensity=(2*elems*batch_positions/max(1,int(read_bytes))) if "x" in r["shape"] else 0.0
        if r["component"]=="token_embedding":
            target_read=3*row_bytes
            draft_read=2*row_bytes
        elif r["component"]=="lm_head" and r["tensor"]=="output.weight":
            target_read=float(b)
            draft_read=2.0*b
        elif r["component"].startswith("mtp") or r["layer"]=="40":
            target_read=0.0
            draft_read=3.0*b
        else:
            target_read=float(b)
            draft_read=0.0
        rows.append({
            "tensor_name":r["tensor"],"shape":r["shape"],"storage_dtype":r["type"],"physical_bytes":b,
            "component":r["component"],"layer":r["layer"],"reads_per_batch3_verification_step":reads,
            "target_verification_read_bytes_batch3":round(target_read,3),
            "native_mtp_draft_additional_read_bytes_batch3":round(draft_read,3),
            "bytes_read_per_batch3_verification_step":round(read_bytes,3),"access_phase":access,
            "reuse_lifetime":reuse,"gpu_cpu_placement":"PROJECTED_GPU_RESIDENT_FOR_DECODE; PLE/engram host-resident",
            "arithmetic_intensity_flops_per_read_byte_batch3":round(intensity,6),
            "evidence":"MEASURED_REMOTE_GGUF_HEADER bytes; ANALYTICAL graph-read classification",
            "source_provenance":"results/phase5/global_optimization/gguf_tensor_allocation_raw.csv + qwen4exp graph inspection",
        })
    # Vision is outside the core GGUF tensor inventory. Include exact HF tensor names/bytes as vision-only rows.
    for r in csv.DictReader((ROOT/"results/tensor_inventory.csv").open()):
        if r["category"]!="vision": continue
        rows.append({
            "tensor_name":r["name"],"shape":r["shape"],"storage_dtype":r["dtype"],"physical_bytes":int(r["bytes"]),
            "component":"vision","layer":"","reads_per_batch3_verification_step":0.0,
            "target_verification_read_bytes_batch3":0.0,"native_mtp_draft_additional_read_bytes_batch3":0.0,
            "bytes_read_per_batch3_verification_step":0.0,"access_phase":"vision_prefill_only_not_decode",
            "reuse_lifetime":"not accessed during text decode verification","gpu_cpu_placement":"PROJECTED_HOST_RESIDENT_UNTIL_VISION_PREFILL",
            "arithmetic_intensity_flops_per_read_byte_batch3":0.0,
            "evidence":"MEASURED_HF_TENSOR_INVENTORY bytes; ANALYTICAL vision-only classification",
            "source_provenance":"results/tensor_inventory.csv; mmproj-BF16 total accounted separately in Phase5",
        })
    rows.append({
        "tensor_name":"external_ple_engram_table.lookup_rows","shape":"160003584x16 heads (logical)","storage_dtype":"Scalar1+rank16 candidate","physical_bytes":PLE_BYTES,
        "component":"ple_table","layer":"","reads_per_batch3_verification_step":3.0,
        "target_verification_read_bytes_batch3":864,"native_mtp_draft_additional_read_bytes_batch3":0.0,
        "bytes_read_per_batch3_verification_step":864,"access_phase":"decode_ple_lookup",
        "reuse_lifetime":"exact hot-row caching may reuse rows; random cold-page latency is UNKNOWN",
        "gpu_cpu_placement":"HOST_RESIDENT","arithmetic_intensity_flops_per_read_byte_batch3":0.0,
        "evidence":"ANALYTICAL logical lookup traffic; quality of compressed candidate NOT established",
        "source_provenance":"PR20 logical lookup 288 bytes/token; PR31 compact runtime handoff",
    })
    return rows

def write_csv(path,rows):
    with path.open("w",newline="") as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)

def model_outputs():
    probs=empirical_probs()
    dense_rows=build_dense_ledger()
    write_csv(OUT/"DENSE_TENSOR_LEDGER.csv",dense_rows)

    # Dense component totals for target verification and native-MTP draft additions.
    comp={}
    for r in dense_rows:
        if r["component"]=="vision": continue
        a=comp.setdefault(r["component"],{"physical_bytes":0,"batch3_read_bytes":0.0,"tensors":0})
        a["physical_bytes"]+=int(r["physical_bytes"]);a["batch3_read_bytes"]+=float(r["target_verification_read_bytes_batch3"]);a["tensors"]+=1

    # Routing temporal reuse: exact aggregate-frequency independent model, no invented temporal measurement.
    routing=[]
    for n in [1,2,3,4,8]:
        uniform=expected_unique_uniform(n)
        freq=expected_unique_independent_probs(probs,n)
        p50,p90,p99,meanmc=mc_unique_quantiles(probs,n)
        measured_u=None
        measured_intersection="UNKNOWN"
        measured_autocorr="UNKNOWN"
        if n==2:
            # Phase2 exact bounded calibration trace measured mean adjacent same-layer overlap fraction 0.4596196183953033.
            overlap=0.4596196183953033
            measured_u=2*TOPK-TOPK*overlap
            measured_intersection=str(TOPK*overlap)
            measured_autocorr="distance1_adjacent_overlap_fraction=0.4596196183953033; true probability autocorrelation UNKNOWN"
        elif n==1:
            measured_u=float(TOPK)
        for model,u,quant in [
            ("uniform_independent_positions",uniform,{}),
            ("aggregate_frequency_independent_positions_ANALYTICAL",freq,{"p50":p50,"p90":p90,"p99":p99,"mc_mean":meanmc}),
            ("measured_temporal_routing",measured_u,{}),
            ("perfect_reuse_oracle",float(TOPK),{}),
        ]:
            routing.append({
                "window_tokens":n,"model":model,"unique_experts_per_layer_mean":u if u is not None else "UNKNOWN",
                "unique_experts_per_layer_p50":quant.get("p50","UNKNOWN"),"unique_experts_per_layer_p90":quant.get("p90","UNKNOWN"),"unique_experts_per_layer_p99":quant.get("p99","UNKNOWN"),
                "top8_intersection":measured_intersection if model=="measured_temporal_routing" else "NOT_APPLICABLE_SYNTHETIC_MODEL",
                "weighted_overlap":"UNKNOWN" if model=="measured_temporal_routing" else "NOT_APPLICABLE_SYNTHETIC_MODEL",
                "autocorrelation_by_distance":measured_autocorr if model=="measured_temporal_routing" else "UNKNOWN","per_layer_distribution":"AVAILABLE_ONLY_FOR_SYNTHETIC_MONTE_CARLO" if quant else ("PER_LAYER_ADJACENT_OVERLAP_AVAILABLE_IN_PHASE2_SUMMARY" if model=="measured_temporal_routing" and n==2 else "UNKNOWN"),
                "domain_specific_reuse":"UNKNOWN_SINGLE_CALIBRATION_TRACE_ONLY","draft_vs_teacher_forced":"UNKNOWN_NO_POSITION_ALIGNED_CAPTURE; existing trace is calibration/teacher-forced-like, not draft rollout",
                "evidence":"MEASURED_ADJACENT_OVERLAP_ONLY_RAW_TRACE_MISSING" if model=="measured_temporal_routing" and n==2 else ("TRIVIAL_ARCHITECTURAL_TOPK" if model=="measured_temporal_routing" and n==1 else ("BLOCKED_NO_POSITION_ALIGNED_ROUTING_CAPTURE" if model=="measured_temporal_routing" else "ANALYTICAL_NOT_TEMPORAL_MEASUREMENT")),
            })
    write_csv(OUT/"ROUTING_TEMPORAL_REUSE.csv",routing)

    # Drafter and feasibility surfaces.
    widths={w:width_layout(w) for w in WIDTHS}
    drafter_rows=[]
    feas=[]
    scenarios=[]
    dflash_variants=[
        ("dflash2_bf16",DFLASH2_BF16_BYTES,"MEASURED_HF_USED_STORAGE"),
        ("dflash2_int8_projected",DFLASH2_INT8_PROJECTED_BYTES,"PROJECTED_PAYLOAD_ONLY_SCALES_METADATA_UNKNOWN"),
        ("dflash2_int4_projected",DFLASH2_INT4_PROJECTED_BYTES,"PROJECTED_PAYLOAD_ONLY_SCALES_METADATA_UNKNOWN"),
    ]
    for w in WIDTHS:
        scenarios.append(("int4_reduced_width",w,"native_mtp",3,1.35,"ASSUMED_ACCEPTANCE_NATIVEmtp_BATCH3",0,""))
        scenarios.append(("int4_reduced_width",w,"native_mtp",3,2.0,"OPTIMISTIC_ACCEPTANCE_SENSITIVITY",0,""))
        scenarios.append(("int4_reduced_width",w,"suffix_cache_64mb",3,1.35,"ASSUMED_COMPACT_DRAFTER_ACCEPTANCE_UNKNOWN",0,""))
        for dv,db,dbe in dflash_variants:
            scales=[1.0] if dv=="dflash2_bf16" else [1.0,0.9,0.75,0.5]
            for scale in scales:
                scenarios.append(("int4_reduced_width",w,dv,8,4.354*scale,"EXTERNAL_DFLASH2_AL_T1_GB300_NOT_RX570"+("" if scale==1.0 else f"_SCALED_{scale}"),db,dbe))
                scenarios.append(("int4_reduced_width",w,dv,8,4.664*scale,"EXTERNAL_DFLASH2_AL_GREEDY_GB300_NOT_RX570"+("" if scale==1.0 else f"_SCALED_{scale}"),db,dbe))
    # Full-width QMoE target is included only as a feasibility sensitivity. Its current quality is closed/failed;
    # DFlash replaces native MTP here, so no unmeasured compressed-MTP storage assumption is needed.
    qmoe_z={"width":512,"down_padded_width":512,"bytes_per_expert_layer":QMOE_EXPERT_BYTES_PER_LAYER,
            "experts_total_bytes":3653793520,"adaptive_mtp_bytes":0,"padded_route_flops":QMOE_WIDTH512_ROUTE_FLOPS}
    for dv,db,dbe in dflash_variants:
        scales=[1.0] if dv=="dflash2_bf16" else [1.0,0.9,0.75,0.5]
        for scale in scales:
            scenarios.append(("qmoe0.907_fullwidth512",512,dv,8,4.354*scale,"EXTERNAL_DFLASH2_AL_T1_GB300_NOT_RX570"+("" if scale==1.0 else f"_SCALED_{scale}"),db,dbe,qmoe_z))
            scenarios.append(("qmoe0.907_fullwidth512",512,dv,8,4.664*scale,"EXTERNAL_DFLASH2_AL_GREEDY_GB300_NOT_RX570"+("" if scale==1.0 else f"_SCALED_{scale}"),db,dbe,qmoe_z))

    for item in scenarios:
        if len(item)==8:
            target_kind,w,drafter,n,acc,acc_label,dflash_bytes,dflash_bytes_evidence=item; z_override=None
        else:
            target_kind,w,drafter,n,acc,acc_label,dflash_bytes,dflash_bytes_evidence,z_override=item
        for bw_name,bw in [("rx570_theoretical_max_224GBs",RX570_THEORETICAL_BW),("rx570_assumed_145p6GBs",RX570_ASSUMED_BW)]:
          for fp32_name,fp32_rate in [("fp32_effective_sensitivity_2p55TF",RX570_FP32),("fp32_theoretical_peak_5p1TF",RX570_FP32_THEORETICAL)]:
            for reuse_name,u in [("uniform_independent",expected_unique_uniform(n)),("aggregate_frequency_independent",22.8395 if n==3 else expected_unique_independent_probs(probs,n)),("perfect_reuse_oracle",float(TOPK))]:
                step,base,extra,em,ec,draft,optimistic_step,total_mem_bytes,total_flops=step_seconds(w,n,bw,u,drafter,z_override=z_override,dflash_weight_bytes=dflash_bytes or None,fp32_rate=fp32_rate)
                required=100*step
                z=z_override or widths[w]
                if target_kind=="int4_reduced_width":
                    native_complete=complete_bytes(w,True)
                    if drafter=="native_mtp": total=native_complete; removable=0
                    elif drafter.startswith("dflash2"): total=native_complete-z["adaptive_mtp_bytes"]+dflash_bytes; removable=z["adaptive_mtp_bytes"]
                    else: total=native_complete-z["adaptive_mtp_bytes"]+64_000_000; removable=z["adaptive_mtp_bytes"]
                else:
                    total=QMOE_NO_MTP_MULTIMODAL_BYTES+dflash_bytes
                    removable=486_792_192
                if drafter=="native_mtp": draft_resident=z.get("adaptive_mtp_bytes",0)
                elif drafter.startswith("dflash2"): draft_resident=dflash_bytes
                else: draft_resident=64_000_000
                experts_resident=z["experts_total_bytes"] if target_kind=="int4_reduced_width" else 3653793520
                gpu_decode_resident=CORE_NO_MTP+experts_resident+cache_bytes(CTX,drafter)+draft_resident
                host_resident=PLE_BYTES+VISION_BYTES+METADATA_BYTES
                pcie_logical=288*n  # Logical PLE row traffic only; target/draft activation taps remain on GPU in this residency plan.
                row={
                    "target_representation":target_kind,"width":w,"drafter":drafter,"verification_width":n,"bandwidth_scenario":bw_name,"fp32_scenario":fp32_name,"routing_reuse_model":reuse_name,
                    "unique_experts_per_layer":u,"step_s":step,"optimistic_roofline_step_s":optimistic_step,"realistic_component_step_s":step,"total_memory_bytes":total_mem_bytes,"total_fp32_equivalent_flops":total_flops,"base_target_step_s":base,"drafter_extra_step_s":extra,
                    "required_accepted_tokens_per_step_for_100toks":required,"assumed_or_external_accepted_tokens":acc,
                    "accepted_tok_s_at_listed_acceptance":acc/step,"acceptance_label":acc_label,
                    "draft_serialized_bytes":dflash_bytes if drafter.startswith("dflash2") else (64_000_000 if drafter=="suffix_cache_64mb" else z.get("adaptive_mtp_bytes",0)),
                    "draft_serialized_bytes_evidence":dflash_bytes_evidence or "NATIVE_OR_SYNTHETIC_CONTROL",
                    "mtp_bytes_removable":removable,"complete_multimodal_bytes":total,"margin_to_10gb_bytes":10_000_000_000-total,
                    "storage_feasible":total<=10_000_000_000,"acceptance_feasible_at_100":required<=n,
                    "draft_weight_bytes":draft["draft_weight_bytes"],"draft_lm_head_bytes":draft["draft_lm_head_bytes"],"draft_kv_bytes":draft["draft_kv_bytes"],"catchup_weight_bytes":draft["catchup_weight_bytes"],
                    "gpu_decode_resident_bytes_projected":gpu_decode_resident,"host_resident_bytes_projected":host_resident,"pcie_logical_bytes_per_step_projected":pcie_logical,"temporary_runtime_buffer_bytes":"UNKNOWN","gpu_residency_feasible_8gib_with_512mib_reserve":gpu_decode_resident+512*1024**2<=8*1024**3,
                    "quality_evidence":"TARGET QUALITY NOT ESTABLISHED; PR29 narrow-output oracle NO-GO for reduced width and PR30 closes current QMoE/PLE quality-safe candidates. Exact speculative verification means draft quantization should affect acceptance rather than target distribution only if exact rejection sampling is implemented correctly.",
                    "evidence":"ANALYTICAL roofline execution with dense/expert compute; EXTERNAL acceptance when labeled; quantized-draft acceptance UNKNOWN; RX570 bandwidth/application bandwidth NOT MEASURED",
                }
                feas.append(row)
                if reuse_name=="aggregate_frequency_independent" and bw_name=="rx570_assumed_145p6GBs":
                    drafter_rows.append(row)
    write_csv(OUT/"DRAFTER_PARETO.csv",drafter_rows)
    write_csv(OUT/"GLOBAL_FEASIBILITY.csv",feas)

    # Hardware lower bounds and dense traffic decomposition.
    canonical=next(r for r in feas if r["target_representation"]=="qmoe0.907_fullwidth512" and r["drafter"]=="dflash2_int8_projected" and r["acceptance_label"]=="EXTERNAL_DFLASH2_AL_T1_GB300_NOT_RX570" and r["bandwidth_scenario"]=="rx570_assumed_145p6GBs" and r["fp32_scenario"]=="fp32_effective_sensitivity_2p55TF" and r["routing_reuse_model"]=="aggregate_frequency_independent")
    canonical_step=float(canonical["step_s"])
    canonical_mem=float(canonical["total_memory_bytes"])
    canonical_flops=float(canonical["total_fp32_equivalent_flops"])
    main_verification_dense=DENSE_ACTIVE_BYTES
    native_extra=2*LM_HEAD_BYTES+3*MTP_OTHER_BYTES
    dflash_extra=DFLASH2_BF16_BYTES+LM_HEAD_BYTES+DFLASH2_WINDOW*DFLASH2_KV_BYTES_PER_TOKEN+8*DFLASH2_KV_BYTES_PER_TOKEN
    activation_upper=3*HIDDEN*4*64  # conservative per-step hidden-scale intermediate order, not exact allocator measurement
    lower={
        "evidence":"ANALYTICAL lower bounds from measured GGUF tensor bytes and Phase8 execution decomposition; RX570 bandwidth/application bandwidth UNKNOWN",
        "bandwidth_bytes_per_second":{"rx570_theoretical_max":RX570_THEORETICAL_BW,"coordinator_assumed_effective":RX570_ASSUMED_BW,"measured_application_bandwidth":"UNKNOWN"},
        "dense_verification_traffic_bytes":main_verification_dense,
        "dense_components_unsloth_UD_IQ1_S":comp,
        "native_mtp_additional_dense_traffic_bytes_batch3":native_extra,
        "native_mtp_lm_head_draft_rereads_bytes_batch3":2*LM_HEAD_BYTES,
        "dflash2_additional_traffic_bytes_estimate":dflash_extra,
        "dflash2_exact_serialized_bytes_measured_hf_api":DFLASH2_BF16_BYTES,
        "fusion_removable_intermediate_traffic_upper_bound_bytes_estimate":activation_upper,
        "fusion_upper_bound_fraction_of_dense_step":activation_upper/main_verification_dense,
        "exact_dense_weight_traffic_lower_bound_bytes_per_verification_step":main_verification_dense,
        "lower_bound_reason":"exact execution cannot discard unchanged dense weights that are mathematically used; batching already amortizes them across verification positions; fusion removes activations, not required weight reads",
        "lm_head_exactness_note":"hierarchical vocabulary screening can reduce compute or memory hierarchy traffic only with exact indices/fallback; approximate vocabulary pruning is not lossless and full worst-case weight bytes remain required without a quality-changing compression",
        "dense_matrix_elements":DENSE_MATRIX_ELEMENTS,
        "dense_fp32_equivalent_flops":{"batch3":2*DENSE_MATRIX_ELEMENTS*3,"batch8":2*DENSE_MATRIX_ELEMENTS*8},
        "compute_rates_flops_per_second":{"rx570_effective_fp32_sensitivity":RX570_FP32,"rx570_theoretical_fp32_peak_sensitivity":RX570_FP32_THEORETICAL,"measured":"UNKNOWN"},
        "dflash2_artifact":{"repo":"RadixArk/Qwen4-35B-A3B-Dflash2","parameters":DFLASH2_PARAMS,"bf16_used_storage_bytes":DFLASH2_BF16_BYTES,"block_size":8,"target_layer_ids":[19,23,27,31,35],"external_pooled_AL_T1":4.354,"external_pooled_AL_greedy":4.664,"borrows_target_embedding_and_lm_head":True},
        "canonical_qmoe_fullwidth_dflash_int8_sensitivity":{
            "step_ms_at_145p6GBs_effective2p55TF":canonical_step*1000,
            "accepted_tok_s_at_external_AL4p354":4.354/canonical_step,
            "required_accepted_tokens_per_step":100*canonical_step,
            "accepted_tok_s_at_75pct_external_AL":4.354*0.75/canonical_step,
            "accepted_tok_s_at_50pct_external_AL":4.354*0.5/canonical_step,
            "bandwidth_at_which_external_AL_is_about100toks_GBs":"approximately 75-100; exact value depends on compute/memory overlap and unmeasured kernels",
            "memory_floor_ms_at_145p6GBs_when_compute_not_limiting":canonical_mem/RX570_ASSUMED_BW*1000,
            "optimistic_roofline_step_ms":float(canonical["optimistic_roofline_step_s"])*1000,
            "realistic_component_step_ms":canonical_step*1000,
            "total_memory_bytes_per_verification_iteration":canonical_mem,
            "memory_bytes_per_external_accepted_token":canonical_mem/4.354,
            "total_fp32_equivalent_flops_per_verification_iteration":canonical_flops,
        },
        "timestamp":"2026-12-10",
    }
    (OUT/"HARDWARE_LOWER_BOUNDS.json").write_text(json.dumps(lower,indent=2))

    handoff={
        "agent2_agent3_measurements":"UNKNOWN/BLOCKED; no future handoff data present in repository at analysis time",
        "required_compact_routing_capture":{
            "format":"position-aligned expert ids and router weights for every MoE layer, sequence id, position, domain, draft_or_teacher_forced flag",
            "minimum_sequences":"100 independent sequences per domain; contexts reset between sequences; include native MTP draft trajectories and teacher-forced references",
            "storage":"uint8 expert id top8 + float16 weights per position per layer; sha256 manifest",
            "required_outputs":"window 1/2/3/4/8 unique expert distribution, intersections, autocorrelation, p50/p90/p99, per-layer/domain splits",
        },
        "required_hardware_measurements":["RX570 Vulkan device/driver/memory heaps","application-level int4 expert bandwidth","QSA F16/FP32 indexer timing","native MTP/DFlash acceptance on target prompts"],
        "missing_quality_measurements":["compressed target end-to-end KLD/PPL/domain probes","DFlash integration with quantized/reduced-width target","multimodal/vision regression"],
        "canonical_execution_budget_for_hardware_agents":{
            "configuration":"qmoe0.907_fullwidth512 target + projected INT8 DFlash2, verification width8, 8K context",
            "complete_multimodal_bytes":9698502096,
            "gpu_decode_resident_bytes_projected":int(float(canonical["gpu_decode_resident_bytes_projected"])),
            "host_resident_bytes_projected":3794024416,
            "memory_bytes_per_verification_iteration":canonical_mem,
            "fp32_equivalent_flops_per_verification_iteration":canonical_flops,
            "required_accepted_tokens_per_step":100*canonical_step,
            "minimum_application_bandwidth_GBs_at_external_AL4p354":canonical_mem/(4.354/100)/1e9,
            "minimum_fp32_equivalent_TFLOPs_at_145p6GBs_external_AL4p354":canonical_flops/(4.354/100)/1e12,
            "rx570_measurement_status":"BLOCKED until LOCAL_MICROBENCH.ps1 is run on target hardware"
        },
        "explicit_non_goals":["do not download the full BF16 checkpoint","do not treat external GB300 acceptance as RX570 evidence","do not expand production kernels before local bandwidth/compute falsification"],
    }
    (OUT/"AGENT2_AGENT3_BUDGET_HANDOFF.json").write_text(json.dumps(handoff,indent=2))

    return dense_rows,routing,feas,lower

if __name__=="__main__":
    model_outputs()
    for src in OUT.iterdir():
        if src.is_file():
            dst=RESEARCH/src.name
            dst.write_bytes(src.read_bytes())
