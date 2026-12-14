#!/usr/bin/env python3
"""Build Phase 8 placement, width-runtime, residency and speculation artifacts."""
import csv, json, math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/phase8/gpu_residency"
RESEARCH = ROOT / "research/phase8/gpu_residency"
OUT.mkdir(parents=True, exist_ok=True)

HIDDEN = 2048
LAYERS = 40
EXPERTS = 256
TOPK = 8
BLOCK = 32
Q4_BLOCK_BYTES = 18  # q4_0/iq4_nl: 16 nibble bytes + one fp16 scale per 32 weights
WIDTHS = [96,112,128,144,256,512]

CORE_NO_MTP = 1_855_525_376
MTP_BYTES = 486_792_192
PLE_BYTES = 2_880_195_712
VISION_BYTES = 902_822_144
METADATA_BYTES = 11_006_560
DENSE_ACTIVE_BYTES = 1_569_460_736
GDN_STATE_BYTES = 62_914_560
CACHE_BYTES_PER_ATTN_LAYER_TOKEN_F16 = 2*2*256*2 + 2*128*2
FULL_ATTN_LAYERS = 10
MTP_ATTN_LAYERS = 1
VRAM = 8*1024**3
RAM_TARGET = 24*1024**3
RAM_STRICT = 2*1024**3
RX570_BW = 145.6e9
RX570_FP32 = 2.55e12
RYzenDRAM = 19.2e9

def ceil_block(x, b=BLOCK): return ((x + b - 1)//b)*b

def width_layout(w):
    padded = ceil_block(w)
    gate_up = 2 * (HIDDEN//BLOCK) * Q4_BLOCK_BYTES * w
    down = HIDDEN * (padded//BLOCK) * Q4_BLOCK_BYTES
    per = gate_up + down
    stock_uniform = 2 * (HIDDEN//BLOCK) * Q4_BLOCK_BYTES * padded + down
    logical_params = 3*HIDDEN*w
    padded_params = 2*HIDDEN*w + HIDDEN*padded
    return {
        "width": w,
        "down_padded_width": padded,
        "gate_up_bytes_per_expert_layer": gate_up,
        "down_bytes_per_expert_layer": down,
        "bytes_per_expert_layer": per,
        "stock_uniform_padded_width": padded,
        "stock_uniform_bytes_per_expert_layer": stock_uniform,
        "stock_uniform_experts_total_bytes": stock_uniform*EXPERTS*LAYERS,
        "logical_params_per_expert_layer": logical_params,
        "padded_params_per_expert_layer": padded_params,
        "bits_per_logical_param": per*8/logical_params,
        "gguf_tensor_alignment_padding_bytes": 0,
        "bits_per_padded_param": per*8/padded_params,
        "experts_total_bytes": per*EXPERTS*LAYERS,
        "active_expert_bytes_per_token_batch1": per*TOPK*LAYERS,
        "expert_flops_per_token_batch1": 2*3*HIDDEN*w*TOPK*LAYERS,
        "expert_flops_per_token_batch1_padded_execution": 2*(2*HIDDEN*w + HIDDEN*padded)*TOPK*LAYERS,
    }

def cache_bytes(ctx):
    return ctx*(FULL_ATTN_LAYERS+MTP_ATTN_LAYERS)*CACHE_BYTES_PER_ATTN_LAYER_TOKEN_F16 + GDN_STATE_BYTES


INDEXER_COMPRESS_RATIO = 4
INDEXER_TOP_K = 2048
INDEXER_HEAD_DIM = 128
ATTN_KV_HEADS = 2
ATTN_HEAD_DIM = 256
MTP_OTHER_BYTES = 33_807_360
LM_HEAD_BYTES = 286_064_640
INDEXER_POOLED_KEY_BYTES_CURRENT = INDEXER_HEAD_DIM*2 + INDEXER_HEAD_DIM*4 + INDEXER_HEAD_DIM*4
INDEXER_POOLED_KEY_BYTES_DIRECT_F16 = INDEXER_HEAD_DIM*2

def qsa_parts(ctx, n, pooled_key_bytes=INDEXER_POOLED_KEY_BYTES_CURRENT):
    scan_one_layer = ((ctx + INDEXER_COMPRESS_RATIO - 1)//INDEXER_COMPRESS_RATIO)*pooled_key_bytes
    selected = min(INDEXER_TOP_K + INDEXER_COMPRESS_RATIO - 1, ctx) * 2*ATTN_KV_HEADS*ATTN_HEAD_DIM*2
    tiles = (n + 7)//8
    main = tiles*FULL_ATTN_LAYERS*scan_one_layer + n*FULL_ATTN_LAYERS*selected
    draft = max(0,n-1)*(scan_one_layer + selected)
    catchup = (tiles*scan_one_layer + n*selected) if n > 1 else 0
    return main, draft, catchup

def measured_cpu_controls():
    path = OUT/"INT4_CPU_BENCHMARK.csv"
    controls = {}
    if path.exists():
        rows=list(csv.DictReader(path.open()))
        for w in sorted({int(r["width"]) for r in rows}):
            controls[w] = {}
            for batch in [1,4]:
                vals=[]
                for pt in ["gate_up","down"]:
                    r=next(x for x in rows if int(x["width"])==w and x["projection_type"]==pt and x["kernel_id"]=="q4_fused_avx2" and x["threads"]=="6" and x["batch_size"]==str(batch))
                    vals.append(int(r["median_ns"])/1e9)
                controls[w][f"batch{batch}_three_projection_s"] = 2*vals[0]+vals[1]
    return controls

def cpu_expert_seconds(width, controls, batch=4):
    key=f"batch{batch}_three_projection_s"
    if width in controls:
        return controls[width][key], "MEASURED_VM_CONTROL"
    keys=sorted(controls)
    if not keys: return 0.0, "MISSING"
    lo=max([k for k in keys if k<width], default=keys[0])
    hi=min([k for k in keys if k>width], default=keys[-1])
    if lo==hi: return controls[lo][key], "MEASURED_NEAREST_VM_CONTROL"
    a=controls[lo][key]; b=controls[hi][key]
    return a+(b-a)*(width-lo)/(hi-lo), "PROJECTED_INTERPOLATED_VM_CONTROL"

def adaptive_mtp_bytes(z):
    return MTP_OTHER_BYTES + z["bytes_per_expert_layer"]*EXPERTS

def complete_bytes(w, vision=True, ple=True, adaptive_mtp=True):
    z=width_layout(w)
    mtp = adaptive_mtp_bytes(z) if adaptive_mtp else MTP_BYTES
    return z["experts_total_bytes"] + CORE_NO_MTP + mtp + METADATA_BYTES + (PLE_BYTES if ple else 0) + (VISION_BYTES if vision else 0)

def gpu_expert_step_seconds(z, unique_per_layer, positions):
    memory_s = unique_per_layer*LAYERS*z["bytes_per_expert_layer"]/RX570_BW
    padded_route_flops = 2*(2*HIDDEN*z["width"] + HIDDEN*z["down_padded_width"])
    compute_s = positions*TOPK*LAYERS*padded_route_flops/RX570_FP32
    return max(memory_s, compute_s), memory_s, compute_s

def model():
    controls=measured_cpu_controls()
    widths=[]
    for w in WIDTHS:
        z=width_layout(w)
        cpu_proj, cpu_label = cpu_expert_seconds(w, controls, batch=4)
        cpu_batch1, cpu_batch1_label = cpu_expert_seconds(w, controls, batch=1)
        gpu_bw_per_expert = z["bytes_per_expert_layer"]/RX570_BW
        gpu_flop_per_expert = (2*(2*HIDDEN*w + HIDDEN*z["down_padded_width"]))/RX570_FP32
        stock_diff = (z["stock_uniform_bytes_per_expert_layer"] - z["bytes_per_expert_layer"])*EXPERTS*(LAYERS+1)
        z.update({
            "text_complete_bytes": complete_bytes(w, vision=False, ple=True),
            "multimodal_complete_bytes": complete_bytes(w, vision=True, ple=True),
            "stock_uniform_text_complete_bytes": complete_bytes(w, vision=False, ple=True) + stock_diff,
            "stock_uniform_multimodal_complete_bytes": complete_bytes(w, vision=True, ple=True) + stock_diff,
            "original_mtp_text_complete_bytes": complete_bytes(w, vision=False, ple=True, adaptive_mtp=False),
            "original_mtp_multimodal_complete_bytes": complete_bytes(w, vision=True, ple=True, adaptive_mtp=False),
            "adaptive_mtp_bytes": adaptive_mtp_bytes(z),
            "cpu_batch1_measured_or_projected_s_per_expert_layer_3proj": cpu_batch1,
            "cpu_batch1_evidence": cpu_batch1_label,
            "cpu_measured_or_projected_s_per_expert_layer_3proj": cpu_proj,
            "cpu_evidence": cpu_label,
            "gpu_analytical_bandwidth_s_per_expert_layer_3proj": gpu_bw_per_expert,
            "gpu_analytical_fp32_s_per_expert_layer_3proj": gpu_flop_per_expert,
            "gpu_analytical_bound_s_per_expert_layer_3proj": max(gpu_bw_per_expert,gpu_flop_per_expert),
        })
        widths.append(z)

    with (OUT/"WIDTH_RUNTIME.csv").open("w",newline="") as f:
        fields=["width","down_padded_width","bytes_per_expert_layer","stock_uniform_padded_width","stock_uniform_bytes_per_expert_layer","stock_uniform_experts_total_bytes","stock_uniform_text_complete_bytes","stock_uniform_multimodal_complete_bytes","original_mtp_text_complete_bytes","original_mtp_multimodal_complete_bytes","adaptive_mtp_bytes","gate_up_bytes_per_expert_layer","down_bytes_per_expert_layer","logical_params_per_expert_layer","bits_per_logical_param","gguf_tensor_alignment_padding_bytes","experts_total_bytes","active_expert_bytes_per_token_batch1","expert_flops_per_token_batch1","expert_flops_per_token_batch1_padded_execution","text_complete_bytes","multimodal_complete_bytes","cpu_batch1_measured_or_projected_s_per_expert_layer_3proj","cpu_batch1_evidence","cpu_measured_or_projected_s_per_expert_layer_3proj","cpu_evidence","gpu_analytical_bandwidth_s_per_expert_layer_3proj","gpu_analytical_fp32_s_per_expert_layer_3proj","gpu_analytical_bound_s_per_expert_layer_3proj"]
        wr=csv.DictWriter(f,fieldnames=fields); wr.writeheader(); wr.writerows([{k:z[k] for k in fields} for z in widths])

    # Placement scenarios. GPU is analytically charged for dense/core+MTP+cache; experts may be CPU or GPU.
    placements=[]
    contexts=[8192,131072,1048576]
    reserve_modes=[("no_runtime_reserve",0),("runtime_reserve_512MiB",512*1024**2)]
    for ctx in contexts:
      cb=cache_bytes(ctx)
      for z in widths:
        mandatory = CORE_NO_MTP + adaptive_mtp_bytes(z) + cb
        w=z["width"]
        for rname,reserve in reserve_modes:
          free=max(0,VRAM-mandatory-reserve)
          gpu_frac=max(0,min(1,free/z["experts_total_bytes"]))
          for strategy in ["cpu_experts","partial_gpu_experts","full_gpu_experts"]:
            if strategy=="cpu_experts": frac=0.0
            elif strategy=="partial_gpu_experts": frac=gpu_frac
            else: frac=1.0
            feasible = mandatory+reserve+z["experts_total_bytes"]*frac <= VRAM
            # Batch-3 verification random routing is used because it is the relevant speculative case.
            u=EXPERTS*(1-(1-TOPK/EXPERTS)**3)
            expert_units=u*LAYERS
            gpu_s_all,gpu_mem_all,gpu_compute_all=gpu_expert_step_seconds(z,u,3)
            gpu_s=gpu_s_all*frac
            cpu_s=expert_units*z["cpu_measured_or_projected_s_per_expert_layer_3proj"]*(1-frac)
            # Fixed nonexpert components from PR20 8K MTP batch3, scaled by context attention/cache terms only approximately.
            dense_s=DENSE_ACTIVE_BYTES/RX570_BW
            gdn_s=125_829_120/RX570_BW
            main_attn_b,draft_attn_b,catchup_attn_b=qsa_parts(ctx,3)
            qsa_s=(main_attn_b+draft_attn_b+catchup_attn_b)/RX570_BW
            main_f16_b,draft_f16_b,catchup_f16_b=qsa_parts(ctx,3,INDEXER_POOLED_KEY_BYTES_DIRECT_F16)
            qsa_f16_s=(main_f16_b+draft_f16_b+catchup_f16_b)/RX570_BW
            # MTP draft rereads nonexpert+lm_head plus only routed expert bytes for each sequential draft step;
            # catch-up batches nonexpert weights once and uses unique routed experts for the verification batch.
            draft_weight_b = 2*(MTP_OTHER_BYTES + TOPK*z["bytes_per_expert_layer"] + LM_HEAD_BYTES)
            catchup_weight_b = MTP_OTHER_BYTES + u*z["bytes_per_expert_layer"]
            mtp_s=(draft_weight_b+catchup_weight_b)/RX570_BW
            fixed=dense_s+gdn_s+qsa_s+mtp_s
            fixed_f16=dense_s+gdn_s+qsa_f16_s+mtp_s
            serialized=fixed+gpu_s+cpu_s
            overlap=max(fixed+gpu_s,cpu_s)
            serialized_f16=fixed_f16+gpu_s+cpu_s
            overlap_f16=max(fixed_f16+gpu_s,cpu_s)
            host_bytes=z["experts_total_bytes"]*(1-frac)+PLE_BYTES+VISION_BYTES
            gpu_bytes=mandatory+z["experts_total_bytes"]*frac
            ram_available=max(0,RAM_TARGET-2*1024**3)  # reserve 2 GiB for OS/runtime/file-cache pressure
            disk=max(0,host_bytes-ram_available)
            placements.append({
              "context":ctx,"width":w,"strategy":strategy,"runtime_reserve_mode":rname,
              "gpu_expert_fraction":frac,"placement_feasible":feasible,
              "expert_gpu_bytes":round(z["experts_total_bytes"]*frac),"expert_host_bytes":round(z["experts_total_bytes"]*(1-frac)),
              "mandatory_gpu_bytes_core_mtp_cache":mandatory,"ple_host_bytes":PLE_BYTES,"vision_host_bytes":VISION_BYTES,
              "gpu_resident_bytes_without_ple":gpu_bytes,"host_capacity_bytes_target":RAM_TARGET,
              "host_required_bytes":round(host_bytes),"ram_available_for_residency_bytes":ram_available,"disk_spill_bytes":round(disk),
              "gpu_expert_step_s":gpu_s,"cpu_expert_step_s":cpu_s,"fixed_nonexpert_step_s":fixed,
              "qsa_current_step_s":qsa_s,"qsa_direct_f16_step_s":qsa_f16_s,
              "serialized_step_s":serialized,"ideal_overlap_step_s":overlap,
              "serialized_step_s_direct_f16_qsa":serialized_f16,"ideal_overlap_step_s_direct_f16_qsa":overlap_f16,
              "accepted_tok_s_at_1p35_serialized":1.35/serialized,"accepted_tok_s_at_1p35_ideal_overlap":1.35/overlap,
              "accepted_tok_s_at_1p35_serialized_direct_f16_qsa":1.35/serialized_f16,"accepted_tok_s_at_1p35_ideal_overlap_direct_f16_qsa":1.35/overlap_f16,
              "evidence":"ANALYTICAL_GPU_PLUS_MEASURED_VM_CPU_CONTROL; CUSTOM_MINIMAL_WIDTH_LAYOUT; RX570 execution BLOCKED",
            })
    with (OUT/"PLACEMENT_PARETO.csv").open("w",newline="") as f:
        fields=list(placements[0]); wr=csv.DictWriter(f,fieldnames=fields); wr.writeheader(); wr.writerows(placements)

    residency={
      "evidence":"ANALYTICAL byte-capacity accounting; no runtime allocator/workspace measurement; RX570 execution BLOCKED",
      "constants_bytes":{"core_no_mtp":CORE_NO_MTP,"mtp_original_width512":MTP_BYTES,"ple":PLE_BYTES,"vision":VISION_BYTES,"metadata":METADATA_BYTES,"dense_active_pr20":DENSE_ACTIVE_BYTES,"gdn_state":GDN_STATE_BYTES},
      "capacities_bytes":{"rx570_vram_gib8":VRAM,"target_ram_gib24":RAM_TARGET,"strict_ram_gib2":RAM_STRICT,"strict_vram_gib3":3*1024**3},
      "cache_bytes":{str(c):cache_bytes(c) for c in contexts},
      "widths":widths,
      "complete_totals":[{"width":w,"text_complete_bytes":complete_bytes(w,False,True),"multimodal_complete_bytes":complete_bytes(w,True,True),"original_mtp_text_complete_bytes":complete_bytes(w,False,True,False),"original_mtp_multimodal_complete_bytes":complete_bytes(w,True,True,False)} for w in WIDTHS],
      "strict_analysis":{
        "strict_total_ram_vram_bytes":RAM_STRICT+3*1024**3,
        "width96_text_complete_bytes":complete_bytes(96,False,True),
        "width96_multimodal_complete_bytes":complete_bytes(96,True,True),
        "width96_active_expert_bytes_per_token_batch1":width_layout(96)["active_expert_bytes_per_token_batch1"],
        "ssd100MBs_expert_only_upper_bound_tok_s_batch1":100e6/width_layout(96)["active_expert_bytes_per_token_batch1"],
        "cache128K_bytes":cache_bytes(131072),
        "cache1M_bytes":cache_bytes(1048576),
        "note":"strict RAM/VRAM cannot residently hold even the smallest arithmetic complete artifact; SSD streaming of width96 batch1 active experts alone has a 0.942 tok/s upper bound before dense/core/cache effects, and 128K f16 cache exceeds either strict RAM or strict VRAM individually"
      },
      "strict_note":"strict profile is NO-GO by combined residency and SSD streaming bounds; placement rows are capacity screens, not proof of a working runtime",
    }
    (OUT/"MEMORY_RESIDENCY.json").write_text(json.dumps(residency,indent=2))

    # Speculation break-even surfaces at 8K. Simplified transparent component model:
    # dense+GDN fixed per verification step; QSA scales with positions; draft cost scales with draft steps.
    rows=[]
    dense=DENSE_ACTIVE_BYTES/RX570_BW
    gdn=125_829_120/RX570_BW
    draft_attn_per_step=(qsa_parts(8192,2)[1]/max(1,1))/RX570_BW
    for n in [1,2,3,4,8]:
      random_u=EXPERTS*(1-(1-TOPK/EXPERTS)**n)
      for reuse_name,u in [("independent_random",random_u),("half_reuse_control",(random_u+TOPK)/2),("perfect_reuse_control",TOPK)]:
        for z in widths:
          expert_gpu,expert_gpu_mem,expert_gpu_compute=gpu_expert_step_seconds(z,u,n)
          main_attn_b,draft_attn_b,catchup_attn_b=qsa_parts(8192,n)
          attn_s=(main_attn_b+draft_attn_b+catchup_attn_b)/RX570_BW
          main_f16_b,draft_f16_b,catchup_f16_b=qsa_parts(8192,n,INDEXER_POOLED_KEY_BYTES_DIRECT_F16)
          attn_f16_s=(main_f16_b+draft_f16_b+catchup_f16_b)/RX570_BW
          draft_weight_per_step=(MTP_OTHER_BYTES + TOPK*z["bytes_per_expert_layer"] + LM_HEAD_BYTES)/RX570_BW
          catchup_weight_s=(MTP_OTHER_BYTES + u*z["bytes_per_expert_layer"])/RX570_BW
          for draft_mult in [0.5,1.0,2.0]:
            for rollback_mult in [1.0,1.5,2.0]:
              step=dense+gdn*rollback_mult+attn_s+expert_gpu
              step_f16=dense+gdn*rollback_mult+attn_f16_s+expert_gpu
              if n>1:
                extra=(n-1)*draft_weight_per_step*draft_mult + catchup_weight_s
                step += extra
                step_f16 += extra
              req=100*step
              req_f16=100*step_f16
              rows.append({
                "verification_batch_positions":n,"expert_reuse_model":reuse_name,"unique_experts_per_layer":u,
                "width":z["width"],"draft_cost_multiplier":draft_mult,"gdn_rollback_catchup_multiplier":rollback_mult,
                "analytical_step_s":step,"analytical_step_s_direct_f16_qsa":step_f16,"gpu_expert_memory_step_s":expert_gpu_mem,"gpu_expert_compute_step_s":expert_gpu_compute,"required_accepted_tokens_per_step_for_100toks":req,"required_accepted_tokens_per_step_for_100toks_direct_f16_qsa":req_f16,
                "max_possible_acceptance_ratio_needed":req/n,
                "accepted_tok_s_at_assumed_1p0":(1.0/step if n>=1 else ""),"accepted_tok_s_at_assumed_1p35":(1.35/step if n>=1.35 else ""),"accepted_tok_s_at_assumed_1p5":(1.5/step if n>=1.5 else ""),"accepted_tok_s_at_assumed_2p0":(2.0/step if n>=2 else ""),
                "feasible_at_100_if_required_acceptance_le_batch":req<=n,"feasible_at_100_if_required_acceptance_le_batch_direct_f16_qsa":req_f16<=n,
                "evidence":"ANALYTICAL_FULL_GPU_EXPERT_SENSITIVITY; CUSTOM_MINIMAL_WIDTH_LAYOUT; CAPACITY_NOT_ENFORCED; acceptance/routing/draft cost not measured"
              })
    with (OUT/"SPECULATION_BREAK_EVEN.csv").open("w",newline="") as f:
        fields=list(rows[0]); wr=csv.DictWriter(f,fieldnames=fields); wr.writeheader(); wr.writerows(rows)

    for name in ["WIDTH_RUNTIME.csv","PLACEMENT_PARETO.csv","SPECULATION_BREAK_EVEN.csv","MEMORY_RESIDENCY.json","INT4_CPU_BENCHMARK.csv"]:
        src=OUT/name
        if src.exists():
            (RESEARCH/name).write_bytes(src.read_bytes())

if __name__=="__main__":
    RESEARCH.mkdir(parents=True,exist_ok=True)
    model()
    print("wrote phase8 outputs")
