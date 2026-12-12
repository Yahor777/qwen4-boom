#!/usr/bin/env python3
"""Build Phase 10 DFlash2 integration, routing, adaptive-width and budget artifacts."""
import csv, json, math, hashlib
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'research/phase10/dflash_integration'
RES=ROOT/'results/phase10/dflash_integration'
OUT.mkdir(parents=True,exist_ok=True)
RES.mkdir(parents=True,exist_ok=True)

# Verified model constants carried from the exact PR33 tensor/GGUF ledger.
HIDDEN=2048; LAYERS=40; EXPERTS=256; TOPK=8; CTX=8192
DENSE_ACTIVE_BYTES=1_569_460_736
GDN_STATE_IO_BYTES=125_829_120       # read+write, one verification call, 30 layers
DENSE_MATRIX_ELEMENTS=2_316_009_472
LM_HEAD_BYTES=286_064_640
LM_HEAD_MATRIX_ELEMENTS=508_559_360
QMOE_EXPERT_BYTES_PER_LAYER=3_653_793_520/(256*40)
QMOE_WIDTH512_ROUTE_FLOPS=2*(2*HIDDEN*512+HIDDEN*512)
BW=145.6e9; FP32=2.55e12
INDEXER_SCAN_BYTES=2_621_440; SELECTED_KV_BYTES=4_200_448
FULL_ATTN_LAYERS=10
CORE_NO_MTP=1_855_525_376; VISION=902_822_144; META=11_006_560
MIXED6_PLE=2_894_923_104
PLE_BASE17_NESTED_EXACT=2_741_319_664
PLE_BASE17_FIXEDROW_MINIMAL=2_720_069_184
QMOE_EXPERT_PAYLOAD=3_653_793_520

# Exact RadixArk DFlash2 architecture/header facts. BF16 tensor payload inventory came from the safetensors header;
# Q8/Q4_K_M facts came from HTTP-range GGUF metadata only, with no weight payload download.
DFLASH_LAYER_ELEMS=246_415_360
DFLASH_FC_ELEMS=20_971_520
DFLASH_SELECTOR_HIDDEN_ELEMS=524_288
DFLASH_LINEAR_ELEMS=DFLASH_LAYER_ELEMS+DFLASH_FC_ELEMS+DFLASH_SELECTOR_HIDDEN_ELEMS
DFLASH_SELECTOR_TOPK=16; DFLASH_WIDTH=8; DFLASH_WINDOW=2048; DFLASH_KV_BYTES_PER_TOKEN=5120
DFLASH_SELECTOR_ROW_ACCESSES=1+16*6+16*7  # anchor predecessor + candidate predecessors + successors at width8

def gguf_tensors(quant):
    return json.loads((RES/'input_evidence/DFLASH_GGUF_METADATA_INVENTORY.json').read_text())[quant]['tensors']

def gguf_payload_sum(quant, pred):
    return sum((t['payload_bytes'] or 0) for t in gguf_tensors(quant) if pred(t['name']))

def gguf_dense_read_bytes(quant):
    return gguf_payload_sum(quant,lambda n:not ('selector_predecessor' in n or 'selector_successor' in n))

DFLASH_VARIANTS={
 'bf16_official': dict(file_bytes=801_484_032,dense_read_bytes=536_037_888,selector_row_bytes=512,evidence='MEASURED_REMOTE_HF_FILE_SIZE_AND_SAFETENSORS_HEADER'),
 'q8_0_gguf': dict(file_bytes=431_124_512,dense_read_bytes=gguf_dense_read_bytes('q8_0'),selector_row_bytes=272,evidence='MEASURED_REMOTE_GGUF_METADATA'),
 'q4_k_m_gguf': dict(file_bytes=240_356_608,dense_read_bytes=gguf_dense_read_bytes('q4_k_m'),selector_row_bytes=144,evidence='MEASURED_REMOTE_GGUF_METADATA'),
}
EXTERNAL_AL={'GSM8K':5.535,'MATH500':5.017,'HumanEval':4.519,'MBPP':4.521,'AIME':3.982,'MT-Bench':2.785}

def sha256(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def uniform_unique(n): return EXPERTS*(1-(1-TOPK/EXPERTS)**n)

def expected_adjacent_window_overlap(freq, width):
    # Exact independent-control expectation for adjacent disjoint windows:
    # sum_e E[min(X_e,Y_e)]/width, where X_e,Y_e are independent Binomial(width,p_e).
    # E[min(X,Y)] = sum_k P[X>=k] P[Y>=k].
    total=0.0
    for p in freq:
        cdf=[];acc=0.0
        for k in range(width+1):
            acc += math.comb(width,k)*(p**k)*((1-p)**(width-k))
            cdf.append(acc)
        total += sum((1.0-cdf[k-1])**2 for k in range(1,width+1))
    return total/(TOPK*width)

def target_components(n,unique):
    attn_bytes=((n+7)//8)*FULL_ATTN_LAYERS*INDEXER_SCAN_BYTES+n*FULL_ATTN_LAYERS*SELECTED_KV_BYTES
    dense_mem=(DENSE_ACTIVE_BYTES+GDN_STATE_IO_BYTES)/BW
    # Delta-net recurrence operations are separate from weight matmuls. Derived from the Vulkan shader loop:
    # per state element: kv reduction is two multiplies plus an add (3), state update is two multiplies plus an add (3), attention output is multiply plus add (2). Exponent/scalar/reduction work is additional backend-dependent cost.
    gdn_recur_flops=n*30*32*8*128*128
    dense_comp=(2*DENSE_MATRIX_ELEMENTS*n+gdn_recur_flops)/FP32
    expert_mem=unique*LAYERS*QMOE_EXPERT_BYTES_PER_LAYER/BW
    expert_comp=n*TOPK*LAYERS*QMOE_WIDTH512_ROUTE_FLOPS/FP32
    return dict(attention_bytes=attn_bytes,attention_s=attn_bytes/BW,dense_memory_s=dense_mem,
                dense_compute_s=dense_comp,gdn_recurrent_flops=gdn_recur_flops,
                expert_memory_s=expert_mem,expert_compute_s=expert_comp,
                base_s=max(dense_mem,dense_comp)+attn_bytes/BW+max(expert_mem,expert_comp))

def draft_components(n,variant,kv_mode='low'):
    v=DFLASH_VARIANTS[variant]
    # Lower bound: KV history is streamed once per layer; upper bound: each of n positions rereads it.
    kv_base=DFLASH_WINDOW*DFLASH_KV_BYTES_PER_TOKEN
    kv_write=n*DFLASH_KV_BYTES_PER_TOKEN
    kv=kv_base+kv_write if kv_mode=='low' else n*kv_base+kv_write
    selector_rows=16*max(0,n-1)+(1 if n>1 else 0)+16*max(0,n-2)
    selector=selector_rows*v['selector_row_bytes']
    feature=n*5*HIDDEN*4
    logits=n*248320*4
    mem=v['dense_read_bytes']+selector+LM_HEAD_BYTES+kv+feature+logits
    attn_flops=n*5*2*2*16*DFLASH_WINDOW*128
    transition_flops=2*256*16*((1 if n>1 else 0)+16*max(0,n-2))
    # Injection is a separate graph pass: fused target features are projected to K and V for each layer.
    # Width8: 5 layers x 2 matrices x 2 flop x 2048x256 x 8 positions = 83,886,080.
    inject_kv_flops=n*5*2*2*HIDDEN*256
    # selector_hidden is already included in DFLASH_LINEAR_ELEMS; only the pairwise transition lattice is extra here.
    flops=2*DFLASH_LINEAR_ELEMS*n+2*LM_HEAD_MATRIX_ELEMENTS*n+attn_flops+transition_flops+inject_kv_flops
    return dict(memory_bytes=mem,memory_s=mem/BW,flops=flops,compute_s=flops/FP32,
                step_s=max(mem/BW,flops/FP32),kv_bytes=kv,selector_gather_bytes=selector,
                activation_logits_bytes=logits,target_feature_bytes=feature)

def write_csv(path,rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys()));w.writeheader();w.writerows(rows)

def routing_rows():
    z=np.load(RES/'input_evidence/layer10_expert_compact_capture.npz',allow_pickle=True)
    ids=z['ordered_routing_sequence_ids_all_positions'].astype(int)
    N=len(ids); nseq=5; L=N//nseq
    freq=np.bincount(ids.ravel(),minlength=256)/(N*8)
    rows=[]
    for width in [1,2,4,8,16]:
        seq_means=[]; vals=[]; intersections=[]; overlaps=[]
        for s in range(nseq):
            a=ids[s*L:(s+1)*L]
            usable=(L//width)*width
            sv=[]; prev=None
            for st in range(0,usable,width):
                cur=a[st:st+width].ravel()
                uniq=len(set(cur));sv.append(uniq);vals.append(uniq)
                counts={}
                for x in cur:counts[int(x)]=counts.get(int(x),0)+1
                if prev is not None:
                    inter=set(prev)&set(counts)
                    intersections.append(len(inter))
                    overlaps.append(sum(min(prev[e],counts.get(e,0)) for e in inter)/(TOPK*width))
                prev=counts
            seq_means.append(float(np.mean(sv)))
        sd=float(np.std(seq_means,ddof=1)) if width>1 else 0.0
        ci=2.7764451051977987*sd/math.sqrt(nseq) if width>1 else 0.0  # Student-t df=4 two-sided 95% for 5 documents
        independent=sum(1-(1-min(1.0,TOPK*p))**width for p in freq)
        uniform=uniform_unique(width)
        ind_overlap=expected_adjacent_window_overlap([min(1.0,TOPK*p) for p in freq],width)
        uni_overlap=expected_adjacent_window_overlap([TOPK/EXPERTS]*EXPERTS,width)
        overlap_mean=float(np.mean(overlaps)) if overlaps else 1.0
        rows.append(dict(window=width,nonoverlapping_windows=len(vals),adjacent_window_pairs=len(overlaps),unique_experts_mean=np.mean(vals),unique_p10=np.quantile(vals,.1),unique_p50=np.quantile(vals,.5),unique_p90=np.quantile(vals,.9),unique_max=max(vals),
            per_sequence_means=';'.join(f'{x:.6f}' for x in seq_means),sequence_mean_ci95_halfwidth=ci,
            adjacent_window_intersection_experts_mean=np.mean(intersections) if intersections else TOPK,
            adjacent_window_weighted_overlap_mean=overlap_mean,
            independent_frequency_expected_weighted_overlap=ind_overlap,uniform_expected_weighted_overlap=uni_overlap,
            independent_frequency_expected_unique=independent,uniform_expected_unique=uniform,
            measured_vs_independent_unique_ratio=np.mean(vals)/independent if width>1 else 1.0,
            measured_vs_uniform_unique_ratio=np.mean(vals)/uniform if width>1 else 1.0,
            measured_vs_independent_overlap_ratio=overlap_mean/ind_overlap if ind_overlap else float('inf'),
            measured_vs_uniform_overlap_ratio=overlap_mean/uni_overlap if uni_overlap else float('inf'),
            sequence_boundaries='5 contiguous 512-position documents; non-overlapping windows never cross multiples of 512',
            evidence='MEASURED layer10 ordered expert IDs only; not extrapolated to all 40 layers; weighted overlap=sum min(expert counts in adjacent windows)/(8*window expert slots)'))
    return rows

def build():
    # Routing reuse
    rr=routing_rows(); write_csv(OUT/'REAL_ROUTING_REUSE.csv',rr)
    manifest=json.loads((RES/'input_evidence/CAPTURE_MANIFEST.json').read_text())
    npz_sha=sha256(RES/'input_evidence/layer10_expert_compact_capture.npz')
    sha_ok=npz_sha==manifest['artifacts']['layer10_expert_compact_capture_npz']['sha256']

    # Graph ledger: source-level components, both PR33 treatment and corrected treatment.
    q8=DFLASH_VARIANTS['q8_0_gguf']; q4=DFLASH_VARIANTS['q4_k_m_gguf']; bf=DFLASH_VARIANTS['bf16_official']
    graph=[]
    def grow(component,pr33,pr33_bytes,pr33_flops,corr,corr_bytes,corr_flops,dep,evidence):
        graph.append(dict(component=component,pr33_treatment=pr33,pr33_bytes_or_model=pr33_bytes,pr33_flops_or_model=pr33_flops,
            corrected_treatment=corr,corrected_bytes_width8=corr_bytes,corrected_fp32_equivalent_flops_width8=corr_flops,
            dependency=dep,evidence=evidence))
    d8=draft_components(8,'q8_0_gguf')
    grow('draft dense 5-layer matrices','charged complete serialized draft payload',395158784,'2*395158784*n','charge only dense layer matrices; fc/selector rows itemized separately; selector codebooks are row-gathered',gguf_payload_sum('q8_0',lambda n:n.startswith('blk.') and n.endswith('.weight') and 'conv_base' not in n and 'norm' not in n),2*DFLASH_LAYER_ELEMS*8,'inside draft token block','MEASURED_REMOTE_GGUF_METADATA + ANALYTICAL graph audit')
    grow('selector predecessor/successor codebooks','charged as if full 254MB BF16 payload was streamed',255328256,'included in parameter-proportional FLOPs','209 logical row gathers maximum at width8/topk16; duplicates may reduce traffic',d8['selector_gather_bytes'],2*256*16*(1+16*6),'after draft logits/top-k','ANALYTICAL exact row-count from selector lattice source')
    grow('selector hidden projection weight','not itemized',0,'included in parameter-proportional FLOPs','rank256 hidden gate matrix is read once per block',gguf_payload_sum('q8_0',lambda n:n=='selector_hidden.weight'),2*DFLASH_SELECTOR_HIDDEN_ELEMS*8,'before selector transition scoring','MEASURED_REMOTE_GGUF_METADATA + ANALYTICAL graph audit')
    grow('target LM-head reuse by draft','one additional full head read + compute per block',LM_HEAD_BYTES,2*LM_HEAD_MATRIX_ELEMENTS*8,'unchanged: borrowed target head is reread; sharing cache residency does not make HBM traffic zero',LM_HEAD_BYTES,2*LM_HEAD_MATRIX_ELEMENTS*8,'after draft final norm,before selector','ANALYTICAL graph audit')
    grow('draft attention and sliding KV history','single 2048-token cache read plus width writes',10526720,0,'low/high bounds: one-pass tiled read vs per-position reread; qk+av FLOPs added',d8['kv_bytes'],8*5*2*2*16*DFLASH_WINDOW*128,'inside 5 draft layers','ANALYTICAL backend-dependent bound')
    grow('target feature capture + fc injection','not separately itemized',0,0,'fc weight read once plus 5 hidden taps x width positions; small but nonzero',gguf_payload_sum('q8_0',lambda n:n=='fc.weight')+d8['target_feature_bytes'],2*DFLASH_FC_ELEMS*8,'after target forward,before draft KV injection','MEASURED_REMOTE_GGUF_METADATA + ANALYTICAL source audit')
    grow('injected draft K/V projections','not separately itemized',0,0,'separate injection graph reapplies layer wk/wv to fused target features; weights may be cache-resident but compute is additional',0,8*5*2*2*HIDDEN*256,'after fc injection,before draft KV cache write','ANALYTICAL upstream graph audit')
    grow('draft norm and conv-base tensors','not itemized',0,0,'small F32 norm/conv-base tensors read once per block; elementwise ops not represented as matmul FLOPs',gguf_payload_sum('q8_0',lambda n:(n.startswith('blk.') and (('conv_base' in n) or ('norm' in n))) or n in ['enc.output_norm.weight','output_norm.weight']),0,'inside draft token block','MEASURED_REMOTE_GGUF_METADATA + ANALYTICAL graph audit')
    grow('draft logits activation traffic for top-k','not itemized',0,0,'248320 fp32 logits per position are materialized/read by top-k',d8['activation_logits_bytes'],0,'after draft LM head','ANALYTICAL activation audit')
    grow('GDN recurrent state update','state read+write bytes included but recurrence FLOPs omitted',GDN_STATE_IO_BYTES,0,'eight logical FP32 operations per state element/token added; replay of rejected suffix adds up to width extra token recurrences',GDN_STATE_IO_BYTES,8*30*32*8*128*128,'inside every target GDN layer','ANALYTICAL Vulkan shader audit')
    grow('GDN rollback/catch-up','lumped as 2x state traffic without semantic split',GDN_STATE_IO_BYTES,0,'Qwen4 uses replay mode, not 7 full state snapshot planes; pending input storage is small, but up to width extra recurrence work may be incurred','backend-dependent','up to width*94,371,840 extra FLOPs','verification rejection rollback','ANALYTICAL source audit')
    grow('synchronization/dequantization','not measured',0,0,'no RX570 measurement; q4/q8 dequantization cost cannot be represented by logical FP32 FLOPs',0,0,'every quantized matmul','BLOCKED hardware evidence')
    grow('accepted-token accounting','external benchmark AL reused with caveat',0,0,'AL values are domain-dependent BF16/NVFP4/GB300/concurrency64; exact greedy output does not imply same AL on compressed target',0,0,'server verification loop','EXTERNAL non-target evidence')
    write_csv(OUT/'DFLASH_GRAPH_LEDGER.csv',graph)

    # Adaptive/break-even surface. Width-dependent target and draft cost; no invented acceptance.
    rows=[]
    upperci={int(r['window']):float(r['unique_experts_mean'])+float(r['sequence_mean_ci95_halfwidth']) for r in rr}
    routing={'uniform':lambda n:uniform_unique(n),'layer10_measured_upperci':lambda n:upperci.get(n,uniform_unique(n))}
    for model,ufn in routing.items():
      for w in [1,2,4,8]:
        tc=target_components(w,ufn(w))
        for variant in ['q8_0_gguf','q4_k_m_gguf']:
          dc=draft_components(w,variant)
          step=tc['base_s']+dc['step_s']
          req=100*step
          rows.append(dict(policy=f'fixed_dflash2_width{w}_{variant}',routing_model=model,verification_width=w,step_s=step,
            target_step_s=tc['base_s'],draft_step_s=dc['step_s'],required_accepted_tokens_per_step_for_100=req,
            throughput_if_one_token_per_step=1/step,throughput_if_width_tokens_per_step=w/step,
            measured_or_external_acceptance='NONE',accepted_tokens_divided_by_total_wall_time='BLOCKED_NO_E2E_RUNTIME',policy_accesses_future=False,
            exactness='greedy exact if match verification correct; probabilistic q algebra exact only if top-k q equals actual normalized conditional sampling law',
            evidence='ANALYTICAL projection; no end-to-end wall-time measurement'))
    # fixed references
    rows.append(dict(policy='fixed_native_mtp_width3_pr33_reference',routing_model='uniform',verification_width=3,step_s=0.01997804967091996,
        target_step_s=0.015255802646670976,draft_step_s=0.004722247024248983,required_accepted_tokens_per_step_for_100=1.997804967091996,
        throughput_if_one_token_per_step=50.055,throughput_if_width_tokens_per_step=150.165,measured_or_external_acceptance='assumed_native_1.35_only',
        accepted_tokens_divided_by_total_wall_time='BLOCKED_NO_E2E_RUNTIME',policy_accesses_future=False,
        exactness='greedy matching can be target-exact; probabilistic q not established',evidence='ANALYTICAL PR33 reference recalculated'))
    tb=target_components(1,uniform_unique(1))
    rows.append(dict(policy='draft_bypass_normal_target_decode',routing_model='uniform',verification_width=1,step_s=tb['base_s'],
        target_step_s=tb['base_s'],draft_step_s=0.0,required_accepted_tokens_per_step_for_100=100*tb['base_s'],
        throughput_if_one_token_per_step=1/tb['base_s'],throughput_if_width_tokens_per_step=1/tb['base_s'],measured_or_external_acceptance='exactly_one_token_per_decode_by_construction',
        accepted_tokens_divided_by_total_wall_time='ANALYTICAL_NORMAL_DECODE_NO_DRAFT_RUNTIME',policy_accesses_future=False,
        exactness='ordinary target decoding; no speculative exactness question',evidence='ANALYTICAL projection; no end-to-end wall-time measurement'))
    for pol in ['adaptive_width_1_2_4_8_ema_acceptance','suffix_cache_assisted']:
      rows.append(dict(policy=pol,routing_model='unknown',verification_width='dynamic' if 'adaptive' in pol else 1,step_s='UNKNOWN',
        target_step_s='UNKNOWN',draft_step_s='UNKNOWN',required_accepted_tokens_per_step_for_100='UNKNOWN',
        throughput_if_one_token_per_step='UNKNOWN',throughput_if_width_tokens_per_step='UNKNOWN',measured_or_external_acceptance='NONE',
        accepted_tokens_divided_by_total_wall_time='BLOCKED_NO_E2E_RUNTIME',policy_accesses_future=False,
        exactness='can be exact only behind correct greedy/rejection verification',evidence='BLOCKED: upstream has no causal adaptive-width policy or suffix-cache implementation measurement'))
    write_csv(OUT/'ADAPTIVE_VERIFICATION.csv',rows)

    # Global budget.
    inv=json.loads((RES/'input_evidence/DFLASH_GGUF_METADATA_INVENTORY.json').read_text())
    configs=[]
    def cfg(name,draft,ple,experts,quality):
        base=CORE_NO_MTP+VISION+META+ple+draft
        total=base+experts
        return dict(configuration=name,core_excluding_mtp_bytes=CORE_NO_MTP,vision_bytes=VISION,metadata_bytes=META,ple_bytes=ple,
            draft_bytes=draft,expert_bytes=experts,total_bytes=total,margin_to_10gb_bytes=10_000_000_000-total,
            maximum_average_expert_bpw_at_10gb=8*(10_000_000_000-base)/(256*40*3*2048*512),quality_status=quality,
            evidence='MEASURED_REMOTE_GGUF_METADATA for q8/q4 draft; ANALYTICAL exact layout totals; no quality approval')
    configs.append(cfg('mixed6_ple_qmoe_experts_q8_dflash2',q8['file_bytes'],MIXED6_PLE,QMOE_EXPERT_PAYLOAD,'NOT_QUALITY_APPROVED'))
    configs.append(cfg('mixed6_ple_qmoe_experts_q4km_dflash2',q4['file_bytes'],MIXED6_PLE,QMOE_EXPERT_PAYLOAD,'NOT_QUALITY_APPROVED'))
    configs.append(cfg('base17_fixedrow_minimal_qmoe_experts_bf16_gguf_dflash2',bf['file_bytes'],PLE_BASE17_FIXEDROW_MINIMAL,QMOE_EXPERT_PAYLOAD,'NOT_QUALITY_APPROVED'))
    configs.append(cfg('base17_nested_index_qmoe_experts_bf16_gguf_dflash2',bf['file_bytes'],PLE_BASE17_NESTED_EXACT,QMOE_EXPERT_PAYLOAD,'NOT_QUALITY_APPROVED'))
    configs.append(cfg('mixed6_ple_qmoe_experts_bf16_gguf_dflash2_exact',bf['file_bytes'],MIXED6_PLE,QMOE_EXPERT_PAYLOAD,'NOT_QUALITY_APPROVED_AND_STORAGE_FAIL'))
    budget=dict(
      ledger_basis='single tensor-level decimal-byte ledger; no unavailable memory counted as free',
      constants=dict(core_excluding_mtp=CORE_NO_MTP,vision=VISION,metadata=META,mixed6_ple=MIXED6_PLE,base17_fixedrow_minimal=PLE_BASE17_FIXEDROW_MINIMAL,base17_nested_index_exact=PLE_BASE17_NESTED_EXACT,qmoe_expert_payload=QMOE_EXPERT_PAYLOAD),
      draft_gguf_inventory_summary={k:{'file_bytes':v['file_size_bytes'],'payload_total_bytes':v['payload_total_bytes'],'metadata_and_padding_bytes':v['metadata_and_padding_bytes']} for k,v in inv.items() if k in ['q4_k_m','q8_0']},draft_tokenizer_cross_artifact=inv.get('cross_artifact'),
      configurations=configs,
      coordinator_correction='The approximately 9.934GB BF16/base-PLE figure counts only raw 17-byte row payloads and omits both PLE metadata and the real GGUF draft metadata. A minimal fixed-row base17 layout with only header+scale-codebook metadata is 9,944,700,816 bytes; preserving the nested mixed6 random-access index overhead gives 9,965,951,296 bytes.',
      sha256_routing_capture=npz_sha,routing_sha256_matches_manifest=sha_ok,
      quality_boundary='Neither QMoE experts nor compact mixed6/base17 PLE is quality-approved; fitting bytes is not GO.')
    (OUT/'GLOBAL_BUDGET.json').write_text(json.dumps(budget,indent=2,ensure_ascii=False))

    # Hardware feasibility rows.
    hw=[
      dict(component='upstream DFlash2 graph ops',status='ANALYTICAL_COMPATIBLE',detail='top_k/get_rows/concat/pad/mul_mat/flash-attention paths exist in Vulkan backend; no CUDA-only DFlash2 op identified',evidence='source inspection'),
      dict(component='Qwen4 GDN replay rollback',status='ANALYTICAL_COMPATIBLE',detail='gated_delta_net_ext replay exists in Vulkan shader and supports S_v=128 F32; RX570 device support/performance not measured',evidence='source inspection'),
      dict(component='Q4_K/Q8_0 quantized matmul',status='ANALYTICAL_COMPATIBLE_UNVALIDATED',detail='generic Vulkan quantized mul_mat support exists, but shape-specific batch8 performance and numerics on gfx803/Polaris are unmeasured',evidence='source inspection'),
      dict(component='RX570 memory bandwidth',status='BLOCKED',detail='145.6GB/s remains assumed, not measured; no user local CSV ingested',evidence='blocked'),
      dict(component='RX570 synchronization/device memory',status='BLOCKED',detail='no Vulkan device on VM; allocation, subgroup, fence and queue behavior cannot be validated',evidence='blocked'),
      dict(component='end-to-end DFlash2 throughput',status='BLOCKED',detail='upstream PR is open/conflicted; no converted target integration and no RX570 runtime measurement',evidence='blocked'),
      dict(component='LOCAL_MICROBENCH',status='RETAINED',detail='corrected PR33 script copied beside Phase10 artifacts; run locally on Ryzen5600+RX570 and provide CSV',evidence='artifact'),
    ]
    write_csv(OUT/'HARDWARE_FEASIBILITY.csv',hw)

    # Exactness tests directory README.
    (OUT/'EXACTNESS_TESTS').mkdir(exist_ok=True)
    (OUT/'EXACTNESS_TESTS/README.md').write_text('''# Phase 10 exactness tests\n\nCPU-only model-free tests. Run:\n\n```bash\npython3 -m pytest experiments/phase10/dflash_integration -q\n```\n\nThey test three separate claims:\n\n1. greedy match verification is target-sequence equivalent independent of draft mistakes;\n2. speculative rejection is distribution-preserving for any normalized proposal `q` actually used by the draft sampler, including a top-k-only support;\n3. reporting raw/unnormalized scores instead of the actual normalized conditional sampling law breaks the identity. Thus upstream normalization is necessary; end-to-end integration still has to prove that the same float32 top-k probabilities are used for sampling and verification.\n''')

    # Upstream compatibility.
    (OUT/'UPSTREAM_COMPATIBILITY.md').write_text(f'''# Phase 10 — upstream DFlash2 compatibility audit

## Вердикт

Upstream llama.cpp PR33695 — полезная реализация- reference, но **не drop-in integration** для этой ветки. PR открыт, имеет merge conflict и maintainer-requested structural changes. Минимальный runtime patch мал because large generic DFlash/DSpark machinery already exists, но это также означает, что final PR не содержит complete conversion/tokenizer integration evidence.

Инспектированы: upstream commits `c57ff498`→`a659fb2e6`, `src/models/dflash.cpp`, `src/models/dflash2.cpp`, `common/speculative.cpp`, `common/sampling.cpp`, server verification/rollback, Vulkan kernels и remote GGUF metadata. Полные веса не скачивались.

## Verified architecture and tokenizer facts

RadixArk DFlash2: hidden2048, 5 sliding-attention layers, window2048, heads16/KV2/head dim128, intermediate6144, block8, conv kernel2/group16, selector rank256/top-k16, target taps GGUF `[20,24,28,32,36]` after converter indexing. Draft has no token embedding or LM head tensors; upstream borrows both from target.

Tokenizer byte-level compatibility is now verified for the inspected artifacts: Q8_0 and Q4_K_M draft GGUFs have identical token/token-type/merge SHA256 digests, and Q8_0 matches the first shard of the Unsloth Qwen4-35B-A3B target GGUF. This proves metadata compatibility for those artifacts, not correctness of conversion for a future custom target. Existing conversion used a fragile `super(type(self), self).set_vocab()` patch for `tokenizer-compat`; upstream commenters report conversion failure/issue #33728. Final upstream diff deliberately removed conversion changes after review, so there is no reviewed conversion path in PR33695.

## Feature source and hidden taps

`llama_model_dflash2_default_layer_input` hardcodes `ATTN_MIX` only for target arch `QWEN4EXP` and type `35B_A3B`; otherwise default mean/head input is used. Runtime searches metadata key `dflash.target.feature_source` with values `attn_mix|mean`. However inspected remote Q4_K_M metadata instead contains legacy key `dflash.target_feature=hc_mixed`, while Q8_0 metadata has neither key. Therefore exact feature capture currently depends on hardcoded target type fallback, not draft-declared metadata. For a custom compressed GGUF whose type metadata changes, capture can silently become wrong. Smallest fix: write/read one explicit key and validate it against the training recipe before conversion/runtime.

## Exactness

Greedy match verification can preserve the deterministic target path even if the draft is quantized or wrong; errors reduce acceptance, not correctness, provided rollback is correct.

Probabilistic mode is **algebraically exact only under a narrower condition**: the verifier's `q` must be the same normalized conditional distribution actually used to sample each draft token. A top-k-only support is not by itself a violation: after softmax normalization across the retained top-k candidates, missing target mass is correctly emitted through the residual distribution. The upstream loop does softmax-normalize the retained lattice scores and appears to use that same vector for sampling and `q`. This is a positive source-level sign, not an end-to-end proof: float rounding, candidate ordering/ties, target temperature transforms, conditional-path bookkeeping and rollback still require integration tests. Reporting raw scores or an unnormalized subset would break exactness, as shown by the CPU tests.

## Rollback/state semantics

Qwen4 uses recurrent replay mode (`rs_replay`) rather than seven full GDN state snapshot planes. `n_rs_seq=draft.n_max` allocates bounded pending-token inputs. Rollback replays kept tokens in the next recurrent op. This avoids huge state copies, but rejected suffixes still create extra recurrent work. KV rollback removes rejected rows; draft KV/state cache must roll back in lockstep. This behavior is source-compatible but not end-to-end validated here.

## Backend support

No CUDA-specific DFlash2 operation was identified. Required ops exist in Vulkan source: `TOP_K`, quantized/nonquantized `GET_ROWS`, `CONCAT`, `PAD`, `MUL_MAT`, flash attention, and `GATED_DELTA_NET` replay. Vulkan GDN requires F32 and supports S_v=128. This is source compatibility only. RX570/Polaris device feature support, subgroup behavior, synchronization and performance remain **BLOCKED** without local measurement.

## Missing pieces / smallest implementation needed

1. Rebase/fix upstream PR conflicts and complete maintainer-requested separation without re-copying DSpark code.
2. Restore or separately implement a reviewed Qwen4 DFlash2 converter path, including tokenizer-compat handling.
3. Emit and consume explicit `dflash.target.feature_source`; reject unsupported/mismatched target capture instead of relying on target type.
4. Convert official draft to GGUF or use existing Q8_0/Q4_K_M artifacts; validate tensor inventory and tokenizer metadata.
5. Greedy equivalence integration test: same target, random/quantized drafts, output must equal target greedy baseline after rollback.
6. Probabilistic integration proof: verify bit-for-bit that sampler and verifier use the same normalized conditional top-k `q`, including temperature/tie handling and rollback. Until then exact claims are strongest for deterministic greedy.
7. RX570 Vulkan execution tests with device memory/fence/subgroup logging before any performance claim.
''')

    # Decision and reproduction.
    tc8=target_components(8,uniform_unique(8)); dc8=draft_components(8,'q8_0_gguf')
    realistic8=tc8['base_s']+dc8['step_s']
    optimistic8=tc8['dense_compute_s']+tc8['expert_compute_s']+dc8['compute_s']
    memory_lower8=tc8['dense_memory_s']+tc8['attention_s']+tc8['expert_memory_s']+dc8['memory_s']
    (OUT/'DECISION.md').write_text(f'''# Phase 10 — DECISION: DFlash2 integration and hardware feasibility

## Вердикт

**CONTINUE, но NO-GO для quality-safe/performance-proven complete artifact.** Corrected optimistic bounds do **not** mathematically exclude 100 tok/s, поэтому stop condition не активирован. Однако low-end external acceptance MT-Bench AL2.785 при corrected realistic width8 projection остаётся около или ниже 100 tok/s depending on unresolved GDN replay/quantization cost, а end-to-end RX570 evidence отсутствует.

## Corrected execution facts

PR33 overcharged DFlash2 selector memory as if both vocabulary-sized selector tables were streamed every block. Actual graph gathers at most 209 rank256 rows per width8 block. At the same time PR33 omitted draft attention FLOPs, selector activation traffic, target-feature injection и GDN recurrence FLOPs; one selector-hidden projection was double-counted in the first Phase10 pass and is corrected here. Net correction is small, not a breakthrough: Q8 logical FP32-equivalent width8 draft cost remains **{dc8['step_s']*1000:.3f}ms** at 2.55TFLOP/s before dequantization/synchronization. Corrected total width8 realistic projection is **{realistic8*1000:.3f}ms/step**, requiring **{100*realistic8:.3f}** accepted tokens/step. At MT-Bench AL2.785 this is **{2.785/realistic8:.1f} tok/s**, below target; at pooled/external T=1 AL4.354 it is **{4.354/realistic8:.1f} tok/s**. The corrected optimistic compute roofline is **{optimistic8*1000:.3f}ms/step** (required AL **{100*optimistic8:.3f}**, AL2.785 -> **{2.785/optimistic8:.1f} tok/s**), while the memory-only lower bound is **{memory_lower8*1000:.3f}ms/step** (required AL **{100*memory_lower8:.3f}**). Therefore the stop condition is not triggered, but the margin is small and depends on unvalidated quantized-kernel behavior.

External acceptance values are BF16 drafter + NVFP4 target on GB300 at concurrency64. They are not transferable acceptance measurements for a QMoE/PLE compressed target on RX570. MT-Bench AL2.785 is dangerously close to break-even and cannot prove target feasibility.

## Routing reuse

SHA256 verification: `{npz_sha}`; manifest match: `{sha_ok}`. Ordered capture contains 5 contiguous 512-position documents, 2560 positions total. Layer10 width8 non-overlapping-window mean unique experts is **26.172** vs independent-frequency expectation **48.775** and uniform **57.421**. Weighted adjacent-window overlap is **0.5566** of expert slots vs **0.3638** independent-frequency and **0.2036** uniform controls. This is real temporal locality, but measured only for layer10 and five bounded documents; it must not be extrapolated to all 40 layers. In the current full-width QMoE analytical schedule expert compute already dominates memory at width8, so measured reuse mainly reduces memory pressure/residency traffic, not the canonical FP32-equivalent compute bottleneck.

## Storage frontier

Exact real GGUF metadata changes the budget: Q8_0 DFlash2 is **431,124,512 bytes**, not the 395,158,784-byte idealized payload projection; Q4_K_M is **240,356,608 bytes**. Both include about 10.95MB metadata/padding, much of it tokenizer metadata. No deduplication is counted as free.

Exact configurations:
- mixed6 PLE + QMoE experts + Q8 DFlash2: **9,749,195,216 bytes**, margin **250,804,784**;
- mixed6 PLE + QMoE experts + Q4_K_M DFlash2: **9,558,427,312 bytes**, margin **441,572,688**;
- base17 fixed-row minimal PLE + QMoE experts + BF16 GGUF DFlash2: **9,944,700,816 bytes**, margin **55,299,184**;
- base17 nested-index PLE + QMoE experts + BF16 GGUF DFlash2: **9,965,951,296 bytes**, margin **34,048,704**;
- mixed6 PLE + QMoE experts + BF16 GGUF DFlash2: **10,119,554,736 bytes**, storage fail.

The coordinator's approximately 9.934GB BF16/base-PLE number omitted PLE metadata and real GGUF draft metadata. Neither configuration is quality-approved.

## Exactness and integration

Greedy verification can be exact. Probabilistic upstream DFlash2 is not automatically disproven by top-k support: normalized top-k proposals can be exact if the sampler and verifier use the same conditional probabilities. That consistency is source-plausible but not end-to-end proven here, so deterministic greedy remains the only exactness claim with a simple proof. Feature capture metadata is inconsistent and currently relies on a hardcoded 35B_A3B fallback; this must be fixed for a custom compressed target.

## Adaptive width

A causal width policy using only past observed acceptance is possible in principle, but upstream has no validated implementation. Width1/2/4/8 projections show lower width reduces step cost, but required acceptance and actual acceptance are unknown. No accepted_tokens/wall_time measurement exists; adaptive speed claims are BLOCKED, not negative evidence.

## Hardware

No CUDA-only DFlash2 op was found. Vulkan source support exists for the required ops, including GDN replay. RX570 execution, memory allocation, synchronization, q4/q8 kernel performance and end-to-end throughput remain **BLOCKED**. No target measurements were invented.
''')

    (OUT/'REPRODUCE.md').write_text('''# Phase 10 reproduction

CPU-only; no GPU execution and no full BF16 target checkpoint download.

```bash
cd /home/ubuntu/repos/qwen4-boom
python3 experiments/phase10/dflash_integration/build_phase10_outputs.py
python3 -m pytest experiments/phase10/dflash_integration -q
```

Inputs already committed/copied in this branch:

- `results/phase10/dflash_integration/input_evidence/layer10_expert_compact_capture.npz` from PR34 branch;
- `results/phase10/dflash_integration/input_evidence/CAPTURE_MANIFEST.json`;
- `results/phase10/dflash_integration/input_evidence/DFLASH_GGUF_METADATA_INVENTORY.json`, extracted from HTTP-range GGUF headers/metadata only.

To regenerate GGUF inventory without downloading weights, run `python3 experiments/phase10/dflash_integration/extract_gguf_metadata.py`; it performs HTTP range requests for the initial metadata of:

- `gufo-org/Qwen4-35B-A3B-DFlash2-GGUF/Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf`
- `foobarbif/Qwen4-35B-A3B-DFlash2-GGUF/dflash2-Qwen4-35B-A3B-Q8_0.gguf`

Upstream source inspection used llama.cpp PR33695 commit `a659fb2e6` and parent chain. Local hardware validation requires running `research/phase10/dflash_integration/LOCAL_MICROBENCH.ps1` on the Ryzen5600+RX570 machine and returning the generated CSV. Until then all RX570 execution evidence is BLOCKED.
''')

if __name__=='__main__': build()
