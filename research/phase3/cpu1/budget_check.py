import csv,json
from pathlib import Path
T=10_000_000_000
# exact values independently recomputed from checkpoint metadata / GGUF tensor inventory
main_params=32_212_254_720
main_experts_current=12_108_955_648
nonexpert_excl_mtp=2_931_159_552
mtp_current=486_792_192
vision_bf16=893_142_496
ple={'bf16':40_960_917_504,'scalar2':5_440_121_856,'scalar1':2_880_064_512,'vq4d4':2_560_057_344,'zero':0}
gguf_reported_container_overhead=11_006_752
safetensors_overhead=198_656

def expert_bytes(bits): return int(round(main_params*bits/8))
def row(scenario,scope,bits,plekey,include_mtp,vision_bytes,evidence,issue,container=0):
    eb=expert_bytes(bits)
    pb=ple[plekey]
    mb=mtp_current if include_mtp else 0
    total=nonexpert_excl_mtp+eb+pb+mb+vision_bytes
    phys=total+container
    return dict(scenario_id=scenario,scope=scope,expert_bits_per_main_param=bits,expert_bytes=eb,nonexpert_core_bytes=nonexpert_excl_mtp,ple_scheme=plekey,ple_bytes=pb,mtp_bytes=mb,vision_bytes=vision_bytes,component_total_lower_bound_bytes=total,container_overhead_bytes=container,physical_total_or_lower_bound_bytes=phys,total_decimal_gb=phys/1e9,total_gib=phys/(2**30),target_margin_bytes=T-phys,evidence_status=evidence,fatal_issue=issue)
rows=[]
# original exact checkpoint as file, all categories in one row approximated using BF16 component allocation: not representable in compressed schema; compute separately
original_total=113_646_722_552
rows.append(dict(scenario_id='original_bf16_full_checkpoint',scope='full checkpoint incl vision/MTP/PLE',expert_bits_per_main_param=16.0,expert_bytes=64_424_509_440,nonexpert_core_bytes=113_646_523_896-64_424_509_440-1_610_612_736-40_960_917_504-893_142_496,ple_scheme='bf16',ple_bytes=40_960_917_504,mtp_bytes=1_610_612_736,vision_bytes=893_142_496,component_total_lower_bound_bytes=113_646_523_896,container_overhead_bytes=198_656,physical_total_or_lower_bound_bytes=113_646_722_552,total_decimal_gb=113.646722552,total_gib=113_646_722_552/(2**30),target_margin_bytes=T-113_646_722_552,evidence_status='exact measured checkpoint metadata + HEAD file sizes',fatal_issue='11.36x target'))
# current measured compressed core tensor bytes + reported GGUF overhead
rows.append(row('current_iq3xxs_scalar2_inclmtp','text generation incl MTP',main_experts_current*8/main_params,'scalar2',True,0,'measured tensor inventory; quality surrogate only','2.097x target; RAM/SSD impossible',gguf_reported_container_overhead))
rows.append(row('current_iq3xxs_scalar2_exclmtp','text generation excl MTP',main_experts_current*8/main_params,'scalar2',False,0,'measured tensor inventory; quality surrogate only','2.048x target; RAM/SSD impossible',gguf_reported_container_overhead))
rows.append(row('current_iq3xxs_scalar1_exclmtp','text generation excl MTP',main_experts_current*8/main_params,'scalar1',False,0,'measured tensor bytes; PLE quality degraded/unvalidated','1.792x target',gguf_reported_container_overhead))
rows.append(row('current_iq3xxs_vq4d4_exclmtp','text generation excl MTP',main_experts_current*8/main_params,'vq4d4',False,0,'measured tensor bytes; PLE quality unvalidated','1.760x target',gguf_reported_container_overhead))
# theoretical / measured compression candidates. Container overhead included as GGUF-like proxy only where stated in fatal/evidence.
rows.append(row('routecond_gptq_measured_1p747_vq','text generation excl MTP',1.747,'vq4d4',False,0,'measured route-conditioned pilot physical rate; quality NO-GO','1.252x target and quality failed',gguf_reported_container_overhead))
rows.append(row('routecond_gptq_measured_1p924_vq','text generation excl MTP',1.924,'vq4d4',False,0,'measured route-conditioned pilot physical rate; quality NO-GO','1.319x target and quality failed',gguf_reported_container_overhead))
rows.append(row('hypothetical_qmoelike_screen_0p742_vq','text generation excl MTP',0.742,'vq4d4',False,0,'small-sample QMoE-like direct-RTN storage arithmetic only; no quality proof','nominally fits but quality unknown; file format not built',gguf_reported_container_overhead))
rows.append(row('targetrequired_1bit_vq','text generation excl MTP',1.0,'vq4d4',False,0,'arithmetic target point, not quality evidence','barely fits before runtime memory; needs unproven 1-bit expert quality',gguf_reported_container_overhead))
rows.append(row('targetrequired_1bit_scalar2','text generation excl MTP',1.0,'scalar2',False,0,'arithmetic counterexample','does not fit even with perfect 1-bit experts',gguf_reported_container_overhead))
rows.append(row('zero_ple_1bit_experts','text generation excl MTP; PLE removed',1.0,'zero',False,0,'counterfactual arithmetic; zero-PLE quality unmeasured','fits storage but changes model architecture/quality',gguf_reported_container_overhead))
rows.append(row('zero_ple_current_experts','text generation excl MTP; PLE removed',main_experts_current*8/main_params,'zero',False,0,'counterfactual arithmetic','does not fit even if PLE is free',gguf_reported_container_overhead))
rows.append(row('fullmodel_bf16vision_1bit_vq','checkpoint-incl vision BF16; text excl MTP',1.0,'vq4d4',False,vision_bf16,'arithmetic full-checkpoint counterexample','does not fit if vision remains BF16',gguf_reported_container_overhead))
# overwrite expert byte values for current scenarios exact rather than formula round
for r in rows:
    if r['scenario_id'].startswith('current') or r['scenario_id']=='zero_ple_current_experts':
        old=r['expert_bytes'];delta=main_experts_current-old
        if delta:
            r['expert_bytes']=main_experts_current;r['component_total_lower_bound_bytes']+=delta;r['physical_total_or_lower_bound_bytes']+=delta;r['total_decimal_gb']=r['physical_total_or_lower_bound_bytes']/1e9;r['total_gib']=r['physical_total_or_lower_bound_bytes']/2**30;r['target_margin_bytes']=T-r['physical_total_or_lower_bound_bytes']
# exact target required bits under key fixed PLE choices, no MTP no vision
req={}
for key in ['scalar2','scalar1','vq4d4','zero']:
    budget=T-nonexpert_excl_mtp-ple[key]-gguf_reported_container_overhead
    req[key]={'expert_budget_bytes':budget,'required_bits_per_param':budget*8/main_params}
out={'rows':rows,'required_main_expert_bits_text_exclmtp_novision':req,'constants':{'target_bytes':T,'main_expert_params':main_params,'nonexpert_excl_mtp_bytes':nonexpert_excl_mtp,'mtp_current_bytes':mtp_current,'vision_bf16_bytes':vision_bf16,'gguf_reported_container_overhead_bytes':gguf_reported_container_overhead,'safetensors_measured_overhead_bytes':safetensors_overhead}}
outdir=Path(__file__).parent
json.dump(out,open(outdir/'budgets.json','w'),indent=2)
with open(outdir/'BYTE_BUDGET.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0].keys()));w.writeheader();w.writerows(rows)
print(json.dumps(req,indent=2))
for r in rows: print(r['scenario_id'],r['physical_total_or_lower_bound_bytes']/1e9,r['target_margin_bytes']/1e9)
