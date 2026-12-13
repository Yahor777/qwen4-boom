#!/usr/bin/env python3
"""Build measured calibration coefficients for the joint constraint solver.

The output is evidence for model evaluation only. Linux/T4 measurements are not RX570 evidence.
"""
import json,hashlib,os,re,statistics,time,math

REPO='/home/ubuntu/repos/qwen4-boom'
OUTDIR=REPO+'/results/boom_final/joint_constraint_calibration'
OUT=OUTDIR+'/joint_constraint_calibration.json'

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):
            h.update(b)
    return h.hexdigest()

def load(rel):
    return json.load(open(REPO+'/'+rel))

def linfit(points):
    xs=[p[0] for p in points];ys=[p[1] for p in points]
    xm=sum(xs)/len(xs);ym=sum(ys)/len(ys)
    den=sum((x-xm)**2 for x in xs)
    slope=sum((x-xm)*(y-ym) for x,y in zip(xs,ys))/den if den else 0.0
    pred=[ym-slope*xm+slope*x for x in xs]
    resid=[y-p for y,p in zip(ys,pred)]
    return {'intercept_us':ym-slope*xm,'slope_us_per_context_token':slope,'max_abs_residual_us':max(abs(x) for x in resid) if resid else 0.0,'points':points}

def context_coefficients():
    rows=[]
    for label in sorted(os.listdir(REPO+'/results/boom_final/context_scaling')):
        base=REPO+'/results/boom_final/context_scaling/'+label
        fn=base+'/decode_summary.json'
        if not os.path.exists(fn):
            continue
        d=json.load(open(fn))['summary']
        fk=next((k for k in d['ops'] if k.startswith('FLASH_ATTN_EXT')),None)
        m=re.search(r'k\(256,(\d+),2,1\)',fk or '')
        L=int(m.group(1)) if m else None
        row={'label':label,'effective_context_positions':L,'total_us':d['gpu_kernel_total_us_median']}
        for name,key in [('flash_attn',fk),('lightning_indexer','LIGHTNING_INDEXER'),('get_rows','GET_ROWS'),('gated_delta_net','GATED_DELTA_NET'),('ssm_conv','SSM_CONV_SILU SSM_CONV'),('set_rows','SET_ROWS'),('cpy','CPY')]:
            row[name]=d['ops'].get(key,{}).get('total_us_median',0.0) if key else 0.0
        rows.append(row)
    rows=[r for r in rows if r['effective_context_positions']]
    rows.sort(key=lambda r:r['effective_context_positions'])
    keys=['total_us','flash_attn','lightning_indexer','get_rows','gated_delta_net','ssm_conv','set_rows','cpy']
    fits={k:linfit([(r['effective_context_positions'],r[k]) for r in rows]) for k in keys}
    return rows,fits

def main():
    os.makedirs(OUTDIR,exist_ok=True)
    roof=load('results/boom_final/production_vulkan_perf/dense_runtime_roofline.json')
    nonmat=load('results/boom_final/production_vulkan_perf/nonmatmul_fusion_priorities.json')
    stream=load('results/boom_final/production_vulkan_perf/moe_cache_timing_stream_greedy_n32.json')
    host=load('results/boom_final/production_vulkan_perf/moe_cache_timing_hostcache_greedy_n32.json')
    pager=load('results/boom_final/cold_pager_payload_crosscheck/payload_pager_crosscheck_summary.json')
    ple=load('results/boom_final/pr65_runtime_integration_20261212/current_pr67_qsa/ple_direct_rows_incremental_cost.json')
    dio=load('results/boom_final/joint_constraint_calibration/direct_io_latency_probe.json')
    solver_manifest=load('results/boom_final/joint_constraint_calibration/joint_constraint_solver_manifest_reference.json')
    scalefusion=load('results/boom_final/graph_fusion_analysis/scale_fusion_perf_comparison.json')
    gdnfusion=load('results/boom_final/graph_fusion_analysis/gdn_qk_scale/gdn_scale_perf_grouped.json')
    ctx_rows,ctx_fits=context_coefficients()

    dense_ops=[]
    for x in roof.get('top_ops',[]):
        if x.get('logical_scan_bytes_per_token'):
            dense_ops.append({
                'op':x['name'],'label':x.get('logical_scan_label'),
                'bytes_per_token':x['logical_scan_bytes_per_token'],
                'median_us_per_token':x['median_us_per_token'],
                'effective_gib_per_s':x.get('effective_scan_gibps'),
                'effective_decimal_gb_per_s':x.get('effective_scan_gibps')*1.073741824 if x.get('effective_scan_gibps') else None,
            })

    ntok=32
    stream_bytes=stream['streamed_experts']['logical_read_bytes']/ntok
    stream_req=stream['streamed_experts']['read_requests']/ntok
    ssd={
        'source':'moe_cache_timing_stream_greedy_n32.json, 32 greedy tokens, cloud Linux direct-I/O, diagnostic',
        'logical_expert_read_bytes_per_token':stream_bytes,
        'read_requests_per_token':stream_req,
        'stream_read_ms_per_token':stream['timing']['stream_read_ns']/ntok/1e6,
        'stream_read_ms_per_request':stream['timing']['stream_read_ns']/stream['streamed_experts']['read_requests']/1e6,
        'logical_stream_read_decimal_gb_per_s':stream['streamed_experts']['logical_read_bytes']/(stream['timing']['stream_read_ns']/1e9)/1e9,
        'cache_lookup_ms_per_token_stream':stream['timing']['cache_lookup_ns']/ntok/1e6,
        'cache_lookup_ms_per_token_hostcache':host['timing']['cache_lookup_ns']/ntok/1e6,
        'expert_upload_submit_ms_per_token_stream':stream['timing']['expert_upload_submit_ns']/ntok/1e6,
        'expert_upload_submit_ms_per_request':stream['timing']['expert_upload_submit_ns']/stream['streamed_experts']['read_requests']/1e6,
        'independent_o_direct_probe':dio,
        'caveat':'aggregate synchronous path coefficients, not intrinsic clean-device latency; includes small-request scheduling/sync behavior; independent probe is cloud virtualized storage and cannot expose physical write amplification',
    }

    state_bytes=30*128*128*32*4
    gdn_times=[r['gated_delta_net'] for r in ctx_rows]
    ssm={
        'full_recurrent_state_bytes_per_sequence':state_bytes,
        'read_plus_write_bytes_per_token_lower_bound':2*state_bytes,
        'solver_conservative_ssm_bytes_per_sequence':66165146,
        'solver_read_plus_write_bytes_per_token':2*66165146,
        'measured_gated_delta_net_us_per_token_by_context':{str(r['effective_context_positions']):r['gated_delta_net'] for r in ctx_rows},
        'measured_effective_state_rw_decimal_gb_per_s_range':[2*state_bytes/(max(gdn_times)*1e-6)/1e9 if gdn_times else None,2*state_bytes/(min(gdn_times)*1e-6)/1e9 if gdn_times else None],
        'measured_state_rw_decimal_gb_per_s_by_context':{str(r['effective_context_positions']):2*state_bytes/(r['gated_delta_net']*1e-6)/1e9 for r in ctx_rows},
        'additional_ssm_conv_us_short_context':ctx_rows[0]['ssm_conv'] if ctx_rows else None,
        'additional_set_rows_us_short_context':ctx_rows[0]['set_rows'] if ctx_rows else None,
    }

    measured_nonmatmul_ms=roof['median_nonmatmul_ms_per_token']
    solver_other_ms=2.0
    direct_fusion_ms=(scalefusion['comparison']['scale_sigmoid_silu_delta_us_split_minus_base']+gdnfusion['comparison']['scale_delta_us'])/1000.0
    upper_fusion_ms=(scalefusion['comparison']['gpu_kernel_total_delta_us_split_minus_base']+gdnfusion['comparison']['gpu_kernel_total_delta_us'])/1000.0
    nonmatmul={
        'measured_current_ms_per_token':measured_nonmatmul_ms,
        'class_medians_us_per_token':nonmat['class_medians_us_per_token'],
        'solver_fixed_other_ms':solver_other_ms,
        'excess_over_solver_ms':measured_nonmatmul_ms-solver_other_ms,
        'validated_fusion_direct_category_reduction_ms_estimate':-direct_fusion_ms,
        'validated_fusion_total_upper_reduction_ms_diagnostic':-upper_fusion_ms,
        'remaining_nonmatmul_after_direct_category_fusion_ms_estimate':measured_nonmatmul_ms+direct_fusion_ms,
        'remaining_excess_after_direct_category_fusion_ms':measured_nonmatmul_ms+direct_fusion_ms-solver_other_ms,
        'interpretation':'even optimistic use of the two validated fusion deltas leaves several ms/token above the solver 2 ms other allowance; additional architectural overlap/fusion is required',
    }

    witness_solver=solver_manifest['witness_only']
    witness_decomposition={}
    for scen in ['10x128Ki','1x1Mi']:
        row=witness_solver['scenarios'][scen]
        scan=row['gpu_scan_bytes_per_output']
        scan_ms=scan/156800000000*1000
        L=row['context']
        components={
            'core_bytes':witness_solver['core_bytes'],
            'active_expert_scan_bytes':witness_solver['active_expert_scan_bytes'],
            'aux_bytes':witness_solver['aux_bytes'],
            'kv_scan_bytes_capped_at_2051_positions':min(L,2051)*320*witness_solver['kv_block32_bytes']+witness_solver['kv_owners']*32*witness_solver['kv_block32_bytes'],
            'index_scan_bytes':((L+3)//4+129+2)*40*witness_solver['index_block32_bytes'],
            'ssm_read_write_scan_bytes':2*66165146,
        }
        witness_decomposition[scen]={
            'gpu_scan_bytes_per_output':scan,
            'scan_components_bytes':components,
            'host_scan_bytes_per_output':row['host_scan_bytes_per_output'],
            'kv_memory_footprint_bytes_not_scan':row['kv_bytes'],'index_memory_footprint_bytes_not_scan':row['index_bytes'],'ssm_memory_footprint_bytes_not_scan':row['ssm_bytes'],
            'scan_ms_at_70pct_rx570_theoretical_156p8GBs':scan_ms,
            'fixed_other_ms':2.0,
            'predicted_total_ms':scan_ms+2.0,
            'solver_reported_ms':witness_solver['times_ns'][scen]/1e6,
        }
    witness={
        'validated_solver_counts':{
            'total_configurations':155520,'memory_primary_pass_count':2986,
            'scan_pass_counts_conditioned_on_memory_primary':{'ideal_scan_only':2557,'70pct_2ms_other':155,'60pct_2ms_other':15,'70pct_8ms_other':0},
            'ten_x_1mi_ideal_scan_pass_count':0,
        },
        'witness_times_ms':{'10x128Ki':8.901015,'1x1Mi':9.954272},
        'witness_decomposition':witness_decomposition,
        'witness_scan_time_ms_before_fixed_other':{'10x128Ki':6.9010145,'1x1Mi':7.9542717},
        'witness_margin_us':{'10x128Ki':1098.985,'1x1Mi':45.728},
        'best_60pct_survivor_margin_us':115.617,
        'witness_time_if_fixed_other_replaced_by_measured_ms':{
            '10x128Ki_current_nonmatmul':witness_decomposition['10x128Ki']['scan_ms_at_70pct_rx570_theoretical_156p8GBs']+measured_nonmatmul_ms,
            '1x1Mi_current_nonmatmul':witness_decomposition['1x1Mi']['scan_ms_at_70pct_rx570_theoretical_156p8GBs']+measured_nonmatmul_ms,
            '10x128Ki_after_direct_category_fusion_estimate':witness_decomposition['10x128Ki']['scan_ms_at_70pct_rx570_theoretical_156p8GBs']+measured_nonmatmul_ms+direct_fusion_ms,
            '1x1Mi_after_direct_category_fusion_estimate':witness_decomposition['1x1Mi']['scan_ms_at_70pct_rx570_theoretical_156p8GBs']+measured_nonmatmul_ms+direct_fusion_ms,
        },
        'small_terms_already_exceeding_1mi_witness_margin_us':{
            'ssm_conv_plus_set_rows_short_context_measured':(ctx_rows[0]['ssm_conv']+ctx_rows[0]['set_rows']) if ctx_rows else None,
            'flash_attention_regression_intercept':ctx_fits['flash_attn']['intercept_us'] if ctx_fits else None,
            'lightning_indexer_regression_intercept':ctx_fits['lightning_indexer']['intercept_us'] if ctx_fits else None,
        },
        'interpretation':'these terms may be intended inside the fixed 2 ms allowance, but measured aggregate nonmatmul is about 8 ms; therefore the witness margins are not credible without a much larger exact nonmatmul reduction than the validated fusions provide',
    }

    def yield_needed(bytes_per_pass):
        return bytes_per_pass/1e6
    accepted_yield={
        'formula':'minimum_accepted_outputs_per_verification_pass = physical_ssd_read_bytes_per_pass / 1e6, for 100 accepted tok/s under 100 MB/s physical SSD; ignores writes and all other I/O',
        'examples':{
            'current_routed_expert_measured_miss_stream_bytes_per_token':{'bytes':stream_bytes,'required_yield':yield_needed(stream_bytes)},
            'current_routed_expert_full_active_scan_bytes_per_token_if_no_reuse':{'bytes':432537600,'required_yield':yield_needed(432537600)},
            'corrected_payload_pager_wholepool_256_B_per_position':{'bytes':584960,'required_yield':yield_needed(584960),'caveat':'synthetic one-layer saturated trace, not production proof'},
            'corrected_payload_pager_slice256_B_per_position':{'bytes':620996,'required_yield':yield_needed(620996),'caveat':'synthetic one-layer saturated trace, not production proof'},
            'ple_direct_system_request_bytes_per_token':{'bytes':ple['per_accepted_token']['system_read_request_bytes'],'required_yield':yield_needed(ple['per_accepted_token']['system_read_request_bytes'])},
        },
        'note':'resident-bank/fully resident candidates can have near-zero steady-state SSD traffic but remain quality-blocked; do not count draft tokens as accepted output',
    }

    result={
        'schema':'qwen4boom.joint-constraint-calibration.v1',
        'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        'status':'MEASURED_CLOUD_T4_COEFFICIENTS_AND_ARITHMETIC__NOT_RX570_OR_QUALITY_PROOF',
        'source_artifacts':{},
        'dense_matmul_coefficients':dense_ops,
        'ssm_coefficients':ssm,
        'context_scaling_current_implementation':{
            'method':'median of final 3 decode forwards per run; Vulkan perf logger, streamed-expert diagnostic build, polarislike controls; linear fit is descriptive over measured padded positions, not a proof of asymptotic behavior',
            'rows':ctx_rows,'fits':ctx_fits,
        'dense_kv_scan_per_point':[{
            'effective_context_positions':r['effective_context_positions'],
            'assumed_f16_dense_kv_bytes_per_token_10_layers':10*2*256*r['effective_context_positions']*2,
            'flash_attn_us':r['flash_attn'],
            'apparent_effective_decimal_gb_per_s':(10*2*256*r['effective_context_positions']*2)/(r['flash_attn']*1e-6)/1e9,
        } for r in ctx_rows],

        },
        'nonmatmul_critical_path':nonmatmul,
        'ssd_pcie_cache_coefficients':ssd,
        'witness_validation_and_margin_failure':witness,
        'machine_readable_solver_extension_model':{
            'formula':'time_ns = dense_weight_time + expert_weight_time + state_time + attention_index_time(context) + copy_layout_time + launch_sync_intercepts + io_miss_time + pcie_upload_time + fixed_cpu_sampler_time - measured_overlap_credit',
            'defaults':{'measured_overlap_credit_ns':0,'uncertainty_policy':'propagate min/max and hardware label','serial_conservative':True},
            'required_candidate_inputs':['per-tensor packed bytes/layout','per-op effective decimal B/s or affine latency coefficients','context-dependent attention/indexer coefficients','physical aligned SSD read/write union per verification pass','accepted outputs per verification pass','quality status'],
            'current_coefficient_sources':{
                'dense_weight_time':'dense_matmul_coefficients',
                'state_time':'ssm_coefficients',
                'attention_index_time':'context_scaling_current_implementation',
                'nonmatmul_floor':'nonmatmul_critical_path',
                'io_and_pcie':'ssd_pcie_cache_coefficients',
                'accepted_yield':'accepted_yield_model',
            },
        },
        'accepted_yield_model':accepted_yield,
        'solver_extension_suggestions':[
            'replace uniform scan/rate + fixed other with per-op affine time coefficients and explicit per-layer launch/intercept terms',
            'use measured effective decimal GB/s per operator/quant layout; do not use theoretical RX570 bandwidth as measured evidence',
            'model context terms as piecewise padded-shape functions for FLASH_ATTN_EXT, LIGHTNING_INDEXER, GET_ROWS, and copy/state-cache kernels',
            'separate serial_time, perfect_overlap_time, and measured_overlap_credit; default overlap credit to zero unless measured end-to-end',
            'model SSD traffic as aligned physical read/write union per verification pass and derive required accepted yield as bytes/1e6',
            'include PCIe/upload submit and cache lookup synchronous coefficients for any nonresident expert path',
            'carry uncertainty ranges and hardware labels through every survivor rather than a single PASS/FAIL bit',
        ],
        'boundary':'all performance coefficients are Linux cloud/T4 diagnostic unless explicitly marked theoretical; no RX570 execution evidence exists in this artifact',
    }
    sources=[
        'results/boom_final/production_vulkan_perf/dense_runtime_roofline.json',
        'results/boom_final/production_vulkan_perf/nonmatmul_fusion_priorities.json',
        'results/boom_final/production_vulkan_perf/moe_cache_timing_stream_greedy_n32.json',
        'results/boom_final/production_vulkan_perf/moe_cache_timing_hostcache_greedy_n32.json',
        'results/boom_final/cold_pager_payload_crosscheck/payload_pager_crosscheck_summary.json',
        'results/boom_final/pr65_runtime_integration_20261212/current_pr67_qsa/ple_direct_rows_incremental_cost.json',
        'results/boom_final/graph_fusion_analysis/scale_fusion_perf_comparison.json',
        'results/boom_final/graph_fusion_analysis/gdn_qk_scale/gdn_scale_perf_grouped.json',
        'results/boom_final/joint_constraint_calibration/direct_io_latency_probe.json',
        'results/boom_final/joint_constraint_calibration/joint_constraint_solver_manifest_reference.json',
    ]
    for rel in sources:
        result['source_artifacts'][rel]=sha(REPO+'/'+rel)
    for label in sorted(os.listdir(REPO+'/results/boom_final/context_scaling')):
        for fn in ['run.err','run_meta.json','decode_summary.json','resources.json']:
            p=REPO+'/results/boom_final/context_scaling/'+label+'/'+fn
            if os.path.exists(p):result['source_artifacts']['results/boom_final/context_scaling/'+label+'/'+fn]=sha(p)
    json.dump(result,open(OUT,'w'),indent=2)
    print(OUT,sha(OUT))
    print('nonmatmul excess',nonmatmul['excess_over_solver_ms'],'fusion remaining excess',nonmatmul['remaining_excess_after_direct_category_fusion_ms'])
    print('witness margin us',witness['witness_margin_us'])

if __name__=='__main__':
    main()
