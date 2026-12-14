#!/usr/bin/env python3
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load(rel):
    return json.loads((ROOT / rel).read_text())

def per_output(run):
    outputs = run['outputs']
    prompt_ms = run['server_prompt_s'] * 1000.0 / outputs
    decode_ms = run['server_decode_s'] * 1000.0 / outputs
    st = run['stream_stats']
    read_ms = (st.get('stream_read_ns') or 0) / 1e6 / outputs
    event_ms = (st.get('stream_event_sync_ns') or 0) / 1e6 / outputs
    submit_ms = (st.get('stream_upload_submit_ns') or 0) / 1e6 / outputs
    stream_ms = read_ms + event_ms + submit_ms
    return {
        'decode_ms_per_accepted_output': decode_ms,
        'prompt_ms_per_accepted_output': prompt_ms,
        'lifecycle_prompt_plus_decode_ms_per_accepted_output': prompt_ms + decode_ms,
        'accepted_decode_tok_s': run['accepted_decode_tps_server_weighted'],
        'process_read_mb_per_accepted_output': run['process_read_mb_per_output'],
        'disk_read_mb_per_accepted_output': run['disk_read_mb_per_output'],
        'process_cpu_ms_per_accepted_output': run['process_cpu_ms_per_output'],
        'vmrss_final_bytes': run['memory_final']['VmRSS'],
        'rss_anon_final_bytes': run['memory_final']['RssAnon'],
        'rss_file_final_bytes': run['memory_final']['RssFile'],
        'max_process_gpu_mib': run['max_process_gpu_mib'],
        'draft_generated_tokens': run.get('draft_generated_tokens'),
        'draft_accepted_tokens': run.get('draft_accepted_tokens'),
        'draft_acceptance_rate': run.get('draft_acceptance_rate'),
        'stream_lifetime_ms_per_accepted_output': {
            'direct_expert_io_read_wait': read_ms,
            'pinned_upload_event_sync': event_ms,
            'pinned_upload_submit_cpu': submit_ms,
            'combined_stream_counter': stream_ms,
        },
        'stream_effective_read_mb_per_main_wait_second': ((st.get('stream_read_bytes') or 0) / 1e6) / ((st.get('stream_read_ns') or 1) / 1e9),
        'decode_phase_bracket_ms_per_accepted_output': {
            # Stream counters are lifetime (prompt+decode). The bounds allocate as much
            # counter time as possible to prompt for the upper residual, and as much as
            # possible to decode for the lower residual. They assume counter components
            # are non-overlapping main-thread waits, the same convention as prior artifacts.
            'direct_io_read_wait_min': max(0.0, read_ms - prompt_ms),
            'combined_stream_wait_min': max(0.0, stream_ms - prompt_ms),
            'residual_after_stream_min_possible': max(0.0, decode_ms - stream_ms),
            'residual_after_stream_max_possible': max(0.0, decode_ms - max(0.0, stream_ms - prompt_ms)),
        },
        'paced_wait_ms_per_accepted_output': run.get('paced_wait_ms_per_output'),
    }

pacer3584 = load('results/boom_final/densec_integrated_mtp_pacer_cache3584/integrated_mtp_pacer_cache3584_summary.json')
pacer4096 = load('results/boom_final/densec_integrated_mtp_pacer_cache4096/integrated_mtp_pacer_cache4096_summary.json')
parallel3584 = load('results/boom_final/densec_integrated_mtp_parallel_control_cache3584/integrated_mtp_parallel_control_cache3584_summary.json')
sched = load('results/boom_final/expert_stream_scheduling/expert_stream_scheduling_summary.json')
prof = load('results/boom_final/densec_joint_cache3072_critical_path/densec_cache3072_comparison_summary.json')
roofline = load('results/boom_final/production_vulkan_perf/dense_runtime_roofline.json')
nonmatmul = load('results/boom_final/nonmatmul_critical_path_ceiling/nonmatmul_ceiling_summary.json')
compact = load('results/boom_final/production_vulkan_perf/compact_representation_execution_requirements.json')
nospec4096 = load('results/boom_final/densec_ownerfallback_cache4096_critical_path/ownerfallback_densec_cache4096_comparison_summary.json')

runs = {}
for source, obj in [('pacer3584', pacer3584), ('pacer4096', pacer4096), ('parallel3584', parallel3584), ('scheduling_unpaced', sched)]:
    for label, run in obj['runs'].items():
        if 'cache3584' in label or 'cache4096' in label:
            x = per_output(run)
            x['source_summary'] = source
            x['cache_mib'] = 3584 if 'cache3584' in label else 4096
            x['pacing'] = 'fixed1400MBs' if '1400' in label else ('fixed800MBs' if '800m' in label or '800M' in label else 'unpaced')
            x['parallel_read'] = ('parallelon' in label) or ('paced' in label) or ('cache3584_unpaced_parallelon' in label)
            runs[label] = x

# Decode cycles are not in summaries; recover them from raw rows for the canonical fixed1.4 arms.
raw_cycle = {}
for base in [
    'results/boom_final/densec_integrated_mtp_pacer_cache3584/raw/densec_integrated_mtp_nmax1_cache3584_paced1400m/streaming_external_mtp_probe.json',
    'results/boom_final/densec_integrated_mtp_pacer_cache4096/raw/densec_integrated_mtp_nmax1_cache4096_paced1400m/streaming_external_mtp_probe.json',
]:
    d = load(base)
    rows = d['arms'][0]['rows']
    outputs = sum((r.get('timings') or {}).get('predicted_n') or 0 for r in rows)
    cycles = sum((r.get('metrics_delta') or {}).get('llamacpp:n_decode_total') or 0 for r in rows)
    label = base.split('/raw/')[-1].split('/')[0]
    raw_cycle[label] = {'target_decode_cycles': cycles, 'accepted_outputs': outputs, 'accepted_outputs_per_decode_cycle': outputs / cycles}
    if label in runs:
        runs[label].update(raw_cycle[label])
        runs[label]['decode_ms_per_target_decode_cycle'] = runs[label]['decode_ms_per_accepted_output'] * outputs / cycles
        runs[label]['process_read_mb_per_target_decode_cycle'] = runs[label]['process_read_mb_per_accepted_output'] * outputs / cycles

# denseC nospec cache4096 comparison for byte inflation. Corrected stats-nohash raw summary lives in run rows.
nospec_raw = load('results/boom_final/densec_ownerfallback_cache4096_critical_path/raw/densec_cache4096_parallel_t2b2ub2_corrected/streaming_external_mtp_probe.json')
rows = nospec_raw['arms'][0]['rows']
nospec_outputs = sum((r.get('timings') or {}).get('predicted_n') or 0 for r in rows)
nospec_decode_ms = sum((r.get('timings') or {}).get('predicted_ms') or 0 for r in rows) / nospec_outputs
nospec_bytes = sum(r.get('process_read_bytes_delta') or 0 for r in rows) / nospec_outputs / 1e6

integrated4096 = runs['densec_integrated_mtp_nmax1_cache4096_paced1400m']
byte_inflation = {
    'densec_nospec_cache4096_process_read_mb_per_output': nospec_bytes,
    'densec_integrated_mtp_cache4096_process_read_mb_per_accepted_output': integrated4096['process_read_mb_per_accepted_output'],
    'integrated_per_accepted_over_nospec_ratio': integrated4096['process_read_mb_per_accepted_output'] / nospec_bytes,
    'densec_integrated_mtp_process_read_mb_per_decode_cycle': integrated4096['process_read_mb_per_target_decode_cycle'],
    'integrated_per_cycle_over_nospec_per_token_ratio': integrated4096['process_read_mb_per_target_decode_cycle'] / nospec_bytes,
    'note': 'Byte comparison is exact for these recorded workloads but pacing differs; bytes are independent of pacing in these controls. Nospec run is unpaced corrected stats-nohash cache4096.'
}

# denseC cache3072 parallel nospec Vulkan profile is the only same-model kernel-stage breakdown.
cats = prof['vulkan_profile_comparison']['categories']
def densec(cat):
    return cats[cat]['densec_ms_per_output']
ordered_kernel_proxy = {
    'routed_expert_matmul': densec('expert_gate_up') + densec('expert_down'),
    'attention_qkv_flash_kv': densec('attention_qkv_gate') + densec('attention_q') + densec('flash_attention_kernel') + densec('attention_kv'),
    'attention_or_ssm_output_projection': densec('attention_or_ssm_output_projection'),
    'gated_delta_net_and_conv': densec('gated_delta_net_and_conv') + densec('ssm_beta_alpha'),
    'hc_path': densec('hc_up') + densec('hc_down_inject') + densec('output_hc_down'),
    'shared_expert_matmul': densec('shared_expert_gate_up') + densec('shared_expert_down'),
    'router_projection_and_topk': densec('router_projection') + densec('router_topk'),
    'output_head': densec('output_head'),
    'ple_or_indexer_bf16': densec('ple_or_indexer_bf16'),
    'dense_projection_unresolved': densec('dense_projection_unresolved'),
    'elementwise_copy_runtime': densec('elementwise_copy_runtime'),
}
ordered_kernel_proxy['sum'] = sum(ordered_kernel_proxy.values())
ordered_kernel_proxy['profile_total'] = prof['vulkan_profile_comparison']['decode_like_total']['densec_ms_per_output']
mean_len = integrated4096['accepted_outputs_per_decode_cycle']
ordered_kernel_proxy['optimistic_ms_per_accepted_output_divide_by_measured_mean_len'] = ordered_kernel_proxy['profile_total'] / mean_len
ordered_kernel_proxy['optimistic_category_ms_per_accepted_output_divide_by_measured_mean_len'] = {
    k: v / mean_len for k, v in ordered_kernel_proxy.items()
    if isinstance(v, (int, float)) and k not in {'sum', 'profile_total', 'optimistic_ms_per_accepted_output_divide_by_measured_mean_len'}
}

# Hostcache roofline constants are fallback/q3d6, not denseC integrated. They are lower-interference kernel bounds.
matmul = roofline['median_matmul_ms_per_token']
nonmm = roofline['median_nonmatmul_ms_per_token']
current_scan_200 = compact['scenarios']['current_layout']['memory_scan_ms_at_200gibps']
economics = {
    'strict_decode_budget_ms_per_accepted_output_at_100toks': 10.0,
    'strict_ssd_bytes_per_accepted_output_at_100toks_and_100MBs': 100000000 / 100 / 1e6,
    'provisional_14MB_budget_bytes_per_accepted_output': 14.0,
    'cache4096_fixed1400_speedup_required_to_100toks': 100.0 / integrated4096['accepted_decode_tok_s'],
    'cache4096_byte_reduction_required_to_14MB': integrated4096['process_read_mb_per_accepted_output'] / 14.0,
    'cache4096_byte_reduction_required_to_strict_1MB_at_100toks': integrated4096['process_read_mb_per_accepted_output'] / 1.0,
    'hostcache_lower_interference_kernel_floor': {
        'matmul_ms_per_target_token': matmul,
        'nonmatmul_ms_per_target_token': nonmm,
        'total_ms_per_target_token': matmul + nonmm,
        'optimistic_total_ms_per_accepted_output_divide_by_mean_len': (matmul + nonmm) / mean_len,
        'optimistic_matmul_only_ms_per_accepted_output_divide_by_mean_len': matmul / mean_len,
        'optimistic_impossible_zero_nonmatmul_toks_ceiling': 1000.0 / (matmul / mean_len),
    },
    'matmul_scan_roofline': {
        'measured_hostcache_matmul_ms_per_target_token': matmul,
        'current_layout_memory_scan_ms_at_200gibps': current_scan_200,
        'max_kernel_layout_upside_ms_per_target_token_if_200gibps_attained': matmul - current_scan_200,
        'max_kernel_layout_upside_ms_per_accepted_output_optimistic_mean_len': (matmul - current_scan_200) / mean_len,
        'matmul_roofline_ms_per_accepted_output_optimistic_mean_len': current_scan_200 / mean_len,
    },
    'validated_nonmatmul_fusion': {
        'direct_ms_per_target_token': nonmatmul['validated_fusion_measurements']['joint_calibration_ms']['validated_direct_category_reduction_estimate'],
        'optimistic_diagnostic_ms_per_target_token': nonmatmul['validated_fusion_measurements']['joint_calibration_ms']['optimistic_total_upper_reduction_diagnostic'],
        'direct_ms_per_accepted_output_optimistic_mean_len': nonmatmul['validated_fusion_measurements']['joint_calibration_ms']['validated_direct_category_reduction_estimate'] / mean_len,
        'optimistic_diagnostic_ms_per_accepted_output_mean_len': nonmatmul['validated_fusion_measurements']['joint_calibration_ms']['optimistic_total_upper_reduction_diagnostic'] / mean_len,
    },
}

sources = {}
for rel in [
    'results/boom_final/densec_integrated_mtp_pacer_cache3584/integrated_mtp_pacer_cache3584_summary.json',
    'results/boom_final/densec_integrated_mtp_pacer_cache4096/integrated_mtp_pacer_cache4096_summary.json',
    'results/boom_final/densec_integrated_mtp_parallel_control_cache3584/integrated_mtp_parallel_control_cache3584_summary.json',
    'results/boom_final/expert_stream_scheduling/expert_stream_scheduling_summary.json',
    'results/boom_final/densec_joint_cache3072_critical_path/densec_cache3072_comparison_summary.json',
    'results/boom_final/densec_ownerfallback_cache4096_critical_path/raw/densec_cache4096_parallel_t2b2ub2_corrected/streaming_external_mtp_probe.json',
    'results/boom_final/production_vulkan_perf/dense_runtime_roofline.json',
    'results/boom_final/production_vulkan_perf/compact_representation_execution_requirements.json',
    'results/boom_final/nonmatmul_critical_path_ceiling/nonmatmul_ceiling_summary.json',
]:
    sources[rel] = sha256(ROOT / rel)

out = {
    'schema': 'qwen4boom.integrated-mtp-residual-economics.v1',
    'status': 'ANALYSIS_ONLY_EXISTING_LOGS__DECODE_PHASE_KERNEL_SPLIT_INCOMPLETE__T4_LINUX_NOT_RX570',
    'model': {
        'path': '/home/ubuntu/models/Qwen4-Boom-denseC-splithead-integrated-mtp-q2nextn.gguf',
        'sha256': '57d6e31878e4fc82cc179612a75256804d0cf6eb5021e442dcfdb66458a23471',
        'bytes': 19200874912,
    },
    'method': 'Existing exact ledgers/logs only. Stream counters are lifetime prompt+decode, so decode-phase attribution is represented as explicit brackets, not falsely exact. Kernel-stage values come from the only existing denseC same-model Vulkan profile: cache3072 nospec, profiler-perturbed, then are not claimed as integrated-MTP measurements.',
    'runs': runs,
    'integrated_mtp_byte_inflation_cache4096': byte_inflation,
    'densec_cache3072_nospec_vulkan_kernel_proxy_ms_per_target_output': ordered_kernel_proxy,
    'accepted_output_economics': economics,
    'top_exact_kernel_runtime_levers': [
        {
            'rank': 1,
            'lever': 'exact width-aware matmul scan/kernel-layout optimization across routed expert q3_K and dense/HC/attention/output MMV kernels',
            'quantitative_upper_evidence_ms_per_accepted_output': {
                'combined_matmul_scan_roofline_upside_if_200gibps': (matmul - current_scan_200) / mean_len,
                'routed_expert_hostcache_scan_gap_to_200gibps': (4.124032 - 432537600 / (200 * 1024**3) * 1000) / mean_len,
                'dense_nonexpert_hostcache_scan_gap_to_200gibps': (11.722225 - 1777373696 / (200 * 1024**3) * 1000) / mean_len,
            },
            'evidence': 'Hostcache fallback decomposition: matmul 15.846ms/target token, of which expert 4.124ms and nonexpert 11.722ms. Current-layout memory scan at 200GiB/s is 10.291ms/token. denseC cache3072 streaming profile puts routed expert matmul at 11.882ms/target output, but this is profiler/I-O contaminated.',
            'expected_upside': 'First-order upper envelope about 4.0ms/accepted output if 200GiB/s scan were attained for all matmul and width-1 MTP mean length 1.391 amortized without draft/width cost. This is not a proven exact implementable delta.',
            'evidence_gaps': ['no GGML_VK_PERF integrated-MTP width1/width2 profile', 'no clean separation of streaming interference from shader cost', 'batch-invariant accumulation-order constraints not yet mapped kernel-by-kernel', 'denseC split-head/HC tensors differ from fallback roofline'],
        },
        {
            'rank': 2,
            'lever': 'exact nonmatmul fusion/copy/launch elimination in elementwise/HC/GDN glue',
            'quantitative_upper_evidence_ms_per_accepted_output': {
                'validated_direct_category_upside': nonmatmul['validated_fusion_measurements']['joint_calibration_ms']['validated_direct_category_reduction_estimate'] / mean_len,
                'optimistic_diagnostic_upper': nonmatmul['validated_fusion_measurements']['joint_calibration_ms']['optimistic_total_upper_reduction_diagnostic'] / mean_len,
                'densec_streaming_elementwise_copy_proxy_cost': densec('elementwise_copy_runtime') / mean_len,
            },
            'evidence': 'Only exact measured mechanisms are HC scale/unary fusion 0.283ms/token direct and GDN q/k scale fusion 0.225ms/token direct. denseC cache3072 profiler has 12.749ms/target output elementwise/copy/runtime, but most of that class is not removable because it includes required state/cache writes and dependent kernels.',
            'expected_upside': '0.365ms/accepted direct validated estimate, 0.566ms/accepted optimistic diagnostic upper after mean-length amortization; necessary but far insufficient.',
            'evidence_gaps': ['integrated-MTP batch-width effect on fusion counts', 'sampling-distribution validation incomplete', 'copy/setrows/getrows removable share not measured'],
        },
        {
            'rank': 3,
            'lever': 'long-context QSA/indexer layout or indirect addressing to reduce GET_ROWS gathers',
            'quantitative_upper_evidence_ms_per_accepted_output': {
                'ctx32k_attention_indexer_getrows_cost_upper': 1.006720 / mean_len,
            },
            'evidence': 'Existing long-context attribution: attention/indexer GET_ROWS median 1.006720ms/token at ctx32k; recurrent-side stays about 0.18-0.23ms/token.',
            'expected_upside': 'At most about 0.724ms/accepted at ctx32k if the entire attention/indexer gather aggregate were removed, which is impossible because pooled keys still must be read. Short-context math+code upside is much smaller.',
            'evidence_gaps': ['no exact elimination A/B', 'sequence-edit/shared-cell/multi-seq/write-order semantics unproven', '128k-1M behavior extrapolated not measured'],
        },
    ],
    'not_recommended_or_closed': {
        'parallel_read_or_stage_scheduling': 'Already closed: parallel-read is exact and gives about 1.06-1.25x decode depending cache/pacing, but no further >10% scheduling win was found; stage-size/read-depth/host-tier/speculative prefetch remain closed.',
        'integrated_mtp_as_byte_lever': 'Not supported: cache4096 integrated width1 has 105.454MB/accepted vs denseC nospec 96.929MB/output; per decode cycle inflation is 146.719/96.929=1.514x while outputs/cycle are 1.391x.',
    },
    'minimal_instrumentation_needed': [
        'phase-tagged expert-stream counters (prompt/decode and ideally target/draft forward) or exact n1/n48 subtraction for denseC integrated MTP cache3584/cache4096',
        'GGML_VK_PERF profile of the exact integrated-MTP production graph at cache3584/cache4096, separating width1 and width2 verification batches and draft blk40 forward',
        'per-op batch-invariant kernel attribution for q3_K MUL_MAT_ID, q4/q5/q6 MMV, HC/GDN/attention, plus a non-perf unprofiled paired control',
        'optional GPU/PCIe timestamp correlation for pinned upload event sync vs actual copy engine transfer',
    ],
    'source_sha256': sources,
}
(OUT / 'integrated_mtp_residual_economics.json').write_text(json.dumps(out, indent=2, sort_keys=True) + '\n')
print(json.dumps({'wrote': str(OUT / 'integrated_mtp_residual_economics.json'), 'runs': len(runs), 'cache4096_decode_ms': integrated4096['decode_ms_per_accepted_output'], 'mean_len': mean_len}, indent=2))
