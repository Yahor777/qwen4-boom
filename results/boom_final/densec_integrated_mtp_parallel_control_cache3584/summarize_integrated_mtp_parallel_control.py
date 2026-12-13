#!/usr/bin/env python3
import hashlib,json
from pathlib import Path

def load_json(p): return json.loads(Path(p).read_text())
def sha256_file(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def ratio(a,b): return a/b if isinstance(a,(int,float)) and isinstance(b,(int,float)) and b else None

def summarize_run(path):
    path=Path(path)
    probe=load_json(path/'streaming_external_mtp_probe.json')
    arm=probe['arms'][0]
    rows=arm['rows']
    outputs=sum((r.get('timings') or {}).get('predicted_n') or len(r.get('tokens') or []) for r in rows)
    wall=sum(r['wall_seconds'] for r in rows)
    prompt_ms=sum((r.get('timings') or {}).get('prompt_ms') or 0 for r in rows)
    decode_ms=sum((r.get('timings') or {}).get('predicted_ms') or 0 for r in rows)
    proc_read=sum(r.get('process_read_bytes_delta') or 0 for r in rows)
    disk_read=sum(r.get('disk_read_bytes_delta') or 0 for r in rows)
    disk_write=sum(r.get('disk_write_bytes_delta') or 0 for r in rows)
    cpu_s=sum(r.get('process_cpu_seconds_delta') or 0 for r in rows)
    stats_path=path/f"{arm['label']}.expert_stream_stats.json"
    stats=load_json(stats_path) if stats_path.exists() else {}
    rate_path=path.parent/(path.name+'.rateledger.json')
    rate=load_json(rate_path) if rate_path.exists() else {}
    draft_generated=sum((r.get('timings') or {}).get('draft_n') or 0 for r in rows)
    draft_accepted=sum((r.get('timings') or {}).get('draft_n_accepted') or 0 for r in rows)
    return {
        'label':path.name,
        'model':probe['model'],
        'server_cmd':arm['server_cmd'],
        'server_sha256':sha256_file(arm['server_cmd'][0]),
        'outputs':outputs,
        'startup_seconds':arm['startup_seconds'],
        'wall_s':wall,
        'server_prompt_s':prompt_ms/1000,
        'server_decode_s':decode_ms/1000,
        'accepted_decode_tps_server_weighted':outputs*1000/decode_ms if decode_ms else None,
        'accepted_end_to_end_tps':outputs/wall if wall else None,
        'process_read_bytes':proc_read,
        'process_read_mb_per_output':proc_read/outputs/1e6,
        'disk_read_bytes':disk_read,
        'disk_read_mb_per_output':disk_read/outputs/1e6,
        'disk_write_bytes':disk_write,
        'disk_write_mb_per_output':disk_write/outputs/1e6,
        'process_cpu_s':cpu_s,
        'process_cpu_ms_per_output':cpu_s*1000/outputs,
        'memory_initial':arm.get('memory_initial'),
        'memory_final':arm.get('memory_final'),
        'max_process_gpu_mib':max((x.get('process_memory_mib') or 0 for x in arm.get('gpu_samples',[])),default=None),
        'vram_headroom_6gib_mib':6144-max((x.get('process_memory_mib') or 0 for x in arm.get('gpu_samples',[])),default=0),
        'token_hashes':{r['case']:r['tokens_sha256'] for r in rows},
        'content_hashes':{r['case']:r['content_sha256'] for r in rows},
        'draft_generated_tokens':draft_generated,
        'draft_accepted_tokens':draft_accepted,
        'draft_acceptance_rate':draft_accepted/draft_generated if draft_generated else None,
        'stream_stats':stats,
        'stream_per_output_ms':{
            'direct_io_read_wait_main_thread':(stats.get('stream_read_ns') or 0)/1e6/outputs,
            'direct_io_parallel_wait':(stats.get('stream_parallel_wait_ns') or 0)/1e6/outputs,
            'pinned_upload_event_sync':(stats.get('stream_event_sync_ns') or 0)/1e6/outputs,
        },
        'rate_ledger':rate,
        'paced_wait_ms_per_output':(rate.get('paced_wait_nanoseconds') or 0)/1e6/outputs,
        'paced_read_mb_per_output':(rate.get('paced_read_bytes') or 0)/outputs/1e6,
        'rows':[{
            'case':r['case'],'wall_s':r['wall_seconds'],'timings':r.get('timings'),
            'process_read_bytes_delta':r.get('process_read_bytes_delta'),
            'disk_read_bytes_delta':r.get('disk_read_bytes_delta'),
            'disk_write_bytes_delta':r.get('disk_write_bytes_delta'),
            'process_cpu_seconds_delta':r.get('process_cpu_seconds_delta'),
            'tokens_sha256':r['tokens_sha256'],'content_sha256':r['content_sha256'],
        } for r in rows],
    }

def compare(slow,fast):
    keys=['accepted_decode_tps_server_weighted','accepted_end_to_end_tps','process_read_mb_per_output','disk_read_mb_per_output','disk_write_mb_per_output','process_cpu_ms_per_output','max_process_gpu_mib','paced_wait_ms_per_output']
    out={k:{'parallelon_over_paralleloff_ratio':ratio(fast.get(k),slow.get(k)),'parallelon_minus_paralleloff':(fast.get(k)-slow.get(k)) if isinstance(fast.get(k),(int,float)) and isinstance(slow.get(k),(int,float)) else None} for k in keys}
    out['memory_final_VmHWM']={'paralleloff':slow['memory_final'].get('VmHWM'),'parallelon':fast['memory_final'].get('VmHWM'),'delta':(fast['memory_final'].get('VmHWM') or 0)-(slow['memory_final'].get('VmHWM') or 0)}
    out['memory_final_VmRSS']={'paralleloff':slow['memory_final'].get('VmRSS'),'parallelon':fast['memory_final'].get('VmRSS'),'delta':(fast['memory_final'].get('VmRSS') or 0)-(slow['memory_final'].get('VmRSS') or 0)}
    out['token_hashes_equal']={c:slow['token_hashes'].get(c)==fast['token_hashes'].get(c) for c in sorted(set(slow['token_hashes'])&set(fast['token_hashes']))}
    out['content_hashes_equal']={c:slow['content_hashes'].get(c)==fast['content_hashes'].get(c) for c in sorted(set(slow['content_hashes'])&set(fast['content_hashes']))}
    out['stream_logical_read_bytes']={'paralleloff':slow['stream_stats'].get('stream_read_bytes'),'parallelon':fast['stream_stats'].get('stream_read_bytes'),'ratio':ratio(fast['stream_stats'].get('stream_read_bytes'),slow['stream_stats'].get('stream_read_bytes'))}
    return out

def main():
    root=Path(__file__).parent
    runs={}
    for d in sorted((root/'raw').glob('*')):
        if d.is_dir() and (d/'streaming_external_mtp_probe.json').exists():
            runs[d.name]=summarize_run(d)
    out={
        'schema':'qwen4boom.integrated-mtp-parallel-control-cache3584.v1',
        'status':'T4_LINUX_VULKAN_DIAGNOSTIC_NOT_RX570_PROOF_SINGLE_REPEAT',
        'shape':'denseC integrated blk40 MTP,cache3584,nmax1/nmin1/pmin0,t2,b2,ub2,pipeline-on,parallel-read on/off,stats-nohash,math+code,n48,fixed1.4GBs',
        'runs':runs,
    }
    a='densec_integrated_mtp_nmax1_cache3584_pipeline_paralleloff'
    b='densec_integrated_mtp_nmax1_cache3584_pipeline_parallelon'
    if a in runs and b in runs:
        out['comparison']=compare(runs[a],runs[b])
    dest=root/'integrated_mtp_parallel_control_cache3584_summary.json'
    dest.write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({'out':str(dest),'sha256':sha256_file(dest)},indent=2))
if __name__=='__main__': main()
