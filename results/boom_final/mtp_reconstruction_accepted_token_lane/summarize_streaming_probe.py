#!/usr/bin/env python3
import json, sys
from pathlib import Path

def gpu_stats(rows):
    vals=[]; mem=[]; power=[]
    for r in rows:
        try:
            a=[float(x.strip()) for x in r['csv'].split(',')]
            vals.append(a[0]); mem.append(a[3]); power.append(a[2])
        except Exception: pass
    return {'samples':len(rows),'max_gpu_util_pct':max(vals) if vals else None,'mean_gpu_util_pct':sum(vals)/len(vals) if vals else None,'max_memory_mib':max(mem) if mem else None,'max_power_w':max(power) if power else None}

def aggregate(rows):
    out={'accepted_output_tokens':0,'wall_seconds':0.0,'server_predicted_ms':0.0,'process_read_bytes':0,'disk_read_bytes':0,'process_cpu_seconds':0.0,'target_decode_batches':0.0,'draft_tokens':0.0,'accepted_draft_tokens':0.0,'cases':len(rows)}
    for r in rows:
        t=r.get('timings') or {}
        n=t.get('predicted_n') or len(r.get('tokens') or [])
        out['accepted_output_tokens']+=n
        out['wall_seconds']+=r['wall_seconds']
        out['server_predicted_ms']+=t.get('predicted_ms') or 0
        out['process_read_bytes']+=r.get('process_read_bytes_delta') or 0
        out['process_cpu_seconds']+=r.get('process_cpu_seconds_delta') or 0
        out['disk_read_bytes']+=r.get('disk_read_bytes_delta') or 0
        out['target_decode_batches']+=r['metrics_delta'].get('llamacpp:n_decode_total',0)
        out['draft_tokens']+=r['metrics_delta'].get('llamacpp:spec_decode_num_draft_tokens_total',0)
        out['accepted_draft_tokens']+=r['metrics_delta'].get('llamacpp:spec_decode_num_accepted_tokens_total',0)
    n=out['accepted_output_tokens']
    out['accepted_decode_tps_server_weighted']=1000*n/out['server_predicted_ms'] if out['server_predicted_ms'] else None
    out['accepted_end_to_end_tps']=n/out['wall_seconds'] if out['wall_seconds'] else None
    out['process_read_bytes_per_output']=out['process_read_bytes']/n if n else None
    out['process_read_bytes_per_wall_second']=out['process_read_bytes']/out['wall_seconds'] if out['wall_seconds'] else None
    out['process_cpu_seconds_per_output']=out['process_cpu_seconds']/n if n else None
    out['process_cpu_utilization_wall']=out['process_cpu_seconds']/out['wall_seconds'] if out['wall_seconds'] else None
    out['disk_read_bytes_per_output']=out['disk_read_bytes']/n if n else None
    out['outputs_per_target_decode_batch']=n/out['target_decode_batches'] if out['target_decode_batches'] else None
    out['draft_acceptance_ratio']=out['accepted_draft_tokens']/out['draft_tokens'] if out['draft_tokens'] else None
    return out

def main(path, outpath=None):
    x=json.load(open(path))
    arms={}
    for a in x['arms']:
        row=aggregate(a['rows'])
        row.update({'startup_seconds':a['startup_seconds'],'memory_final':a.get('memory_final'),'gpu':gpu_stats(a.get('gpu_samples',[])),'moe_cache_log_tail':a.get('moe_cache_log_tail','')})
        arms[a['label']]=row
    # pair first and repeat arms for like-order cost controls
    pairs=[]
    for first,repeat in [('nospec','nospec_repeat'),('nmax1','nmax1_repeat'),('nmax2','nmax2_repeat')]:
        if first in arms and repeat in arms:
            pairs.append({'first':first,'repeat':repeat,'repeat_over_first_end_to_end':arms[repeat]['accepted_end_to_end_tps']/arms[first]['accepted_end_to_end_tps'] if arms[first]['accepted_end_to_end_tps'] else None})
    comp={}
    for spec,base in [('nmax1','nospec'),('nmax2','nospec'),('nmax1_repeat','nospec_repeat'),('nmax2_repeat','nospec_repeat')]:
        if spec in arms and base in arms:
            comp[spec+'_vs_'+base]={
                'end_to_end_speedup':arms[spec]['accepted_end_to_end_tps']/arms[base]['accepted_end_to_end_tps'] if arms[base]['accepted_end_to_end_tps'] else None,
                'server_decode_speedup':arms[spec]['accepted_decode_tps_server_weighted']/arms[base]['accepted_decode_tps_server_weighted'] if arms[base]['accepted_decode_tps_server_weighted'] else None,
                'read_bytes_per_output_ratio':arms[spec]['process_read_bytes_per_output']/arms[base]['process_read_bytes_per_output'] if arms[base]['process_read_bytes_per_output'] else None,
                'disk_read_bytes_per_output_ratio':(arms[spec]['disk_read_bytes_per_output']/arms[base]['disk_read_bytes_per_output']) if arms[base]['disk_read_bytes_per_output'] else None,
                'target_decode_batch_reduction':1-(arms[spec]['target_decode_batches']/arms[base]['target_decode_batches']) if arms[base]['target_decode_batches'] else None,
            }
    exact=x.get('exact_tokens_vs_nospec',{})
    out={'schema':'qwen4boom.streaming-external-mtp-probe-analysis.v1','source':str(path),'status':'PASS_EXACT' if exact and all(all(v) for v in exact.values()) else 'EXACTNESS_FAIL_OR_INCOMPLETE','arms':arms,'comparisons':comp,'repeat_controls':pairs,'exact_tokens_vs_nospec':exact,'draft':x.get('draft'),'model':x.get('model'),'environment':x.get('environment')}
    text=json.dumps(out,indent=2)+"\n"
    if outpath:
        with open(outpath,"w") as f: f.write(text)
    else:
        print(text,end="")

if __name__=='__main__': main(sys.argv[1], sys.argv[2] if len(sys.argv)>2 else None)
