#!/usr/bin/env python3
"""Interleaved CUDA microbenchmarks for dominant qwen4exp dense/head matmul shapes."""
import argparse,json,subprocess,time
from pathlib import Path

SHAPES=[
    {'name':'qkv_gate','type':'q4_K','input':2048,'output':12288,'count':30,'reps':4,'iters':50,'warmup':20},
    {'name':'attn_q','type':'q6_K','input':2048,'output':8192,'count':10,'reps':4,'iters':50,'warmup':20},
    {'name':'attn_kv','type':'q6_K','input':2048,'output':512,'count':20,'reps':16,'iters':50,'warmup':20},
    {'name':'proj_out','type':'q6_K','input':4096,'output':2048,'count':40,'reps':8,'iters':50,'warmup':20},
    {'name':'hc_up','type':'q6_K','input':256,'output':8192,'count':80,'reps':32,'iters':50,'warmup':20},
    {'name':'hc_down_inject','type':'q8_0','input':8192,'output':260,'count':80,'reps':24,'iters':50,'warmup':20},
    {'name':'shared_gateup','type':'q5_K','input':2048,'output':512,'count':80,'reps':32,'iters':50,'warmup':20},
    {'name':'shared_down','type':'q5_K','input':512,'output':2048,'count':40,'reps':32,'iters':50,'warmup':20},
    {'name':'router','type':'f32','input':2048,'output':256,'count':40,'reps':16,'iters':50,'warmup':20},
    {'name':'ssm_beta_alpha','type':'q8_0','input':2048,'output':64,'count':30,'reps':32,'iters':50,'warmup':20},
    {'name':'output_head','type':'q5_K','input':2048,'output':248320,'count':1,'reps':1,'iters':20,'warmup':10},
    {'name':'output_hc_down','type':'q8_0','input':8192,'output':256,'count':1,'reps':8,'iters':50,'warmup':20},
    {'name':'output_hc_up','type':'q8_0','input':256,'output':8192,'count':1,'reps':8,'iters':50,'warmup':20},
    {'name':'indexer_q','type':'bf16','input':2048,'output':512,'count':10,'reps':16,'iters':50,'warmup':20},
    {'name':'indexer_k','type':'bf16','input':2048,'output':128,'count':10,'reps':16,'iters':50,'warmup':20},
    {'name':'ple_key_upper','type':'bf16','input':2048,'output':8192,'count':1,'reps':2,'iters':30,'warmup':10},
    {'name':'ple_value_upper','type':'bf16','input':2048,'output':2048,'count':1,'reps':4,'iters':30,'warmup':10},
]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--binary',required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--rounds',type=int,default=2)
    ap.add_argument('--batches',default='1,2,4,8')
    args=ap.parse_args()
    batches=[int(x) for x in args.batches.split(',')]
    jobs=[dict(s,batch=b) for s in SHAPES for b in batches]
    n=0
    for rnd in range(args.rounds):
        for j in jobs:
            cmd=[args.binary,j['type'],str(j['input']),str(j['output']),str(j['batch']),str(j['reps']),str(j['iters']),str(j['warmup'])]
            t0=time.time();cp=subprocess.run(cmd,text=True,capture_output=True,timeout=180);wall=time.time()-t0
            row={'round':rnd,'name':j['name'],'count_per_scan':j['count'],'cmd':cmd,'process_wall_s':wall,'returncode':cp.returncode,'stderr':cp.stderr.strip()}
            if cp.stdout.strip():
                try: row.update(json.loads(cp.stdout.strip().splitlines()[-1]))
                except Exception as e: row['parse_error']=str(e)
            with args.out.open('a') as f:f.write(json.dumps(row)+'\n')
            n+=1
            print(n,'/',len(jobs)*args.rounds,j['name'],j['batch'],row.get('us_per_mat'),flush=True)
    print(json.dumps({'rows':n,'out':str(args.out)}))
if __name__=='__main__':main()
