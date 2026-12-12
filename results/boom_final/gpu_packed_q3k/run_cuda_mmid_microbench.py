#!/usr/bin/env python3
"""Run interleaved CUDA MUL_MAT_ID packed-quant microbenchmarks and write JSONL."""
import argparse,json,subprocess,time
from pathlib import Path

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--binary',required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--rounds',type=int,default=2)
    ap.add_argument('--iters',type=int,default=100)
    ap.add_argument('--types',default='q3_K,q4_K,q6_K,q8_0')
    ap.add_argument('--n-used',type=int,default=8)
    ap.add_argument('--n-mats',type=int,default=256)
    ap.add_argument('--batches',default='1,2,4')
    ap.add_argument('--warmup',type=int,default=200)
    a=ap.parse_args()
    shapes=[(2048,1024,'gateup'),(512,2048,'down')]
    batches=[int(x) for x in a.batches.split(',')]
    jobs=[(typ,k,m,label,b) for typ in a.types.split(',') for k,m,label in shapes for b in batches]
    rows=[]
    for rnd in range(a.rounds):
        for typ,k,m,label,b in jobs:
            cmd=[a.binary,typ,str(k),str(m),str(b),str(a.n_used),str(a.n_mats),str(a.iters),str(a.warmup)]
            t0=time.time()
            cp=subprocess.run(cmd,text=True,capture_output=True,timeout=180)
            wall=time.time()-t0
            row={'round':rnd,'shape':label,'cmd':cmd,'process_wall_s':wall,'returncode':cp.returncode,'stderr':cp.stderr.strip(),'stdout':cp.stdout.strip()}
            if cp.stdout.strip():
                try: row.update(json.loads(cp.stdout.strip().splitlines()[-1]))
                except Exception as e: row['parse_error']=str(e)
            rows.append(row)
            with a.out.open('a') as f: f.write(json.dumps(row)+'\n')
    print(json.dumps({'rows':len(rows),'out':str(a.out)}))

if __name__=='__main__': main()
