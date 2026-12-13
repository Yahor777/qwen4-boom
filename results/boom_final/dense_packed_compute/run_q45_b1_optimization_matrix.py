#!/usr/bin/env python3
import subprocess,json,threading,time,os

D=os.path.dirname(os.path.abspath(__file__))
BIN=os.environ.get('Q45_BENCH','/tmp/bench_q45_gemv_vulkan')
samples=[]
stop=False

def sampler():
    cmd=['nvidia-smi','--query-gpu=utilization.gpu,utilization.memory,power.draw,memory.used','--format=csv,noheader,nounits','--loop-ms=200']
    p=subprocess.Popen(cmd,stdout=subprocess.PIPE,text=True)
    while not stop:
        line=p.stdout.readline()
        if not line:
            time.sleep(0.05)
            continue
        parts=[x.strip() for x in line.split(',')]
        if len(parts)==4:
            samples.append({'t':time.time(),'gpu_pct':float(parts[0]),'memctrl_pct':float(parts[1]),'power_w':float(parts[2]),'mem_mib':float(parts[3])})
    p.terminate()

def run(case,nin,nout,iters,shader,mode,variant):
    cmd=[BIN,str(nin),str(nout),'1','1',str(iters),shader,'f32','256',mode]
    t=time.time()
    r=subprocess.run(cmd,cwd=D,capture_output=True,text=True,timeout=300)
    row={'case':case,'variant':variant,'wall_start':t,'wall_end':time.time(),'cmd':cmd,'rc':r.returncode}
    if r.returncode==0 and r.stdout.strip():
        row.update(json.loads(r.stdout.strip().splitlines()[-1]))
    else:
        row['stderr']=r.stderr[-1000:]
    return row

def main():
    global stop
    th=threading.Thread(target=sampler);th.start()
    rows=[]
    tests=[
      ('qkv_gate',2048,12288,1000,'q45_vecfast256_b1.spv','vecfast','dynamic_control'),
      ('qkv_gate',2048,12288,1000,'q45_vecfast_bit_b1_256.spv','vecfast','batch1_bitmagic'),
      ('output_head',2048,248320,200,'q45_vecfast256_b1.spv','vecfast','dynamic_control'),
      ('output_head',2048,248320,200,'q45_vecfast_bit_b1_256.spv','vecfast','batch1_bitmagic'),
      ('attn_q',2048,8192,1000,'q45_vecfast256_b1.spv','vecfast','dynamic_control'),
      ('attn_q',2048,8192,1000,'q45_vecfast_bit_b1_256.spv','vecfast','batch1_bitmagic'),
      ('hc_up',256,8192,1000,'q45_vecfast256_b1.spv','vecfast','dynamic_control'),
      ('hc_up',256,8192,1000,'q45_vecfast_bit_b1_256.spv','vecfast','batch1_bitmagic'),
      ('hcdown',8192,260,3000,'q45_split32_warp256.spv','split32','dynamic_warp32_control'),
      ('hcdown',8192,260,3000,'q45_splitwarp32_b1_256.spv','split32','batch1_warp32_bitmagic'),
      ('router',2048,256,3000,'q45_split32_warp256.spv','split32','dynamic_warp32_control'),
      ('router',2048,256,3000,'q45_splitwarp32_b1_256.spv','split32','batch1_warp32_bitmagic'),
      ('ssm_out',4096,2048,1000,'q45_split4_256.spv','split4','dynamic_split4_control'),
      ('ssm_out',4096,2048,1000,'q45_split4_b1_256.spv','split4','batch1_split4_bitmagic'),
    ]
    for x in tests:
        row=run(*x)
        rows.append(row)
        print(json.dumps(row),flush=True)
    stop=True;th.join(timeout=2)
    suffix=time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())
    with open(os.path.join(D,'q45_b1_optimization_matrix.jsonl'),'w') as f:
        for r in rows:f.write(json.dumps(r)+'\n')
    with open(os.path.join(D,'q45_b1_optimization_utilization.jsonl'),'w') as f:
        for s in samples:f.write(json.dumps(s)+'\n')
    print('wrote',len(rows),'rows',len(samples),'samples')
if __name__=='__main__':main()
