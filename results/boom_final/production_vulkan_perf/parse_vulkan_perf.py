#!/usr/bin/env python3
import json,re,sys,collections
path=sys.argv[1]
text=open(path,errors='ignore').read()
sections=text.split('----------------\nVulkan Timings:')[1:]
line_re=re.compile(r'^(.*?): (\d+) x ([0-9.e+]+) us = ([0-9.e+]+) us(?: \(([0-9.e+]+) GFLOPS/s\))?$')
total_re=re.compile(r'^Total time: ([0-9.e+]+) us\.')
parsed=[]
for s in sections:
    ops=[]
    total=None
    for line in s.strip().splitlines():
        m=line_re.match(line)
        if m:
            ops.append({'name':m.group(1),'count':int(m.group(2)),'avg_us':float(m.group(3)),'total_us':float(m.group(4)),'gflops':float(m.group(5) or 0)})
        tm=total_re.match(line)
        if tm: total=float(tm.group(1))
    parsed.append({'ops':ops,'total_us':total or sum(o['total_us'] for o in ops),'raw':s})
ends=[i for i,x in enumerate(parsed) if any('MUL_MAT_VEC q5_K m=248320 n=1' in o['name'] for o in x['ops'])]
segments=[]
start=0
for k,end in enumerate(ends):
    label='prompt' if k==0 else f'decode_{k}'
    segments.append({'label':label,'start_section':start,'end_section':end,'sections':parsed[start:end+1]})
    start=end+1

def summarize(seg):
    agg=collections.defaultdict(float);cnt=collections.defaultdict(int)
    for sec in seg['sections']:
        for op in sec['ops']:
            agg[op['name']]+=op['total_us'];cnt[op['name']]+=op['count']
    total=sum(x['total_us'] for x in seg['sections'])
    def get(part): return sum(v for k,v in agg.items() if part in k)
    matmul=sum(v for k,v in agg.items() if k.startswith('MUL_MAT'))
    return {
        'label':seg['label'],'start_section':seg['start_section'],'end_section':seg['end_section'],
        'sections':len(seg['sections']),'gpu_kernel_total_us':total,
        'matmul_total_us':matmul,
        'q4k_qkv_us':get('MUL_MAT_VEC q4_K m=12288 n=1 k=2048'),
        'output_head_q5k_us':get('MUL_MAT_VEC q5_K m=248320 n=1 k=2048'),
        'ssm_out_q6k_us':get('MUL_MAT_VEC q6_K m=2048 n=1 k=4096'),
        'expert_mm_id_us':sum(v for k,v in agg.items() if k.startswith('MUL_MAT_ID')),
        'attention_flash_us':sum(v for k,v in agg.items() if k.startswith('FLASH_ATTN')),
        'gated_delta_us':sum(v for k,v in agg.items() if k.startswith('GATED_DELTA_NET')),
        'all_ops':[{'name':k,'total_us':v,'count':cnt[k]} for k,v in sorted(agg.items(),key=lambda z:-z[1])]
    }
out={'source':path,'sections':len(parsed),'output_head_sections':ends,'segments':[summarize(x) for x in segments]}
print(json.dumps(out,indent=2))
