#!/usr/bin/env python3
"""vkperf subtraction attribution: decode-only kernel time vs barrier/dispatch overhead.
Input: two server logs (long=n48, short=n1) with Vulkan Timings rows, same prompt/binaries/shape.
Rows format: 'OP(shape...) [desc]: N x AVG us = TOT us'. Output: per-op delta table + split summary."""
import re, sys, json
pat1=re.compile(r'^([A-Z0-9_]+)\(([^)]*)\)(.*?): (\d+) x [\d.]+ us = ([\d.]+) us')
pat2=re.compile(r'^([A-Z][A-Z0-9_ ]+?) ([^(:][^:]*?): (\d+) x [\d.]+ us = ([\d.]+) us')
def parse(fn):
    rows={}; wall={}
    for line in open(fn):
        s=line.strip()
        m=pat1.match(s) or pat2.match(s)
        if m:
            if m.re is pat1: op,desc,n,t=m.group(1),'('+m.group(2)+')'+m.group(3),int(m.group(4)),float(m.group(5))
            else: op,desc,n,t=m.group(1).strip(),m.group(2),int(m.group(3)),float(m.group(4))
            key=(op,desc.strip())
            rows[key]=rows.get(key,0.0)+t
        mm=re.search(r'eval time =\s+([\d.]+) ms /\s+(\d+) tokens',line)
        if mm: wall['eval_ms']=float(mm.group(1)); wall['eval_tokens']=int(mm.group(2))
        mp=re.search(r'prompt eval time =\s+([\d.]+) ms /\s+(\d+) tokens',line)
        if mp: wall['prompt_ms']=float(mp.group(1))
    return rows,wall
long_rows,long_wall=parse(sys.argv[1]); short_rows,short_wall=parse(sys.argv[2])
n_decode=long_wall.get('eval_tokens',0)-short_wall.get('eval_tokens',0)
delta={}
for k,t in long_rows.items():
    dt=t-short_rows.get(k,0.0)
    if abs(dt)>1.0: delta[k]=dt
total=sum(delta.values())
per_tok_kernel_ms=total/1000/max(n_decode,1)
decode_wall_ms=(long_wall.get('eval_ms',0)-short_wall.get('eval_ms',0))/max(n_decode,1)
out={'decode_tokens_delta':n_decode,
 'decode_wall_ms_per_output':round(decode_wall_ms,3),
 'kernel_ms_per_output':round(per_tok_kernel_ms,3),
 'overhead_ms_per_output':round(decode_wall_ms-per_tok_kernel_ms,3),
 'overhead_fraction':round((decode_wall_ms-per_tok_kernel_ms)/decode_wall_ms,4) if decode_wall_ms else None,
 'note':'overhead = io wait + barrier/dispatch gaps + cpu runtime; use --io-free fast storage or compare stream stats to further split io vs dispatch',
 'by_op':sorted([{'op':k[0],'shape':k[1][:80],'delta_kernel_ms':round(v/1000,3),'ms_per_output':round(v/1000/max(n_decode,1),4)} for k,v in delta.items()],key=lambda x:-x['delta_kernel_ms'])}
print(json.dumps(out,indent=1))
