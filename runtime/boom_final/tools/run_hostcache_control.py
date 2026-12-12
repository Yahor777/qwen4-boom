#!/usr/bin/env python3
"""Compare streamed external experts with host-resident experts using the same MoE-cache execution path."""
import argparse,hashlib,json,os,re,subprocess
from pathlib import Path

def sha_file(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def run(exporter,model,mode,cache,device,ub,lazy,case,host_env,outdir):
    stem=f'{case["name"]}.{mode}'
    raw=outdir/f'{stem}.raw.json'; err=outdir/f'{stem}.stderr.log'; ledger=outdir/f'{stem}.ledger.json'
    for p in (raw,err,ledger):
        if p.exists(): p.unlink()
    env=os.environ.copy(); env['A1_CLOUD_PREFLIGHT']='budget-and-build-verified'; env['LLAMA_BOOM_IO_LEDGER']=str(ledger)
    if host_env: env['A1_HOST_EXPERTS']='1'
    else: env.pop('A1_HOST_EXPERTS',None)
    cmd=['/usr/bin/time','-v',str(exporter),mode,str(model),str(cache),device,str(ub),lazy,
         ','.join(map(str,case['input_ids'])),','.join(map(str,case['forced_ids'])),','.join(map(str,case['logit_positions'])),str(case['generation_steps'])]
    with raw.open('w') as fo, err.open('w') as fe:
        rc=subprocess.run(cmd,stdout=fo,stderr=fe,env=env).returncode
    text=err.read_text(errors='replace')
    mm=re.search(r'Maximum resident set size \(kbytes\): (\d+)',text)
    ww=re.search(r'Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): (\S+)',text)
    return {'rc':rc,'raw':raw,'stderr':err,'ledger':ledger,'max_rss_kib':int(mm.group(1)) if mm else None,'wall':ww.group(1) if ww else None,'command':cmd[2:],'host_experts_env':host_env or mode == 'hostcache'}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--exporter',required=True,type=Path); ap.add_argument('--model',required=True,type=Path); ap.add_argument('--manifest',required=True,type=Path); ap.add_argument('--outdir',required=True,type=Path)
    ap.add_argument('--device',default='all'); ap.add_argument('--ubatch',type=int,default=8); ap.add_argument('--lazy',default='on'); ap.add_argument('--cache-mib',type=int,default=1024)
    ap.add_argument('--reuse-streamed-dir',type=Path)
    a=ap.parse_args(); a.outdir.mkdir(parents=True,exist_ok=True)
    manifest=json.loads(a.manifest.read_text()); cases=[]; perf={}; comparisons={}; ok=True
    for name,case0 in manifest['cases'].items():
        case=dict(case0); case['name']=name; cases.append(case)
        hs=run(a.exporter,a.model,'hostcache',a.cache_mib,a.device,a.ubatch,a.lazy,case,False,a.outdir)
        if a.reuse_streamed_dir:
            stem=f'{case["name"]}.streamed'
            st={'rc':0,'raw':a.reuse_streamed_dir/f'{stem}.raw.json','stderr':a.reuse_streamed_dir/f'{stem}.stderr.log','ledger':a.reuse_streamed_dir/f'{stem}.ledger.json','max_rss_kib':None,'wall':None,'command':['reused final paired parity streamed capture'],'host_experts_env':False}
            if not st['raw'].exists():
                raise RuntimeError(f'missing reused streamed capture: {st["raw"]}')
        else:
            st=run(a.exporter,a.model,'streamed',a.cache_mib,a.device,a.ubatch,a.lazy,case,False,a.outdir)
        perf[name+'.hostcache']={k:v for k,v in hs.items() if k not in ('raw','stderr','ledger')}; perf[name+'.streamed']={k:v for k,v in st.items() if k not in ('raw','stderr','ledger')}
        if hs['rc'] or st['rc']:
            comparisons[name]={'verdict':'CAPTURE_FAILED','hostcache_rc':hs['rc'],'streamed_rc':st['rc']}; ok=False; continue
        hc=json.loads(hs['raw'].read_text())['case']; sc=json.loads(st['raw'].read_text())['case']
        rows=[]; exact=hc['generated_ids']==sc['generated_ids']
        for x,y in zip(hc['logits'],sc['logits']):
            mismatches=[i for i,(u,v) in enumerate(zip(x['values'],y['values'])) if u!=v]
            maxabs=max((abs(u-v) for u,v in zip(x['values'],y['values'])),default=0.0)
            rows.append({'position':x['position'],'bitexact':not mismatches,'first_mismatch_index':mismatches[0] if mismatches else None,'mismatch_count':len(mismatches),'max_abs':maxabs})
            exact &= not mismatches
        comparisons[name]={'verdict':'BITEXACT' if exact else 'MISMATCH','generated_hostcache':hc['generated_ids'],'generated_streamed':sc['generated_ids'],'rows':rows}
        ok &= exact
    result={'schema':'qwen4boom.hostcache-parity-control.v1','verdict':'BITEXACT' if ok else 'MISMATCH','scope':'streamed external expert bytes versus host-resident expert bytes using the same MoE-cache/GPU execution path; full frozen-position logits and greedy IDs only','model_sha256':sha_file(a.model),'exporter_sha256':sha_file(a.exporter),'comparisons':comparisons,'performance':perf}
    (a.outdir/'SUMMARY.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
    return 0 if ok else 2
if __name__=='__main__': raise SystemExit(main())
