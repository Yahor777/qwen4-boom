#!/usr/bin/env python3
"""Run bounded same-binary eager/streamed forced-logits parity on Linux."""
import argparse,hashlib,json,os,re,subprocess,sys
from pathlib import Path

def sha_file(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
def sha_obj(x): return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def need(ok,msg):
    if not ok: raise RuntimeError(msg)

def run_case(exporter,model,mode,cache,device,ub,lazy,case,outdir,timeout):
    raw=outdir/f'{case["name"]}.{mode}.raw.json'; log=outdir/f'{case["name"]}.{mode}.stderr.log'; ledger=outdir/f'{case["name"]}.{mode}.ledger.json'
    for p in (raw,log,ledger):
        if p.exists(): p.unlink()
    env=os.environ.copy()
    env['A1_CLOUD_PREFLIGHT']='budget-and-build-verified'
    env['LLAMA_BOOM_IO_LEDGER']=str(ledger)
    if mode == 'eager':
        env['A1_HOST_EXPERTS']='1'
    else:
        env.pop('A1_HOST_EXPERTS',None)
    cmd=['/usr/bin/time','-v',str(exporter),mode,str(model),str(cache),device,str(ub),lazy,
         ','.join(map(str,case['input_ids'])),','.join(map(str,case['forced_ids'])),','.join(map(str,case['logit_positions'])),str(case['generation_steps'])]
    with raw.open('w') as fo, log.open('w') as fe:
        t0=__import__('time').time(); rc=subprocess.run(cmd,stdout=fo,stderr=fe,env=env,timeout=timeout).returncode; wall=__import__('time').time()-t0
    text=log.read_text(errors='replace')
    mm=re.search(r'Maximum resident set size \(kbytes\): (\d+)',text)
    return {'raw':raw,'log':log,'ledger':ledger,'rc':rc,'wall_s':wall,'max_rss_kib':int(mm.group(1)) if mm else None}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--exporter',required=True,type=Path); ap.add_argument('--model',required=True,type=Path)
    ap.add_argument('--manifest',required=True,type=Path); ap.add_argument('--outdir',required=True,type=Path)
    ap.add_argument('--device',default='all'); ap.add_argument('--ubatch',type=int,default=32); ap.add_argument('--lazy',default='on')
    ap.add_argument('--cache-mib',type=int,default=1024); ap.add_argument('--timeout',type=int,default=600)
    ap.add_argument('--lib-dir',type=Path,default=Path('/home/ubuntu/repos/llama-stream-work/build-stream/bin'))
    a=ap.parse_args(); outdir=a.outdir; outdir.mkdir(parents=True,exist_ok=True)
    need(a.exporter.is_file() and a.model.is_file() and a.manifest.is_file(),'missing executable/model/manifest')
    manifest=json.loads(a.manifest.read_text())
    cases=manifest['cases']; need(isinstance(cases,dict) and cases,'no cases')
    libs=[]
    bindir=a.exporter.parent
    for name in ('libllama.so.1.1.0','libggml.so.1.1.1','libggml-base.so.1.1.1','libggml-cpu.so.1.1.1','libggml-cuda.so.1.1.1'):
        p=bindir/name
        if not p.exists(): p=a.lib_dir/name
        if p.exists(): libs.append({'name':name,'path':str(p),'sha256':sha_file(p.resolve())})
    build_core={'exporter_sha256':sha_file(a.exporter),'shared_libraries':libs,'source_sha256':manifest.get('forced_logits_source_sha256')}
    build_sha=sha_obj(build_core)
    vocab_size=None
    input_manifest={'cases':cases,'device':a.device,'ubatch':a.ubatch,'lazy':a.lazy,'cache_mib':a.cache_mib}
    input_sha=sha_obj(input_manifest)
    checkpoint_sha=sha_file(a.model)
    greedy_sha=sha_obj({'profile':'raw full-logit argmax in diagnostic exporter only; no sampler chain; forced suffix fixed'})
    protocol_core={'checkpoint':checkpoint_sha,'vocabulary':'0'*64,'input_manifest':input_sha,'build':build_sha,'greedy_sampler':greedy_sha}
    protocol_sha=sha_obj(protocol_core)
    evidence={}
    perf={}
    for cname,case in cases.items():
        case=dict(case); case['name']=cname
        vocab_size=case['vocab_size']
        for mode,cache in [('eager',0),('streamed',a.cache_mib)]:
            r=run_case(a.exporter,a.model,mode,cache,a.device,a.ubatch,a.lazy,case,outdir,a.timeout)
            perf[f'{cname}.{mode}']={k:v for k,v in r.items() if k not in ('raw','log','ledger')}
            perf[f'{cname}.{mode}']['host_experts_env'] = mode == 'eager'
            perf[f'{cname}.{mode}'].update({'raw_file':r['raw'].name,'stderr_file':r['log'].name,'ledger_file':r['ledger'].name})
            if r['rc']!=0:
                continue
            sys.path.insert(0,str(Path(__file__).parent))
            from capture_reader import read_capture
            cap=read_capture(r['raw'].read_bytes(),r['ledger'],process_rc=r['rc'],mode=mode,cache_mib=cache,ubatch=a.ubatch,device=a.device,lazy=a.lazy,expected=case,expected_deferred=manifest['expected_deferred_tensor_bytes'][mode])
            evidence.setdefault(mode,{'cases':{}})['cases'][cname]=cap
    vocabulary_sha=sha_obj({'vocab_size':vocab_size,'bound_by_checkpoint_sha256':checkpoint_sha})
    protocol={'checkpoint':checkpoint_sha,'vocabulary':vocabulary_sha,'input_manifest':input_sha,'build':build_sha,'greedy_sampler':greedy_sha,'protocol':protocol_sha,
              'max_abs':manifest.get('max_abs',0.0),'raw_argmax_logits':True,'required_cases':cases}
    for mode,x in evidence.items():
        x.update({'execution':mode,'rc':0,'greedy':True,'speculation':False,'prompt_cache':False,'fixed_token_ids':True,
                  'checkpoint':checkpoint_sha,'vocabulary':vocabulary_sha,'input_manifest':input_sha,'build':build_sha,'greedy_sampler':greedy_sha,'protocol':protocol_sha})
    prot_path=outdir/'protocol.json'; prot_path.write_text(json.dumps(protocol,indent=2))
    build_path=outdir/'build_manifest.json'; build_path.write_text(json.dumps(build_core,indent=2))
    result={'verdict':'INCOMPLETE','reason':'one or more captures failed','performance':perf,'protocol_file':str(prot_path),'build_manifest_file':str(build_path)}
    if all(mode in evidence and set(evidence[mode]['cases'])==set(cases) for mode in ('eager','streamed')):
        result['reason']='captures complete; verdict is paired comparator result'
        ep=outdir/'eager.evidence.json'; sp=outdir/'streamed.evidence.json'
        ep.write_text(json.dumps(evidence['eager'])); sp.write_text(json.dumps(evidence['streamed']))
        cp=subprocess.run([sys.executable,str(Path(__file__).parent/'paired_parity.py'),str(prot_path),str(ep),str(sp)],text=True,capture_output=True)
        (outdir/'paired_parity.stdout.json').write_text(cp.stdout); (outdir/'paired_parity.stderr.txt').write_text(cp.stderr)
        try: result.update(json.loads(cp.stdout))
        except Exception: result['reason']='paired comparator output parse failed'
        result['paired_rc']=cp.returncode
    (outdir/'SUMMARY.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
    return 0 if result.get('verdict')=='MATCH' else 2
if __name__=='__main__': raise SystemExit(main())
