#!/usr/bin/env python3
"""Bounded paired dev quality screen for OpenAI-compatible local servers.

This is a small transparent dev screen, not the final closed benchmark and not proof
of original parity. It records raw outputs and deterministic heuristic scores.
"""
from __future__ import annotations
import argparse, json, re, time, urllib.request
from pathlib import Path


def post_json(url, payload, timeout):
    data=json.dumps(payload).encode()
    req=urllib.request.Request(url,data=data,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=timeout) as r:
        return json.loads(r.read().decode())

def content_of(data):
    ch=data.get('choices',[{}])[0]
    return (ch.get('message') or {}).get('content') or ch.get('text') or ''

def norm_num(s):
    vals=re.findall(r'-?\d+(?:\.\d+)?',s.replace(',',''))
    return vals[-1].rstrip('.') if vals else None

def strip_json(text):
    t=text.strip()
    if t.startswith('```'):
        t=re.sub(r'^```(?:json)?\s*','',t)
        t=re.sub(r'\s*```$','',t)
    return t.strip()

def score(item,text):
    typ=item['type']; exp=item['expected']
    if typ=='numeric':
        got=norm_num(text)
        return got == str(exp), {'got':got,'expected':str(exp)}
    if typ=='regex':
        ok=re.search(str(exp),text,re.I) is not None
        return ok,{'regex':str(exp)}
    if typ=='all_regex':
        missing=[p for p in exp if not re.search(p,text,re.I)]
        return not missing,{'missing':missing}
    if typ in ('json_exact','json_shape'):
        try:
            obj=json.loads(strip_json(text))
        except Exception as e:
            return False,{'json_error':repr(e)}
        if typ=='json_exact':
            return obj==exp,{'object':obj,'expected':exp}
        def subset(want,have):
            if isinstance(want,dict):
                return isinstance(have,dict) and all(k in have and subset(v,have[k]) for k,v in want.items())
            return want==have
        return subset(exp,obj),{'object':obj,'expected_shape':exp}
    return False,{'error':'unknown score type'}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--prompts',default=str(Path(__file__).parents[1]/'eval'/'dev_prompts.jsonl'))
    ap.add_argument('--endpoint',required=True,help='base URL or full /v1/chat/completions URL')
    ap.add_argument('--model-label',required=True)
    ap.add_argument('--output-dir',required=True)
    ap.add_argument('--timeout',type=float,default=180)
    ap.add_argument('--max-items',type=int)
    ap.add_argument('--api-key')
    args=ap.parse_args()
    items=[json.loads(x) for x in Path(args.prompts).read_text().splitlines() if x.strip()]
    if args.max_items: items=items[:args.max_items]
    out=Path(args.output_dir);out.mkdir(parents=True,exist_ok=True)
    endpoint=args.endpoint
    if not endpoint.endswith('/chat/completions'): endpoint=endpoint.rstrip()+'/v1/chat/completions'
    rows=[];t0=time.perf_counter()
    for item in items:
        payload={'messages':item['messages'],'temperature':0.0,'top_k':1,'max_tokens':item['max_tokens'],'stream':False,'cache_prompt':False,'chat_template_kwargs':{'enable_thinking':False}}
        st=time.perf_counter();err=None;data=None;text=''
        try:
            data=post_json(endpoint,payload,args.timeout)
            text=content_of(data)
        except Exception as e: err=repr(e)
        wall=time.perf_counter()-st
        ok,detail=(False,{'error':err}) if err else score(item,text)
        usage=(data or {}).get('usage') or {}
        rows.append({'id':item['id'],'domain':item['domain'],'status':'MEASURED' if not err else 'BLOCKED','pass':bool(ok),'score_detail':detail,'text':text,'usage':usage,'wall_seconds':wall,'error':err})
        print(item['id'], 'PASS' if ok else 'FAIL', f'{wall:.2f}s')
    raw=out/'QUALITY_DEV_RAW.jsonl'
    with raw.open('w') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    domains={}
    for r in rows:
        d=domains.setdefault(r['domain'],{'n':0,'pass':0});d['n']+=1;d['pass']+=int(r['pass'])
    for d in domains.values():d['acc']=d['pass']/d['n'] if d['n'] else None
    summary={'schema':'qwen4boom.final.quality-dev-screen.v1','status':'MEASURED_DEV_SCREEN_NOT_CLOSED_TEST_NOT_ORIGINAL_PARITY','model_label':args.model_label,'items':len(rows),'passed':sum(r['pass'] for r in rows),'accuracy':sum(r['pass'] for r in rows)/len(rows),'domains':domains,'wall_seconds':time.perf_counter()-t0,'raw':str(raw),'prompts':str(args.prompts),'generation':{'temperature':0,'top_k':1,'thinking':'disabled_by_chat_template_kwarg'}}
    (out/'QUALITY_DEV_SUMMARY.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({'accuracy':summary['accuracy'],'passed':summary['passed'],'items':len(rows),'output':str(out)},indent=2))
    return 0
if __name__=='__main__':raise SystemExit(main())
