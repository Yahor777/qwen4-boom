#!/usr/bin/env python3
"""Controlled long-context passkey evaluation harness.

Builds deterministic filler prompts locally, measures prompt token counts through
the server tokenizer when available, inserts position-specific keys, and checks
exact key recall. Harness only; a pass is not proof of 1M-quality in general.
"""
import argparse,hashlib,json,time,urllib.request
from pathlib import Path

FILLER = "The archive contains ordinary technical notes about compression, routing, memory layout, and careful measurement. "


def post(url,payload,timeout=30):
    req=urllib.request.Request(url,data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=timeout) as r:return json.loads(r.read().decode())

def token_count(base,text,timeout):
    try:
        res=post(base.rstrip()+'/tokenize',{'content':text,'add_special':True},timeout)
        toks=res.get('tokens') or res.get('data',{}).get('tokens') or []
        return len(toks)
    except Exception:
        return None

def make_prompt(target_tokens,depth,key,base=None,timeout=10):
    # Build filler independently before and after the key, so length correction
    # cannot accidentally truncate the key away.
    approx=max(2,int(target_tokens/23.0))
    before=max(1,int(approx*depth))
    after=max(1,approx-before)
    question=" What is the secret key for this test? Answer with only the key."
    def build(b,a):
        return (FILLER*b)+f" The secret key for this test is {key}. "+(FILLER*a)+question
    prompt=build(before,after)
    n=token_count(base,prompt,timeout) if base else None
    if n:
        # Adjust only the after-key filler. Two bounded corrections are enough for
        # an approximate harness target; measured usage/tokenize count remains authoritative.
        for _ in range(2):
            err=target_tokens-n
            if abs(err)<64:break
            delta=int(err/23.0)
            if delta==0:delta=1 if err>0 else -1
            after=max(1,after+delta)
            prompt=build(before,after)
            n=token_count(base,prompt,timeout) or n
    return prompt,n

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--server-url',default='http://127.0.0.1:9940')
    ap.add_argument('--output-dir',required=True)
    ap.add_argument('--target-tokens',type=int,default=131072)
    ap.add_argument('--model',default='')
    ap.add_argument('--model-sha256',default='')
    ap.add_argument('--binary-sha256',default='')
    ap.add_argument('--server-command',default='')
    ap.add_argument('--max-tokens',type=int,default=16)
    ap.add_argument('--timeout',type=float,default=600)
    args=ap.parse_args()
    outdir=Path(args.output_dir);outdir.mkdir(parents=True,exist_ok=True)
    rows=[]
    for label,depth in [('early',0.1),('middle',0.5),('late',0.9)]:
        key=f"KX{args.target_tokens:x}-{label}-7f29"
        prompt,ntok=make_prompt(args.target_tokens,depth,key,args.server_url)
        psha=hashlib.sha256(prompt.encode()).hexdigest()
        payload={'model':args.model or 'local','messages':[{'role':'user','content':prompt}],'temperature':0,'top_k':1,'max_tokens':args.max_tokens,'stream':False}
        t0=time.perf_counter()
        try:
            res=post(args.server_url.rstrip('/')+'/v1/chat/completions',payload,args.timeout)
            wall=time.perf_counter()-t0
            msg=(res.get('choices') or [{}])[0].get('message') or {}
            text=msg.get('content') or ''
            rows.append({'id':label,'depth':depth,'key':key,'prompt_sha256':psha,'prompt_chars':len(prompt),'prompt_tokens_measured':ntok,'response_text':text,'pass':key in text,'wall_seconds':wall,'usage':res.get('usage'),'timings':res.get('timings')})
        except Exception as e:
            rows.append({'id':label,'depth':depth,'key':key,'prompt_sha256':psha,'prompt_chars':len(prompt),'prompt_tokens_measured':ntok,'error':repr(e),'pass':False})
    passed=sum(1 for r in rows if r.get('pass'))
    doc={'schema':'qwen4boom.longctx-passkey-eval.v1','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'status':'PASS' if passed==len(rows) else 'FAIL','passed':passed,'total':len(rows),'target_tokens':args.target_tokens,'server_url':args.server_url,'model':args.model,'model_sha256':args.model_sha256,'binary_sha256':args.binary_sha256,'server_command':args.server_command,'boundary':'controlled passkey retrieval only; does not prove general long-context quality or strict resource gates','rows':rows}
    path=outdir/f'longctx_passkey_{args.target_tokens}.json';path.write_text(json.dumps(doc,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({'status':doc['status'],'passed':passed,'total':len(rows),'output':str(path)},indent=2))
    return 0 if passed==len(rows) else 1

if __name__=='__main__':raise SystemExit(main())
