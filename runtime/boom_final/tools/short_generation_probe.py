#!/usr/bin/env python3
"""Bounded short real-generation probe for an already running llama-server."""
import argparse, json, time
from pathlib import Path
from windows_server_benchmark import stream_completion


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--base-url',default='http://127.0.0.1:9940')
    ap.add_argument('--output',required=True)
    ap.add_argument('--prompt',default='What is the capital of France? Answer briefly.')
    ap.add_argument('--max-tokens',type=int,default=6)
    ap.add_argument('--timeout',type=float,default=300)
    ap.add_argument('--label',default='short_generation')
    ap.add_argument('--wait-health-seconds',type=float,default=0)
    args=ap.parse_args()
    if args.max_tokens<=0: ap.error('max-tokens must be positive')
    if args.wait_health_seconds > 0:
        import urllib.request
        deadline=time.time()+args.wait_health_seconds
        last_error=None
        while time.time()<deadline:
            try:
                with urllib.request.urlopen(args.base_url+'/health',timeout=5) as response:
                    if response.status==200: break
            except Exception as exc:
                last_error=exc
            time.sleep(1)
        else:
            out={'schema':'qwen4boom.short-generation-probe.v1','created_epoch':time.time(),'status':'FAIL_HEALTH','base_url':args.base_url,'error':repr(last_error)}
            Path(args.output).parent.mkdir(parents=True,exist_ok=True)
            Path(args.output).write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
            print(json.dumps({'status':'FAIL_HEALTH','output':args.output,'error':repr(last_error)}))
            return 1
    t0=time.perf_counter()
    try:
        result=stream_completion(args.base_url,args.prompt,args.max_tokens,args.timeout)
        status='PASS' if result['completion_tokens']>0 and result['content_chars']>0 else 'INCOMPLETE'
    except Exception as exc:
        result={'error':repr(exc)}
        status='FAIL'
    out={
        'schema':'qwen4boom.short-generation-probe.v1',
        'created_epoch':time.time(),
        'status':status,
        'label':args.label,
        'base_url':args.base_url,
        'prompt':args.prompt,
        'max_tokens':args.max_tokens,
        'outer_wall_seconds':time.perf_counter()-t0,
        'result':result,
        'boundary':'probe only measures accepted completion tokens from server usage for an already running server; resource enforcement belongs to the external guard and quality/context/concurrency gates are not represented',
    }
    Path(args.output).parent.mkdir(parents=True,exist_ok=True)
    Path(args.output).write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({'status':status,'output':args.output,'completion_tokens':result.get('completion_tokens'),'wall_seconds':result.get('wall_seconds'),'end_to_end_tps':result.get('accepted_output_tokens_per_second_end_to_end'),'server_decode_tps':result.get('accepted_output_tokens_per_second_server_decode')},indent=2))
    return 0 if status=='PASS' else 1

if __name__=='__main__':
    raise SystemExit(main())
