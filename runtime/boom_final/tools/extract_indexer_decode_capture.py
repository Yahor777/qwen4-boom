#!/usr/bin/env python3
"""Extract decode-time indexer_top_k qcap captures with exact verbose-log position validation."""
import argparse, glob, hashlib, json, os, re, sys, time

def sha256_path(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def parse_prompt_tokens(stdout_log):
    text=open(stdout_log,errors='ignore').read()
    m=re.search(r'new prompt, n_ctx_slot = \d+, n_keep = \d+, task\.n_tokens = (\d+)',text)
    if not m: raise ValueError('task.n_tokens not found in verbose stdout log')
    n=int(m.group(1))
    cached=[int(x) for x in re.findall(r'cached n_tokens = (\d+), memory_seq_rm',text)]
    return n,cached

def load_qcap_records(path):
    sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
    from inspect_qcap import iter_qcap
    return list(iter_qcap(path))

def extract_seq(capdir, seq_id, kpool, decode_only=True):
    stdout_log=os.path.join(capdir,'stdout.log')
    prompt_tokens,cached=parse_prompt_tokens(stdout_log)
    files=sorted(glob.glob(os.path.join(capdir,'indexer_top_k-*.qcap')),key=lambda p:int(re.search(r'-(\d+)\.qcap$',p).group(1)))
    if len(files)!=10: raise ValueError(f'{seq_id}: expected 10 indexer layer files, got {len(files)}')
    layers=[int(re.search(r'-(\d+)\.qcap$',p).group(1)) for p in files]
    recsets=[]; signatures=[]; finfo=[]
    for p in files:
        recs=load_qcap_records(p)
        rows=[int(r['array'].shape[-2]) for r in recs]
        signatures.append(tuple(rows));recsets.append(recs)
        finfo.append({'file':os.path.basename(p),'sha256':sha256_path(p),'bytes':os.path.getsize(p),'records':len(recs)})
    if len(set(signatures))!=1: raise ValueError(f'{seq_id}: layer qcap record shapes differ')
    rows=list(signatures[0])
    if rows[:2] != [2,2]: raise ValueError(f'{seq_id}: expected two warmup shape-2 records, got {rows[:4]}')
    body=rows[2:]
    first_one=next((i for i,x in enumerate(body) if x==1),None)
    if first_one is None: raise ValueError(f'{seq_id}: no decode shape-1 records')
    if any(x!=1 for x in body[first_one:]): raise ValueError(f'{seq_id}: non-decode record inside trailing shape-1 run')
    prefill_rows=body[:first_one]
    n_prefill=sum(prefill_rows)
    if n_prefill != prompt_tokens:
        raise ValueError(f'{seq_id}: prefill qcap rows {n_prefill} != verbose task.n_tokens {prompt_tokens}; rows={prefill_rows[:10]}')
    ndecode=len(body)-first_one
    out=[]
    maxpool=-1
    for li,(layer,recs) in enumerate(zip(layers,recsets)):
        # Skip two warmup records.  Prefill positions are contiguous 0..prompt_tokens-1;
        # trailing one-token records are autoregressive inputs at prompt_tokens..prompt_tokens+ndecode-1.
        token_pos=prompt_tokens
        for rec in recs[2+first_one:]:
            arr=rec['array'].reshape(-1,rec['array'].shape[-1])
            if arr.shape[0]!=1: raise ValueError('internal decode selection error')
            vals=arr[0].astype('float32')
            pools=[int(x) for x in vals.tolist()]
            if any(float(x)!=int(x) for x in vals.tolist()): raise ValueError(f'{seq_id} layer{layer} pos{token_pos}: non-integer pool id')
            if any(x<0 for x in pools): raise ValueError(f'{seq_id} layer{layer} pos{token_pos}: negative pool id')
            maxpool=max(maxpool,max(pools))
            tail_len=(token_pos+1)%kpool
            tail=list(range(token_pos-tail_len+1,token_pos+1)) if tail_len else []
            out.append({'seq':seq_id,'layer':layer,'pos':token_pos,'pools':pools,'tail':tail,'tail_derivation':'exact external from validated absolute decode pos: incomplete current 4-token pool; input tensor not capturable through cb_eval','n_tokens_in_record':1,'selection_semantics':'reference indexer_top_k with LLAMA_QSA_PACKED_DISABLE=1, not packed-kernel internal sorted-cell trace'})
            token_pos+=1
    return {'records':out,'layers':layers,'prompt_tokens':prompt_tokens,'decode_positions':ndecode,'cached_progression':cached,'prefill_record_rows':prefill_rows,'files':finfo,'max_pool_id':maxpool}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--capture-root',required=True)
    ap.add_argument('--sequences',nargs='+',required=True)
    ap.add_argument('--kpool',type=int,default=4)
    ap.add_argument('--out-jsonl',required=True)
    ap.add_argument('--manifest',required=True)
    args=ap.parse_args()
    allrec=[];seqmeta={}
    for seq in args.sequences:
        capdir=os.path.join(args.capture_root,'seq_'+seq+'_v2')
        r=extract_seq(capdir,int({'en':1,'ru':2,'code':3}.get(seq,seq)),args.kpool)
        allrec.extend(r.pop('records'));seqmeta[seq]=r
    allrec.sort(key=lambda x:(x['seq'],x['pos'],x['layer']))
    with open(args.out_jsonl,'w') as f:
        for r in allrec: f.write(json.dumps(r,separators=(',',':'))+'\n')
    man={'schema':'qwen4boom.production-indexer-decode-capture-manifest.v1','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'status':'VALIDATED_DECODE_TIME_REFERENCE_SELECTION_CAPTURE_BOUNDED','capture_root':args.capture_root,'output_jsonl':args.out_jsonl,'output_jsonl_sha256':sha256_path(args.out_jsonl),'output_jsonl_bytes':os.path.getsize(args.out_jsonl),'record_count':len(allrec),'sequences':seqmeta,'validation':['10 indexer layer qcap files per sequence with identical record-shape signatures','two initial shape-2 warmup records rejected','sum of prefill qcap token rows exactly equals verbose llama.cpp task.n_tokens','trailing shape-1 records assigned absolute positions prompt_tokens..prompt_tokens+ndecode-1','pool ids verified integer-valued nonnegative','positions monotonic per sequence/layer by construction after validation'],'boundary':'reference-selection semantics with LLAMA_QSA_PACKED_DISABLE=1; not packed kernel internal cell trace; 3 synthetic-but-long distinct sequences on cloud CUDA/T4, not broad distribution or target-platform evidence','capture_command_template':'LLAMA_QSA_PACKED_DISABLE=1 QWEN_CAPTURE_DIR=<dir> QWEN_CAPTURE_NAMES=indexer_top_k QWEN_CAPTURE_MAX_RECORDS=100000 llama-cli -m <production> -f <prompt> -n 32 --ctx-size 8192 -ngl all --n-cpu-moe 8 -t 4 --threads-batch 4 --temp 0 --seed 1 --single-turn --no-display-prompt --log-jsonl --log-verbosity 4'}
    with open(args.manifest,'w') as f: json.dump(man,f,indent=2);f.write('\n')
    print(json.dumps({'records':len(allrec),'jsonl_sha256':man['output_jsonl_sha256'],'sequences':{k:{'prompt_tokens':v['prompt_tokens'],'decode_positions':v['decode_positions'],'max_pool_id':v['max_pool_id']} for k,v in seqmeta.items()}},indent=2))
    return 0
if __name__=='__main__': raise SystemExit(main())
