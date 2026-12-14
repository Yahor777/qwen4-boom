#!/usr/bin/env python3
"""Analyze paired token-level math degradation from llama.cpp KL dumps."""
from __future__ import annotations

import csv
import json
import math
import re
import struct
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'experiments'))
from ngram_trace_analysis import ple_rows_for_tokens  # noqa: E402

BASE='/home/ubuntu/data/phase2c/math_bf16_logits.bin'
TOK='/home/ubuntu/data/qwen_tokenizer/tokenizer-compat/tokenizer.json'
MATH_TERMS=set('equation algebra fraction percent percentage solve compute multiply divide sum difference result value linear probability vector matrix number integer ratio'.split())
REASON_WORDS=set('first then therefore because thus hence finally next step so'.split())

def parse_base(path=BASE):
    with open(path,'rb') as f:
        magic=f.read(8)
        assert magic==b'_logits_'
        n_ctx,n_vocab,n_chunk=struct.unpack('<Iii',f.read(12))
        ntok=n_ctx*n_chunk
        tokens=np.fromfile(f,dtype=np.int32,count=ntok).copy()
        data_offset=f.tell()
    first=n_ctx//2
    per_chunk=n_ctx-1-first
    nv=2*((n_vocab+1)//2)+4
    mm=np.memmap(path,dtype=np.uint16,mode='r',offset=data_offset)
    return {'n_ctx':n_ctx,'n_vocab':n_vocab,'n_chunk':n_chunk,'tokens':tokens,'first':first,'per_chunk':per_chunk,'nv':nv,'mm':mm}

def base_logprob(info,pos,target):
    chunk=pos//info['n_ctx']; first=info['first']; within=pos-(chunk*info['n_ctx']+first)
    idx=chunk*info['per_chunk']+within
    rec=info['mm'][idx*info['nv']:(idx+1)*info['nv']]
    hdr=rec[:4].copy().view(np.float32)
    scale=float(hdr[0]);minlp=float(hdr[1])
    lp=scale*float(rec[4+target])+minlp
    return lp

def classify(text):
    s=text.strip()
    if not s:return 'special_symbols'
    if re.fullmatch(r'\d+',s):return 'digits'
    if re.fullmatch(r'[+-]?(?:\d+\.\d*|\d*\.\d+|\d+)',s):return 'numbers'
    if re.fullmatch(r'[+\-*/=()%^×÷<>]+',s):return 'math_operations'
    if re.search(r'\d',s) and re.search(r'[+\-*/=()%^xX]',s):return 'formulas'
    low=s.lower()
    if low in MATH_TERMS:return 'math_terms'
    if low in REASON_WORDS:return 'reasoning_like'
    if re.fullmatch(r'[A-Za-z]+',s):return 'ordinary_words'
    if re.fullmatch(r'[\s\.,;:\n\t]+',s):return 'special_symbols'
    return 'formulas' if re.search(r'\d',s) else 'special_symbols'

def load_variant(tag):
    info=parse_base()
    rows=[]
    with open(ROOT/'results'/'phase2c'/f'kld_{tag}.csv') as f:
        for r in csv.DictReader(f):
            pos=int(r['global_pos']);target=int(r['target_token']);cur=int(r['current_token'])
            lp=base_logprob(info,pos,target)
            pb=math.exp(lp) if lp>-80 else 0.0
            pd=float(r['p_diff'])
            pq=max(pb+pd,1e-45)
            rows.append({'pos':pos,'current':cur,'target':target,'kld':float(r['kld']),'p_base':pb,'p_q':pq,'nll_base':-lp,'nll_q':-math.log(pq),'delta_nll':(-math.log(pq))-(-lp)})
    return info,rows

def bootstrap_task_delta(rows,task_by_pos,seed=20261208):
    by={}
    for r in rows:
        tid=task_by_pos.get(r['pos'],-1)
        if tid>=0:by.setdefault(tid,[]).append(r['delta_nll'])
    vals=np.array([np.mean(v) for v in by.values() if v])
    rng=np.random.default_rng(seed)
    boots=[]
    for _ in range(5000):
        samp=rng.choice(vals,size=len(vals),replace=True)
        boots.append(float(np.mean(samp)))
    return {'tasks_with_positions':len(vals),'mean_task_delta_nll':float(vals.mean()),'bootstrap_ci95':[float(np.percentile(boots,2.5)),float(np.percentile(boots,97.5))]}

def analyze(tag):
    info,rows=load_variant(tag)
    meta=json.loads((ROOT/'data'/'phase2c'/'math_probe_metadata.json').read_text())
    tokmeta=meta['token_meta'];task_by_pos={x['local_index']:x['task_index'] for x in tokmeta};cat_by_pos={x['local_index']:x['category'] for x in tokmeta};ans_by_pos={x['local_index']:x['is_answer'] for x in tokmeta}
    tokenizer=Tokenizer.from_file(TOK)
    for r in rows:
        text=tokenizer.decode([r['target']])
        r['token_text']=text;r['token_category']=classify(text)
        target_pos = r['pos'] + 1
        r['target_pos'] = target_pos
        r['task_index']=task_by_pos.get(target_pos,-1)
        r['task_category']=cat_by_pos.get(target_pos,'boundary')
        r['is_answer']=ans_by_pos.get(target_pos,False)
    total_delta=sum(r['delta_nll'] for r in rows)
    summary={'tag':tag,'positions':len(rows),'mean_delta_nll':float(np.mean([r['delta_nll'] for r in rows])),'median_delta_nll':float(np.median([r['delta_nll'] for r in rows])),'mean_kld':float(np.mean([r['kld'] for r in rows])),'p90_kld':float(np.percentile([r['kld'] for r in rows],90)),'p99_kld':float(np.percentile([r['kld'] for r in rows],99)),'total_delta_nll':float(total_delta)}
    cats={}
    for r in rows:
        c=cats.setdefault(r['token_category'],{'n':0,'delta':0.0,'kld':0.0})
        c['n']+=1;c['delta']+=r['delta_nll'];c['kld']+=r['kld']
    summary['token_categories']={k:{'n':v['n'],'mean_delta_nll':v['delta']/v['n'],'mean_kld':v['kld']/v['n'],'delta_contribution_share':v['delta']/total_delta if total_delta else 0.0} for k,v in cats.items()}
    ans=[r['delta_nll'] for r in rows if r['is_answer']];non=[r['delta_nll'] for r in rows if not r['is_answer']]
    summary['answer_positions']={'n':len(ans),'mean_delta_nll':float(np.mean(ans)) if ans else None,'nonanswer_mean_delta_nll':float(np.mean(non)) if non else None}
    tcats={}
    for r in rows:
        c=tcats.setdefault(r['task_category'],{'n':0,'delta':0.0})
        c['n']+=1;c['delta']+=r['delta_nll']
    summary['task_categories']={k:{'n':v['n'],'mean_delta_nll':v['delta']/v['n']} for k,v in tcats.items()}
    summary['paired_bootstrap']=bootstrap_task_delta(rows,{int(k):v for k,v in task_by_pos.items()})
    # PLE head/row association. target at pos is predicted from current token pos; use rows for current position.
    tokens=info['tokens'].astype(np.int64)
    rr,_=ple_rows_for_tokens(tokens.tolist())
    head_stats={};row_stats={}
    for r in rows:
        pos=r['pos']
        if pos>=len(rr):continue
        for h,rowid in enumerate(rr[pos]):
            hs=head_stats.setdefault(h,{'n':0,'delta':0.0});hs['n']+=1;hs['delta']+=r['delta_nll']
            rs=row_stats.setdefault(int(rowid),{'n':0,'delta':0.0,'head':h});rs['n']+=1;rs['delta']+=r['delta_nll']
    summary['head_effects']={str(k):{'n':v['n'],'mean_delta_nll':v['delta']/v['n']} for k,v in head_stats.items()}
    repeated=[{'row':k,**v,'mean_delta_nll':v['delta']/v['n']} for k,v in row_stats.items() if v['n']>=2]
    repeated.sort(key=lambda x:x['mean_delta_nll'],reverse=True)
    summary['top_repeated_hash_rows']=repeated[:15]
    out=ROOT/'results'/'phase2c'/f'math_token_analysis_{tag}.json'
    out.write_text(json.dumps({'summary':summary,'token_rows':rows},indent=2)+'\n')
    print(json.dumps(summary,indent=2)[:4000])

if __name__=='__main__':
    for tag in ['scalar1_kl','scalar2_kl']:
        analyze(tag)
