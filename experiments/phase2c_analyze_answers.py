#!/usr/bin/env python3
"""Compute constrained answer-selection accuracy from paired token logprobs."""
from __future__ import annotations
import csv,json,math,struct,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def parse_base(path):
    with open(path,'rb') as f:
        assert f.read(8)==b'_logits_'
        n_ctx,n_vocab,n_chunk=struct.unpack('<Iii',f.read(12))
        tokens=np.fromfile(f,dtype=np.int32,count=n_ctx*n_chunk).copy();off=f.tell()
    first=n_ctx//2;per=n_ctx-1-first;nv=2*((n_vocab+1)//2)+4
    mm=np.memmap(path,dtype=np.uint16,mode='r',offset=off)
    return n_ctx,n_vocab,n_chunk,tokens,first,per,nv,mm

def base_lp(info,pos,target):
    n_ctx,n_vocab,n_chunk,tokens,first,per,nv,mm=info
    chunk=pos//n_ctx;within=pos-(chunk*n_ctx+first);idx=chunk*per+within
    rec=mm[idx*nv:(idx+1)*nv]
    scale,minlp=rec[:4].copy().view(np.float32)
    return float(scale)*float(rec[4+target])+float(minlp)

def load(tag, base='/home/ubuntu/data/phase2c/math_answer_bf16_logits.bin'):
    info=parse_base(base);out={}
    with open(ROOT/'results'/'phase2c'/f'kld_{tag}.csv') as f:
        for r in csv.DictReader(f):
            pos=int(r['global_pos']);target=int(r['target_token']);tpos=pos+1
            lp=base_lp(info,pos,target);pb=math.exp(lp) if lp>-80 else 0.0
            pq=max(pb+float(r['p_diff']),1e-45)
            out[tpos]={'base_lp':lp,'q_lp':math.log(pq),'target':target}
    return info,out

def analyze(tag, base="/home/ubuntu/data/phase2c/math_answer_bf16_logits.bin", metadata="math_answer_variants_metadata.json"):
    info,lp=load(tag, base)
    meta=json.loads((ROOT/'data'/'phase2c'/metadata).read_text())
    lines={}
    for tm in meta['token_meta']:
        if not tm['is_answer']:continue
        pos=tm['local_index']
        if pos not in lp:continue
        line=lines.setdefault(tm['line_index'],{'base':0.0,'q':0.0,'n':0,'task_index':tm['task_index'],'answer_index':tm['answer_index'],'is_correct':tm['is_correct'],'category':tm['category'],'copy':tm.get('copy',0)})
        line['base']+=lp[pos]['base_lp'];line['q']+=lp[pos]['q_lp'];line['n']+=1
    bycopy={}
    complete_lines=0
    for li,x in lines.items():
        if x['n']>0:
            complete_lines+=1
            bycopy.setdefault((x['task_index'],x.get('copy',0)),[]).append(x)
    candidates={}
    for (tid,copy),xs in bycopy.items():
        if len(xs)==4 and len({x['n'] for x in xs})==1:
            candidates.setdefault(tid,{})[copy]=xs
    results=[];skipped=0
    for tid,copies in candidates.items():
        # fixed preference for copy 0 avoids double counting; copy 1 is a positional fallback
        if 0 in copies:
            xs=copies[0]
        elif 1 in copies:
            xs=copies[1]
        else:
            skipped+=1;continue
        b=max(xs,key=lambda x:x['base']);q=max(xs,key=lambda x:x['q'])
        correct=[x for x in xs if x['is_correct']==1][0]
        cb=correct['base'];cq=correct['q']
        results.append({'task_index':tid,'category':correct['category'],'base_correct':int(b['is_correct']==1),'q_correct':int(q['is_correct']==1),'base_margin':cb-max(x['base'] for x in xs if x is not correct),'q_margin':cq-max(x['q'] for x in xs if x is not correct),'correct_base_lp':cb,'correct_q_lp':cq,'correct_lp_delta':cq-cb})
    skipped += len(set(x['task_index'] for x in lines.values()) - set(candidates))
    rng=np.random.default_rng(20261208)
    def boot(vals):
        vals=np.array(vals,dtype=float);bs=[]
        if len(vals)==0:return [None,None]
        for _ in range(5000):bs.append(float(np.mean(rng.choice(vals,len(vals),replace=True))))
        return [float(np.percentile(bs,2.5)),float(np.percentile(bs,97.5))]
    accb=[x['base_correct'] for x in results];accq=[x['q_correct'] for x in results];margin=[x['q_margin']-x['base_margin'] for x in results];corrlp=[x['correct_lp_delta'] for x in results]
    cats={}
    for x in results:cats.setdefault(x['category'],[]).append(x)
    out={'tag':tag,'tasks_evaluated':len(results),'tasks_skipped_incomplete':skipped,'lines_with_answer_positions':complete_lines,'base_accuracy':float(np.mean(accb)) if accb else None,'q_accuracy':float(np.mean(accq)) if accq else None,'accuracy_delta':float(np.mean(accq)-np.mean(accb)) if accb else None,'accuracy_delta_boot_ci95':boot(np.array(accq)-np.array(accb)),'mean_correct_answer_lp_delta':float(np.mean(corrlp)) if corrlp else None,'correct_answer_lp_delta_boot_ci95':boot(corrlp),'mean_margin_delta':float(np.mean(margin)) if margin else None,'margin_delta_boot_ci95':boot(margin),'categories':{c:{'n':len(xs),'base_accuracy':float(np.mean([x['base_correct'] for x in xs])),'q_accuracy':float(np.mean([x['q_correct'] for x in xs])),'mean_correct_lp_delta':float(np.mean([x['correct_lp_delta'] for x in xs]))} for c,xs in cats.items()},'task_results':results}
    path=ROOT/'results'/'phase2c'/f'answer_selection_{tag}.json';path.write_text(json.dumps(out,indent=2)+'\n')
    print(tag,json.dumps({k:v for k,v in out.items() if k!='task_results'},indent=2))

if __name__=='__main__':
    for tag in ['scalar1_answer2','scalar2_answer2']:
        analyze(tag, base='/home/ubuntu/data/phase2c/math_answer2_bf16_logits.bin', metadata='math_answer_variants2_metadata.json')
