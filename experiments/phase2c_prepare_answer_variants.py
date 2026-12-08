#!/usr/bin/env python3
"""Prepare a compact teacher-forced answer-variant corpus.

This measures constrained answer selection from logprobs. It is not free-form generation.
"""
from __future__ import annotations
import json
from pathlib import Path
from tokenizers import Tokenizer

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data'/'phase2c'
meta=json.loads((OUT/'math_probe_metadata.json').read_text())
# deterministic stride: 5 tasks per category, preserving category balance
selected=[]
for cat in sorted(set(t['category'] for t in meta['tasks'])):
    selected.extend([t for t in meta['tasks'] if t['category']==cat][:5])
lines=[]; spans=[]; pos=0; rowidx=0
for t in selected:
    correct=[a for a,l in zip(t['answers'],t['labels']) if l==1][0]
    for ai,a in enumerate(t['answers']):
        line=f"Question: {t['question']} Answer: {a}"
        ans_start=line.rfind(a)
        lines.append(line)
        spans.append({'line_index':rowidx,'task_index':meta['tasks'].index(t),'category':t['category'],'answer_index':ai,'is_correct':int(a==correct),'answer':a,'char_start':pos,'char_end':pos+len(line),'answer_char_start':pos+ans_start,'answer_char_end':pos+ans_start+len(a)})
        pos+=len(line)+1; rowidx+=1
text='\n'.join(lines)+'\n'
(OUT/'math_answer_variants.txt').write_text(text,encoding='utf-8')
tok=Tokenizer.from_file('/home/ubuntu/data/qwen_tokenizer/tokenizer-compat/tokenizer.json')
enc=tok.encode(text,add_special_tokens=False)
tm=[]
for j,(tokid,(a,b)) in enumerate(zip(enc.ids,enc.offsets)):
    mid=(a+b)/2
    sp=next((s for s in spans if s['char_start']<=mid<s['char_end']),None)
    tm.append({'local_index':j,'token_id':tokid,'char_start':a,'char_end':b,'line_index':sp['line_index'] if sp else -1,'task_index':sp['task_index'] if sp else -1,'category':sp['category'] if sp else 'boundary','answer_index':sp['answer_index'] if sp else -1,'is_correct':sp['is_correct'] if sp else 0,'is_answer':bool(sp and sp['answer_char_start']<=mid<sp['answer_char_end'])})
out={'selected_task_count':len(selected),'lines':len(lines),'spans':spans,'token_count_no_special':len(enc.ids),'token_meta':tm}
(OUT/'math_answer_variants_metadata.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({'lines':len(lines),'tasks':len(selected),'tokens':len(enc.ids)}))
