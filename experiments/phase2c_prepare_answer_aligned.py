#!/usr/bin/env python3
"""Create 512-token-aligned answer variants so answers fall in evaluated half of each perplexity window."""
import json
from pathlib import Path
from tokenizers import Tokenizer
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'data'/'phase2c'
TOK=Tokenizer.from_file('/home/ubuntu/data/qwen_tokenizer/tokenizer-compat/tokenizer.json')
orig=(OUT/'math_answer_variants.txt').read_text().splitlines()
base_meta=json.loads((OUT/'math_answer_variants_metadata.json').read_text())
groups=[]
for i in range(0,len(orig),4):groups.append((orig[i:i+4],base_meta['spans'][i:i+4]))
blocks=[]
for lines,spans in groups:
    body='\n'.join(lines)+'\n'
    body_tokens=len(TOK.encode(body,add_special_tokens=False).ids)
    pre_tokens=250
    total=pre_tokens+1+body_tokens
    if total>512:raise RuntimeError((spans[0]['task_index'],body_tokens))
    pad_tokens=512-total
    pre=' x'*pre_tokens+'\n'
    pad=' x'*pad_tokens+'\n' if pad_tokens else ''
    blocks.append((pre+body+pad,lines,spans,pre_tokens,body_tokens,pad_tokens))
text=''.join(b[0] for b in blocks)
(OUT/'math_answer_aligned.txt').write_text(text)
enc=TOK.encode(text,add_special_tokens=False)
spans=[];charpos=0
for bi,(bt,lines,bs,pre_tokens,body_tokens,pad_tokens) in enumerate(blocks):
    pos=charpos+len(' x'*250+'\n')
    for line,sp in zip(lines,bs):
        ans_rel=sp['answer_char_start']-sp['char_start']
        spans.append({'line_index':len(spans),'block_index':bi,'copy':0,'task_index':sp['task_index'],'category':sp['category'],'answer_index':sp['answer_index'],'is_correct':sp['is_correct'],'answer':sp['answer'],'char_start':pos,'char_end':pos+len(line),'answer_char_start':pos+ans_rel,'answer_char_end':pos+ans_rel+len(sp['answer'])})
        pos+=len(line)+1
    charpos+=len(bt)
assert charpos==len(text)
tm=[]
for j,(tokid,(a,b)) in enumerate(zip(enc.ids,enc.offsets)):
    mid=(a+b)/2;sp=next((s for s in spans if s['char_start']<=mid<s['char_end']),None)
    tm.append({'local_index':j,'token_id':tokid,'line_index':sp['line_index'] if sp else -1,'copy':0,'task_index':sp['task_index'] if sp else -1,'category':sp['category'] if sp else 'boundary','answer_index':sp['answer_index'] if sp else -1,'is_correct':sp['is_correct'] if sp else 0,'is_answer':bool(sp and sp['answer_char_start']<=mid<sp['answer_char_end'])})
answers=[x for x in tm if x['is_answer']]
mods=[x['local_index']%512 for x in answers]
bad=[x for x in answers if x['local_index']%512<256]
# record all answer-token counts per line
counts={}
for x in answers:counts[x['line_index']]=counts.get(x['line_index'],0)+1
out={'spans':spans,'token_count_no_special':len(enc.ids),'token_meta':tm,'alignment':{'window':512,'evaluated_half_start':256,'tokens':len(enc.ids),'chunks':(len(enc.ids)+511)//512,'answer_positions':len(answers),'answer_mod_min':min(mods),'answer_mod_max':max(mods),'bad_answer_positions':len(bad),'line_answer_token_counts':counts}}
(OUT/'math_answer_aligned_metadata.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out['alignment'],indent=2))
if bad:raise SystemExit('answer positions outside evaluated half')
