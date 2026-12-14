#!/usr/bin/env python3
"""Duplicate answer-variant corpus in reversed order to improve KL positional coverage."""
import json
from pathlib import Path
from tokenizers import Tokenizer
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'data'/'phase2c'
meta=json.loads((OUT/'math_answer_variants_metadata.json').read_text())
lines=[]
# reconstruct lines from spans/text
orig=(OUT/'math_answer_variants.txt').read_text().splitlines()
lines=orig+list(reversed(orig))
text='\n'.join(lines)+'\n'
(OUT/'math_answer_variants2.txt').write_text(text)
tok=Tokenizer.from_file('/home/ubuntu/data/qwen_tokenizer/tokenizer-compat/tokenizer.json')
enc=tok.encode(text,add_special_tokens=False)
# map lines by cumulative char positions using original span lengths
spans=[];pos=0
for li,line in enumerate(lines):
    base=meta['spans'][li%len(orig)]
    ans_rel=base['answer_char_start']-base['char_start']
    spans.append({'line_index':li,'source_line_index':li%len(orig),'copy':li//len(orig),'task_index':base['task_index'],'category':base['category'],'answer_index':base['answer_index'],'is_correct':base['is_correct'],'answer':base['answer'],'char_start':pos,'char_end':pos+len(line),'answer_char_start':pos+ans_rel,'answer_char_end':pos+ans_rel+len(base['answer'])})
    pos+=len(line)+1
tm=[]
for j,(tokid,(a,b)) in enumerate(zip(enc.ids,enc.offsets)):
    mid=(a+b)/2;sp=next((s for s in spans if s['char_start']<=mid<s['char_end']),None)
    tm.append({'local_index':j,'token_id':tokid,'line_index':sp['line_index'] if sp else -1,'copy':sp['copy'] if sp else -1,'task_index':sp['task_index'] if sp else -1,'category':sp['category'] if sp else 'boundary','answer_index':sp['answer_index'] if sp else -1,'is_correct':sp['is_correct'] if sp else 0,'is_answer':bool(sp and sp['answer_char_start']<=mid<sp['answer_char_end'])})
out={'spans':spans,'token_count_no_special':len(enc.ids),'token_meta':tm}
(OUT/'math_answer_variants2_metadata.json').write_text(json.dumps(out,indent=2)+'\n')
print({'tokens':len(enc.ids),'lines':len(lines)})
