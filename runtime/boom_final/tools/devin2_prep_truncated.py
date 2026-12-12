#!/usr/bin/env python3
import json, glob
from pathlib import Path
from tokenizers import Tokenizer
p = glob.glob('/home/ubuntu/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots/*/tokenizer-compat/tokenizer.json')[0]
tok = Tokenizer.from_file(p)
CORP = Path('/home/ubuntu/work/devin2/corpus')
man = json.loads((CORP/'CORPUS_MANIFEST.json').read_text())
NTOK = 768
out = []
for d in man['documents']:
    text = (CORP/f"{d['id']}.txt").read_text()
    ids = tok.encode(text, add_special_tokens=False).ids[:NTOK]
    tr = tok.decode(ids)
    (CORP/f"{d['id']}.trunc.txt").write_text(tr)
    # verify roundtrip count
    n = len(tok.encode(tr, add_special_tokens=False).ids)
    out.append({'id': d['id'], 'split': d['split'], 'domain': d['domain'], 'trunc_tokens': n})
    print(d['id'], d['split'], d['domain'], n)
json.dump(out, open(CORP/'TRUNC_MANIFEST.json','w'), indent=1)
tot = {}
for o in out: tot[o['split']] = tot.get(o['split'],0)+o['trunc_tokens']
print('tokens per split', tot)
