#!/usr/bin/env python3
"""Build a reduced MTP draft vocabulary from train/calibration frequency plus script coverage.

Selection deliberately uses only calibration frequency, tokenizer-wide script membership,
special-token IDs, and token/merge order. It does not use evaluation outputs or test text.
"""
import argparse,json
from collections import Counter
from tokenizers import Tokenizer

TOK='/home/ubuntu/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots/c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenizer-compat/tokenizer.json'
CAL='runtime/boom_final/eval/mixed_activation_calib_large.txt'

def has(s,a,b): return any(a<=c<=b for c in s)
def latin_ext(s):
    return any(c in s for c in 'ąćęłńóśźżĄĆĘŁŃÓŚŹŻáéíóúÁÉÍÓÚàèìòùÀÈÌÒÙâêîôûÂÊÎÔÛäëïöüÄËÏÖÜçÇñÑ')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('size',type=int);ap.add_argument('output');ap.add_argument('--profile',choices=['multilingual','euro-general','euro'],default='multilingual')
    args=ap.parse_args()
    tok=Tokenizer.from_file(TOK)
    decoded=[tok.decode([i],skip_special_tokens=False) for i in range(248077)]
    freq=Counter(tok.encode(open(CAL,encoding='utf8').read()).ids)
    freq_order=[i for i,n in sorted(freq.items(),key=lambda kv:(-kv[1],kv[0]))]
    selected=[]
    seen=set()
    def add(ids):
        for i in ids:
            if 0<=i<248320 and i not in seen:
                selected.append(i);seen.add(i)
    add(freq_order)
    add(range(248044,248077))
    groups={
      'cyrillic':[i for i,x in enumerate(decoded) if has(x,'\u0400','\u04ff')],
      'latin_extended':[i for i,x in enumerate(decoded) if latin_ext(x)],
      'kana':[i for i,x in enumerate(decoded) if has(x,'\u3040','\u30ff')],
      'hangul':[i for i,x in enumerate(decoded) if has(x,'\uac00','\ud7af')],
      'cjk':[i for i,x in enumerate(decoded) if has(x,'\u4e00','\u9fff')],
    }
    if args.profile=='multilingual':
        for name in ['cyrillic','latin_extended','kana','hangul']:
            add(groups[name])
        # CJK is too large for small vocabularies. Token/merge order is the only broad,
        # test-independent proxy for importance; calibration-observed CJK is already above.
        remaining=args.size-len(selected)
        add(groups['cjk'][:max(0,remaining)])
    elif args.profile=='euro-general':
        # Owner-language/code-oriented small profile: full Cyrillic and Latin-extended coverage,
        # then low token/merge-order general vocabulary, with the residue assigned to CJK.
        for name in ['cyrillic','latin_extended']:
            add(groups[name])
        reserve=max(0,args.size-len(selected)-8192)
        add(range(reserve))
        remaining=args.size-len(selected)
        add(groups['cjk'][:max(0,remaining)])
    else:
        # Small owner-language profile: full Cyrillic and Latin-extended coverage, all remaining
        # budget to low token/merge-order general vocabulary. East Asian coverage is only what
        # calibration frequency already selected; use the multilingual profile for broad CJK.
        for name in ['cyrillic','latin_extended']:
            add(groups[name])
        add(range(args.size))
    # Fill any residue with the calibration-frequency list, then plain token order.
    add(freq_order)
    add(range(248320))
    out=selected[:args.size]
    if len(out)!=args.size or len(set(out))!=len(out): raise RuntimeError('bad vocabulary construction')
    out_set=set(out);counts={k:sum(i in out_set for i in v) for k,v in groups.items()}
    meta={'schema':'qwen4boom.mtp-reduced-vocab-selection.v1','size':args.size,'profile':args.profile,'method':('calibration frequency + special tokens + all Cyrillic/Latin-extended/Kana/Hangul + CJK by token order; no evaluation-output or test-text selection' if args.profile=='multilingual' else ('calibration frequency + special tokens + all Cyrillic/Latin-extended + low token-order general reserve + CJK residue; no evaluation-output or test-text selection' if args.profile=='euro-general' else 'calibration frequency + special tokens + all Cyrillic/Latin-extended + low token-order general fill; no evaluation-output or test-text selection')),'calibration_sha256_hint':'mixed_activation_calib_large.txt documented in canonical manifest','group_counts_selected':counts,'group_sizes':{k:len(v) for k,v in groups.items()}}
    if args.output.endswith('.json'):
        json.dump(out,open(args.output,'w'),separators=(',',':'))
        json.dump(meta,open(args.output+'.meta.json','w'),indent=2)
    else: raise RuntimeError('output must be .json')
    print(json.dumps({'output':args.output,'size':len(out),'counts':counts,'group_sizes':meta['group_sizes']},indent=2))
if __name__=='__main__':main()
