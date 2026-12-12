#!/usr/bin/env python3
"""Extract compact provenance/result digests from forced-logits captures."""
import argparse, hashlib, json, struct
from array import array
from pathlib import Path

def f32_bytes(values):
    a=array('f')
    a.fromlist([float(x) for x in values])
    return a.tobytes()

def topk(values,k=5):
    order=sorted(range(len(values)),key=lambda i: values[i],reverse=True)[:k]
    return [{'id':int(i),'logit':float(values[i])} for i in order]

def digest(path):
    data=path.read_bytes()
    obj=json.loads(data)
    case=obj['case']
    rows=[]
    for row in case['logits']:
        vals=row['values']
        rows.append({
            'position':row['position'],
            'n':len(vals),
            'sha256_f32le':hashlib.sha256(f32_bytes(vals)).hexdigest(),
            'top5':topk(vals),
        })
    return {
        'capture_file':path.name,
        'capture_sha256':hashlib.sha256(data).hexdigest(),
        'case':path.name.split('.')[0],
        'mode':obj.get('execution'),
        'returncode':None,
        'generated_ids':case['generated_ids'],
        'input_ids':case['input_ids'],
        'forced_ids':case['forced_ids'],
        'positions':[int(r['position']) for r in case['logits']],
        'rows':rows,
        'capture_header':{k:v for k,v in obj.items() if k != 'case'},
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('captures',type=Path,nargs='+')
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    out={'schema':'qwen4boom.forced-logits-digest.v1','captures':[digest(p) for p in a.captures]}
    a.out.write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__': main()
