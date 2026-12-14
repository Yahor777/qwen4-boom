#!/usr/bin/env python3
import argparse,json,math,re,sys

HEX64=re.compile(r'^[0-9a-f]{64}$')
SCHEMA='qwen4-boom.runtime-manifest.v1'
REQUIRED=['binary.path','binary.sha256','source_revision','local_patch_sha256','environment','backend','guard','telemetry','measured','analytical']

def get(doc,path):
    cur=doc
    for part in path.split('.'):
        if not isinstance(cur,dict) or part not in cur:return None
        cur=cur[part]
    return cur

def check_finite(value, path, errors):
    if isinstance(value, dict):
        for key, item in value.items():
            check_finite(item, f"{path}.{key}", errors)
    elif isinstance(value, list):
        for i, item in enumerate(value):
            check_finite(item, f"{path}[{i}]", errors)
    elif isinstance(value, float) and not math.isfinite(value):
        errors.append({"path": path, "message": "non-finite number"})

def validate(doc):
    errors=[];warnings=[]
    if not isinstance(doc, dict):
        errors.append({"path": "$", "message": "expected object"})
        doc = {}
    check_finite(doc, "$", errors)
    if doc.get('schema')!=SCHEMA:errors.append({'path':'schema','message':f'expected {SCHEMA}'})
    for path in REQUIRED:
        if get(doc,path) is None:errors.append({'path':path,'message':'missing required field'})
    for path in ['binary.sha256','local_patch_sha256']:
        v=get(doc,path)
        if v is not None and (not isinstance(v,str) or not HEX64.fullmatch(v)):
            errors.append({'path':path,'message':'not lowercase sha256 hex'})
    for key in ['measured','analytical','environment','guard','telemetry']:
        v=doc.get(key)
        if v is not None and not isinstance(v,dict):errors.append({'path':key,'message':'must be object'})
    if isinstance(doc.get('measured'),dict) and isinstance(doc.get('analytical'),dict) and doc['measured'] is doc['analytical']:
        errors.append({'path':'analytical','message':'aliases measured object'})
    if isinstance(doc.get('measured'),dict) and not doc['measured']:
        warnings.append({'path':'measured','message':'empty measured object'})
    return {'schema':'qwen4boom.runtime-manifest-validation.v1','valid':not errors,'errors':errors,'warnings':warnings}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('manifest');args=ap.parse_args()
    res=validate(json.load(open(args.manifest)))
    print(json.dumps(res,indent=2))
    return 0 if res['valid'] else 2

if __name__=='__main__':sys.exit(main())
