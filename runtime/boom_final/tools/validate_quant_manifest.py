#!/usr/bin/env python3
import argparse,json,re,sys

HEX64=re.compile(r'^[0-9a-f]{64}$')
SCHEMA='qwen4-boom.quant-manifest.v2'

def err(errors,path,msg):
    errors.append({'path':path,'message':msg})

def validate(doc):
    errors=[];warnings=[]
    if doc.get('schema')!=SCHEMA:
        err(errors,'schema',f'expected {SCHEMA}')
    for path in ['status','candidate.path','candidate.sha256','candidate.size_bytes','package.mmproj_bytes','package.total_with_mmproj_bytes','package.budget_bytes','package.headroom_bytes','active_estimate','measured_quality','selection_split','limitations']:
        cur=doc
        for part in path.split('.'):
            if not isinstance(cur,dict) or part not in cur:
                cur=None;break
            cur=cur[part]
        if cur is None:err(errors,path,'missing required field')
    cand=doc.get('candidate',{})
    if isinstance(cand.get('sha256'),str) and not HEX64.match(cand['sha256']):
        err(errors,'candidate.sha256','not lowercase sha256 hex')
    for key in ['size_bytes']:
        if not isinstance(cand.get(key),int) or cand.get(key,0)<=0:err(errors,'candidate.'+key,'must be positive integer')
    pkg=doc.get('package',{})
    for key in ['mmproj_bytes','total_with_mmproj_bytes','budget_bytes','headroom_bytes']:
        if key in pkg and not isinstance(pkg[key],int):err(errors,'package.'+key,'must be integer')
    if isinstance(cand.get('size_bytes'),int) and isinstance(pkg.get('mmproj_bytes'),int) and isinstance(pkg.get('total_with_mmproj_bytes'),int):
        if cand['size_bytes']+pkg['mmproj_bytes']!=pkg['total_with_mmproj_bytes']:
            err(errors,'package.total_with_mmproj_bytes','does not equal candidate size + mmproj bytes')
    if isinstance(pkg.get('total_with_mmproj_bytes'),int) and isinstance(pkg.get('budget_bytes'),int) and isinstance(pkg.get('headroom_bytes'),int):
        if pkg['budget_bytes']-pkg['total_with_mmproj_bytes']!=pkg['headroom_bytes']:
            err(errors,'package.headroom_bytes','does not equal budget - total_with_mmproj')
    mq=doc.get('measured_quality',{})
    if isinstance(mq,dict):
        if 'heldout_ppl' not in mq: warnings.append({'path':'measured_quality.heldout_ppl','message':'missing measured heldout PPL'})
        if 'teacher_kld' not in mq: warnings.append({'path':'measured_quality.teacher_kld','message':'missing paired teacher KLD'})
    ae=doc.get('active_estimate')
    if isinstance(ae,dict) and 'logical_weight_mib_per_token' not in ae and 'boundary' not in ae:
        warnings.append({'path':'active_estimate','message':'no logical active estimate or explicit boundary'})
    lim=doc.get('limitations')
    if not isinstance(lim,list) or not lim:err(errors,'limitations','must be a non-empty array')
    return {'schema':'qwen4boom.quant-manifest-validation.v1','valid':not errors,'errors':errors,'warnings':warnings}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('manifest');args=ap.parse_args()
    res=validate(json.load(open(args.manifest)))
    print(json.dumps(res,indent=2))
    return 0 if res['valid'] else 2

if __name__=='__main__':sys.exit(main())
