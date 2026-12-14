#!/usr/bin/env python3
"""Estimate routing-frequency-weighted expert bytes/token for expert recipes."""
import argparse,json,time

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('recipe')
    ap.add_argument('activation_analysis',help='results/phase2/expert_activation_analysis.json-compatible counts')
    ap.add_argument('--layer',type=int,action='append',required=True)
    ap.add_argument('--topk',type=int,default=8)
    ap.add_argument('--out',required=True)
    args=ap.parse_args()
    recipe=json.load(open(args.recipe));act=json.load(open(args.activation_analysis))['layers']
    rows=[]
    for li in args.layer:
        L=next((x for x in recipe['layers'] if x.get('layer_index')==li),None)
        if L is None:raise SystemExit(f'missing layer {li} in recipe')
        counts=act[str(li)]['ffn_down_exps']['routing']['counts']
        if len(counts)!=256:raise SystemExit(f'layer {li} expected 256 counts')
        q3=3*450560
        total_assign=sum(counts);weighted=0;bytype={}
        for e,E in enumerate(L['experts']):
            b=sum(p['packed_bytes'] for p in E['projections'].values())
            typ=next(iter(E['projections'].values()))['type'] if len({p['type'] for p in E['projections'].values()})==1 else 'mixed_projection'
            weighted+=counts[e]*b
            bytype.setdefault(typ,{'assignments':0,'bytes':0})
            bytype[typ]['assignments']+=counts[e];bytype[typ]['bytes']+=counts[e]*b
        mean_per_assignment=weighted/total_assign if total_assign else 0
        rows.append({'layer':li,'activation_count_source':'legacy_phase2_diagnostic_not_real_bf16_worker_capture','total_assignments':total_assign,'uniform_q3_bytes_per_token':q3*args.topk,'recipe_expected_bytes_per_token':mean_per_assignment*args.topk,'ratio_vs_uniform_q3':mean_per_assignment/q3,'by_type':bytype})
    out={'schema':'qwen4boom.recipe-execution-bytes.v1','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'status':'DIAGNOSTIC_FREQUENCY_WEIGHTED_ESTIMATE','recipe':args.recipe,'activation_analysis':args.activation_analysis,'topk':args.topk,'rows':rows,'boundary':'uses supplied activation counts; legacy phase2 counts are not a substitute for real BF16 document-disjoint capture statistics'}
    open(args.out,'w').write(json.dumps(out,indent=2)+'\n')
    print(json.dumps({'out':args.out,'rows':[{k:r[k] for k in ['layer','recipe_expected_bytes_per_token','ratio_vs_uniform_q3']} for r in rows]},indent=2))
if __name__=='__main__':main()
