#!/usr/bin/env python3
"""Validate machine-readable per-expert compression recipes."""
import argparse,json,re,sys

HEX=re.compile(r'^[0-9a-f]{64}$')
REQ=['schema','created_utc','status','base_model','selection','byte_ledger','layers','limitations']

def err(e,p):e.append(p)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('recipe');a=ap.parse_args()
    j=json.load(open(a.recipe));errs=[];warn=[]
    if j.get('schema')!='qwen4-boom.expert-recipe.v1':err(errs,'schema must be qwen4-boom.expert-recipe.v1')
    for k in REQ:
        if k not in j:err(errs,'missing '+k)
    bm=j.get('base_model') or {}
    if bm.get('name')!='Qwen4-35B-A3B':warn.append('base_model.name is not Qwen4-35B-A3B')
    if bm.get('sha256') and not HEX.match(str(bm['sha256'])):err(errs,'base_model.sha256 invalid')
    sel=j.get('selection') or {}
    for k in ['method','train_val_test','selection_split']:
        if k not in sel:err(errs,'selection missing '+k)
    layers=j.get('layers') or []
    if not isinstance(layers,list) or not layers:err(errs,'layers must be nonempty list')
    seen=set();total_entries=0;computed_expert_bytes=0
    for li,L in enumerate(layers):
        if not isinstance(L,dict):err(errs,f'layers[{li}] not object');continue
        ix=L.get('layer_index')
        if ix in seen:err(errs,f'duplicate layer_index {ix}')
        seen.add(ix)
        experts=L.get('experts')
        if not isinstance(experts,list):err(errs,f'layer {ix} missing experts list');continue
        eseen=set()
        for ei,E in enumerate(experts):
            total_entries+=1
            ex=E.get('expert') if isinstance(E,dict) else None
            if not isinstance(ex,int) or not 0<=ex<256:err(errs,f'layer {ix} entry {ei} invalid expert')
            elif ex in eseen:err(errs,f'layer {ix} duplicate expert {ex}')
            else:eseen.add(ex)
            projs=E.get('projections') if isinstance(E,dict) else None
            if not isinstance(projs,dict):err(errs,f'layer {ix} expert {ex} missing projections');continue
            for pn in ['gate','up','down']:
                P=projs.get(pn)
                if not isinstance(P,dict):err(errs,f'layer {ix} expert {ex} missing projection {pn}');continue
                if not P.get('type'):err(errs,f'layer {ix} expert {ex} {pn} missing type')
                if not isinstance(P.get('packed_bytes'),int) or P.get('packed_bytes')<=0:err(errs,f'layer {ix} expert {ex} {pn} invalid packed_bytes')
                else:computed_expert_bytes+=P['packed_bytes']
        if len(experts)!=256:warn.append(f'layer {ix} has {len(experts)} experts, not full 256')
    full=j.get('full_model',False)
    if full and len(layers)!=40:err(errs,'full_model true requires exactly 40 layers')
    if full and total_entries!=40*256:err(errs,'full_model true requires 10240 expert entries')
    bl=j.get('byte_ledger') or {}
    for k in ['expert_payload_bytes','total_package_bytes','method']:
        if k not in bl:warn.append('byte_ledger missing '+k)
    if isinstance(bl.get('expert_payload_bytes'),int) and bl['expert_payload_bytes']!=computed_expert_bytes:
        err(errs,f"byte_ledger.expert_payload_bytes {bl['expert_payload_bytes']} != computed projection sum {computed_expert_bytes}")
    out={'schema':'qwen4boom.expert-recipe-validation.v1','valid':not errs,'errors':errs,'warnings':warn,'computed_expert_bytes':computed_expert_bytes}
    print(json.dumps(out,indent=2));return 1 if errs else 0
if __name__=='__main__':sys.exit(main())
