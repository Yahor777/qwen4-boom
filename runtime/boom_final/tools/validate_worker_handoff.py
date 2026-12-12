#!/usr/bin/env python3
import argparse,json,os,re,sys

ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),'..','..','..'))
IFACE=os.path.join(ROOT,'research','boom_final','WORKER_HANDOFF_INTERFACE.json')
HEX64=re.compile(r'^[0-9a-f]{64}$')

def get(obj,path):
    cur=obj
    for part in path.split('.'):
        if not isinstance(cur,dict) or part not in cur:return None
        cur=cur[part]
    return cur

def has_path(obj,path):
    parts=path.split('.')
    def walk(cur,parts):
        if not parts:return cur is not None
        part=parts[0]
        if part.endswith('[]'):
            key=part[:-2]
            if not isinstance(cur,dict) or key not in cur:return False
            arr=cur[key]
            return isinstance(arr,list) and any(walk(item,parts[1:]) for item in arr if isinstance(item,dict))
        return isinstance(cur,dict) and part in cur and walk(cur[part],parts[1:])
    return walk(obj,parts)

def add(errs,kind,path,msg):
    errs.append({'severity':kind,'path':path,'message':msg})

def sha_ok(v):
    return isinstance(v,str) and HEX64.match(v or '') is not None

def validate(handoff,iface,repo_root):
    errs=[];warn=[]
    role=handoff.get('worker_role')
    for f in iface['common_artifact_envelope']['required_fields']:
        if not has_path(handoff,f):add(errs,'error',f,'missing required common field')
    status=handoff.get('status')
    if status and status not in iface['common_artifact_envelope']['status_enum']:
        add(errs,'error','status',f'unknown status {status!r}')
    decision=handoff.get('decision')
    if decision and decision not in iface['common_artifact_envelope']['decision_enum']:
        add(errs,'error','decision',f'unknown decision {decision!r}')
    role_key=None
    if role in ('devin2','quality','quality_compression','devin2_quality_compression'):role_key='devin2_quality_compression'
    elif role in ('devin3','runtime','windows_runtime','devin3_windows_runtime_guard'):role_key='devin3_windows_runtime_guard'
    elif role in ('devin4','speed','accelerator','devin4_accelerator_runtime'):role_key='devin4_accelerator_runtime'
    if not role_key:
        add(errs,'error','worker_role',f'cannot map role {role!r} to interface worker')
    else:
        spec=iface['worker_interfaces'][role_key]
        # Pilot evidence is useful before a converted GGUF exists. It must still
        # carry selection provenance and controls, but conversion/downstream-only
        # fields become mandatory once the handoff claims an integrable candidate
        # or actually includes an output object.
        conversion_required = decision in ('INTEGRATE_CANDIDATE','NEEDS_RUNTIME') or isinstance(handoff.get('output_gguf'),dict)
        pilot_optional_prefixes = (
            'output_gguf.', 'quant_recipe_file', 'tensor_type_overrides', 'imatrix.',
            'imatrix_calibration_manifest', 'actual_packed_byte_costs_by_tensor_class',
            'heldout_ppl.', 'paired_teacher_kld', 'task_results'
        )
        for f in spec['required_additional_fields']:
            if role_key == 'devin2_quality_compression' and not conversion_required and any(f.startswith(x) for x in pilot_optional_prefixes):
                continue
            if not has_path(handoff,f):add(errs,'error',f,'missing required role field')
    hashes=handoff.get('hashes')
    if isinstance(hashes,dict):
        for k,v in hashes.items():
            if isinstance(v,str) and not sha_ok(v):add(errs,'error','hashes.'+k,'not lowercase sha256 hex')
    for path in ['source_gguf.sha256','output_gguf.sha256','imatrix.sha256','same_checkpoint_baseline.sha256','exact_binary_sha256','checkpoint_sha256']:
        v=get(handoff,path)
        if v is not None and not sha_ok(v):add(errs,'error',path,'not lowercase sha256 hex')
    metrics=handoff.get('metrics')
    if not isinstance(metrics,dict):add(errs,'error','metrics','must be object')
    else:
        analytical=metrics.get('analytical');measured=metrics.get('measured')
        if analytical is not None and measured is analytical:
            add(errs,'error','metrics.analytical','analytical object aliases measured object')
        if analytical is None:warn.append({'path':'metrics.analytical','message':'no explicit analytical metrics object'})
        if measured is None:warn.append({'path':'metrics.measured','message':'no explicit measured metrics object'})
    if role_key=='devin2_quality_compression':
        if handoff.get('router_probability_normalization') not in ('top8_normalized','not_applicable'):
            add(errs,'error','router_probability_normalization','MRCA/router scoring must declare top8_normalized or not_applicable')
        controls=handoff.get('controls')
        if not isinstance(controls,dict) or 'uniform' not in controls:
            add(errs,'error','controls.uniform','required quality control missing')
    if role_key=='devin4_accelerator_runtime':
        exact=handoff.get('exactness_vs_same_checkpoint')
        if isinstance(exact,dict):
            if not exact.get('accepted_token_ids'):add(errs,'error','exactness_vs_same_checkpoint.accepted_token_ids','must contain actual fixed token IDs, not only hashes')
            if not exact.get('context_lengths'):add(errs,'error','exactness_vs_same_checkpoint.context_lengths','missing context lengths')
        if not handoff.get('fixed_token_id_trace'):
            add(errs,'error','fixed_token_id_trace','missing fixed token-ID trace artifact')
    limitations=handoff.get('limitations')
    if not isinstance(limitations,list) or not limitations:
        warn.append({'path':'limitations','message':'limitations should be a non-empty array'})
    return {'schema':'qwen4boom.worker-handoff-validation.v1','valid':not errs,'errors':errs,'warnings':warn,'worker_role':role,'role_key':role_key}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('handoff')
    ap.add_argument('--interface',default=IFACE)
    args=ap.parse_args()
    handoff=json.load(open(args.handoff))
    iface=json.load(open(args.interface))
    res=validate(handoff,iface,ROOT)
    print(json.dumps(res,indent=2))
    return 0 if res['valid'] else 2

if __name__=='__main__':sys.exit(main())
