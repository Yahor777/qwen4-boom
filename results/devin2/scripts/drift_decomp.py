# decompose drift: systematic (mean-shift, correctable by static bias) vs input-dependent
import sys, os, json
import numpy as np, torch
sys.path.insert(0, '/home/ubuntu/work/devin2')
from parse_capture import parse_xfile
res = {}
docs = ['doc002','doc003','doc004','doc005']
for layer in [0, 10, 20, 30, 39]:
    diffs = []
    for d in docs:
        pt = f'/home/ubuntu/work/devin2/capture/{d}/x_blk_{layer}_ffn_gate_exps_weight.bin'
        ps = f'/home/ubuntu/work/devin2/capture_student/{d}/x_blk_{layer}_ffn_gate_exps_weight.bin'
        if not (os.path.exists(pt) and os.path.exists(ps)): continue
        rt = parse_xfile(pt); rs = parse_xfile(ps)
        Xt = np.concatenate([np.array(r[0], dtype=np.float32) for r in rt], 0)
        Xs = np.concatenate([np.array(r[0], dtype=np.float32) for r in rs], 0)
        n = min(len(Xt), len(Xs))
        diffs.append(torch.from_numpy((Xs - Xt)[:n]))
    if not diffs: continue
    D = torch.cat(diffs, 0)  # [N, 2048] signed drift per token
    mean_shift = D.mean(0)  # systematic component
    centered = D - mean_shift.unsqueeze(0)
    tot_var = (D**2).mean().item()
    sys_frac = (mean_shift**2).mean().item() / tot_var
    resid = (centered**2).mean().item() / tot_var
    # also: how much of drift is low-rank in input-dependent part? quick svd on sample
    sample = centered[torch.randperm(len(centered))[:4000]].float()
    sv = torch.linalg.svdvals(sample / sample.norm(dim=1, keepdim=True).clamp_min(1e-9))
    res[str(layer)] = dict(systematic_frac=sys_frac, input_dependent_frac=resid,
                           top1_sv= float(sv[0]), top8_sv_mass=float((sv[:8]**2).sum()/(sv**2).sum()))
    print(f'L{layer}: systematic {sys_frac:.4f} inputdep {resid:.4f} top8/total sv mass {(sv[:8]**2).sum()/(sv**2).sum():.3f}', flush=True)
json.dump(res, open('/home/ubuntu/work/devin2/drift_decomp.json','w'), indent=1)
print('DONE')
