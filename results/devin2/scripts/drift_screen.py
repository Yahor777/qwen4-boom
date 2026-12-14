# screening: student-vs-teacher hidden state drift across layers from paired captures
# same docs (doc002 etc) exist in both capture/ (bf16 teacher) and capture_student/ (udq3 student)
# x_blk_N_ffn_gate_exps captures = input to expert FFN per layer — direct drift measurement
import sys, os, json
import numpy as np, torch
sys.path.insert(0, '/home/ubuntu/work/devin2')
from parse_capture import parse_xfile
res = {}
docs = ['doc002','doc003','doc004','doc005']
for layer in [0, 5, 10, 20, 30, 39]:
    rels = []; coss = []
    for d in docs:
        pt = f'/home/ubuntu/work/devin2/capture/{d}/x_blk_{layer}_ffn_gate_exps_weight.bin'
        ps = f'/home/ubuntu/work/devin2/capture_student/{d}/x_blk_{layer}_ffn_gate_exps_weight.bin'
        if not (os.path.exists(pt) and os.path.exists(ps)): continue
        rt = parse_xfile(pt); rs = parse_xfile(ps)
        Xt = np.concatenate([np.array(r[0], dtype=np.float32) for r in rt], 0)
        Xs = np.concatenate([np.array(r[0], dtype=np.float32) for r in rs], 0)
        n = min(len(Xt), len(Xs))
        a = torch.from_numpy(Xt[:n]); b = torch.from_numpy(Xs[:n])
        diff = (b - a).norm(dim=1) / a.norm(dim=1).clamp_min(1e-9)
        cos = torch.nn.functional.cosine_similarity(a, b, dim=1)
        rels.append(diff); coss.append(cos)
    if rels:
        r = torch.cat(rels); c = torch.cat(coss)
        res[str(layer)] = dict(rel_drift_mean=float(r.mean()), rel_drift_p90=float(r.quantile(0.9)), cos_mean=float(c.mean()), cos_min=float(c.min()))
        print(f'L{layer}: rel drift {r.mean():.4f} p90 {r.quantile(0.9):.4f} cos {c.mean():.5f} min {c.min():.5f}', flush=True)
json.dump(res, open('/home/ubuntu/work/devin2/drift_screen.json','w'), indent=1)
print('DONE')
