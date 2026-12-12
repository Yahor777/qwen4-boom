#!/usr/bin/env python3
"""split covariances: train vs val, per expert, for heldout GPTQ evaluation."""
import sys, os, json, time
import numpy as np, torch
torch.set_num_threads(8)
from devin2_parse_capture import parse_xfile

def build(layer):
    t0=time.time()
    CAP='/home/ubuntu/work/devin2/capture'
    tm = {d['id']: d for d in json.load(open('/home/ubuntu/work/devin2/corpus/TRUNC_MANIFEST.json'))}
    out = {}
    for split in ['train','val','test']:
        H = torch.zeros(256,2048,2048); cnt = torch.zeros(256,dtype=torch.int64)
        for ddir in sorted(os.listdir(CAP)):
            if tm.get(ddir,{}).get('split') != split: continue
            p=f'{CAP}/{ddir}'
            if not os.path.exists(f'{p}/done'): continue
            recs = parse_xfile(f'{p}/x_blk_{layer}_ffn_gate_exps_weight.bin')
            X = np.concatenate([np.array(r[0],dtype=np.float32) for r in recs],0)
            I = np.concatenate([np.array(r[1],dtype=np.int32) for r in recs],0)
            if len(X) != len(I):
                raise ValueError(f'capture row mismatch in {p} layer {layer}: x={len(X)} ids={len(I)}')
            Xt = torch.from_numpy(X)
            for e in range(256):
                rows = np.where((I==e).any(axis=1))[0]
                if len(rows)==0: continue
                xr = Xt[torch.from_numpy(rows)]
                H[e] += xr.T@xr
                cnt[e] += len(rows)
        out[split] = (H,cnt)
        print(split,'done',round(time.time()-t0,1),flush=True)
    torch.save(out, f'/home/ubuntu/work/devin2/pilot/l{layer}_covsplit.pt')
    print('saved',flush=True)

if __name__=='__main__':
    build(int(sys.argv[1]))
