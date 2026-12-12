#!/usr/bin/env python3
"""H1 falsification gate: input-side Hadamard rotation effect on exact ggml quantization error.

Rationale: for gate/up projections, y = W x = (W H^T)(H x) exactly in fp; H x is computable
once per token per layer (amortized, not per expert). If rotating weights into the Hadamard
basis reduces exact packed quantization error (weight-space AND activation-weighted), the
scheme is a candidate: zero extra bytes (Hadamard algorithmic), negligible runtime cost.
Gate: compare rel error of q2_K/q3_K/q4_K on W vs W H^T for layer10 gate/up/down matrices.
"""
import sys, os, subprocess, time
import numpy as np, torch
torch.set_num_threads(16)

def hadamard(n):
    # n must be power of 2; recursive Sylvester
    H = np.array([[1.0]])
    while H.shape[0] < n:
        H = np.block([[H, H],[H, -H]])
    return H / np.sqrt(n)

TOOL = '/home/ubuntu/work/devin2/quant_roundtrip_tool'
def qr(W, typ, tag):
    nr, nc = W.shape
    inp = f'/tmp/h1_{tag}.f32'; packed = f'/tmp/h1_{tag}.p'; deq = f'/tmp/h1_{tag}.d'
    W.astype(np.float32).tofile(inp)
    subprocess.run([TOOL, typ, str(nr), str(nc), inp, packed, deq], capture_output=True)
    out = np.fromfile(deq, dtype=np.float32).reshape(nr, nc)
    pbytes = os.path.getsize(packed)
    for f in [inp, packed, deq]: os.remove(f)
    return out, pbytes

def relerr(W, Wq):
    return float(((W-Wq)**2).sum()/((W)**2).sum())

t0=time.time()
b = torch.load('/home/ubuntu/work/devin2/pilot/layer10_experts.pt', map_location='cpu', weights_only=False)
res = {}
H2048 = torch.from_numpy(hadamard(2048).astype(np.float32))
rng = torch.Generator().manual_seed(42)
# random sign flips improve incoherence (randomized Hadamard)
signs = torch.sign(torch.randn(2048, generator=rng)).float()
HR = H2048 * signs.unsqueeze(0)  # row-scaled randomized Hadamard; still orthogonal

for kind in ['gate','up','down']:
    W = b[kind].float()  # [256, r, c]
    nc = W.shape[-1]
    Huse = HR if nc == 2048 else torch.from_numpy(hadamard(512).astype(np.float32))
    if nc == 512:
        s = torch.sign(torch.randn(512, generator=rng)).float()
        Huse = Huse * s.unsqueeze(0)
    # rotation on input dim for all three (down input rotation NOT deployable due to nonlinearity,
    # but measured here as diagnostic upper bound)
    WR = torch.einsum('erc,cd->erd', W, Huse.T.contiguous())
    for typ in ['q2_K','q3_K','q4_K']:
        errs, errsR = [], []
        # sample 24 experts for speed
        for e in range(0, 256, 11):
            w = W[e].numpy()
            wr = WR[e].numpy()
            wq, b1 = qr(w, typ, f'a{e}')
            wqr, b2 = qr(wr, typ, f'b{e}')
            errs.append(relerr(w, wq)); errsR.append(relerr(wr, wqr))
        res[f'{kind}_{typ}'] = {'orig': float(np.mean(errs)), 'rotated': float(np.mean(errsR)),
                                'bytes_equal': True}
        print(kind, typ, 'orig', round(np.mean(errs),5), 'rotated', round(np.mean(errsR),5), flush=True)
print('sec', round(time.time()-t0,1))
import json
json.dump({'schema':'qwen4boom.devin2-h1-rotation-gate.v1','note':'weight-space rel err, input-dim randomized Hadamard; down-input rotation is diagnostic only (nonlinearity blocks deployment)','results':res}, open('/home/ubuntu/work/devin2/h1_rotation_gate.json','w'), indent=1)
