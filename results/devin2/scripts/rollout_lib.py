"""End-to-end student rollout pilot: layers 0-2 adjacent MoE blocks.
Rollout: student outputs chain through blocks; attention frozen at teacher (documented approx).
Teacher reference precomputed from BF16 experts with captured routing.
"""
import torch, numpy as np, json, sys, time
sys.path.insert(0, '/home/ubuntu/work/devin2')
import pilot_build_errors
from pilot_build_errors import load_layer_rows

dev = 'cuda'
torch.set_num_threads(16)
CAPT = '/home/ubuntu/work/devin2/capture'
PILOT = '/home/ubuntu/work/devin2/pilot'
LAYERS = [0, 1, 2]
H, I_DIM, NE = 2048, 512, 256

def load_all():
    pilot_build_errors.CAP = CAPT
    tm = json.load(open('/home/ubuntu/work/devin2/corpus/TRUNC_MANIFEST.json'))
    splitmap = {x['id']: x['split'] for x in tm}
    data = {}
    docs = None
    for L in LAYERS:
        X, I, Lg, D, dcs = load_layer_rows(L)
        docs = dcs
        row_split = np.array([splitmap.get(dcs[di],'?') for di in D])
        data[L] = dict(
            X=torch.from_numpy(X).float(),
            I=torch.from_numpy(I).long(),
            Lg=torch.from_numpy(Lg).float(),
            split=row_split, D=D)
    return data, docs

def teacher_outputs(L, data, batch_rows=None):
    """precompute teacher mixture output for all rows of layer L from BF16 experts. cached to disk."""
    cache = f'{PILOT}/teacher_out_L{L}.pt'
    import os
    if os.path.exists(cache):
        return torch.load(cache, weights_only=False)
    b16 = torch.load(f'{PILOT}/layer{L}_experts.pt', map_location='cpu', weights_only=False)
    Wg = b16['gate'].float().to(dev); Wu = b16['up'].float().to(dev); Wd = b16['down'].float().to(dev)
    X = data[L]['X']; Ids = data[L]['I']; lg = data[L]['Lg']
    probs = torch.softmax(lg, 1)
    w8 = torch.gather(probs, 1, Ids); w8 = w8 / w8.sum(1, keepdim=True)
    n = X.shape[0]
    out = torch.zeros(n, H)
    bs = 2048
    for s in range(0, n, bs):
        e = min(s+bs, n)
        Xe = X[s:e].to(dev); ids = Ids[s:e].to(dev); w = w8[s:e].to(dev)
        o = torch.zeros(e-s, H, device=dev)
        for ex in torch.unique(ids).tolist():
            mask = (ids == ex)
            rr, ss = torch.nonzero(mask, as_tuple=True)
            if len(rr)==0: continue
            x = Xe[rr]
            h = torch.nn.functional.silu(x @ Wg[ex].T) * (x @ Wu[ex].T)
            o[rr] += w[rr, ss].unsqueeze(1) * (h @ Wd[ex].T)
        out[s:e] = o.cpu()
    torch.save(out, cache)
    del Wg, Wu, Wd
    torch.cuda.empty_cache()
    return out

class BankStudent(torch.nn.Module):
    """resident bank of B full-rank expert slots + learned input-dependent routing + always-on lowrank residual"""
    def __init__(self, B=16, k=4, r=16, init_experts=None):
        super().__init__()
        if init_experts is not None:
            self.Wg = torch.nn.Parameter(init_experts['gate'].clone().float())  # [B,512,2048]
            self.Wu = torch.nn.Parameter(init_experts['up'].clone().float())
            self.Wd = torch.nn.Parameter(init_experts['down'].clone().float())
        else:
            scale = 0.02
            self.Wg = torch.nn.Parameter(torch.randn(B, I_DIM, H)*scale)
            self.Wu = torch.nn.Parameter(torch.randn(B, I_DIM, H)*scale)
            self.Wd = torch.nn.Parameter(torch.randn(B, H, I_DIM)*scale)
        self.router = torch.nn.Linear(H, B)
        self.k = k
        # always-on residual on down-proj path: lowrank correction applied to mixture output
        self.RA = torch.nn.Parameter(torch.zeros(H, r))   # [2048, r]
        self.RB = torch.nn.Parameter(torch.zeros(r, H)*0.01)  # [r, 2048]
    def forward(self, x):
        # vectorized: bmm all slots, sparse top-k weighting
        lg = self.router(x)  # [n,B]
        topv, topi = torch.topk(lg, self.k, dim=1)
        w = torch.softmax(topv, dim=1)  # [n,k]
        xb = x.unsqueeze(0).expand(self.Wg.shape[0], -1, -1)  # [B,n,2048]
        g = torch.bmm(xb, self.Wg.transpose(1, 2))  # [B,n,512]
        u = torch.bmm(xb, self.Wu.transpose(1, 2))
        h = torch.nn.functional.silu(g) * u
        o = torch.bmm(h, self.Wd.transpose(1, 2))  # [B,n,2048]
        o = o.permute(1, 0, 2)  # [n,B,2048]
        wfull = torch.zeros_like(lg).scatter(1, topi, w)  # [n,B] sparse weights
        out = (o * wfull.unsqueeze(2)).sum(1)
        return out + x @ self.RA @ self.RB

class DenseStudent(torch.nn.Module):
    """always-on dense SwiGLU student width W — no routing, byte-matched comparator"""
    def __init__(self, W=2048):
        super().__init__()
        scale = 0.02
        self.Wg = torch.nn.Parameter(torch.randn(W, H)*scale)
        self.Wu = torch.nn.Parameter(torch.randn(W, H)*scale)
        self.Wd = torch.nn.Parameter(torch.zeros(H, W))  # zero-init down: starts as identity passthrough (zero delta)
    def forward(self, x):
        h = torch.nn.functional.silu(x @ self.Wg.T) * (x @ self.Wu.T)
        return h @ self.Wd.T

def rollout_chain(students, data, Touts, rows, teacher_forced=False):
    """chain layers 0->1->2. returns per-layer student outputs and deltas.
    students: dict L->module. rows: indices."""
    acc = None  # accumulated delta [n,2048]
    res = {}
    for i, L in enumerate(LAYERS):
        xT = data[L]['X'][rows].to(dev)
        if teacher_forced or acc is None:
            inp = xT
        else:
            inp = xT + acc.detach() if not training_rollout else xT + acc
        s_out = students[L](inp)
        t_out = Touts[L][rows].to(dev)
        d = s_out - t_out
        acc = d if acc is None else acc + d
        res[L] = dict(inp=inp, s_out=s_out, t_out=t_out, delta=s_out - t_out)
    return res, acc

training_rollout = True
