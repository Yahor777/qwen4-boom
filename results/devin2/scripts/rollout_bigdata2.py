"""bigdata v2 — owner P0 integrity fixes: exact doc-name row tracking, superseded truncated rows dropped,
fresh teacher cache with row-count+hash verification, seeded. bank16 fixed config only."""
import torch, numpy as np, json, sys, time, os, hashlib
sys.path.insert(0, '/home/ubuntu/work/devin2')
import rollout_lib as RL
import pilot_build_errors
from parse_capture import parse_xfile, parse_tfile

torch.manual_seed(42)
dev = 'cuda'
t0 = time.time()
CAPBIG = '/home/ubuntu/work/devin2/capture_big'

def load_big(layer):
    Xs, Is, Ls, Ds = [], [], [], []
    for ddir in sorted(os.listdir(CAPBIG)):
        p = f'{CAPBIG}/{ddir}'
        if not os.path.exists(f'{p}/done'): continue
        xf = f'{p}/x_blk_{layer}_ffn_gate_exps_weight.bin'
        if not os.path.exists(xf): continue
        recs = parse_xfile(xf)
        X = np.concatenate([np.array(r[0], dtype=np.float32) for r in recs], 0)
        I = np.concatenate([np.array(r[1], dtype=np.int32) for r in recs], 0)
        lg = parse_tfile(f'{p}/t_ffn_moe_logits-{layer}.bin')
        L = np.concatenate([np.frombuffer(d, dtype=np.float32).reshape(ne1, ne0) for ne0,ne1,_,d in lg], 0)
        n = min(len(X), len(L))
        assert len(X)==len(L), f'row count mismatch {ddir} L{layer}: X{len(X)} L{len(L)} — fail closed'
        Xs.append(X[:n]); Is.append(I[:n]); Ls.append(L[:n])
        Ds.append(np.full(n, ddir, dtype=object))
    if not Xs: return None
    return np.concatenate(Xs,0), np.concatenate(Is,0), np.concatenate(Ls,0), np.concatenate(Ds,0)

# base capture with doc NAMES per row (fix owner point 4: name-based, fail closed on mismatch)
def load_base(layer):
    Xs, Is, Ls, Ds = [], [], [], []
    for ddir in sorted(os.listdir(pilot_build_errors.CAP)):
        p = f'{pilot_build_errors.CAP}/{ddir}'
        if not os.path.isdir(p): continue
        if not os.path.exists(f'{p}/done'): continue
        xf = f'{p}/x_blk_{layer}_ffn_gate_exps_weight.bin'
        if not os.path.exists(xf): continue
        recs = parse_xfile(xf)
        X = np.concatenate([np.array(r[0], dtype=np.float32) for r in recs], 0)
        I = np.concatenate([np.array(r[1], dtype=np.int32) for r in recs], 0)
        lg = parse_tfile(f'{p}/t_ffn_moe_logits-{layer}.bin')
        L = np.concatenate([np.frombuffer(d, dtype=np.float32).reshape(ne1, ne0) for ne0,ne1,_,d in lg], 0)
        assert len(X)==len(L), f'base row mismatch {ddir} L{layer}'
        Xs.append(X); Is.append(I); Ls.append(L)
        Ds.append(np.full(len(X), ddir, dtype=object))
    return np.concatenate(Xs,0), np.concatenate(Is,0), np.concatenate(Ls,0), np.concatenate(Ds,0)

big = {}
for L in RL.LAYERS:
    r = load_big(L)
    if r is not None: big[L] = r
bigdocs = sorted(set(big[0][3])) if 0 in big else []
print('big docs done:', bigdocs, flush=True)

# verify big row counts identical across layers (fail closed, owner point 4)
counts = {L: big[L][0].shape[0] for L in big}
assert len(set(counts.values()))==1, f'big rows differ across layers {counts}'

data = {}
tm = json.load(open('/home/ubuntu/work/devin2/corpus/TRUNC_MANIFEST.json'))
splitmap = {x['id']: x['split'] for x in tm}
for L in RL.LAYERS:
    Xb, Ib, Lb, Db = load_base(L)
    # drop truncated rows of docs superseded by big captures (owner point 3: no overlapping prefix duplication)
    keep = np.array([d not in bigdocs for d in Db])
    Xk, Ik, Lk, Dk = Xb[keep], Ib[keep], Lb[keep], Db[keep]
    # membership verification: only train docs in big (owner point 3)
    for d in bigdocs:
        sp = splitmap.get(d)
        assert sp == 'train', f'big capture doc {d} split={sp} — val leakage, fail closed'
    X = np.concatenate([Xk, big[L][0]], 0)
    I = np.concatenate([Ik, big[L][1]], 0)
    Lg = np.concatenate([Lk, big[L][2]], 0)
    Dn = np.concatenate([Dk, big[L][3]], 0)
    sp = np.array([splitmap.get(d, 'train') for d in Dn])
    data[L] = dict(X=torch.from_numpy(X).float(), I=torch.from_numpy(I).long(),
                   Lg=torch.from_numpy(Lg).float(), split=sp, D=Dn)
    print(f'L{L} rows {X.shape[0]} (base-kept {keep.sum()} + big {len(big[L][0])})', flush=True)

# row alignment across layers: verify per-doc counts identical (owner point 4)
for refdoc in set(data[0]['D']):
    c0 = (data[0]['D']==refdoc).sum()
    for L in RL.LAYERS:
        cL = (data[L]['D']==refdoc).sum()
        assert c0==cL, f'doc {refdoc} row count differs L0 {c0} vs L{L} {cL} — fail closed'
print('cross-layer per-doc row alignment verified', flush=True)

# teacher outputs: fresh compute with integrity hash (owner point 3: no stale cache acceptance)
Touts = {}
for L in RL.LAYERS:
    cache = f'{RL.PILOT}/teacher_out_big2_L{L}.pt'
    meta = cache + '.meta.json'
    X = data[L]['X']; Ids = data[L]['I']; lg = data[L]['Lg']
    rowhash = hashlib.sha256(np.ascontiguousarray(Ids.numpy()).tobytes()[:1<<20]).hexdigest()[:16] + f':{X.shape[0]}'
    if os.path.exists(cache) and os.path.exists(meta):
        m = json.load(open(meta))
        if m.get('rowhash') == rowhash:
            Touts[L] = torch.load(cache, weights_only=False)
            print(f'teacher big2 L{L} cache hit', flush=True)
            continue
        print(f'teacher big2 L{L} cache STALE — recompute', flush=True)
    b16 = torch.load(f'{RL.PILOT}/layer{L}_experts.pt', map_location='cpu', weights_only=False)
    Wg = b16['gate'].float().to(dev); Wu = b16['up'].float().to(dev); Wd = b16['down'].float().to(dev)
    probs = torch.softmax(lg, 1)
    w8 = torch.gather(probs, 1, Ids); w8 = w8 / w8.sum(1, keepdim=True)
    nall = X.shape[0]
    out = torch.zeros(nall, 2048)
    bs = 4096
    for s in range(0, nall, bs):
        e = min(s+bs, nall)
        Xe = X[s:e].to(dev); ids = Ids[s:e].to(dev); w = w8[s:e].to(dev)
        o = torch.zeros(e-s, 2048, device=dev)
        for ex in torch.unique(ids).tolist():
            mask = (ids == ex)
            rr, ss = torch.nonzero(mask, as_tuple=True)
            if len(rr)==0: continue
            x = Xe[rr]
            h = torch.nn.functional.silu(x @ Wg[ex].T) * (x @ Wu[ex].T)
            o[rr] += w[rr, ss].unsqueeze(1) * (h @ Wd[ex].T)
        out[s:e] = o.cpu()
    torch.save(out, cache)
    json.dump({'rowhash': rowhash, 'n': nall, 'created': time.time()}, open(meta,'w'))
    Touts[L] = out
    del Wg, Wu, Wd; torch.cuda.empty_cache()
    print(f'teacher big2 L{L} computed {time.time()-t0:.0f}s', flush=True)

splits = data[0]['split']
tr_rows = torch.nonzero(torch.from_numpy(splits=='train')).squeeze(1)
va_rows = torch.nonzero(torch.from_numpy(splits=='val')).squeeze(1)
print(f'train {len(tr_rows)} val {len(va_rows)} — bigdata2 scaling experiment', flush=True)

# train bank16 fixed config — mirror rollout_train.py exactly
students = {}
for L in RL.LAYERS:
    b16w = torch.load(f'{RL.PILOT}/layer{L}_experts.pt', map_location='cpu', weights_only=False)
    Ids = data[L]['I']
    tr_mask = torch.nonzero(torch.from_numpy(data[L]['split']=='train')).squeeze(1)
    Idtr = Ids[tr_mask]
    cnt = torch.zeros(256)
    for e in range(256): cnt[e] = (Idtr==e).sum()
    top = torch.topk(cnt, 16).indices
    init = dict(gate=b16w['gate'][top].float(), up=b16w['up'][top].float(), down=b16w['down'][top].float())
    students[L] = RL.BankStudent(B=16, k=4, r=16, init_experts=init).to(dev)
    del b16w

torch.manual_seed(42)
params = [p for L in RL.LAYERS for p in students[L].parameters()]
opt = torch.optim.Adam(params, lr=3e-4)

def evalset(rows):
    with torch.no_grad():
        rl, acc = RL.rollout_chain(students, data, Touts, rows, teacher_forced=False)
        per_layer = {}
        for L in RL.LAYERS:
            dd = rl[L]['delta']; t = rl[L]['t_out']
            per_layer[L] = (dd.pow(2).sum(1).mean() / t.pow(2).sum(1).mean()).item()
        tsum = sum(Touts[L][rows].to(dev).pow(2).sum(1).mean() for L in RL.LAYERS)
        chain = (acc.pow(2).sum(1).mean() / tsum).item()
    return per_layer, chain

bs = 1024
nsteps = 3000
log = []
for step in range(nsteps):
    idx = tr_rows[torch.randint(0, len(tr_rows), (bs,))]
    rl, acc = RL.rollout_chain(students, data, Touts, idx, teacher_forced=False)
    tsum = sum(Touts[L][idx].to(dev).pow(2).sum(1).mean() for L in RL.LAYERS)
    loss = acc.pow(2).sum(1).mean() / tsum
    loss = loss + 0.2 * sum(rl[L]['delta'].pow(2).sum(1).mean() / rl[L]['t_out'].pow(2).mean() for L in RL.LAYERS)
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 500 == 0 or step == nsteps-1:
        pl, chain = evalset(va_rows)
        print(f'step {step} loss {loss.item():.4f} val chain relL2^2 {chain:.4f} perlayer {pl}', flush=True)
        log.append(dict(step=step, loss=loss.item(), val_chain=chain, per_layer={str(k):v for k,v in pl.items()}))

pl, chain = evalset(va_rows)
pltr, chaintr = evalset(tr_rows[:4096])
result = dict(arch='bank16', mode='rollout_bigdata2_fixed', final_val_chain=chain,
              final_val_perlayer={str(k):v for k,v in pl.items()}, train_chain=chaintr,
              train_rows=len(tr_rows), val_rows=len(va_rows), bigdocs=bigdocs,
              log=log, walltime=time.time()-t0)
json.dump(result, open('/home/ubuntu/work/devin2/rollout_bigdata2_result.json','w'), indent=1)
torch.save({L: students[L].state_dict() for L in RL.LAYERS}, '/home/ubuntu/work/devin2/rollout_bank16_bigdata2.weights.pt')
print('BIGDATA2-DONE', flush=True)
