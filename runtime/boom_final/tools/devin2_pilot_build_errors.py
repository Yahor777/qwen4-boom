#!/usr/bin/env python3
"""Devin2 controlled compression pilot — stage 1: per-layer exact quantization + error caches.

For one layer: load expert bundle, quantize q2_K/q3_K/q4_K exact ggml (no imatrix),
compute per-expert yt/yq outputs on captured routed rows, store memmaps + meta.
Correct mixture weights: softmax over dumped runtime logits, normalized over top8 (norm_w).
"""
import sys, os, json, subprocess, time, concurrent.futures
import numpy as np, torch
torch.set_num_threads(16)
from devin2_parse_capture import parse_xfile, parse_tfile_float32

WORK = '/home/ubuntu/work/devin2'
CAP = f'{WORK}/capture'
PILOT = f'{WORK}/pilot'
TOOL = f'{WORK}/quant_roundtrip_tool'

def load_layer_rows(layer):
    """aggregate capture rows across docs: returns x[N,2048] f32, ids[N,8], logits[N,256], docidx[N], doclist"""
    Xs, Is, Ls, Ds, docs = [], [], [], [], []
    for di, ddir in enumerate(sorted(os.listdir(CAP))):
        p = f'{CAP}/{ddir}'
        if not os.path.exists(f'{p}/done'): continue
        xf = f'{p}/x_blk_{layer}_ffn_gate_exps_weight.bin'
        if not os.path.exists(xf): continue
        recs = parse_xfile(xf)
        X = np.concatenate([np.array(r[0], dtype=np.float32) for r in recs], 0)
        I = np.concatenate([np.array(r[1], dtype=np.int32) for r in recs], 0)
        lg = parse_tfile_float32(f'{p}/t_ffn_moe_logits-{layer}.bin')
        L = np.concatenate([arr for _, _, _, arr in lg], 0)
        if len(X) != len(L) or len(I) != len(X):
            raise ValueError(f'capture row mismatch in {p} layer {layer}: x={len(X)} ids={len(I)} logits={len(L)}')
        n = len(X)
        Xs.append(X); Is.append(I); Ls.append(L)
        Ds.append(np.full(n, di, dtype=np.int32))
        docs.append(ddir)
    return (np.concatenate(Xs,0), np.concatenate(Is,0), np.concatenate(Ls,0),
            np.concatenate(Ds,0), docs)

def quantize_all(layer):
    """exact ggml quantize all expert projections; returns dict recipe->kind->(memmap dequant path, packed bytes per expert)"""
    D = f'{PILOT}/l{layer}'
    os.makedirs(D, exist_ok=True)
    b = torch.load(f'{PILOT}/layer{layer}_experts.pt', map_location='cpu', weights_only=False)
    shapes = {'gate': (256,512,2048), 'up': (256,512,2048), 'down': (256,2048,512)}
    jobs = []
    for kind, sh in shapes.items():
        inp = f'{D}/{kind}_all.f32'
        if not os.path.exists(inp):
            w = b[kind].float().numpy().astype(np.float32)
            w.tofile(inp)
        for typ in ['q2_K','q3_K','q4_K']:
            packed = f'{D}/{kind}_{typ}.packed'
            deq = f'{D}/{kind}_{typ}.dequant.f32'
            if os.path.exists(deq) and os.path.getsize(deq) == 256*sh[1]*sh[2]*4: continue
            jobs.append((typ, kind, 256*sh[1], sh[2], inp, packed, deq))
    def run(j):
        typ, kind, nr, nc, inp, packed, deq = j
        r = subprocess.run([TOOL, typ, str(nr), str(nc), inp, packed, deq], capture_output=True, text=True)
        return (typ, kind, r.returncode)
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
        for z in ex.map(run, jobs):
            if z[2] != 0: print('FAIL', z, flush=True)
    print('quant done', flush=True)
    out = {}
    for typ in ['q2_K','q3_K','q4_K']:
        out[typ] = {}
        for kind, sh in shapes.items():
            nbytes = os.path.getsize(f'{D}/{kind}_{typ}.packed')
            out[typ][kind] = {'deq': f'{D}/{kind}_{typ}.dequant.f32', 'shape': sh,
                              'packed_bytes_per_expert': nbytes//256}
    return out

def build_errors(layer):
    t0 = time.time()
    X, I, L, D, docs = load_layer_rows(layer)
    nrows = X.shape[0]
    print(f'layer{layer}: rows {nrows} docs {len(docs)}', flush=True)
    b = torch.load(f'{PILOT}/layer{layer}_experts.pt', map_location='cpu', weights_only=False)
    q = quantize_all(layer)
    # mixture weights from runtime logits: softmax then top8 renorm (norm_w semantics)
    Lt = torch.from_numpy(L)
    probs = torch.softmax(Lt.float(), dim=1)  # [N,256]
    It = torch.from_numpy(I.astype(np.int64))
    p8 = torch.gather(probs, 1, It)  # [N,8]
    w8 = p8 / p8.sum(dim=1, keepdim=True)
    # sanity: uniform weights error later
    Xt = torch.from_numpy(X)
    nassign = nrows*8
    D_ = f'{PILOT}/l{layer}'
    # per-assignment delta errors for recipes relative to true; and per-row true mixture/residual
    res = {typ: torch.zeros(nrows, 2048) for typ in ['q2_K','q3_K','q4_K']}
    true_y = torch.zeros(nrows, 2048)
    # per-expert assignment index for fast marginal evaluation
    locs = {}
    for e in range(256):
        pos = (It == e).nonzero(as_tuple=False)
        locs[e] = (pos[:,0].numpy().astype(np.int64), pos[:,1].numpy().astype(np.int64))
    # dequant memmaps
    dq = {}
    for typ in ['q2_K','q3_K','q4_K']:
        dq[typ] = {}
        for kind in ['gate','up','down']:
            sh = q[typ][kind]['shape']
            dq[typ][kind] = np.memmap(q[typ][kind]['deq'], dtype=np.float32, mode='r', shape=sh)
    Eg = b['gate'].float(); Eu = b['up'].float(); Ed = b['down'].float()
    # storage for per-assignment recipe deltas relative to q3: [nassign,2048] memmap
    delta_paths = {'q4_K': f'{D_}/delta_q4.bin', 'q2_K': f'{D_}/delta_q2.bin'}
    for p in delta_paths.values():
        if not os.path.exists(p) or os.path.getsize(p) != nassign*2048*4:
            with open(p,'wb') as f: f.truncate(nassign*2048*4)
    Dmem = {k: np.memmap(v, dtype=np.float32, mode='r+', shape=(nassign,2048)) for k,v in delta_paths.items()}
    stats = []
    for e in range(256):
        rr, pp = locs[e]
        if len(rr) == 0:
            stats.append({'e': e, 'assignments': 0}); continue
        rows = torch.from_numpy(rr)
        xs = Xt[rows]
        w = w8[rows, torch.from_numpy(pp)].float().unsqueeze(1)  # [A,1] normalized weights
        def ev(wg, wu, wd):
            g = xs @ wg.T; u = xs @ wu.T
            return torch.nn.functional.silu(g) * u @ wd.T
        yt = ev(Eg[e], Eu[e], Ed[e])
        yq = {}
        for typ in ['q2_K','q3_K','q4_K']:
            yq[typ] = ev(torch.from_numpy(np.array(dq[typ]['gate'][e])),
                         torch.from_numpy(np.array(dq[typ]['up'][e])),
                         torch.from_numpy(np.array(dq[typ]['down'][e])))
        true_y.index_add_(0, rows, w*yt)
        aidx = rr*8 + pp
        for typ in ['q2_K','q3_K','q4_K']:
            res[typ].index_add_(0, rows, w*(yq[typ]-yt))
        for typ in ['q4_K','q2_K']:
            Dmem[typ][aidx] = (w*(yq[typ]-yq['q3_K'])).numpy().astype(np.float32)
        # per-expert independent train losses (unnormalized sums; split applied later)
        st = {'e': e, 'assignments': int(len(rr))}
        for typ in ['q2_K','q3_K','q4_K']:
            st['loss_'+typ] = float((((w*(yq[typ]-yt))**2).sum()).item())
        st['mass'] = float(w.sum().item())
        stats.append(st)
        if e % 64 == 0: print('expert', e, 'sec', round(time.time()-t0,1), flush=True)
    for dm in Dmem.values(): dm.flush()
    torch.save({'true_y': true_y, 'res_q3': res['q3_K'], 'res_q2': res['q2_K'], 'res_q4': res['q4_K'],
                'locs': locs, 'stats': stats, 'docs': docs, 'docidx': D, 'w8': w8, 'ids': I},
               f'{D_}/core_cache.pt')
    meta = {'layer': layer, 'rows': nrows, 'docs': docs,
            'bytes_per_expert': {typ: sum(q[typ][k]['packed_bytes_per_expert'] for k in q[typ]) for typ in q}}
    json.dump(meta, open(f'{D_}/errorcache_meta.json','w'), indent=1)
    print('layer done', layer, 'sec', round(time.time()-t0,1), flush=True)

if __name__ == '__main__':
    build_errors(int(sys.argv[1]))
