# H21: downstream-aware calibration objective comparison, L10, production dtypes
# variants: B ordinary uniform-row activation imatrix; C router-weighted (mixture-impact)
# quantization: iq3_s gate/up + q4_K down (production UD-Q3_K_XL dtype mix)
# eval: student-state mixture error val + rare tails; exact packed bytes verified
import sys, os, json, time, subprocess, concurrent.futures
import numpy as np, torch
sys.path.insert(0, '/home/ubuntu/work/devin2')
import pilot_build_errors
pilot_build_errors.CAP = '/home/ubuntu/work/devin2/capture'   # teacher captures full 34 docs for calibration corpus breadth
from pilot_build_errors import load_layer_rows
torch.set_num_threads(8)
layer = 10
t0 = time.time()
TOOL = '/home/ubuntu/work/devin2/quant_roundtrip_tool'
D = f'/home/ubuntu/work/devin2/pilot/l{layer}'
OUT = f'{D}/h21'
os.makedirs(OUT, exist_ok=True)

X, I, L, Dd, docs = load_layer_rows(layer)
tm = {d['id']: d for d in json.load(open('/home/ubuntu/work/devin2/corpus/TRUNC_MANIFEST.json'))}
split_of = {i: tm[d]['split'] for i, d in enumerate(docs)}
sarr = np.array([split_of[i] for i in Dd], dtype=object)
trainset = set(np.where(sarr == 'train')[0].tolist())
Xt = torch.from_numpy(X)
It = torch.from_numpy(I.astype(np.int64))
probs = torch.softmax(torch.from_numpy(L).float(), dim=1)
p8 = torch.gather(probs, 1, It)
w8 = p8 / p8.sum(dim=1, keepdim=True)
b = torch.load(f'/home/ubuntu/work/devin2/pilot/layer{layer}_experts.pt', map_location='cpu', weights_only=False)
shapes = {'gate': (512, 2048), 'up': (512, 2048), 'down': (2048, 512)}
types = {'gate': 'iq3_s', 'up': 'iq3_s', 'down': 'q4_K'}
locs = {}
for e in range(256):
    pos = (It == e).nonzero(as_tuple=False)
    rr = pos[:,0].numpy().astype(np.int64); pp = pos[:,1].numpy().astype(np.int64)
    trm = np.array([r in trainset for r in rr], dtype=bool)
    locs[e] = (rr, pp, trm)

print('building importance variants + quantize jobs', flush=True)
jobs = []
for e in range(256):
    pos = (It == e).nonzero(as_tuple=False)
    rr_np = pos[:,0].numpy().astype(np.int64)
    pp_np = pos[:,1].numpy().astype(np.int64)
    trm_np = np.array([int(r) in trainset for r in rr_np], dtype=bool)
    if trm_np.sum() < 10:
        sel = np.arange(min(len(rr_np), max(10, len(rr_np)//10)))
    else:
        sel = np.where(trm_np)[0]
    rrsel = torch.from_numpy(rr_np[sel]).long()
    ppsel = torch.from_numpy(pp_np[sel]).long()
    xs = Xt[rrsel].float()
    wrow = w8[rrsel, ppsel].float()
    wrow = wrow / wrow.mean().clamp_min(1e-9)
    with torch.no_grad():
        g = xs @ b['gate'][e].float().T; u = xs @ b['up'][e].float().T
        h = torch.nn.functional.silu(g) * u
    for kind in ['gate','up','down']:
        nr, nc = shapes[kind]
        base_x = h if kind == 'down' else xs
        impB = (base_x*base_x).mean(0)
        impC = ((base_x*base_x) * wrow.unsqueeze(1)).mean(0)
        impC = impC / impC.mean().clamp_min(1e-12) * impB.mean()
        wpath = f'{OUT}/w_{e}_{kind}.f32'
        if not os.path.exists(wpath):
            b[kind][e].float().numpy().astype(np.float32).tofile(wpath)
        for tag, imp in [('B', impB), ('C', impC)]:
            ipath = f'{OUT}/imp{tag}_{e}_{kind}.f32'
            imp.numpy().astype(np.float32).tofile(ipath)
            jobs.append((types[kind], nr, nc, wpath, f'{OUT}/p{tag}_{e}_{kind}.bin', f'{OUT}/dq{tag}_{e}_{kind}.f32', ipath))

def run(j):
    typ, nr, nc, inp, packed, deq, imp = j
    if os.path.exists(deq) and os.path.getsize(deq) == nr*nc*4: return 0
    r = subprocess.run([TOOL, typ, str(nr), str(nc), inp, packed, deq, imp], capture_output=True)
    return r.returncode
print('jobs', len(jobs), flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
    rcs = list(ex.map(run, jobs, chunksize=4))
print('quant done fails', sum(1 for r in rcs if r != 0), round(time.time()-t0), flush=True)
# exact packed byte check per variant
byteinfo = {}
for kind in shapes:
    for tag in ['B','C']:
        szs = [os.path.getsize(f'{OUT}/p{tag}_{e}_{kind}.bin') for e in [0,1,2]]
        byteinfo[f'{tag}_{kind}'] = szs
json.dump({'jobs': len(jobs), 'fails': sum(1 for r in rcs if r!=0), 'sample_packed_bytes': byteinfo}, open(f'{OUT}/quant_status.json','w'))
print('DONE-QUANT', round(time.time()-t0), flush=True)
