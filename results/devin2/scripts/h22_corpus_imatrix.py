# H22: tensor-level (production-faithful) activation imatrix from real captures
# compare: domain-matched train corpus vs no-imatrix vs production dequant reference
# quantize whole-tensor [256*out, in] with iq3_s gate/up + q4_K down — production dtype+layout faithful
import sys, os, json, time, subprocess
import numpy as np, torch
sys.path.insert(0, '/home/ubuntu/work/devin2')
import pilot_build_errors
pilot_build_errors.CAP = '/home/ubuntu/work/devin2/capture'
from pilot_build_errors import load_layer_rows
torch.set_num_threads(16)
layer = 10
t0 = time.time()
TOOL = '/home/ubuntu/work/devin2/quant_roundtrip_tool'
D = f'/home/ubuntu/work/devin2/pilot/l{layer}'
OUT = f'{D}/h22'
os.makedirs(OUT, exist_ok=True)
X, I, L, Dd, docs = load_layer_rows(layer)
tm = {d['id']: d for d in json.load(open('/home/ubuntu/work/devin2/corpus/TRUNC_MANIFEST.json'))}
split_of = {i: tm[d]['split'] for i, d in enumerate(docs)}
dom_of = {i: tm[d].get('domain','?') for i, d in enumerate(docs)}
sarr = np.array([split_of[i] for i in Dd], dtype=object)
darr = np.array([dom_of[i] for i in Dd], dtype=object)
Xt = torch.from_numpy(X)
It = torch.from_numpy(I.astype(np.int64))
b = torch.load(f'/home/ubuntu/work/devin2/pilot/layer{layer}_experts.pt', map_location='cpu', weights_only=False)
shapes = {'gate': (512, 2048), 'up': (512, 2048), 'down': (2048, 512)}
types = {'gate': 'iq3_s', 'up': 'iq3_s', 'down': 'q4_K'}
# tensor-level importance: mean x^2 over train rows (all rows pass tensor input distribution)
# need h intermediate for down-proj: compute per-row h for routed experts — expensive across all experts; approximate via routed slots only
trmask = torch.from_numpy(sarr == 'train')
tridx = torch.nonzero(trmask).squeeze(1)
print('train rows', len(tridx), flush=True)
xs_all = Xt[tridx].float()
imp_x = (xs_all*xs_all).mean(0)  # [2048] tensor-level for gate/up
# down-proj importance: activation h distribution — accumulate over a sample of routed occurrences per expert
hacc = torch.zeros(512); cnt = 0
for e in range(0, 256, 4):  # sample every 4th expert for speed
    pos = (It == e).nonzero(as_tuple=False)
    rr = pos[:,0]
    rrtr = rr[trmask[rr]]
    if len(rrtr) == 0: continue
    rrtr = rrtr[:500]
    xs = Xt[rrtr].float()
    with torch.no_grad():
        g = xs @ b['gate'][e].float().T; u = xs @ b['up'][e].float().T
        h = torch.nn.functional.silu(g)*u
    hacc += (h*h).sum(0); cnt += h.shape[0]
imp_h = hacc/max(cnt,1)
imp_xn = imp_x / imp_x.mean()
imp_hn = imp_h / imp_h.mean()
# variant domains: english-only train rows as mismatched-ish narrow control
enmask = torch.from_numpy((sarr == 'train') & (darr == 'english'))
enidx = torch.nonzero(enmask).squeeze(1)
imp_x_en = (Xt[enidx].float()**2).mean(0) if len(enidx)>100 else imp_x
imp_x_en = imp_x_en / imp_x_en.mean()
print('importance built', flush=True)
# write fp32 whole-tensor matrices and quantize
jobs = []
for kind,(nr,nc) in shapes.items():
    wall = torch.cat([b[kind][e].float() for e in range(256)], 0).numpy().astype(np.float32)  # [256*nr, nc]
    wpath = f'{OUT}/{kind}_all.f32'
    wall.tofile(wpath)
    for tag, imp in [('matched', imp_xn if kind!='down' else imp_hn), ('english', imp_x_en if kind!='down' else imp_hn), ('none', None)]:
        ipath = f'{OUT}/imp_{tag}_{kind}.f32' if imp is not None else None
        if imp is not None:
            imp.numpy().astype(np.float32).tofile(ipath)
        pk = f'{OUT}/{kind}_{tag}.packed'
        dq = f'{OUT}/{kind}_{tag}.dequant.f32'
        cmd = [TOOL, types[kind], str(256*nr), str(nc), wpath, pk, dq]
        if ipath: cmd.append(ipath)
        jobs.append((kind, tag, cmd))
print('jobs', len(jobs), flush=True)
def run(j):
    kind, tag, cmd = j
    if os.path.exists(j[2][5]) and os.path.getsize(j[2][5]) == 256*shapes[j[0]][0]*shapes[j[0]][1]*4: return 0
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        print('FAIL', kind, tag, r.stderr[-150:], flush=True)
        return 1
    return 0
import concurrent.futures
with concurrent.futures.ThreadPoolExecutor(max_workers=9) as ex:
    rcs = list(ex.map(run, jobs))
print('quant done fails', sum(rcs), round(time.time()-t0), flush=True)
led = {}
for kind,(nr,nc) in shapes.items():
    for tag in ['matched','english','none']:
        pk = f'{OUT}/{kind}_{tag}.packed'
        if os.path.exists(pk):
            led[f'{kind}_{tag}'] = os.path.getsize(pk)
json.dump({'packed_bytes': led, 'fails': sum(rcs)}, open(f'{OUT}/status.json','w'), indent=1)
print('bytes sample', led, flush=True)
print('DONE-QUANT')
