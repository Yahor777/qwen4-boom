# deployable mixed-type packing prototype, one layer (L10):
# grouped hot/cold tensor sets + expert offset/type directory + permutation table
# exact dequant roundtrip control vs reference caches + exact byte ledger
import numpy as np, torch, json, subprocess, os, hashlib, time
t0 = time.time()
L = 10
D = f'/home/ubuntu/work/devin2/pilot/l{L}'
OUT = '/home/ubuntu/work/devin2/packed_proto'
os.makedirs(OUT, exist_ok=True)
TOOL = '/home/ubuntu/work/devin2/quant_roundtrip_tool'
shapes = {'gate': (256,512,2048), 'up': (256,512,2048), 'down': (256,2048,512)}

# frequency order from teacher captures (reuse computed freq: recompute quickly here)
import sys
sys.path.insert(0, '/home/ubuntu/work/devin2')
import pilot_build_errors
from pilot_build_errors import load_layer_rows
X, I, Lg, Dd, docs = load_layer_rows(L)
freq = np.zeros(256, dtype=np.int64)
u, c = np.unique(I, return_counts=True)
freq[u.astype(int)] = c
order = np.argsort(-freq)  # hottest first
NHOT = 128
hot = order[:NHOT]; cold = order[NHOT:]
# permutation table: new grouped index -> original expert id
perm = np.concatenate([hot, cold]).astype(np.int32)
inv_perm = np.argsort(perm).astype(np.int32)

b = torch.load(f'/home/ubuntu/work/devin2/pilot/layer{L}_experts.pt', map_location='cpu', weights_only=False)
ledger = {'layer': L, 'nhot': NHOT, 'hot_recipe': 'q4_K', 'cold_recipe': 'q2_K', 'tensors': {}, 'perm_sha256': hashlib.sha256(perm.tobytes()).hexdigest()}
np.save(f'{OUT}/expert_perm_l{L}.npy', perm)
report = {'roundtrip': {}, 'ledger': ledger}

for kind, sh in shapes.items():
    w = b[kind].float().numpy()  # [256, out, in]
    # build grouped fp32: hot group rows = all rows of hot experts, then cold
    nrows_per_exp, ncols = sh[1], sh[2]
    hot_w = np.concatenate([w[e] for e in hot], 0).astype(np.float32)   # [NHOT*out, in]
    cold_w = np.concatenate([w[e] for e in cold], 0).astype(np.float32)
    hot_w.tofile(f'{OUT}/{kind}_hot.f32'); cold_w.tofile(f'{OUT}/{kind}_cold.f32')
    for grp, grp_w, rec in [('hot', hot_w, 'q4_K'), ('cold', cold_w, 'q2_K')]:
        nr = grp_w.shape[0]
        inp = f'{OUT}/{kind}_{grp}.f32'
        pk = f'{OUT}/{kind}_{grp}.{rec}.packed'
        dq = f'{OUT}/{kind}_{grp}.{rec}.dequant.f32'
        r = subprocess.run([TOOL, rec, str(nr), str(ncols), inp, pk, dq], capture_output=True)
        if r.returncode != 0:
            print('FAIL', kind, grp, r.stderr[-200:]); raise SystemExit(1)
        # roundtrip control: compare dequant against reference cache slices
        ref = np.fromfile(f'{D}/{kind}_{rec}.dequant.f32', dtype=np.float32).reshape(shapes[kind])
        mine = np.fromfile(dq, dtype=np.float32).reshape(NHOT if grp=='hot' else 256-NHOT, nrows_per_exp, ncols)
        experts = hot if grp == 'hot' else cold
        maxdiff = 0.0
        for gi, e in enumerate(experts[:8]):  # check first 8 experts per group for speed
            d = np.abs(mine[gi] - ref[e]).max()
            maxdiff = max(maxdiff, float(d))
        report['roundtrip'][f'{kind}_{grp}'] = dict(max_abs_diff_vs_reference= maxdiff, experts_checked=8)
        ledger['tensors'][f'{kind}_{grp}'] = dict(recipe=rec, rows=int(nr), cols=int(ncols),
            packed_bytes=os.path.getsize(pk), sha256=hashlib.sha256(open(pk,'rb').read()).hexdigest()[:16])
    os.remove(f'{OUT}/{kind}_hot.f32'); os.remove(f'{OUT}/{kind}_cold.f32')

# byte ledger totals
tot_pack = sum(t['packed_bytes'] for t in ledger['tensors'].values())
# reference: existing per-recipe uniform pack totals for the layer
ref_uni = {}
for rec in ['q2_K','q3_K','q4_K']:
    ref_uni[rec] = sum(os.path.getsize(f'{D}/{k}_{rec}.packed') for k in shapes)
ledger['mixed_total_packed_bytes'] = tot_pack
ledger['uniform_totals_bytes'] = ref_uni
ledger['ratio_vs_uniform_q3'] = tot_pack / ref_uni['q3_K']
ledger['layout_note'] = 'grouped tensors one dtype each — GGUF-compatible as separate tensors; runtime needs expert-index remap table (perm) + dual-path expert fetch; interface proposal for Devin3/4, no merge performed'
json.dump(report, open(f'{OUT}/PACKED_PROTO_L{L}.json','w'), indent=1)
print(json.dumps(ledger['tensors'], indent=1)[:600])
print('total packed', tot_pack, 'ratio vs uniform q3', round(ledger['ratio_vs_uniform_q3'],4))
print('roundtrip maxdiffs', {k: v['max_abs_diff_vs_reference'] for k,v in report['roundtrip'].items()})
print('DONE', f'{time.time()-t0:.0f}s')
