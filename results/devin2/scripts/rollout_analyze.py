import json, glob, os
rows = []
for f in sorted(glob.glob('rollout_*.json')):
    if 'queue' in f: continue
    d = json.load(open(f))
    best = min(d['log'], key=lambda x: x['val_chain'])
    rows.append(dict(arch=d['arch'], mode=d['mode'],
        final_val=d['final_val_chain'], best_val=best['val_chain'], best_step=best['step'],
        train_chain=d['train_chain'], walltime=int(d['walltime'])))
print(f"{'arch':<10} {'mode':<14} {'final_val':>9} {'best_val':>8} {'@step':>6} {'train':>7}")
for r in rows:
    print(f"{r['arch']:<10} {r['mode']:<14} {r['final_val']:>9.4f} {r['best_val']:>8.4f} {r['best_step']:>6} {r['train_chain']:>7.4f}")
json.dump(rows, open('rollout_summary.json','w'), indent=1)
