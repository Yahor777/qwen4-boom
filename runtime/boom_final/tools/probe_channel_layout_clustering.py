#!/usr/bin/env python3
"""Measure whether coactivation-aware channel permutation compacts dynamic selections."""
import json
from pathlib import Path
import torch,numpy as np
from scipy.cluster.hierarchy import linkage,leaves_list
from scipy.spatial.distance import squareform
b=torch.load('/home/ubuntu/models/layer10_dynamic_t4_bundle_r8192.pt',map_location='cpu',weights_only=False)
nrows=4096;nexperts=32;x=b['x'][:nrows].float();ids=b['ids'][:nrows];router=b['router'].float();probs=torch.softmax(x@router.T,1);sel=torch.gather(probs,1,ids);sel=sel/sel.sum(1,keepdim=True).clamp_min(1e-30)
mass=torch.zeros(256)
for e in range(256):
 m=ids==e
 if m.any():mass[e]=sel[m].sum()
used=[int(z) for z in torch.argsort(mass,descending=True) if mass[int(z)]>0 and f'{int(z)}_gate' in b['experts']][:nexperts]
res={'schema':'qwen4boom.channel-layout-clustering.v1','status':'OFFLINE_LAYOUT_DIAGNOSTIC_NOT_RUNTIME_OR_QUALITY_PROOF','rows':nrows,'experts':len(used),'results':{}}
for k in [64,128,256]:
 rows=[]
 for e in used:
  g=b['experts'][f'{e}_gate'].float();u=b['experts'][f'{e}_up'].float();d=b['experts'][f'{e}_down'].float();col=(d*d).mean(0);pos=(ids==e).any(1).nonzero().reshape(-1)
  if len(pos)<16:continue
  xx=x[pos];h=torch.nn.functional.silu(xx@g.T)*(xx@u.T);score=(h*h)*col.unsqueeze(0);top=torch.argsort(score,descending=True,dim=1)[:,:k]
  bits=torch.zeros((len(pos),512));bits.scatter_(1,top,1.0)
  freq=bits.mean(0);freqord=torch.argsort(freq,descending=True).numpy()
  corr=np.corrcoef(bits.numpy().T);corr=np.nan_to_num(corr,nan=0.0);dist=np.clip(1-corr,0,2)
  try:
   z=linkage(squareform(dist,checks=False),method='average');cluord=leaves_list(z)
  except Exception:cluord=freqord
  orders={'natural':np.arange(512,dtype=np.int64),'frequency':np.asarray(freqord,dtype=np.int64),'coactivation':np.asarray(cluord,dtype=np.int64)}
  row={'positions':len(pos)}
  for name,order in orders.items():
   inv=np.empty(512,dtype=np.int64);inv[order]=np.arange(512)
   vals={}
   for bs in [8,16,32]:
    ratios=[];blocks=[]
    for r in range(len(pos)):
     loc=np.sort(inv[top[r].numpy()]);touched=np.unique(loc//bs);ratios.append(len(touched)*bs/k);blocks.append(len(touched))
    vals[f'b{bs}']={'overfetch_ratio':float(np.mean(ratios)),'touched_blocks':float(np.mean(blocks))}
   row[name]=vals
  rows.append(row)
 agg={}
 for name in ['natural','frequency','coactivation']:
  agg[name]={}
  for bs in [8,16,32]:
   agg[name][f'b{bs}']={'overfetch_ratio':float(np.mean([r[name][f'b{bs}']['overfetch_ratio'] for r in rows])),'touched_blocks':float(np.mean([r[name][f'b{bs}']['touched_blocks'] for r in rows]))}
 res['results'][f'k{k}']=agg
 print(k,json.dumps(agg),flush=True)
Path('/home/ubuntu/models/channel_layout_clustering_l10.json').write_text(json.dumps(res,indent=2)+'\n')
