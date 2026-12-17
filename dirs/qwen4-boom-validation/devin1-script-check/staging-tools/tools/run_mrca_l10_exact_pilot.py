import torch,numpy as np,os,json,time,random
from pathlib import Path
torch.set_num_threads(16)
D=Path('/home/ubuntu/models/mrca_l10_exact')
B='/home/ubuntu/models/layer10_full256_bundle_r8192.pt'
OUT=D/'mrca_l10_exact_pilot.json'
META=D/'mrca_l10_assignmeta.npz'
t0=time.time()
b=torch.load(B,map_location='cpu',weights_only=False)
x=b['x'].float();ids=b['ids'].long();router=b['router'].float()
nrows=x.shape[0];nassign=nrows*8
probs=torch.softmax(x@router.T,dim=1)
# validate original routes exactly
pred=x@router.T
assert torch.equal(pred.topk(8,dim=1).indices.cpu(),ids.cpu())
E={}
for kind in ['gate','up','down']:E.update(b['experts_'+kind])
# chunk-aware split: 16 contiguous capture chunks of 512 rows; use chunk sets, never optimize val/test
rows_per_chunk=512
chunks=np.arange(nrows)//rows_per_chunk
train_chunks=set(range(0,10));val_chunks=set(range(10,13));test_chunks=set(range(13,16))
split=np.array(['train' if c in train_chunks else 'val' if c in val_chunks else 'test' for c in chunks],dtype=object)
train_rows=np.where(split=='train')[0];val_rows=np.where(split=='val')[0];test_rows=np.where(split=='test')[0]
# shapes
shapes={'gate':(256,512,2048),'up':(256,512,2048),'down':(256,2048,512)}
qs={}
for typ in ['q2_K','q3_K','q4_K']:
 qs[typ]={}
 for kind,sh in shapes.items():
  qs[typ][kind]=np.memmap(D/f'{kind}_{typ}.dequant.f32',dtype=np.float32,mode='r',shape=sh)
# per-expert packed bytes, all 3 projections have exactly 1,048,576 scalar weights
nweights=512*2048+512*2048+2048*512
bytes_per={typ:sum(os.path.getsize(D/f'{kind}_{typ}.packed')//256 for kind in shapes) for typ in ['q2_K','q3_K','q4_K']}
print('bytes_per',bytes_per,flush=True)
# allocate exact marginal delta memmaps: target recipe minus q3 baseline, already multiplied by router prob
delta_paths={'q4_K':D/'delta_q4_minus_q3.f32','q2_K':D/'delta_q2_minus_q3.f32'}
for p in delta_paths.values():
 if not p.exists() or p.stat().st_size != nassign*2048*4:
  with open(p,'wb') as f:f.truncate(nassign*2048*4)
Dmem={k:np.memmap(v,dtype=np.float32,mode='r+',shape=(nassign,2048)) for k,v in delta_paths.items()}
cache_core=D/'core_true_res_q3.npy'
cache_y=D/'core_true_y.npy'
if cache_core.exists() and cache_y.exists() and META.exists():
 res_q3=torch.from_numpy(np.load(cache_core)).float();true_y=torch.from_numpy(np.load(cache_y)).float()
 meta=np.load(META,allow_pickle=True)
 locs=meta['locs'].item();stats=json.loads(str(meta['stats_json']))
 print('loaded cached core',flush=True)
else:
 true_y=torch.zeros(nrows,2048);res_q3=torch.zeros(nrows,2048)
 locs={};stats=[]
 z=np.zeros((1,2048),dtype=np.float32)
 for dm in Dmem.values():dm[:]=0
 for e in range(256):
  pos=(ids==e).nonzero(as_tuple=False)
  rr=pos[:,0].cpu().numpy();pp=pos[:,1].cpu().numpy();aidx=(rr*8+pp).astype(np.int64)
  locs[str(e)]={'rows':rr.astype(np.int32),'pos':pp.astype(np.int8),'aidx':aidx}
  if len(rr)==0:
   stats.append({'e':e,'assignments':0,'train_mass':0.0,'loss3':0.0,'loss4':0.0,'loss2':0.0});continue
  xs=x[pos[:,0]]
  p=probs[pos[:,0],e].float().unsqueeze(1)
  def ev(wg,wu,wd):
   g=xs@wg.T;u=xs@wu.T;h=torch.nn.functional.silu(g)*u
   return h@wd.T
  yt=ev(E[f'{e}_gate'].float(),E[f'{e}_up'].float(),E[f'{e}_down'].float())
  yq={}
  for typ in ['q2_K','q3_K','q4_K']:
   yq[typ]=ev(torch.from_numpy(np.array(qs[typ]['gate'][e])),torch.from_numpy(np.array(qs[typ]['up'][e])),torch.from_numpy(np.array(qs[typ]['down'][e])))
  rows_t=pos[:,0]
  true_y.index_add_(0,rows_t,p*yt)
  err3=p*(yq['q3_K']-yt)
  res_q3.index_add_(0,rows_t,err3)
  for typ in ['q4_K','q2_K']:
   dd=(p*(yq[typ]-yq['q3_K'])).numpy().astype(np.float32)
   Dmem[typ][aidx]=dd
  # independent train-only magnitude losses for ranking, normalized later
  trmask=np.isin(rr,train_rows)
  def msl(y):
   z=(yq[y]-yt)[trmask]
   pw=p[trmask]
   return float((((pw*z)**2).sum()/max(1,int(trmask.sum()))).item())
  stats.append({'e':e,'assignments':int(len(rr)),'train_assignments':int(trmask.sum()),'train_mass':float(probs[pos[:,0],e][torch.from_numpy(trmask)].sum().item()) if trmask.any() else 0.0,'loss3':msl('q3_K'),'loss4':msl('q4_K'),'loss2':msl('q2_K')})
  if e%32==0:print('expert',e,'sec',time.time()-t0,flush=True)
 np.save(cache_core,res_q3.numpy());np.save(cache_y,true_y.numpy())
 stats_json=json.dumps(stats)
 np.savez(META,locs=locs,stats_json=np.array(stats_json))
 for dm in Dmem.values():dm.flush()
 print('core built sec',time.time()-t0,flush=True)
# byte-exact quotas derived from packed sizes
upcost=bytes_per['q4_K']-bytes_per['q3_K'];downsaving=bytes_per['q3_K']-bytes_per['q2_K']
# find small integer exact quota; expected 39 upgrades and 51 downgrades for q4/q3/q2 K sizes
best=None
for nu in range(1,257):
 nd=round(nu*upcost/downsaving)
 if 0<nd<=256:
  err=abs(nu*upcost-nd*downsaving)
  if best is None or err<best[0]:best=(err,nu,nd)
assert best is not None
errq,nup,ndown=best
print('quota exact',nup,ndown,'err',errq,flush=True)
# load deltas into RAM for fast greedy
Dtorch={}
for typ in ['q4_K','q2_K']:
 Dtorch[typ]=torch.from_numpy(np.array(Dmem[typ])).float()
# helpers
def apply_switch(S,e,typ,sign=1.0):
 a=locs[str(e)];rows=torch.from_numpy(a['rows'].astype(np.int64));aidx=torch.from_numpy(a['aidx'].astype(np.int64))
 d=Dtorch[typ][aidx]
 if sign==1.0:S.index_add_(0,rows,d)
 else:S.index_add_(0,rows,-d)
 return d,rows

def marginal(A,e,typ,train_only=True):
 a=locs[str(e)]
 if len(a['rows'])==0:return float('inf')
 rows_np=a['rows'];mask=np.isin(rows_np,train_rows) if train_only else np.ones_like(rows_np,dtype=bool)
 if not mask.any():return float('inf')
 rows=torch.from_numpy(rows_np[mask].astype(np.int64));aidx=torch.from_numpy(a['aidx'][mask].astype(np.int64))
 d=Dtorch[typ][aidx]
 aa=(A[rows]*d).sum().item();nn=(d*d).sum().item()
 return 2*aa+nn

def greedy_select(nselect,typ,base_res,exclude=None,prefer='benefit'):
 exclude=set() if exclude is None else set(exclude)
 S=torch.zeros_like(base_res)
 A=base_res.clone()
 A[[r for r in range(nrows) if split[r]!='train']]=0 # only train objective
 selected=[]
 for step in range(nselect):
  vals=[]
  for e in range(256):
   if e in exclude or e in selected:continue
   if len(locs[str(e)]['rows'])==0:continue
   m=marginal(A,e,typ,True)
   vals.append((m,e))
  if not vals:break
  # benefit: most negative first; damage: least positive first
  vals.sort(key=lambda z:z[0])
  m,e=vals[0]
  d,rows=apply_switch(S,e,typ,1.0)
  # update A only on train rows; nontrain zero remains irrelevant
  A.index_add_(0,rows,d)
  A[[r for r in range(nrows) if split[r]!='train']]=0
  selected.append(e)
  if step%10==0:print('greedy',typ,step,e,m,flush=True)
 return selected,S

def loss_with_S(S,rows):
 R=res_q3+S;Y=true_y
 rr=torch.from_numpy(rows.astype(np.int64))
 num=((R[rr]-torch.zeros_like(R[rr]))**2).sum().item() # R is already residual yhat-y
 den=(Y[rr]**2).sum().item()
 return num/den

def eval_selection(up,down,label):
 S=torch.zeros_like(res_q3)
 for e in up:apply_switch(S,e,'q4_K',1.0)
 for e in down:apply_switch(S,e,'q2_K',1.0)
 return {'label':label,'up':up,'down':down,'train_rel':loss_with_S(S,train_rows),'val_rel':loss_with_S(S,val_rows),'test_rel':loss_with_S(S,test_rows)}
# base losses
zero=torch.zeros_like(res_q3)
base={'train_rel':loss_with_S(zero,train_rows),'val_rel':loss_with_S(zero,val_rows),'test_rel':loss_with_S(zero,test_rows)}
print('base q3',base,flush=True)
# controls
train_mass=[s['train_mass'] for s in stats];train_count=[s.get('train_assignments',0) for s in stats]
# protect rare experts from downgrade: require at least 32 train assignments
eligible_down={e for e,c in enumerate(train_count) if c>=32}
# independent ranking: upgrade largest q3-q4 reduction; downgrade smallest q2-q3 increase among eligible
up_ind=sorted(range(256),key=lambda e:stats[e]['loss3']-stats[e]['loss4'],reverse=True)[:nup]
down_ind=sorted([e for e in range(256) if e in eligible_down],key=lambda e:stats[e]['loss2']-stats[e]['loss3'])[:ndown]
# frequency control: upgrade high mass, downgrade low mass eligible
up_freq=sorted(range(256),key=lambda e:train_mass[e],reverse=True)[:nup]
down_freq=sorted([e for e in range(256) if e in eligible_down],key=lambda e:train_mass[e])[:ndown]
# MRCA sequential exact greedy: select upgrades on train residual, then least-damaging downgrades conditioned on upgraded residual
print('start greedy up',flush=True)
up_mrca,S_up=greedy_select(nup,'q4_K',res_q3,prefer='benefit')
print('start greedy down',flush=True)
# condition baseline residual with upgrades for marginal decisions; selection itself uses q2 deltas
res_after_up=res_q3+S_up
down_mrca,S_down=greedy_select(ndown,'q2_K',res_after_up,exclude=[],prefer='damage')
# evaluate
results=[]
for fn,up,down in [
 ('mrca_exact_greedy',up_mrca,down_mrca),('independent_weighted',up_ind,down_ind),('frequency_control',up_freq,down_freq)]:
 results.append(eval_selection(up,down,fn))
# random controls median of 16
rng=random.Random(391)
randres=[]
eligible_down_list=sorted(eligible_down)
for z in range(16):
 up=rng.sample(range(256),nup);down=rng.sample(eligible_down_list,ndown)
 randres.append(eval_selection(up,down,'random'))
med={k:float(np.median([r[k] for r in randres])) for k in ['train_rel','val_rel','test_rel']}
# overlap diagnostics
res={'schema':'qwen4boom.mrca-l10-exact-packed-pilot.v1','layer':10,'rows':nrows,'split':'contiguous capture chunks: train chunks0-9, val10-12, test13-15; train-only optimization','experts':256,'recipes':{'q2_K':'exact ggml q2_K no imatrix','q3_K':'exact ggml q3_K no imatrix','q4_K':'exact ggml q4_K no imatrix'},'bytes_per_expert':bytes_per,'quota':{'q4_upgrades':nup,'q2_downgrades':ndown,'byte_error':errq},'baseline_uniform_q3':base,'results':results,'random_median':{'label':'random_median_16',**med},'overlap':{'mrca_ind_up':len(set(up_mrca)&set(up_ind)),'mrca_ind_down':len(set(down_mrca)&set(down_ind)),'mrca_freq_up':len(set(up_mrca)&set(up_freq)),'mrca_freq_down':len(set(down_mrca)&set(down_freq))},'selections':{'mrca_up':up_mrca,'mrca_down':down_mrca,'ind_up':up_ind,'ind_down':down_ind,'freq_up':up_freq,'freq_down':down_freq},'elapsed_sec':time.time()-t0,'limitations':['single layer10 only','capture chunks are contiguous text segments, not fully verified independent documents','exact ggml packed recipes but without imatrix in this screen','fixed teacher routes and fixed widths; local mixture objective, not downstream proof','greedy sequential selection is not globally optimal MRCA']}
OUT.write_text(json.dumps(res,indent=2))
print(json.dumps({'base':base,'results':[{k:r[k] for k in ['label','train_rel','val_rel','test_rel']} for r in results],'random':med,'elapsed':time.time()-t0},indent=2),flush=True)
