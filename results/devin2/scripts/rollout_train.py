"""Rollout training driver. Usage: python3 rollout_train.py <arch> <control_mode>
arch: bank16 | dense2048
control_mode: rollout | teacherforced | randominit (bank only) | frozenrouter (bank only)
"""
import torch, numpy as np, json, sys, time
sys.path.insert(0, '/home/ubuntu/work/devin2')
import rollout_lib as RL

arch = sys.argv[1] if len(sys.argv)>1 else 'bank16'
mode = sys.argv[2] if len(sys.argv)>2 else 'rollout'
t0 = time.time()
dev = 'cuda'

data, docs = RL.load_all()
Touts = {}
for L in RL.LAYERS:
    Touts[L] = RL.teacher_outputs(L, data)
    print(f'teacher out L{L} ready {time.time()-t0:.0f}s', flush=True)

# split rows
splits = data[0]['split']
tr_rows = torch.nonzero(torch.from_numpy(splits=='train')).squeeze(1)
va_rows = torch.nonzero(torch.from_numpy(splits=='val')).squeeze(1)
print(f'train {len(tr_rows)} val {len(va_rows)}', flush=True)

# build students
def build_bank(freqinit=True):
    students = {}
    for L in RL.LAYERS:
        init = None
        if freqinit:
            # frequency init: top-16 frequency experts from routing stream counts
            b16 = torch.load(f'{RL.PILOT}/layer{L}_experts.pt', map_location='cpu', weights_only=False)
            Ids = data[L]['I']
            cnt = torch.zeros(256)
            for e in range(256): cnt[e] = (Ids==e).sum()
            top = torch.topk(cnt, 16).indices
            init = dict(gate=b16['gate'][top].float(), up=b16['up'][top].float(), down=b16['down'][top].float())
        students[L] = RL.BankStudent(B=16, k=4, r=16, init_experts=init).to(dev)
    return students

if arch == 'bank16':
    students = build_bank(freqinit=(mode != 'randominit'))
elif arch in ('dense2048','dense8192','dense4096'):
    students = {L: RL.DenseStudent(W=int(arch[5:])).to(dev) for L in RL.LAYERS}
else:
    raise SystemExit('unknown arch')

if mode == 'frozenrouter':
    for L in RL.LAYERS:
        students[L].router.weight.requires_grad_(False)
        students[L].router.bias.requires_grad_(False)

params = [p for L in RL.LAYERS for p in students[L].parameters()]
opt = torch.optim.Adam(params, lr=3e-4)
tf = (mode == 'teacherforced')

def evalset(rows):
    with torch.no_grad():
        rl, acc = RL.rollout_chain(students, data, Touts, rows, teacher_forced=False)
        per_layer = {}
        for L in RL.LAYERS:
            d = rl[L]['delta']; t = rl[L]['t_out']
            per_layer[L] = (d.pow(2).sum(1).mean() / t.pow(2).sum(1).mean()).item()
        # chain end error: total accumulated delta vs sum of teacher outs norm
        tsum = sum(Touts[L][rows].to(dev).pow(2).sum(1).mean() for L in RL.LAYERS)
        chain = (acc.pow(2).sum(1).mean() / tsum).item()
    return per_layer, chain

bs = 1024
nsteps = 3000
log = []
for step in range(nsteps):
    idx = tr_rows[torch.randint(0, len(tr_rows), (bs,))]
    rl, acc = RL.rollout_chain(students, data, Touts, idx, teacher_forced=tf)
    if tf:
        loss = sum(rl[L]['delta'].pow(2).sum(1).mean() / rl[L]['t_out'].pow(2).sum(1).mean() for L in RL.LAYERS)
    else:
        tsum = sum(Touts[L][idx].to(dev).pow(2).sum(1).mean() for L in RL.LAYERS)
        loss = acc.pow(2).sum(1).mean() / tsum
        # auxiliary per-layer anchoring (small weight) to prevent degenerate cancellation
        loss = loss + 0.2 * sum(rl[L]['delta'].pow(2).sum(1).mean() / rl[L]['t_out'].pow(2).mean() for L in RL.LAYERS)
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 500 == 0 or step == nsteps-1:
        pl, chain = evalset(va_rows[:2048])
        print(f'step {step} loss {loss.item():.4f} val chain relL2^2 {chain:.4f} perlayer {pl}', flush=True)
        log.append(dict(step=step, loss=loss.item(), val_chain=chain, per_layer={str(k):v for k,v in pl.items()}))

pl, chain = evalset(va_rows)
pltr, chaintr = evalset(tr_rows[:4096])
result = dict(arch=arch, mode=mode, final_val_chain=chain, final_val_perlayer={str(k):v for k,v in pl.items()},
              train_chain=chaintr, log=log, walltime=time.time()-t0)
out = f'/home/ubuntu/work/devin2/rollout_{arch}_{mode}.json'
json.dump(result, open(out,'w'), indent=1)
torch.save({L: students[L].state_dict() for L in RL.LAYERS}, f'/home/ubuntu/work/devin2/rollout_{arch}_{mode}.weights.pt')
print('SAVED', out, flush=True)
