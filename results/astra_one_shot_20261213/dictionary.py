"""Last-block router-indexed INT4 dictionary. Teacher = TableFree Q3 only."""
import hashlib
import json
import time
from pathlib import Path

import gguf
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path("tf")
VOCAB = 248320
DEVICE = "cuda"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4<<20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(doc, key, width, n):
    p = doc/key
    if p.stat().st_size != n * width * 4:
        raise ValueError(str(p))
    x = np.fromfile(p, "<f4").reshape(n, width)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite "+str(p))
    return torch.from_numpy(x).to(DEVICE)


def routes(logits):
    idx = logits.argsort(descending=True, stable=True)[:, :8]
    values = logits.gather(1, idx).softmax(1)
    return torch.zeros_like(logits).scatter(1, idx, values)


def batch(doc):
    tokens = np.fromfile(doc/"tokens","<i4")
    n = len(tokens)
    if not 1 < n <= 128 or not ((tokens >= 0) & (tokens < VOCAB)).all():
        raise ValueError(doc)
    hidden = read(doc, "hc_combine-39",8192,n).view(n,4,2048)
    ffn = read(doc,"ffn_out-39",2048,n)[:,None,:]
    delta = read(doc,"l_last-39",8192,n).view_as(hidden) - hidden
    # The injection coefficients depend only on the pre-FFN streams.
    inject = (delta*ffn).sum(-1,True)/ffn.square().sum(-1,True)
    torch.testing.assert_close(delta,inject*ffn,rtol=2e-5,atol=3e-5)
    moe = read(doc,"ffn_moe_out-39",2048,n)
    return dict(base=hidden+inject*(ffn-moe[:,None,:]), inject=inject, moe=moe,
                route=routes(read(doc,"ffn_moe_logits-39",256,n)),
                target=read(doc,"logits",VOCAB,n).half())


class Suffix:
    def __init__(self):
        r = gguf.GGUFReader("wolle-one-checkpoint-Q3_K_XL.gguf")
        tensors = {t.name: t for t in r.tensors}

        def load(key):
            t = tensors[key+".weight"]
            return torch.cat([torch.tensor(gguf.dequantize(t.data[i:i+2048], t.tensor_type),
                                           device=DEVICE,dtype=torch.half)
                              for i in range(0, t.data.shape[0],2048)])
        self.norm = load("output_hc_norm").float()
        self.down = load("output_hc_down").float()
        self.up = load("output_hc_up").float()
        self.out = load("output")

    def __call__(self, b, prediction):
        x = b["base"] + b["inject"] * prediction[:,None,:]
        x = (x * torch.rsqrt(x.square().mean(-1, True)+1e-6)).flatten(1) * self.norm
        gate = F.silu((x @ self.down.T)*0.25) @ self.up.T
        norm = (gate.sigmoid()*x).reshape(-1,4,2048).mean(1)
        return (norm.half() @ self.out.T).float()


def kl(target, student):
    ref = target.float().log_softmax(1)
    return (ref.exp() * (ref - student.log_softmax(1))).sum(1)


def pack(name, codes, scales):
    q = (codes.detach().cpu().numpy().astype("i1")+8).astype("u1").ravel()
    payload = (q[::2] | (q[1::2]<<4)).tobytes()+scales.detach().cpu().numpy().astype("<f2").tobytes()
    if len(payload) != 278528:
        raise ValueError("wrong size")
    p = Path(name+".bin")
    p.write_bytes(payload)
    raw = p.read_bytes()
    ints = np.frombuffer(raw, "u1", count=262144)
    recovered = np.stack((ints&15,ints>>4),axis=1).reshape(-1,64).astype("f4")-8
    values = np.frombuffer(raw,"<f2",offset=262144)
    check = torch.tensor(recovered*values[:,None],device=DEVICE)
    torch.testing.assert_close(check, codes*scales.half().float(),rtol=0,atol=0)
    return dict(bytes=len(raw), sha256=digest(p), roundtrip=True)


def train(b, suffix, mode, seed):
    torch.manual_seed(seed)
    # Ridge initializer on training routes only.
    x = b["route"]
    w = torch.linalg.solve(x.T@x + torch.eye(256,device=DEVICE)*0.05, x.T@b["moe"])
    w = w.reshape(-1,64)
    scale = w.abs().amax(1,True).clamp_min(1e-5)/7
    code = (w/scale).round().clamp(-7,7).requires_grad_(mode in ("kl","mse"))
    log_scale = scale.log().requires_grad_()
    params = [dict(params=[log_scale],lr=0.015)]
    if mode == "gumbel":
        # GSQ integer shift relaxation (IST-DASLab/GSQ, 03fc164), adapted
        # to this dictionary, symmetric grid and downstream KL objective.
        shifts = torch.arange(-2,3,device=DEVICE,dtype=w.dtype)
        candidates = code.unsqueeze(-1) + shifts
        invalid = candidates.abs() > 7
        logits = (-0.5*shifts.square()).expand_as(candidates).clone().requires_grad_()
        params.append(dict(params=[logits],lr=0.055))
    elif code.requires_grad:
        params.append(dict(params=[code],lr=0.055))
    opt = torch.optim.Adam(params)
    batches = torch.Generator(device=DEVICE).manual_seed(seed)
    losses = []
    for step in range(160):
        idx = torch.randint(len(x),(48,),device=DEVICE,generator=batches)
        mb = {k:v[idx] for k,v in b.items()}
        opt.zero_grad(set_to_none=True)
        if mode == "gumbel":
            dist = F.gumbel_softmax(logits.masked_fill(invalid,-torch.inf),tau=1-0.9*step/159)
            grid = (dist*candidates).sum(-1)
        else:
            z = code.clamp(-7,7)
            grid = z+(z.round()-z).detach()
        pred = mb["route"] @ (grid*log_scale.exp()).view(256,2048)
        if mode == "mse":
            loss = (pred-mb["moe"]).square().mean()
        else:
            loss = kl(mb["target"],suffix(mb,pred)).mean()
        loss.backward()
        opt.step()
        if step % 40 == 0 or step == 159:
            losses.append(loss.item())
    if mode == "gumbel":
        code = code + shifts[logits.masked_fill(invalid,-torch.inf).argmax(-1)]
    result = pack(f"{mode}_{seed}",code.round().clamp(-7,7),log_scale.exp())
    result["train_loss_steps_0_40_80_120_159"] = losses
    return result


def main():
    start = time.monotonic()
    torch.set_num_threads(4)
    docs = [ROOT/line.split("\t")[0] for line in Path("all.tsv").read_text().splitlines()]
    train_docs = [p for p in docs if p.name.startswith("train_")]
    assert len(set(docs)) == len(docs) == 36 and len(train_docs) == 28
    assert len(set(digest(p/"tokens") for p in docs)) == len(docs)
    suffix = Suffix()
    chunks = [batch(p) for p in train_docs]
    b = {k:torch.cat([c[k] for c in chunks]) for k in chunks[0]}
    del chunks
    control = {k:v[:48] for k,v in b.items()}
    calibration = kl(control["target"],suffix(control,control["moe"])).mean().item()
    print("control",calibration,flush=True)
    if not calibration < 0.02:
        raise ValueError("suffix mismatch")
    result = dict(seed=[42,73,111], training_rows=len(b["base"]), calibration_first48_KL=calibration,
                  boundary="FP16 teacher logits in training, FP32 HC math with half-rounded dequants and FP16 output GEMM. Held evaluation reruns ggml and compares original FP32 logits.", runs={})
    for seed in result["seed"]:
        for mode in ["mse","scale","kl","gumbel"]:
            key = f"{mode}_{seed}"
            result["runs"][key] = train(b,suffix,mode,seed)
            print(key,result["runs"][key],flush=True)
    zero = Path("zero.bin")
    zero.write_bytes(bytes(278528))
    result["runs"]["zero"] = dict(bytes=zero.stat().st_size,sha256=digest(zero))
    result["seconds"] = time.monotonic()-start
    result["peak_cuda_allocated"] = torch.cuda.max_memory_allocated()
    Path("training.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
