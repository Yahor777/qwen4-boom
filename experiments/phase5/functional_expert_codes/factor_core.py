"""Core primitives for Phase 5 functional expert factorization screens."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import torch


def load_layer_activation(dump_dir: str | Path, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
    dump = Path(dump_dir)
    x = np.memmap(dump / f"blk_{layer}_ffn_gate_exps_weight.bin", dtype=np.float32, mode="r").reshape(-1, 2048).copy()
    chunks = sorted(dump.glob(f"blk_{layer}_ffn_gate_exps_weight_ids_chunk*.csv"))
    if not chunks:
        raise FileNotFoundError("no routed id chunks")
    all_ids = []
    for csv_path in chunks:
        lines = csv_path.read_text().splitlines()
        ne0, ne1, nb0, nb1 = map(int, lines[1].split(","))
        raw = np.fromfile(csv_path.with_suffix(".bin"), dtype=np.uint8)
        ids = np.empty((ne1, ne0), dtype=np.int32)
        for row in range(ne1):
            base = row * nb1
            for idx in range(ne0):
                ids[row, idx] = np.frombuffer(raw[base + idx * nb0 : base + idx * nb0 + 4], dtype=np.int32)[0]
        all_ids.append(ids)
    ids = np.concatenate(all_ids, axis=0)
    n = min(len(x), len(ids))
    return torch.tensor(x[:n], dtype=torch.float32), torch.tensor(ids[:n], dtype=torch.long)


def routing_probs(x: torch.Tensor, ids: torch.Tensor, router: torch.Tensor) -> torch.Tensor:
    logits = x @ router.T
    logits = logits - logits.max(dim=1, keepdim=True).values
    probs = torch.exp(logits)
    probs = probs / probs.sum(dim=1, keepdim=True)
    got = torch.gather(probs, 1, ids)
    return got / got.sum(dim=1, keepdim=True).clamp_min(1e-30)


def make_slots(ids: torch.Tensor, probs: torch.Tensor, selected: list[int], row_start: int, row_end: int) -> dict[str, torch.Tensor]:
    sel = torch.tensor(selected, dtype=torch.long)
    rows = []
    cols = []
    experts = []
    ps = []
    for row in range(row_start, row_end):
        for col in range(ids.shape[1]):
            e = int(ids[row, col])
            hit = int((sel == e).nonzero()[0, 0]) if bool((sel == e).any()) else -1
            if hit >= 0:
                rows.append(row)
                cols.append(col)
                experts.append(hit)
                ps.append(float(probs[row, col]))
    order = np.argsort(np.asarray(experts), kind="stable")
    return {
        "token": torch.tensor(np.asarray(rows)[order], dtype=torch.long),
        "slot": torch.tensor(np.asarray(cols)[order], dtype=torch.long),
        "expert": torch.tensor(np.asarray(experts)[order], dtype=torch.long),
        "prob": torch.tensor(np.asarray(ps)[order], dtype=torch.float32),
    }


def exact_slot_outputs(x: torch.Tensor, slots: dict[str, torch.Tensor], gate: torch.Tensor, up: torch.Tensor, down_t: torch.Tensor) -> torch.Tensor:
    outs = []
    pos = 0
    nslots = len(slots["expert"])
    while pos < nslots:
        e = int(slots["expert"][pos])
        end = pos + 1
        while end < nslots and int(slots["expert"][end]) == e:
            end += 1
        xe = x[slots["token"][pos:end]]
        g = xe @ gate[e].T
        u = xe @ up[e].T
        h = torch.nn.functional.silu(g) * u
        outs.append(h @ down_t[e])
        pos = end
    return torch.cat(outs, dim=0)


def rel_l2_rows(pred: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    return (pred - ref).norm(dim=1) / ref.norm(dim=1).clamp_min(1e-20)


def error_summary(pred: torch.Tensor, ref: torch.Tensor) -> dict[str, float]:
    e = rel_l2_rows(pred, ref).detach().cpu()
    return {
        "mean": float(e.mean()),
        "median": float(e.quantile(0.5)),
        "p90": float(e.quantile(0.9)),
        "max": float(e.max()),
    }


def mixture_errors(pred: torch.Tensor, ref: torch.Tensor, slots: dict[str, torch.Tensor]) -> dict[str, float | int]:
    pred_acc: dict[int, torch.Tensor] = {}
    ref_acc: dict[int, torch.Tensor] = {}
    counts: dict[int, int] = {}
    for i in range(len(slots["token"])):
        tok = int(slots["token"][i])
        p = slots["prob"][i]
        if tok not in pred_acc:
            pred_acc[tok] = torch.zeros_like(pred[i])
            ref_acc[tok] = torch.zeros_like(ref[i])
            counts[tok] = 0
        pred_acc[tok] += p * pred[i]
        ref_acc[tok] += p * ref[i]
        counts[tok] += 1
    rows = sorted(pred_acc)
    if not rows:
        return {"rows": 0, "mean": float("nan"), "median": float("nan"), "p90": float("nan"), "max": float("nan")}
    pr = torch.stack([pred_acc[t] for t in rows])
    rr = torch.stack([ref_acc[t] for t in rows])
    out = error_summary(pr, rr)
    out["rows"] = len(rows)
    out["mean_slots_per_row"] = float(np.mean([counts[t] for t in rows]))
    return out


class SLBFModel(torch.nn.Module):
    def __init__(self, n: int, r: int, k: int, m: int):
        super().__init__()
        self.n, self.r, self.k, self.m = n, r, k, m
        self.a = torch.nn.ParameterList()
        self.u = torch.nn.ParameterList()
        self.v = torch.nn.ParameterList()
        self.logits = torch.nn.ParameterList()
        for _ in range(3):
            self.a.append(torch.nn.Parameter(torch.empty(n, 512, r)))
            self.u.append(torch.nn.Parameter(torch.empty(m, r, k)))
            self.v.append(torch.nn.Parameter(torch.empty(m, k, 2048)))
            self.logits.append(torch.nn.Parameter(torch.zeros(n, m)))

    @torch.no_grad()
    def init_matrix_sign(self, targets: list[torch.Tensor], seed: int, dense_u: bool = False) -> None:
        torch.manual_seed(seed)
        for j, target in enumerate(targets):
            # Randomized low-rank approximation of the matrix-sign/SVD initialization.
            # The spectrum is deliberately discarded, following the paper's initialization rule.
            for e in range(self.n):
                q = min(self.r, target.shape[-1])
                uu, _, vh = torch.svd_lowrank(target[e], q=q, niter=2)
                self.a[j][e].copy_(uu)
            self.u[j].zero_()
            for b in range(self.m):
                if dense_u:
                    rnd = torch.randn(self.r, self.k)
                    qu, _ = torch.linalg.qr(rnd)
                    self.u[j][b].copy_(qu)
                else:
                    self.u[j][b, : self.k, :].copy_(torch.eye(self.k))
                if b < self.n:
                    _, _, vv = torch.svd_lowrank(targets[j][b], q=self.k, niter=2)
                    self.v[j][b].copy_(vv.T)
                else:
                    rnd = torch.randn(self.k, 2048)
                    q, _ = torch.linalg.qr(rnd.T)
                    self.v[j][b].copy_(q.T[: self.k])
            eye = torch.eye(self.n, self.m)
            self.logits[j].copy_(eye + 0.01 * torch.randn(self.n, self.m))

    def reconstruct(self) -> list[torch.Tensor]:
        out = []
        for a, u, v, logit in zip(self.a, self.u, self.v, self.logits):
            w = torch.softmax(logit, dim=1)
            mixed = torch.einsum("nm,mrk,mkd->nrd", w, u, v)
            mixed = torch.nn.functional.silu(mixed)
            out.append(torch.einsum("nor,nrd->nod", a, mixed))
        return out

    def parameter_count(self) -> int:
        # Exact implemented tensor-record accounting. The paper gauge reduction can
        # remove k*k entries per U basis, but this prototype does not implement that
        # packed asymmetric representation, so the conservative full tensors are counted.
        per_projection = self.n * 512 * self.r + self.m * self.k * (self.r + 2048) + self.n * self.m
        return 3 * per_projection


class ResCodeModel(torch.nn.Module):
    def __init__(self, n: int, clusters: int, rank: int):
        super().__init__()
        self.n, self.clusters, self.rank = n, clusters, rank
        self.a = torch.nn.ParameterList()
        self.b = torch.nn.ParameterList()
        self.z = torch.nn.ParameterList()
        self.bases: list[torch.Tensor] = []
        self.assignments: torch.Tensor | None = None
        for _ in range(3):
            self.a.append(torch.nn.Parameter(torch.randn(clusters, 512, rank) * (rank ** -0.5)))
            self.b.append(torch.nn.Parameter(torch.randn(clusters, rank, 2048) * (2048 ** -0.5)))
            self.z.append(torch.nn.Parameter(torch.zeros(n, rank)))

    @torch.no_grad()
    def set_bases(self, bases: list[torch.Tensor], assignments: torch.Tensor) -> None:
        self.bases = [b.clone() for b in bases]
        self.assignments = assignments.clone()
        for z in self.z:
            z.fill_(0.05)

    def reconstruct(self) -> list[torch.Tensor]:
        if self.assignments is None or not self.bases:
            raise RuntimeError("bases not initialized")
        out = []
        for base, a, b, z in zip(self.bases, self.a, self.b, self.z):
            aa = a[self.assignments] * z[:, None, :]
            residual = torch.bmm(aa, b[self.assignments])
            out.append(base[self.assignments] + residual)
        return out

    def parameter_count(self) -> int:
        per_projection = self.clusters * 512 * 2048 + self.clusters * self.rank * (512 + 2048) + self.n * self.rank
        return 3 * per_projection + self.n  # uint8 cluster ids counted as one parameter-like byte elsewhere


def train_weight_loss(model: SLBFModel, targets: list[torch.Tensor], steps: int, lr: float, seed: int) -> list[float]:
    torch.manual_seed(seed)
    params_a = list(model.a.parameters()) + list(model.logits.parameters())
    params_b = list(model.u.parameters()) + list(model.v.parameters())
    opt = torch.optim.AdamW([
        {"params": params_a, "lr": lr},
        {"params": params_b, "lr": lr * 0.3},
    ], weight_decay=0.02, betas=(0.9, 0.999))
    norm_targets = targets
    hist = []
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        rec = model.reconstruct()
        loss = sum(torch.mean((r - t) ** 2) for r, t in zip(rec, norm_targets))
        loss.backward()
        opt.step()
        if step % 20 == 0 or step == steps - 1:
            hist.append(float(loss.detach()))
    return hist


def train_output_loss(model: torch.nn.Module, x: torch.Tensor, slots: dict[str, torch.Tensor], target: torch.Tensor, steps: int, batch: int, lr: float, seed: int) -> list[float]:
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0, betas=(0.9, 0.999))
    n = len(target)
    hist = []
    for step in range(steps):
        perm = torch.randperm(n)[:batch]
        # Random batches break expert-contiguous ordering. Sort the batch back into contiguous expert order.
        order = torch.argsort(slots["expert"][perm], stable=True)
        perm = perm[order]
        opt.zero_grad(set_to_none=True)
        rec = model.reconstruct()
        pred = exact_slot_outputs(
            x,
            {k: v[perm] for k, v in slots.items()},
            rec[0], rec[1], rec[2],
        )
        loss = torch.mean((pred - target[perm]) ** 2) / target[perm].pow(2).mean().clamp_min(1e-20)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 10 == 0 or step == steps - 1:
            hist.append(float(loss.detach()))
    return hist


def quantize_rows(x: torch.Tensor, bits: int) -> tuple[bytes, torch.Tensor, torch.Tensor]:
    arr = x.detach().cpu().float()
    shape = arr.shape
    rows = arr.reshape(-1, shape[-1])
    qmax = (1 << bits) - 1
    mn = rows.min(dim=1).values
    mx = rows.max(dim=1).values
    scale = ((mx - mn) / qmax).clamp_min(1e-12)
    q = torch.round((rows - mn[:, None]) / scale[:, None]).clamp(0, qmax).to(torch.uint8)
    if bits == 8:
        packed = q.numpy().tobytes()
    elif bits == 4:
        qa = q.numpy()
        if qa.shape[1] % 2:
            qa = np.pad(qa, ((0, 0), (0, 1)))
        packed = np.bitwise_or(qa[:, 0::2], qa[:, 1::2] << 4).astype(np.uint8).tobytes()
    else:
        raise ValueError(bits)
    return packed, mn, scale


def dequantize_rows(packed: bytes, shape: tuple[int, ...], bits: int, mn: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    rows = int(np.prod(shape[:-1]))
    width = shape[-1]
    if bits == 8:
        q = torch.from_numpy(np.frombuffer(packed, dtype=np.uint8).copy().reshape(rows, width))
    elif bits == 4:
        raw = np.frombuffer(packed, dtype=np.uint8)
        q = np.empty((raw.size, 2), dtype=np.uint8)
        q[:, 0] = raw & 15
        q[:, 1] = raw >> 4
        q = q.reshape(-1)[: rows * width].reshape(rows, width)
        q = torch.from_numpy(q.copy())
    else:
        raise ValueError(bits)
    out = q.float() * scale[:, None] + mn[:, None]
    return out.reshape(shape)


def quantized_state_bytes(tensors: dict[str, torch.Tensor], bits: int) -> tuple[int, dict[str, torch.Tensor]]:
    total = 64
    restored = {}
    for name, x in tensors.items():
        packed, mn, sc = quantize_rows(x, bits)
        mn = mn.half()
        sc = sc.half()
        rows = int(np.prod(x.shape[:-1]))
        rec = 32 + len(name.encode()) + len(packed) + rows * 4 + 8 * len(x.shape)
        rec += (-rec) % 64
        total += rec
        restored[name] = dequantize_rows(packed, tuple(x.shape), bits, mn, sc)
    return total, restored


def roundtrip_bf16_state(tensors: dict[str, torch.Tensor]) -> tuple[int, dict[str, torch.Tensor]]:
    return unquantized_state_bytes(tensors), {name: x.detach().to(torch.bfloat16).to(torch.float32) for name, x in tensors.items()}


def cluster_assignment_record_bytes(n: int) -> int:
    # One uncompressed uint8 cluster id per expert, serialized as a normal tensor record.
    # Projections share the same assignment vector.
    name_len = len("cluster_assignments".encode())
    rec = 32 + name_len + n + 8
    rec += (-rec) % 64
    return rec


def flatten_parameters(model: torch.nn.Module, include_bases: bool = True) -> dict[str, torch.Tensor]:
    out = {}
    for name, p in model.named_parameters():
        out[name] = p.detach().clone()
    if include_bases and isinstance(model, ResCodeModel):
        for i, base in enumerate(model.bases):
            out[f"fixed_base.{i}"] = base.detach().clone()
    return out


def restore_parameters_(model: torch.nn.Module, restored: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name in restored:
                p.copy_(restored[name])
        if isinstance(model, ResCodeModel):
            for i in range(len(model.bases)):
                key = f"fixed_base.{i}"
                if key in restored:
                    model.bases[i].copy_(restored[key])


def write_json(path: str | Path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def sha256_file(path: str | Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def unquantized_state_bytes(tensors: dict[str, torch.Tensor], bytes_per_value: int = 2) -> int:
    total = 64
    for name, x in tensors.items():
        rec = 32 + len(name.encode()) + int(np.prod(x.shape)) * bytes_per_value + 8 * len(x.shape)
        rec += (-rec) % 64
        total += rec
    return total


@torch.no_grad()
def fit_slbf_adapters_least_squares(model: SLBFModel, targets: list[torch.Tensor]) -> list[dict[str, float]]:
    """Closed-form optimal linear adapters for fixed SLBF shared bases.

    This is an optimization accelerator for the bounded CPU screen, not a claim
    that the published AdamW schedule converges this quickly.
    """
    stats = []
    for proj, (target, a, u, v, logit) in enumerate(zip(targets, model.a, model.u, model.v, model.logits)):
        w = torch.softmax(logit, dim=1)
        mixed = torch.einsum("nm,mrk,mkd->nrd", w, u, v)
        mixed = torch.nn.functional.silu(mixed)
        errs = []
        for e in range(model.n):
            gram = mixed[e] @ mixed[e].T
            gram = gram + torch.eye(gram.shape[0]) * (gram.diagonal().mean() * 1e-8 + 1e-12)
            rhs = mixed[e] @ target[e].T
            sol = torch.linalg.solve(gram, rhs).T
            a[e].copy_(sol)
            rec = sol @ mixed[e]
            errs.append(float(((rec - target[e]).norm() / target[e].norm().clamp_min(1e-20))))
        stats.append({"projection": proj, "mean_relative_frobenius": float(np.mean(errs)), "max_relative_frobenius": float(np.max(errs))})
    return stats


@torch.no_grad()
def init_rescode_from_residuals(model: ResCodeModel, targets: list[torch.Tensor]) -> list[dict[str, float]]:
    """Initialize ResCode factors from cluster residual structure.

    A/B come from the cluster mean residual; each diagonal code is then the
    exact least-squares solution for the linear expansion sum_r z_r a_r b_r^T.
    This is only an initialization: output-guided fitting remains necessary.
    """
    if model.assignments is None or not model.bases:
        raise RuntimeError("bases not initialized")
    stats = []
    for proj, (target, base, a, b, z) in enumerate(zip(targets, model.bases, model.a, model.b, model.z)):
        errs = []
        for ci in range(model.clusters):
            idx = (model.assignments == ci).nonzero().reshape(-1)
            resid = target[idx] - base[ci][None, :, :]
            mean_resid = resid.mean(dim=0)
            uu, ss, vv = torch.svd_lowrank(mean_resid, q=model.rank, niter=2)
            a[ci].copy_(uu)
            b[ci].copy_((ss[:, None] * vv.T))
            gram = (a[ci].T @ a[ci]) * (b[ci] @ b[ci].T)
            gram = gram + torch.eye(model.rank) * (gram.diagonal().mean() * 1e-6 + 1e-12)
            for ei in idx:
                rr = target[ei] - base[ci]
                rhs = torch.einsum("or,od,rd->r", a[ci], rr, b[ci])
                zz = torch.linalg.solve(gram, rhs)
                z[ei].copy_(zz)
                rec = base[ci] + (a[ci] * zz[None, :]) @ b[ci]
                errs.append(float(((rec - target[ei]).norm() / target[ei].norm().clamp_min(1e-20))))
        stats.append({"projection": proj, "mean_relative_frobenius": float(np.mean(errs)), "max_relative_frobenius": float(np.max(errs))})
    return stats
