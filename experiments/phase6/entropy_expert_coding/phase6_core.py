"""Core utilities for Phase 6 sensitivity-aware entropy-constrained expert coding."""
from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
import zlib
from pathlib import Path

import numpy as np
import torch

GROUP = 256
HEADER_BYTES = 4096
OFFSET_BYTES = 8


def write_json(path: str | Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=True) + "\n")


def load_layer_activation(dump_dir: str | Path, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
    dump = Path(dump_dir)
    x = np.memmap(dump / f"blk_{layer}_ffn_gate_exps_weight.bin", dtype=np.float32, mode="r").reshape(-1, 2048).copy()
    chunks = sorted(dump.glob(f"blk_{layer}_ffn_gate_exps_weight_ids_chunk*.csv"), key=lambda p: int(p.stem.rsplit("chunk", 1)[1]))
    all_ids = []
    for csv_path in chunks:
        lines = csv_path.read_text().splitlines()
        ne0, ne1, nb0, nb1 = map(int, lines[1].split(","))
        raw = np.fromfile(csv_path.with_suffix(".bin"), dtype=np.uint8)
        ids = np.empty((ne1, ne0), dtype=np.int32)
        for row in range(ne1):
            base = row * nb1
            for idx in range(ne0):
                ids[row, idx] = np.frombuffer(raw[base + idx * nb0: base + idx * nb0 + 4], dtype=np.int32)[0]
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


def make_slots(ids: torch.Tensor, probs: torch.Tensor, selected: list[int], rows_allowed: set[int]) -> dict[str, torch.Tensor]:
    sel = torch.tensor(selected, dtype=torch.long)
    rows, cols, experts, ps = [], [], [], []
    for row in sorted(rows_allowed):
        for col in range(ids.shape[1]):
            e = int(ids[row, col])
            hit = int((sel == e).nonzero()[0, 0]) if bool((sel == e).any()) else -1
            if hit >= 0:
                rows.append(row); cols.append(col); experts.append(hit); ps.append(float(probs[row, col]))
    order = np.argsort(np.asarray(experts), kind="stable") if experts else np.array([], dtype=np.int64)
    return {
        "token": torch.tensor(np.asarray(rows, dtype=np.int64)[order], dtype=torch.long),
        "slot": torch.tensor(np.asarray(cols, dtype=np.int64)[order], dtype=torch.long),
        "expert": torch.tensor(np.asarray(experts, dtype=np.int64)[order], dtype=torch.long),
        "prob": torch.tensor(np.asarray(ps, dtype=np.float32)[order], dtype=torch.float32),
    }


def exact_slot_outputs(x: torch.Tensor, slots: dict[str, torch.Tensor], gate, up, down) -> torch.Tensor:
    outs = []
    pos = 0
    while pos < len(slots["expert"]):
        e = int(slots["expert"][pos])
        end = pos + 1
        while end < len(slots["expert"]) and int(slots["expert"][end]) == e:
            end += 1
        xe = x[slots["token"][pos:end]]
        ge = gate[e] if isinstance(gate[e], torch.Tensor) else torch.from_numpy(np.ascontiguousarray(gate[e]))
        ue = up[e] if isinstance(up[e], torch.Tensor) else torch.from_numpy(np.ascontiguousarray(up[e]))
        de = down[e] if isinstance(down[e], torch.Tensor) else torch.from_numpy(np.ascontiguousarray(down[e]))
        g = xe @ ge.T
        u = xe @ ue.T
        h = torch.nn.functional.silu(g) * u
        outs.append(h @ de.T)
        pos = end
    return torch.cat(outs, dim=0) if outs else torch.empty(0, 2048)


def rel_l2_rows(pred: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    return (pred - ref).norm(dim=1) / ref.norm(dim=1).clamp_min(1e-20)


def error_summary(pred: torch.Tensor, ref: torch.Tensor) -> dict[str, float]:
    e = rel_l2_rows(pred, ref).detach().cpu()
    absn = (pred - ref).norm(dim=1).detach().cpu()
    refn = ref.norm(dim=1).detach().cpu()
    return {
        "mean": float(e.mean()), "median": float(e.quantile(0.5)), "p90": float(e.quantile(0.9)), "max": float(e.max()),
        "abs_mean": float(absn.mean()), "abs_p90": float(absn.quantile(0.9)), "ref_norm_mean": float(refn.mean()),
    }


def mixture_rows(pred: torch.Tensor, ref: torch.Tensor, slots: dict[str, torch.Tensor]) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor], dict[int, int]]:
    pred_acc, ref_acc, counts = {}, {}, {}
    for i in range(len(slots["token"])):
        tok = int(slots["token"][i]); p = slots["prob"][i]
        if tok not in pred_acc:
            pred_acc[tok] = torch.zeros_like(pred[i]); ref_acc[tok] = torch.zeros_like(ref[i]); counts[tok] = 0
        pred_acc[tok] += p * pred[i]; ref_acc[tok] += p * ref[i]; counts[tok] += 1
    return pred_acc, ref_acc, counts


def mixture_errors(pred: torch.Tensor, ref: torch.Tensor, slots: dict[str, torch.Tensor], full_only: bool = False) -> dict[str, float | int]:
    pred_acc, ref_acc, counts = mixture_rows(pred, ref, slots)
    rows = sorted(t for t in pred_acc if (not full_only or counts[t] == 8))
    if not rows:
        return {"rows": 0, "mean": float("nan"), "median": float("nan"), "p90": float("nan"), "max": float("nan"), "abs_mean": float("nan"), "abs_p90": float("nan"), "ref_norm_mean": float("nan")}
    pr = torch.stack([pred_acc[t] for t in rows]); rr = torch.stack([ref_acc[t] for t in rows])
    out = error_summary(pr, rr); out["rows"] = len(rows); out["mean_slots_per_row"] = float(np.mean([counts[t] for t in rows]))
    return out


def evaluate_candidate(x, slots, ref, gate, up, down, row_domain=None):
    pred = exact_slot_outputs(x, slots, gate, up, down)
    out = {"active": error_summary(pred, ref), "partial_mixture": mixture_errors(pred, ref, slots, False), "full_mixture": mixture_errors(pred, ref, slots, True)}
    if row_domain is not None:
        active_by_domain = {}
        mix_by_domain = {}
        pred_acc, ref_acc, counts = mixture_rows(pred, ref, slots)
        for dom in sorted(set(row_domain)):
            idx = torch.tensor([i for i, t in enumerate(slots["token"].tolist()) if row_domain[int(t)] == dom], dtype=torch.long)
            if len(idx):
                active_by_domain[dom] = error_summary(pred[idx], ref[idx])
            rows = sorted(t for t in pred_acc if row_domain[t] == dom and counts[t] == 8)
            if rows:
                mix_by_domain[dom] = error_summary(torch.stack([pred_acc[t] for t in rows]), torch.stack([ref_acc[t] for t in rows]))
                mix_by_domain[dom]["rows"] = len(rows)
            else:
                mix_by_domain[dom] = {"rows": 0}
        out["active_by_domain"] = active_by_domain; out["full_mixture_by_domain"] = mix_by_domain
    return pred, out


def bf16_round_np(a: np.ndarray) -> np.ndarray:
    return torch.tensor(np.ascontiguousarray(a), dtype=torch.float32).to(torch.bfloat16).to(torch.float32).numpy()


def compressed_len(data: bytes, level: int = 1) -> int:
    return len(zlib.compress(data, level))


def quantize_affine_grouped(mat: np.ndarray, widths: np.ndarray, group: int = GROUP) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Quantize one matrix with per-group widths. Returns q uint8, dq, bf16 min, bf16 scale."""
    flat = mat.reshape(-1)
    if len(flat) % group:
        raise ValueError("matrix size must be divisible by group")
    g = flat.reshape(-1, group)
    q = np.empty_like(g, dtype=np.uint8)
    dq = np.empty_like(g, dtype=np.float32)
    mins = np.empty(g.shape[0], dtype=np.float32)
    scales = np.empty(g.shape[0], dtype=np.float32)
    for bits in sorted(set(int(x) for x in widths)):
        idx = np.flatnonzero(widths == bits)
        sub = g[idx]
        mn = sub.min(axis=1); mx = sub.max(axis=1)
        raw_scale = (mx - mn) / max(1, (1 << bits) - 1)
        raw_scale = np.where(raw_scale > 0, raw_scale, 1e-30)
        mn_b = bf16_round_np(mn); sc_b = bf16_round_np(raw_scale)
        qq = np.rint((sub - mn_b[:, None]) / sc_b[:, None]).clip(0, (1 << bits) - 1).astype(np.uint8)
        q[idx] = qq
        dq[idx] = mn_b[:, None] + qq.astype(np.float32) * sc_b[:, None]
        mins[idx] = mn_b; scales[idx] = sc_b
    return q.reshape(mat.shape), dq.reshape(mat.shape), mins, scales


def flatten_mats(mats: list[np.ndarray]) -> tuple[np.ndarray, list[tuple[int, int]]]:
    spans = []; pos = 0; flats = []
    for m in mats:
        f = m.reshape(-1); flats.append(f); spans.append((pos, len(f))); pos += len(f)
    return np.concatenate(flats), spans


def huffman_blocks_accounting(symbol_payloads: list[bytes], block_symbols: int, tag: str = "phase6") -> dict:
    """Encode equal-sized uint16 symbol blocks with the compact canonical Huffman container.
    Returns exact serialized byte accounting; the C++ encoder is compiled from the
    repository source when absent.
    """
    codec = Path(__file__).with_name("huffman_block_codec")
    source = Path(__file__).with_name("huffman_block_codec.cpp")
    if not codec.exists():
        subprocess.check_call(["g++", "-O3", "-o", str(codec), str(source)])
    arrays = [p if isinstance(p, np.ndarray) else np.frombuffer(p, dtype=np.uint8).astype("<u2") for p in symbol_payloads]
    arrays = [a.astype("<u2", copy=False) for a in arrays]
    if arrays:
        # Equal-size blocks must align with every stored matrix. Gate/up matrices
        # are exactly twice the down matrices in this expert layout, so using the
        # first matrix size would skip offsets for every second down matrix.
        block_symbols = math.gcd(block_symbols, *(len(a) for a in arrays))
    with tempfile.TemporaryDirectory(prefix=tag) as td:
        inp = Path(td) / "symbols.u16"; outp = Path(td) / "symbols.qh6"
        with inp.open("wb") as f:
            for a in arrays:
                f.write(memoryview(np.ascontiguousarray(a)))
        txt = subprocess.check_output([str(codec), "encode", str(inp), str(outp), str(block_symbols)], text=True)
        total, payload, nblocks = map(int, txt.split()[:3])
    return {
        "entropy_stream_bytes": total,
        "entropy_payload_bytes": payload,
        "entropy_metadata_bytes": total - payload,
        "entropy_blocks": nblocks,
        "entropy_codec": "compact canonical Huffman over uint16 symbols, exact bit offsets per aligned matrix block",
    }


def scalar_accounting(payloads: list[bytes], width_bytes: bytes, group_count: int, extra_bytes: int = 0) -> dict:
    # Scalar symbols are one uint16 value per weight; every matrix has the same number of symbols.
    symbol_arrays = [np.frombuffer(p, dtype=np.uint8).astype("<u2") for p in payloads]
    ent = huffman_blocks_accounting(symbol_arrays, len(payloads[0]))
    widthmap_bytes = (group_count + 3) // 4 if any(width_bytes) and len(set(width_bytes)) > 1 else 0
    return {
        "payload_bytes": ent["entropy_payload_bytes"],
        "entropy_stream_bytes": ent["entropy_stream_bytes"],
        "entropy_metadata_bytes": ent["entropy_metadata_bytes"],
        "widthmap_bytes": widthmap_bytes,
        "scale_min_bytes": group_count * 4,
        "offset_bytes": 0,
        "header_bytes": HEADER_BYTES,
        "extra_bytes": extra_bytes,
        "total_bytes": ent["entropy_stream_bytes"] + widthmap_bytes + group_count * 4 + HEADER_BYTES + extra_bytes,
        "entropy_codec": ent["entropy_codec"],
    }


def quantize_scalar_candidate(mats: list[np.ndarray], widths_flat_groups: np.ndarray, group: int = GROUP) -> tuple[list[np.ndarray], dict]:
    qs, dqs, payloads = [], [], []
    total_groups = 0
    pos = 0
    for mat in mats:
        ng = mat.size // group
        widths = widths_flat_groups[pos:pos + ng]
        q, dq, mn, sc = quantize_affine_grouped(mat, widths, group)
        # Context-separate the Huffman alphabet. The bitwidth schedule is known
        # from the width map, so remapping is lossless and prevents 1-bit zeros
        # and 2-bit zeros from sharing one entropy symbol.
        offsets = {1: 0, 2: 2, 3: 6, 4: 14, 8: 30}
        wflat = np.repeat(widths, group).reshape(mat.shape)
        lut = np.zeros(256, dtype=np.uint8)
        for bits, off in offsets.items():
            lut[bits] = off
        sym = (q.astype(np.uint8) + lut[wflat]).astype(np.uint8)
        qs.append(q); dqs.append(dq); payloads.append(sym.astype(np.uint8).tobytes())
        total_groups += ng; pos += ng
    acc = scalar_accounting(payloads, widths_flat_groups.astype(np.uint8).tobytes(), total_groups)
    return dqs, acc


def fwht_rows(a: torch.Tensor) -> torch.Tensor:
    n = a.shape[-1]
    if n & (n - 1):
        raise ValueError("last dimension must be a power of two")
    y = a.clone()
    h = 1
    while h < n:
        y = y.reshape(*y.shape[:-1], n // (2 * h), 2, h)
        x1 = y[..., 0, :].clone(); x2 = y[..., 1, :].clone()
        y[..., 0, :] = x1 + x2; y[..., 1, :] = x1 - x2
        y = y.reshape(*a.shape)
        h *= 2
    return y / math.sqrt(n)


def make_signs(n: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.where(torch.rand(n, generator=gen) < 0.5, -1.0, 1.0).float()


def transform_weight(w: np.ndarray, signs: torch.Tensor) -> torch.Tensor:
    return fwht_rows(torch.tensor(w, dtype=torch.float32) * signs)


def inverse_transform_weight(z: torch.Tensor, signs: torch.Tensor) -> np.ndarray:
    return (fwht_rows(z) * signs).numpy().astype(np.float32)


def train_kmeans_weighted(xs: torch.Tensor, k: int, iters: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(xs), generator=gen)[:k]
    centers = xs[idx].clone()
    for _ in range(iters):
        assign = torch.empty(len(xs), dtype=torch.long)
        x2 = (xs * xs).sum(dim=1)
        c2 = (centers * centers).sum(dim=1)
        for st in range(0, len(xs), 10000):
            d = x2[st:st + 10000, None] - 2 * xs[st:st + 10000] @ centers.T + c2[None, :]
            assign[st:st + 10000] = d.argmin(dim=1)
        for j in range(k):
            hit = assign == j
            if bool(hit.any()):
                centers[j] = xs[hit].mean(dim=0)
            else:
                centers[j] = xs[int(torch.randint(len(xs), (1,), generator=gen))]
    return centers


def vq_quantize_mats(mats: list[np.ndarray], scales: list[np.ndarray], dim: int, k: int, sample_per_mat: int, seed: int) -> tuple[list[np.ndarray], dict, np.ndarray]:
    # Train one shared diagonal-sensitivity-weighted codebook for a projection family.
    # Scaling is per input column, not per position modulo dim: vectors are contiguous
    # input-column segments, so modulo-position whitening would discard most of the
    # actual column sensitivity signal. The inverse column scale is required for
    # fused decoding and is included in physical storage.
    rng = np.random.default_rng(seed)
    input_dim = int(mats[0].shape[1])
    col_importance = np.zeros(input_dim, dtype=np.float64)
    for se in scales:
        if se.shape[1] != input_dim:
            raise ValueError("all matrices in one VQ family must have the same input dimension")
        col_importance += se.mean(axis=0, dtype=np.float64)
    col_scale = np.sqrt(col_importance / max(float(col_importance.mean()), 1e-30))
    col_scale = np.clip(col_scale, 1e-2, 1e2).astype(np.float32)
    col_scale = bf16_round_np(col_scale).astype(np.float32)

    samples = []
    for mat in mats:
        ms = mat * col_scale[None, :]
        v = ms.reshape(-1, dim)
        take = min(sample_per_mat, len(v))
        idx = rng.choice(len(v), size=take, replace=False)
        samples.append(v[idx])
    x = torch.tensor(np.concatenate(samples), dtype=torch.float32)
    centers_scaled = train_kmeans_weighted(x, k, iters=12, seed=seed)
    centers_scaled = torch.tensor(bf16_round_np(centers_scaled.numpy()), dtype=torch.float32)

    dqs, payload_symbols = [], []
    c2 = (centers_scaled * centers_scaled).sum(dim=1)
    for mat in mats:
        ms = mat * col_scale[None, :]
        v = torch.tensor(ms.reshape(-1, dim), dtype=torch.float32)
        idxs = torch.empty(len(v), dtype=torch.long)
        x2 = (v * v).sum(dim=1)
        for st in range(0, len(v), 10000):
            d = x2[st:st + 10000, None] - 2 * v[st:st + 10000] @ centers_scaled.T + c2[None, :]
            idxs[st:st + 10000] = d.argmin(dim=1)
        rec_scaled = centers_scaled[idxs].numpy().reshape(mat.shape).astype(np.float32)
        rec = (rec_scaled / col_scale[None, :]).astype(np.float32)
        dqs.append(rec)
        if k <= 256:
            payload_symbols.append(idxs.numpy().astype(np.uint8).tobytes())
        else:
            payload_symbols.append(idxs.numpy().astype(np.uint16).tobytes())
    block_symbols = len(mats[0].reshape(-1, dim)) if mats else 0
    if k <= 256:
        symbol_arrays = [np.frombuffer(p, dtype=np.uint8).astype("<u2") for p in payload_symbols]
    else:
        symbol_arrays = [np.frombuffer(p, dtype="<u2").copy() for p in payload_symbols]
    ent = huffman_blocks_accounting(symbol_arrays, block_symbols)
    codebook_bytes = k * dim * 2
    input_scale_bytes = input_dim * 2
    extra_bytes = codebook_bytes + input_scale_bytes
    acc = {
        "payload_bytes": ent["entropy_payload_bytes"], "entropy_stream_bytes": ent["entropy_stream_bytes"],
        "entropy_metadata_bytes": ent["entropy_metadata_bytes"], "widthmap_bytes": 0,
        "scale_min_bytes": 0, "offset_bytes": 0,
        "header_bytes": HEADER_BYTES, "extra_bytes": extra_bytes,
        "total_bytes": ent["entropy_stream_bytes"] + HEADER_BYTES + extra_bytes,
        "codebook_bytes": codebook_bytes, "input_scale_bytes": input_scale_bytes,
        "entropy_codec": ent["entropy_codec"],
    }
    return dqs, acc, centers_scaled.numpy()


def apply_group_residual(mats: list[np.ndarray], dqs: list[np.ndarray], sens: list[np.ndarray], fraction: float, group: int = GROUP, random_selection: bool = False, seed: int = 0) -> tuple[list[np.ndarray], dict]:
    out = [x.copy() for x in dqs]
    scale_bytes = 0; mask_bytes = 0; selected_groups = 0; payloads=[]
    for mi, (mat, dq, se) in enumerate(zip(mats, dqs, sens)):
        res = mat - dq
        gf = res.reshape(-1, group); sf = se.reshape(-1, group)
        cost = (sf * gf * gf).sum(axis=1)
        nsel = max(1, int(round(len(cost) * fraction)))
        if random_selection:
            rng = np.random.default_rng(seed + mi)
            idx = rng.choice(len(cost), size=nsel, replace=False)
        else:
            idx = np.argsort(cost)[-nsel:]
        # Affine q8 residuals within each selected group, with bf16 storage rounding.
        sub = gf[idx]
        mn = sub.min(axis=1); mx = sub.max(axis=1)
        sc = (mx - mn) / 255.0; sc = np.where(sc > 0, sc, 1e-30)
        mn = bf16_round_np(mn); sc = bf16_round_np(sc)
        q = np.rint((sub - mn[:, None]) / sc[:, None]).clip(0, 255).astype(np.uint8)
        corr = (mn[:, None] + q.astype(np.float32) * sc[:, None]).reshape(-1)
        flatout = out[mi].reshape(-1).copy()
        positions = (idx[:, None] * group + np.arange(group)[None, :]).reshape(-1)
        flatout[positions] += corr
        out[mi] = flatout.reshape(mat.shape)
        payloads.append(q.astype("<u2").reshape(-1))
        scale_bytes += nsel * 4; selected_groups += nsel
    # One bitmap per matrix; uncompressed accounting is conservative.
    for mat in mats:
        mask_bytes += (mat.size // group + 7) // 8
    ent = huffman_blocks_accounting(payloads, len(payloads[0])) if payloads else {"entropy_stream_bytes": 0, "entropy_payload_bytes": 0, "entropy_metadata_bytes": 0}
    total = ent["entropy_stream_bytes"] + scale_bytes + mask_bytes
    return out, {"payload_bytes": ent["entropy_payload_bytes"], "entropy_stream_bytes": ent["entropy_stream_bytes"], "entropy_metadata_bytes": ent["entropy_metadata_bytes"], "scale_min_bytes": scale_bytes, "mask_bytes": mask_bytes, "offset_bytes": 0, "total_bytes": total, "selected_groups": selected_groups}

def pack_widths2(widths: np.ndarray) -> bytes:
    vals = np.asarray(widths, dtype=np.uint8).reshape(-1)
    if vals.size == 0 or vals.max(initial=0) > 3:
        raise ValueError("widths must be nonempty uint8 values in [0,3]")
    pad = (-len(vals)) % 4
    vals = np.concatenate([vals, np.zeros(pad, dtype=np.uint8)]).reshape(-1, 4)
    packed = vals[:, 0] | (vals[:, 1] << 2) | (vals[:, 2] << 4) | (vals[:, 3] << 6)
    return packed.astype(np.uint8).tobytes()


def unpack_widths2(data: bytes, count: int) -> np.ndarray:
    if len(data) != (count + 3) // 4:
        raise ValueError("wrong packed widthmap length")
    raw = np.frombuffer(data, dtype=np.uint8)
    out = np.empty(len(raw) * 4, dtype=np.uint8)
    out[0::4] = raw & 3
    out[1::4] = (raw >> 2) & 3
    out[2::4] = (raw >> 4) & 3
    out[3::4] = (raw >> 6) & 3
    return out[:count]
