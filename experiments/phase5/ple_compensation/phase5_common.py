#!/usr/bin/env python3
"""Shared utilities for Phase 5 PLE compensation. CPU-only, checkpoint streaming only."""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))

from ngram_trace_analysis import ple_rows_for_tokens
from qwen4boom.hf_stream import HfStreamingCheckpoint

REPO = "Qwen/Qwen4-35B-A3B"
REVISION = "e45bb9529f2e6c3f4c2c91984926a3e1619f296d"
CACHE = ROOT / "data" / "phase5_hf_cache"
LOCAL = ROOT / "data" / "phase5" / "ple_compensation"
RESULTS = ROOT / "results" / "phase5" / "ple_compensation"
WIDTH = 128
SHARD_ROWS = 1_250_028
ROW_BYTES = 256
HIDDEN = 2048
HC = 4
HC_HIDDEN = 8192
SEQ_LEN = 256
SEED = 20261209

DOMAINS = {
    "english": "data/phase2b/english_2048.txt",
    "russian": "data/phase2b/russian_2048.txt",
    "polish": "data/phase2b/polish_2048.txt",
    "math": "data/phase2b/math_2048.txt",
    "python": "data/phase2b/python_2048.txt",
    "javascript": "data/phase2b/javascript_2048.txt",
    "json_tool": "data/phase2b/json_tool_2048.txt",
}
TOKENIZER_URL = f"https://huggingface.co/{REPO}/resolve/{REVISION}/tokenizer-compat/tokenizer.json"
TOKENIZER_SHA256 = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"
TOKENIZER_PATH = CACHE / "small" / "tokenizer-compat" / "tokenizer.json"

SCALAR_LLOYD_CENTERS = {
    1: np.array([-0.8020263314247131, 0.7969827055931091], dtype=np.float32),
    2: np.array([-1.5098345279693604, -0.4535883367061615, 0.4509848952293396, 1.4992868900299072], dtype=np.float32),
}

_THREAD_LOCAL = threading.local()


def http_session() -> requests.Session:
    session = getattr(_THREAD_LOCAL, "session", None)
    if session is None:
        session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=8, pool_maxsize=8, max_retries=0)
        session.mount("https://", adapter)
        _THREAD_LOCAL.session = session
    return session


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def bf16_round_np(x: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(x, dtype=np.float32)
    bits = arr.view(np.uint32)
    rounding_bias = ((bits >> 16) & 1) + 0x7FFF
    return (((bits + rounding_bias) >> 16).astype(np.uint32) << 16).view(np.float32)


def bf16_bytes_to_torch(data: bytes, shape: tuple[int, ...]) -> torch.Tensor:
    u16 = np.frombuffer(data, dtype="<u2")
    arr = (u16.astype(np.uint32) << 16).view(np.float32).copy()
    return torch.from_numpy(arr).reshape(shape)


def tensor_torch(ck: HfStreamingCheckpoint, name: str, max_bytes: int = 128 * 1024 * 1024) -> torch.Tensor:
    info = ck.tensors()[name]
    # Payloads are small bounded projection/hyper-connection tensors, never checkpoint shards.
    # Cache them locally so validation and training do not repeatedly hit HF rate limits.
    safe = hashlib.sha256((REVISION + ":" + name).encode()).hexdigest()[:32]
    payload_cache = ck.cache_dir / "tensor_payloads" / f"{safe}.bin"
    if payload_cache.exists() and payload_cache.stat().st_size == info.nbytes:
        raw = payload_cache.read_bytes()
    else:
        raw = ck.read_tensor(name, max_bytes=max_bytes)
        payload_cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = payload_cache.with_suffix(".tmp")
        tmp.write_bytes(raw)
        os.replace(tmp, payload_cache)
    if info.dtype == "BF16":
        return bf16_bytes_to_torch(raw, info.shape)
    if info.dtype in ("F32", "F16"):
        dt = np.dtype("<f4") if info.dtype == "F32" else np.dtype("<f2")
        return torch.from_numpy(np.frombuffer(raw, dtype=dt).astype(np.float32).copy()).reshape(info.shape)
    if info.dtype == "I64":
        return torch.from_numpy(np.frombuffer(raw, dtype="<i8").copy()).reshape(info.shape)
    raise ValueError(f"unsupported dtype {info.dtype} for {name}")


def ensure_tokenizer() -> Tokenizer:
    TOKENIZER_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not TOKENIZER_PATH.exists() or sha256_file(TOKENIZER_PATH) != TOKENIZER_SHA256:
        tmp = TOKENIZER_PATH.with_suffix(".tmp")
        with requests.get(TOKENIZER_URL, stream=True, timeout=120) as rr:
            rr.raise_for_status()
            with tmp.open("wb") as f:
                for chunk in rr.iter_content(1024 * 1024):
                    if chunk:
                        f.write(chunk)
        if sha256_file(tmp) != TOKENIZER_SHA256:
            raise RuntimeError("tokenizer sha256 mismatch")
        os.replace(tmp, TOKENIZER_PATH)
    return Tokenizer.from_file(str(TOKENIZER_PATH))


def row_tensor_name(row: int) -> tuple[str, int]:
    shard = row // SHARD_ROWS
    local = row % SHARD_ROWS
    return f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{shard}.weight", local


def resolve_urls(ck: HfStreamingCheckpoint, names: list[str]) -> dict[str, str]:
    out = {}
    cache_path = ck.cache_dir / "resolved_urls.json"
    cached = {}
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text())
        except Exception:
            cached = {}
    now = time.time()
    for name in names:
        fn = ck.tensors()[name].file
        if fn in out:
            continue
        cent = cached.get(fn)
        # Signed CDN URLs expire; keep them only with a ten-minute safety margin.
        if cent and float(cent.get("expires", 0)) > now + 600:
            out[fn] = cent["url"]
            continue
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{fn}"
        last = None
        for attempt in range(8):
            try:
                rr = requests.head(url, allow_redirects=True, timeout=60)
                if rr.status_code == 429:
                    raise requests.HTTPError("HTTP 429 while resolving shard URL", response=rr)
                rr.raise_for_status()
                expires = 0.0
                import urllib.parse
                qs = urllib.parse.parse_qs(urllib.parse.urlsplit(rr.url).query)
                if "Expires" in qs:
                    expires = float(qs["Expires"][0])
                out[fn] = rr.url
                cached[fn] = {"url": rr.url, "expires": expires or now + 3600}
                break
            except Exception as exc:
                last = exc
                time.sleep(2.0 * (attempt + 1))
        else:
            raise RuntimeError(f"failed to resolve {fn}: {last}")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cached, indent=2, sort_keys=True))
    return out


def fetch_scattered_rows(row_ids: np.ndarray, workers: int = 48) -> np.ndarray:
    """Fetch unique PLE rows and return float32 rows aligned to input row order."""
    LOCAL.mkdir(parents=True, exist_ok=True)
    cache_path = LOCAL / "ple_row_cache.npz"
    cached_ids = np.empty(0, dtype=np.int64)
    cached = np.empty((0, WIDTH), dtype=np.uint16)
    if cache_path.exists():
        z = np.load(cache_path)
        cached_ids, cached = z["ids"], z["u16"]
    pos = {int(r): i for i, r in enumerate(cached_ids.tolist())}
    missing = sorted({int(r) for r in row_ids.tolist()} - set(pos))
    if missing:
        ck = HfStreamingCheckpoint(REPO, revision=REVISION, cache_dir=CACHE, timeout=45)
        tensors = ck.tensors()
        shard_names = sorted({row_tensor_name(int(r))[0] for r in missing})
        urls = resolve_urls(ck, shard_names)
        print(json.dumps({"event": "fetch_ple_rows", "missing": len(missing), "resolved_files": len(urls)}), flush=True)

        # Persist in bounded chunks so a rate-limit/network failure does not discard tens of
        # thousands of successful random-access fetches.
        for st in range(0, len(missing), 512):
            chunk = missing[st:st + 512]

            async def fetch_chunk() -> list[tuple[int, np.ndarray]]:
                import aiohttp
                sem = asyncio.Semaphore(workers)
                connector = aiohttp.TCPConnector(limit=workers, limit_per_host=workers, keepalive_timeout=60)
                timeout = aiohttp.ClientTimeout(total=45)
                async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
                    async def one_async(row: int) -> tuple[int, np.ndarray]:
                        name, local = row_tensor_name(row)
                        info = tensors[name]
                        url = urls[info.file]
                        absolute = info.data_start_absolute + local * ROW_BYTES
                        last = None
                        for attempt in range(8):
                            try:
                                async with sem:
                                    async with session.get(url, headers={"Range": f"bytes={absolute}-{absolute + ROW_BYTES - 1}"}) as rr:
                                        if rr.status == 429:
                                            last = RuntimeError("HTTP 429 rate limit")
                                            await asyncio.sleep(1.0 * (attempt + 1))
                                            continue
                                        rr.raise_for_status()
                                        payload = await rr.read()
                                if len(payload) != ROW_BYTES:
                                    raise IOError(f"short row fetch {len(payload)}")
                                return row, np.frombuffer(payload, dtype="<u2").copy()
                            except Exception as exc:
                                last = exc
                                await asyncio.sleep(0.3 + 0.3 * attempt)
                        raise RuntimeError(f"PLE row {row} fetch failed: {last}")
                    return await asyncio.gather(*[one_async(int(row)) for row in chunk])

            got = asyncio.run(fetch_chunk())
            add_ids = np.array([r for r, _ in got], dtype=np.int64)
            add = np.stack([x for _, x in got]).astype(np.uint16)
            cached_ids = np.concatenate([cached_ids, add_ids])
            cached = np.concatenate([cached, add], axis=0)
            np.savez(cache_path, ids=cached_ids, u16=cached)
            print(json.dumps({"event": "fetch_ple_rows_chunk", "done": min(st + 512, len(missing)), "missing": len(missing)}), flush=True)
    pos = {int(r): i for i, r in enumerate(cached_ids.tolist())}
    idx = np.array([pos[int(r)] for r in row_ids.tolist()], dtype=np.int64)
    u16 = cached[idx]
    return (u16.astype(np.uint32) << 16).view(np.float32).copy()


def fetch_embedding_rows(token_ids: list[int], workers: int = 24) -> torch.Tensor:
    """Fetch unique token embedding rows by HTTP range reads; returns rows aligned to input."""
    LOCAL.mkdir(parents=True, exist_ok=True)
    cache_path = LOCAL / "token_embedding_cache.npz"
    cached_ids = np.empty(0, dtype=np.int64)
    cached = np.empty((0, HIDDEN), dtype=np.uint16)
    if cache_path.exists():
        z = np.load(cache_path)
        cached_ids, cached = z["ids"], z["u16"]
    pos = {int(r): i for i, r in enumerate(cached_ids.tolist())}
    missing = sorted({int(r) for r in token_ids} - set(pos))
    name = "model.language_model.embed_tokens.weight"
    row_bytes = HIDDEN * 2
    if missing:
        ck = HfStreamingCheckpoint(REPO, revision=REVISION, cache_dir=CACHE, timeout=45)
        info = ck.tensors()[name]
        base = resolve_urls(ck, [name])[info.file]

        def one(tok: int) -> tuple[int, np.ndarray]:
            absolute = info.data_start_absolute + tok * row_bytes
            last = None
            for attempt in range(8):
                try:
                    rr = http_session().get(base, headers={"Range": f"bytes={absolute}-{absolute + row_bytes - 1}"}, timeout=45, allow_redirects=True)
                    if rr.status_code == 429:
                        time.sleep(2.0 * (attempt + 1))
                        continue
                    rr.raise_for_status()
                    if len(rr.content) != row_bytes:
                        raise IOError(f"short embedding row fetch {len(rr.content)}")
                    return tok, np.frombuffer(rr.content, dtype="<u2").copy()
                except Exception as exc:
                    last = exc
                    time.sleep(0.5 + attempt)
            raise RuntimeError(f"embedding row {tok} fetch failed: {last}")

        print(json.dumps({"event": "fetch_embedding_rows", "missing": len(missing)}), flush=True)
        for st in range(0, len(missing), 1024):
            batch = missing[st:st + 1024]
            with ThreadPoolExecutor(max_workers=workers) as ex:
                got = list(ex.map(one, batch))
            add_ids = np.array([r for r, _ in got], dtype=np.int64)
            add = np.stack([x for _, x in got]).astype(np.uint16)
            cached_ids = np.concatenate([cached_ids, add_ids])
            cached = np.concatenate([cached, add], axis=0)
            np.savez(cache_path, ids=cached_ids, u16=cached)
    pos = {int(r): i for i, r in enumerate(cached_ids.tolist())}
    idx = np.array([pos[int(r)] for r in token_ids], dtype=np.int64)
    arr = (cached[idx].astype(np.uint32) << 16).view(np.float32).copy()
    return torch.from_numpy(arr)


def rms_norm_group(x: torch.Tensor, weight: torch.Tensor, group_size: int, eps: float = 1e-6) -> torch.Tensor:
    sh = x.shape[:-1] + (-1, group_size)
    z = x.reshape(sh).float()
    z = z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + eps)
    z = z.reshape(x.shape)
    return z * (1.0 + weight.float())


def gated_residual(x: torch.Tensor, w: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    hn = rms_norm_group(x, w["hc_norm"], HIDDEN)
    mix = F.silu(hn @ w["down"].t() / HC)
    mix = torch.sigmoid(mix @ w["up"].t())
    mixed = (mix.unflatten(-1, (HC, HIDDEN)) * hn.unflatten(-1, (HC, HIDDEN))).mean(dim=-2)
    inj = 2.0 * torch.sigmoid(hn @ w["block"].t() / HC)
    # The residual branch is the raw hyper-connection input; normalization is used
    # only for mixing/injection coefficients.
    return mixed, x, inj


def causal_depthwise_conv(x_seq: torch.Tensor, weight: torch.Tensor, dilation: int = 1, activation: bool = True) -> torch.Tensor:
    """x_seq [seq,channels]; weight [channels,1,k]; causal output [seq,channels]."""
    seq, ch = x_seq.shape
    x = x_seq.t().unsqueeze(0)
    k = weight.shape[-1]
    if dilation == 1:
        x = F.pad(x, (k - 1, 0))
    else:
        x = F.pad(x, ((k - 1) * dilation, 0))
    y = F.conv1d(x, weight, groups=ch, dilation=dilation)
    if activation:
        y = F.silu(y)
    return y.squeeze(0).t()


def l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def linear_attention_forward(x: torch.Tensor, w: dict[str, torch.Tensor]) -> torch.Tensor:
    """Exact sequential fallback for Qwen4MoeTextGatedDeltaNet, batch=1 input [seq,2048]."""
    seq = x.shape[0]
    mixed_qkv = x @ w["in_proj_qkv"].t()
    z = (x @ w["in_proj_z"].t()).reshape(seq, 32, 128)
    b = x @ w["in_proj_b"].t()
    a = x @ w["in_proj_a"].t()
    mixed_qkv = causal_depthwise_conv(mixed_qkv, w["conv1d"], dilation=1, activation=True)
    qkv_q, qkv_k, qkv_v = torch.split(mixed_qkv, [2048, 2048, 4096], dim=-1)
    q = qkv_q.reshape(seq, 16, 128).transpose(0, 1).float()  # heads,seq,dim
    k = qkv_k.reshape(seq, 16, 128).transpose(0, 1).float()
    v = qkv_v.reshape(seq, 32, 128).transpose(0, 1).float()
    q = q.repeat_interleave(2, dim=0)
    k = k.repeat_interleave(2, dim=0)
    beta = b.sigmoid().t().float()  # heads,seq
    g = (-w["A_log"].float().exp()[None, :] * F.softplus(a.float() + w["dt_bias"].float()[None, :])).t()
    q = l2norm(q) / math.sqrt(128.0)
    k = l2norm(k)
    state = torch.zeros(32, 128, 128, dtype=torch.float32)
    out = torch.empty(32, seq, 128, dtype=torch.float32)
    for i in range(seq):
        state = state * g[:, i].exp()[:, None, None]
        kk = k[:, i]
        vv = v[:, i]
        kv_mem = (state * kk[:, :, None]).sum(dim=1)
        delta = (vv - kv_mem) * beta[:, i, None]
        state = state + kk[:, :, None] * delta[:, None, :]
        out[:, i] = (state * q[:, i, :, None]).sum(dim=1)
    core = out.transpose(0, 1).reshape(seq * 32, 128)
    zz = z.reshape(seq * 32, 128).float()
    var = core.pow(2).mean(-1, keepdim=True)
    core = core * torch.rsqrt(var + 1e-6)
    core = w["norm"].float()[None, :] * core
    core = core * torch.sigmoid(zz)
    return (core.reshape(seq, 4096) @ w["out_proj"].t())


def hyper_inject(hyper_input: torch.Tensor, block_out: torch.Tensor, inj: torch.Tensor) -> torch.Tensor:
    return hyper_input + (block_out.unsqueeze(-2) * inj.unsqueeze(-1)).flatten(-2)


def layer0_attention_and_premlp(token_emb: torch.Tensor, w: dict[str, dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Return R input to layer1 and tensors needed for layer0 MLP completion.

    token_emb [seq,2048]. Batch dimension is omitted for memory efficiency.
    """
    hidden = token_emb.repeat(1, HC)
    mixed, hyper, inj = gated_residual(hidden, w["attn_hc"])
    attn_out = linear_attention_forward(mixed, w["linear"])
    hidden = hyper_inject(hyper, attn_out, inj)
    mlp_mixed, mlp_hyper, mlp_inj = gated_residual(hidden, w["mlp_hc"])
    return {
        "pre_mlp_hidden": hidden,
        "mlp_mixed": mlp_mixed,
        "mlp_hyper": mlp_hyper,
        "mlp_inj": mlp_inj,
    }


def moe_forward(x: torch.Tensor, w: dict[str, torch.Tensor], experts: dict[int, tuple[torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    flat = x.reshape(-1, HIDDEN)
    logits = flat @ w["router"].t()
    probs = torch.softmax(logits.float(), dim=-1)
    topv, topi = torch.topk(probs, 8, dim=-1)
    topv = topv / topv.sum(dim=-1, keepdim=True)
    out = torch.zeros_like(flat)
    for e in torch.unique(topi).tolist():
        gu, down = experts[int(e)]
        positions, slots = torch.where(topi == e)
        cur = flat[positions]
        gate_up = cur @ gu.t()
        gate, up = gate_up.chunk(2, dim=-1)
        hh = F.silu(gate) * up
        contrib = (hh @ down.t()) * topv[positions, slots, None]
        out.index_add_(0, positions, contrib)
    shared = ((F.silu(flat @ w["shared_gate_proj"].t()) * (flat @ w["shared_up_proj"].t())) @ w["shared_down_proj"].t())
    shared = torch.sigmoid(flat @ w["shared_expert_gate"].t()) * shared
    return (out + shared).reshape(x.shape), topi, topv


def finish_layer0(pre: dict[str, torch.Tensor], mlp_out: torch.Tensor) -> torch.Tensor:
    return hyper_inject(pre["mlp_hyper"], mlp_out, pre["mlp_inj"])


def load_layer0_static(ck: HfStreamingCheckpoint) -> dict:
    p = "model.language_model.layers.0"
    def tt(name: str) -> torch.Tensor:
        return tensor_torch(ck, name)
    return {
        "attn_hc": {
            "hc_norm": tt(f"{p}.attn_hyper_connection.hc_norm.weight"),
            "down": tt(f"{p}.attn_hyper_connection.input_mix_weight_down.weight"),
            "up": tt(f"{p}.attn_hyper_connection.input_mix_weight_up.weight"),
            "block": tt(f"{p}.attn_hyper_connection.block_inject_weight.weight"),
        },
        "mlp_hc": {
            "hc_norm": tt(f"{p}.mlp_hyper_connection.hc_norm.weight"),
            "down": tt(f"{p}.mlp_hyper_connection.input_mix_weight_down.weight"),
            "up": tt(f"{p}.mlp_hyper_connection.input_mix_weight_up.weight"),
            "block": tt(f"{p}.mlp_hyper_connection.block_inject_weight.weight"),
        },
        "linear": {
            "A_log": tt(f"{p}.linear_attn.A_log"),
            "conv1d": tt(f"{p}.linear_attn.conv1d.weight"),
            "dt_bias": tt(f"{p}.linear_attn.dt_bias"),
            "in_proj_a": tt(f"{p}.linear_attn.in_proj_a.weight"),
            "in_proj_b": tt(f"{p}.linear_attn.in_proj_b.weight"),
            "in_proj_qkv": tt(f"{p}.linear_attn.in_proj_qkv.weight"),
            "in_proj_z": tt(f"{p}.linear_attn.in_proj_z.weight"),
            "norm": tt(f"{p}.linear_attn.norm.weight"),
            "out_proj": tt(f"{p}.linear_attn.out_proj.weight"),
        },
        "mlp_static": {
            "router": tt(f"{p}.mlp.gate.weight"),
            "shared_gate_proj": tt(f"{p}.mlp.shared_expert.gate_proj.weight"),
            "shared_up_proj": tt(f"{p}.mlp.shared_expert.up_proj.weight"),
            "shared_down_proj": tt(f"{p}.mlp.shared_expert.down_proj.weight"),
            "shared_expert_gate": tt(f"{p}.mlp.shared_expert_gate.weight"),
        },
    }


def load_ple_weights(ck: HfStreamingCheckpoint) -> dict[str, torch.Tensor]:
    p = "model.language_model.layers.1.ple"
    return {
        "key_proj": tensor_torch(ck, f"{p}.key_proj.weight"),
        "value_proj": tensor_torch(ck, f"{p}.value_proj.weight"),
        "norm_key": tensor_torch(ck, f"{p}.norm_key.weight"),
        "norm_query": tensor_torch(ck, f"{p}.norm_query.weight"),
        "norm_conv": tensor_torch(ck, f"{p}.norm_conv.weight"),
        "conv1d": tensor_torch(ck, f"{p}.conv1d.weight"),
    }


def fetch_expert_slices(ck: HfStreamingCheckpoint, expert_ids: list[int], workers: int = 12) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Fetch routed expert slices in parallel without materializing checkpoint shards."""
    gu_name = "model.language_model.layers.0.mlp.experts.gate_up_proj"
    down_name = "model.language_model.layers.0.mlp.experts.down_proj"
    gu_info = ck.tensors()[gu_name]
    down_info = ck.tensors()[down_name]

    def one(e: int) -> tuple[int, torch.Tensor, torch.Tensor]:
        def read_slice(info, name):
            row_bytes = int(np.prod(info.shape[1:])) * info.itemsize
            absolute = info.data_start_absolute + e * row_bytes
            url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{info.file}"
            last = None
            for attempt in range(7):
                try:
                    rr = http_session().get(url, headers={"Range": f"bytes={absolute}-{absolute + row_bytes - 1}"}, timeout=90, allow_redirects=True)
                    if rr.status_code == 429:
                        time.sleep(2.0 * (attempt + 1))
                        continue
                    rr.raise_for_status()
                    if len(rr.content) != row_bytes:
                        raise IOError(f"short expert slice {len(rr.content)} != {row_bytes}")
                    return rr.content
                except Exception as exc:
                    last = exc
                    time.sleep(1.0 + attempt)
            raise RuntimeError(f"expert {e} slice fetch failed: {last}")
        gu = bf16_bytes_to_torch(read_slice(gu_info, gu_name), gu_info.shape[1:])
        dn = bf16_bytes_to_torch(read_slice(down_info, down_name), down_info.shape[1:])
        return e, gu, dn

    print(json.dumps({"event": "fetch_experts", "unique_experts": len(expert_ids)}), flush=True)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        vals = list(ex.map(one, expert_ids))
    return {e: (gu, dn) for e, gu, dn in vals}


def ple_embeddings_from_rows(rows_f32: np.ndarray) -> torch.Tensor:
    """rows_f32 [seq,16,128] -> [seq,2048], head order exactly as lookup order."""
    return torch.from_numpy(rows_f32.reshape(rows_f32.shape[0], 16 * WIDTH).astype(np.float32, copy=True))


def causal_depthwise_conv_batch(x_seq: torch.Tensor, weight: torch.Tensor, dilation: int = 1, activation: bool = True) -> torch.Tensor:
    """x_seq [batch,seq,channels]; causal depthwise convolution, output same shape."""
    x = x_seq.transpose(1, 2)
    k = weight.shape[-1]
    x = F.pad(x, ((k - 1) * dilation, 0))
    y = F.conv1d(x, weight, groups=x_seq.shape[-1], dilation=dilation)
    if activation:
        y = F.silu(y)
    return y.transpose(1, 2)


def ple_forward(emb: torch.Tensor, hidden_r: torch.Tensor, w: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact local Qwen4MoeTextPLELayer forward for one sequence or batch.

    emb [seq,2048] or [batch,seq,2048], hidden_r same leading shape; returns key, value, output.
    """
    key = emb @ w["key_proj"].t()
    value = emb @ w["value_proj"].t()
    key_normed = rms_norm_group(key, w["norm_key"], HIDDEN).unflatten(-1, (HC, HIDDEN))
    query_normed = rms_norm_group(hidden_r, w["norm_query"], HIDDEN).unflatten(-1, (HC, HIDDEN))
    gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(HIDDEN)
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    gated = torch.sigmoid(gate) * value.unsqueeze(-2)
    flat = gated.flatten(-2)
    normed = rms_norm_group(flat, w["norm_conv"], HIDDEN)
    if emb.ndim == 2:
        conv = causal_depthwise_conv(normed, w["conv1d"], dilation=3, activation=True)
    else:
        conv = causal_depthwise_conv_batch(normed, w["conv1d"], dilation=3, activation=True)
    return key, value, flat + conv


def scalar_rms_quantize_rows(x: np.ndarray, bits: int) -> np.ndarray:
    scale = np.sqrt(np.mean(x.astype(np.float32) ** 2, axis=1, keepdims=True)) + 1e-20
    scale = bf16_round_np(scale)
    centers = SCALAR_LLOYD_CENTERS[bits]
    boundaries = (centers[:-1] + centers[1:]) / 2
    idx = np.searchsorted(boundaries, x / scale, side="right")
    return bf16_round_np(centers[idx].astype(np.float32) * scale)


def json_dump(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
