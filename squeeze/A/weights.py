"""Load one text layer and gather its PLE rows for the exact token streams."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf

from fetch import MODEL, ROOT

CFG = hf.Qwen4MoeTextConfig.from_pretrained(str(MODEL))
CFG._attn_implementation = "sdpa"
CFG._experts_implementation = "eager"
INDEX = json.loads((MODEL / "model.safetensors.index.json").read_text())["weight_map"]
CORPUS = json.loads(Path(__file__).with_name("corpus.json").read_text())
DOMAINS = CORPUS["domains"]
PREFIX = "model.language_model."
PLE = "layers.1.ple.ple_embedding."


def weight(name):
    key = PREFIX + name
    with safe_open(MODEL / INDEX[key], framework="pt") as f:
        return f.get_tensor(key)


def tokens(run):
    meta = CORPUS[run]
    raw = Path(meta["path"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == meta["sha256"]
    ids = torch.from_numpy(np.frombuffer(raw, "<i4").copy()).long()
    short = meta["short_blocks_per_domain"]
    split = short * 6 * 1024
    return [*ids[:split].view(6, short, 1024), ids[split:].view(-1, 8192)]


class IndexOnly(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.empty(0)

    def forward(self, ids):
        return ids.unsqueeze(-1)


def ngram_indices():
    with torch.device("meta"):
        emb = hf.Qwen4MoeTextNGramEmbedding(CFG, CFG.ple_embed_dim, 1)
    emb.ngram_embedding = IndexOnly()
    emb.load_state_dict({k: weight(PLE + k) for k in emb.state_dict()}, assign=True)
    values = []
    for quick, full in zip(tokens("quick"), tokens("full"), strict=True):
        assert torch.equal(quick, full[:len(quick)])
        values.append(emb(full, cache=None).reshape(-1, 16))
    return torch.cat(values)


def prepare_ple():
    indices = ngram_indices()
    rows = weight(PLE + "ngram_embedding.shard_0.weight").size(0)
    assert indices.min() >= 0 and indices.max() < CFG.split_ngram_parts * rows
    result = torch.empty((*indices.shape, 128), dtype=torch.bfloat16)
    flat = result.flatten(0, 1)
    order = indices.flatten().argsort()
    sizes = torch.bincount(indices.flatten() // rows, minlength=CFG.split_ngram_parts)
    for shard, positions in enumerate(order.split(sizes.tolist())):
        table = weight(PLE + f"ngram_embedding.shard_{shard}.weight")
        assert table.shape == (rows, 128) and table.dtype == result.dtype
        local = indices.flatten()[positions] % rows
        flat[positions] = table[local]
        assert torch.equal(flat[positions], table[local])
        print("PLE", shard, len(positions), flush=True)
    path = ROOT / "ple.pt"
    torch.save(dict(ids=indices, vectors=result), path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)
    with path.open("rb") as f:
        print(path, path.stat().st_size, hashlib.file_digest(f, "sha256").hexdigest())


class GatheredPLE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.empty(0)
        self.cache = torch.load(ROOT / "ple.pt", weights_only=True, mmap=True)
        self.offset = 0

    def forward(self, ids):
        span = slice(self.offset, self.offset + ids.shape[0] * ids.shape[1])
        if not torch.equal(self.cache["ids"][span], ids.flatten(0, 1)):
            raise ValueError("PLE indices differ from the calibration stream")
        return self.cache["vectors"][span].view(*ids.shape, 128)


def decoder(i):
    with torch.device("meta"):
        layer = hf.Qwen4MoeTextDecoderLayer(CFG, i)
    if layer.ple is not None:
        layer.ple.ple_embedding.ngram_embedding = GatheredPLE()
    state = {k: weight(f"layers.{i}." + k) for k in layer.state_dict()}
    layer.load_state_dict(state, assign=True, strict=True)
    return layer.eval()


if __name__ == "__main__":
    torch.set_num_threads(8)
    with torch.inference_mode():
        prepare_ple()
