"""Windows x64 llama.cpp b13368. Stream Q8 teacher top-64 and routed REAP scores."""
import argparse
import ctypes as c
import hashlib
import random
import json
import os
from pathlib import Path

import numpy as np

from fetch import ROOT

BIN = ROOT.parent / "B" / "cuda"
P = c.c_void_p
I = c.c_int32
S = c.c_size_t
VOCAB = 248320


class ModelParams(c.Structure):
    _fields_ = [("devices", P), ("override", P), ("layers", I), ("modes", I * 4),
                ("options", P * 4), ("flags", c.c_bool * 6)]


class ContextParams(c.Structure):
    _fields_ = [("ctx", I), ("batch", I), ("ubatch", I), ("seq", I), ("reserved", I * 3),
                ("threads", I), ("threads_batch", I), ("options", I * 4), ("flash", I),
                ("rope", I * 7), ("callback", P), ("user", P), ("types", I * 2),
                ("cache", S), ("share", c.c_float), ("abort", P * 2), ("flags", c.c_bool * 6),
                ("samplers", P), ("count", S), ("other", P)]


class Batch(c.Structure):
    _fields_ = [("n", I), ("tokens", P), ("embeddings", P), ("pos", P), ("n_seq", P),
                ("seq_id", P), ("logits", P)]


class Tensor(c.Structure):
    _fields_ = [("type", I), ("buffer", P), ("shape", c.c_int64 * 4), ("stride", S * 4)]


def bind(lib, name, result, *args):
    fn = getattr(lib, name)
    fn.restype = result
    fn.argtypes = args
    return fn


class Engine:
    def __init__(self, model, teacher, length, *, cpu_only=False, context=None):
        self.directory = os.add_dll_directory(str(BIN))
        self.cuda = c.CDLL(str(BIN / "ggml-cuda.dll"))
        base = c.CDLL(str(BIN / "ggml-base.dll"))
        ggml = c.CDLL(str(BIN / "ggml.dll"))
        lib = c.CDLL(str(BIN / "llama.dll"))
        bind(ggml, "ggml_backend_load_all_from_path", None, c.c_char_p)(os.fsencode(BIN))
        bind(lib, "llama_backend_init", None)()
        self.name = bind(base, "ggml_get_name", c.c_char_p, P)
        self.get = bind(base, "ggml_backend_tensor_get", None, P, P, S, S)
        self.size = bind(base, "ggml_nbytes", S, P)
        self.teacher = teacher
        self.tensors = {}
        self.callback = c.CFUNCTYPE(c.c_bool, P, c.c_bool, P)(self.observe)
        params = bind(lib, "llama_model_default_params", ModelParams)()
        params.layers = 11 if teacher else 99
        if cpu_only:
            params.layers = 0
        cpu = bind(ggml, "ggml_backend_dev_by_type", P, I)(0)
        if not cpu:
            raise RuntimeError("CPU backend missing")
        buft = bind(base, "ggml_backend_dev_buffer_type", P, P)(cpu)
        pattern = c.c_char_p(b"per_layer_token_embd")
        rules = (P * 4)(c.cast(pattern, P), buft, None, None)
        params.override = c.addressof(rules)
        self.model = bind(lib, "llama_model_load_from_file", P, c.c_char_p, ModelParams)(
            os.fsencode(model), params)
        if not self.model:
            raise RuntimeError("Model load failed")
        vocab = bind(lib, "llama_model_get_vocab", P, P)(self.model)
        self.vocab = vocab
        self.tokenize = bind(lib, "llama_tokenize", I, P, c.c_char_p, I, P, I, c.c_bool, c.c_bool)
        if bind(lib, "llama_vocab_n_tokens", I, P)(vocab) != VOCAB:
            raise ValueError("Vocabulary mismatch")
        ctx = bind(lib, "llama_context_default_params", ContextParams)()
        ctx.ctx = context or length
        ctx.batch = ctx.ubatch = length
        ctx.seq = ctx.flash = 1
        ctx.threads = ctx.threads_batch = 12
        ctx.callback = c.cast(self.callback, P)
        self.ctx = bind(lib, "llama_init_from_model", P, P, ContextParams)(self.model, ctx)
        if not self.ctx:
            raise RuntimeError("Context creation failed")
        self.memory = bind(lib, "llama_get_memory", P, P)(self.ctx)
        self.clear = bind(lib, "llama_memory_clear", None, P, c.c_bool)
        self.decode = bind(lib, "llama_decode", I, P, Batch)
        self.logits = bind(lib, "llama_get_logits", c.POINTER(c.c_float), P)

    def observe(self, tensor, ask, user):
        name = self.name(tensor).decode()
        if ask:
            if self.teacher:
                return name.startswith(("ffn_moe_topk-", "ffn_moe_weighted-")) and name[-1].isdigit()
            return name in {"attn_gated-39", "l_last-38", "result_norm"}
        info = Tensor.from_address(tensor)
        data = np.empty(self.size(tensor), dtype=np.uint8)
        self.get(tensor, data.ctypes.data, 0, data.nbytes)
        dtype = np.int32 if "topk" in name or "argsort" in name else np.float32
        view = np.ndarray(tuple(info.shape)[::-1], dtype, data, strides=tuple(info.stride)[::-1])
        self.tensors[name] = view.squeeze()
        return True

    def forward(self, ids, *, reset=True):
        self.tensors.clear()
        if reset:
            self.clear(self.memory, True)
        out = np.ones(len(ids), np.int8)
        batch = Batch(len(ids), ids.ctypes.data, None, None, None, None, out.ctypes.data)
        if self.decode(self.ctx, batch):
            raise RuntimeError("Decode failed")
        logits = np.ctypeslib.as_array(self.logits(self.ctx), shape=(len(ids), VOCAB))
        if not np.isfinite(logits).all():
            raise ValueError("Nonfinite logits")
        return logits


def scores(tensors, length):
    result = np.zeros((40, 256), dtype=np.float64)
    for layer in range(40):
        ids = tensors.get(f"ffn_moe_topk-{layer}")
        if ids is None:
            ids = tensors[f"ffn_moe_argsort-{layer}"][:, :8]
        weighted = tensors[f"ffn_moe_weighted-{layer}"].reshape(length, 8, 2048)
        norms = np.linalg.norm(weighted, axis=-1)
        np.add.at(result[layer], ids.ravel(), norms.ravel())
    if not np.isfinite(result).all() or np.any(result.sum(1) <= 0):
        raise ValueError("Invalid expert scores")
    return result / length


def training_blocks(engine, name, count, length):
    sources = {"code": ["python", "typescript", "sql", "c++"],
               "math": ["gsm8k", "algebra", "geometry", "number_theory"]}.get(name, [name])
    for index in range(count):
        source = sources[index % len(sources)]
        rows = json.loads((ROOT / f"sample-{source}.json").read_bytes())
        random.Random(f"20261216:{source}").shuffle(rows)
        tokens = []
        excluded = (ROOT.parent / "B" / f"test-{name}.txt")
        prefix = excluded.read_text(encoding="utf-8")[:200] if excluded.exists() else ""
        for row in rows:
            if not row or (prefix and prefix in row):
                continue
            data = row.encode()
            ids = np.empty(len(data) + 1, np.int32)
            n = engine.tokenize(engine.vocab, data, len(data), ids.ctypes.data, len(ids), False, False)
            if n < 0:
                raise ValueError("Tokenization failed")
            tokens.extend(ids[:min(n, 4095)])
            tokens.append(248044)
            if len(tokens) >= length * (1 + index // len(sources)):
                break
        start = length * (index // len(sources))
        yield np.array(tokens[start:start + length], dtype=np.int32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["teacher", "student"])
    parser.add_argument("model", type=Path)
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--length", type=int, default=256)
    args = parser.parse_args()
    teacher = args.mode == "teacher"
    meta = json.loads(Path(__file__).with_name("corpus.json").read_bytes())
    engine = Engine(args.model, teacher, args.length)
    for name in meta["domains"][:5]:
        for i, ids in enumerate(training_blocks(engine, name, args.blocks, args.length)):
            if not teacher:
                saved = np.load(ROOT / f"teacher-{name}-{i}.npz")
                np.testing.assert_array_equal(ids, saved["ids"])
            logits = engine.forward(ids)
            if teacher:
                indices = np.argpartition(logits, -64, axis=1)[:, -64:]
                data = dict(top=indices.astype(np.int32), values=np.take_along_axis(logits, indices, axis=1),
                            reap=scores(engine.tensors, len(ids)))
            else:
                data = dict(hidden=engine.tensors["l_last-38"], gated=engine.tensors["attn_gated-39"],
                            head=engine.tensors["result_norm"])
            target = ROOT / f"{args.mode}-{name}-{i}.npz"
            np.savez(target, ids=ids, **data)
            print(target, hashlib.sha256(target.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
