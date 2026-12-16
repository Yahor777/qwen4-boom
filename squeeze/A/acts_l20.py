"""Capture the zero-based layer 20 FFN mixer output and verify it against the Q8_0 router."""
import hashlib
from pathlib import Path

import gguf
import numpy as np

from capture import Engine, ROOT, training_blocks

MODEL = ROOT.parent / "B/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf"
DOMAINS = ("en", "ru", "pl", "code")


class Layer20(Engine):
    def observe(self, tensor, ask, user):
        if ask:
            return self.name(tensor) in {
                b"hc_mixed-20", b"ffn_moe_logits-20", b"ffn_moe_topk-20",
                b"ffn_moe_weights_norm-20", b"ffn_moe_weights_scaled-20",
            }
        # Both mixers use hc_mixed-20. The second (FFN) overwrites the attention input.
        return super().observe(tensor, ask, user)


def extract(engine, router, tokens):
    engine.forward(tokens)
    tensors = engine.tensors
    inputs = tensors["hc_mixed-20"]
    logits = tensors["ffn_moe_logits-20"]
    ids = tensors["ffn_moe_topk-20"]
    weights = tensors["ffn_moe_weights_norm-20"].reshape(len(tokens), 8)
    if "ffn_moe_weights_scaled-20" in tensors:
        raise ValueError("Unexpected router scaling")
    if inputs.shape != (len(tokens), 2048) or ids.shape != (len(tokens), 8):
        raise ValueError("Unexpected layer 20 shape")
    error = np.max(np.abs(inputs @ router.T - logits))
    if not error < 0.001:
        raise ValueError(f"Wrong mixer or router input: {error}")
    selected = np.take_along_axis(logits, ids, axis=1)
    np.testing.assert_allclose(selected, np.sort(logits, axis=1)[:, -8:][:, ::-1], atol=1e-5)
    if np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0):
        raise ValueError("Duplicate routed expert")
    probs = np.exp(selected - selected.max(1, keepdims=True))
    np.testing.assert_allclose(weights, probs / probs.sum(1, keepdims=True), atol=2e-6)
    print("max router error", error, flush=True)
    return inputs.astype(np.float16), ids.astype(np.int32), weights.copy()


def main():
    reader = gguf.GGUFReader(str(MODEL))
    gate = next(t for t in reader.tensors if t.name == "blk.20.ffn_gate_inp.weight")
    if gate.data.shape != (256, 2048) or gate.data.dtype != np.float32:
        raise ValueError("Expected the original router")
    engine = Layer20(MODEL, True, 256, cpu_only=True)
    rows = []
    for domain in DOMAINS:
        for i, tokens in enumerate(training_blocks(engine, domain, 4, 256)):
            print(domain, i, flush=True)
            with np.load(ROOT / f"teacher-{domain}-{i}.npz") as teacher:
                np.testing.assert_array_equal(teacher["ids"], tokens)
            rows.append((*extract(engine, gate.data, tokens), tokens))
    x, ids, weights, tokens = map(np.concatenate, zip(*rows))
    if x.shape != (4096, 2048) or not np.isfinite(x).all():
        raise ValueError("Invalid activation set")
    path = Path(__file__).with_suffix(".npz")
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, x=x, expert_ids=ids, expert_weights=weights, token_ids=tokens,
             domains=np.array(DOMAINS), domain_id=np.repeat(np.arange(4, dtype=np.uint8), 1024),
             layer=np.int32(20), block_size=np.int32(256), model=np.array(MODEL.name))
    if tmp.stat().st_size > 50_000_000:
        raise ValueError("NPZ exceeds size limit")
    with np.load(tmp, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["x"], x)
        np.testing.assert_array_equal(saved["expert_ids"], ids)
        np.testing.assert_array_equal(saved["expert_weights"], weights)
        np.testing.assert_allclose(saved["expert_weights"].sum(1), 1, atol=1e-6)
    tmp.replace(path)
    print(path, path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
