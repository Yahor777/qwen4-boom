#!/usr/bin/env python3
"""Export frozen Phase 5 compact compensation adapters with exact BF16 bit layout."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments" / "phase5" / "ple_compensation"))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from phase5_common import CACHE, LOCAL, REPO, RESULTS as P5_RESULTS, REVISION, WIDTH, load_ple_weights
from phase6_common import RESULTS
from qwen4boom.hf_stream import HfStreamingCheckpoint
from run_compensation_screen import quantized_embeddings, train_lora_affine, train_lowrank


def bf16_uint16(x: torch.Tensor) -> np.ndarray:
    arr = x.detach().to(torch.bfloat16).float().numpy().astype(np.float32)
    return (arr.view(np.uint32) >> 16).astype(np.uint16)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main() -> None:
    t0 = time.time()
    torch.set_grad_enabled(True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    z = np.load(LOCAL / "teacher_activations_s256_all.npz")
    manifest = json.loads((P5_RESULTS / "TEACHER_EXTRACTION_MANIFEST.json").read_text())
    ck = HfStreamingCheckpoint(REPO, revision=REVISION, cache_dir=CACHE, timeout=60)
    w = load_ple_weights(ck)
    items = []
    domains = []
    for m in manifest["sequences_meta"]:
        if m["split"] != "calibration":
            continue
        if m["domain"] not in domains:
            domains.append(m["domain"])
        p = f"s{m['index']}"
        items.append({
            "domain": m["domain"],
            "embedding": torch.from_numpy(z[f"{p}_ple_embedding"]).float(),
            "hidden_r": torch.from_numpy(z[f"{p}_hidden_r"]).float(),
            "out": torch.from_numpy(z[f"{p}_ple_out"]).float(),
        })
    items = sorted(items, key=lambda x: domains.index(x["domain"]))
    emb = torch.stack([x["embedding"] for x in items])
    hidden = torch.stack([x["hidden_r"] for x in items])
    target = torch.stack([x["out"] for x in items])
    eq = quantized_embeddings(emb, 1)

    tensors = {}
    audit = {"seed": 20261209, "protocol": "exact fixed Phase 5 protocol: Adam lr=0.01 epochs=150 weight_decay=1e-4; calibration only", "methods": {}}
    for objective in ("row", "out"):
        v, u, tr = train_lowrank(eq, emb, hidden, target, w, objective)
        name = f"embed_lowrank16_{objective}"
        tensors[f"{name}/v"] = bf16_uint16(v)
        tensors[f"{name}/u"] = bf16_uint16(u)
        audit["methods"][name] = {
            "shapes": {"v": list(v.shape), "u": list(u.shape)},
            "semantics": "corrected_embedding = quantized_embedding + (quantized_embedding @ v) @ u",
            "deployment_dtype": "BF16",
            "training": tr,
            "tensor_sha256": {k: sha256_bytes(tensors[f"{name}/{k}"].tobytes()) for k in ("v", "u")},
        }
        print(json.dumps({"event": "exported_adapter", "method": name, "final_loss": tr["final_loss"]}), flush=True)

    lora, tr = train_lora_affine(eq, hidden, target, w)
    for k, v in lora.items():
        tensors[f"lora4_affine/{k}"] = bf16_uint16(v)
    audit["methods"]["lora4_affine"] = {
        "shapes": {k: list(v.shape) for k, v in lora.items()},
        "semantics": "key += (embedding @ ak) @ bk; value += (embedding @ av) @ bv; then affine scale/bias and output gain",
        "deployment_dtype": "BF16",
        "training": tr,
        "tensor_sha256": {k: sha256_bytes(tensors[f"lora4_affine/{k}"].tobytes()) for k in sorted(lora)},
    }

    out_npz = RESULTS / "PHASE5_FROZEN_ADAPTERS_BF16.npz"
    np.savez(out_npz, **tensors)
    file_sha = sha256_bytes(out_npz.read_bytes())
    audit.update({
        "artifact": str(out_npz.relative_to(ROOT)),
        "artifact_sha256": file_sha,
        "artifact_bytes": out_npz.stat().st_size,
        "format": "npz; every array is uint16 high bits of exact deployment BF16 values; reconstruct float32 bits as uint32(uint16)<<16",
        "source_pr": "PR #19 bounded functional screen; retrained here with the same fixed protocol because PR #19 did not serialize parameters",
        "wall_time_s": time.time() - t0,
    })
    (RESULTS / "PHASE5_ADAPTER_EXPORT_AUDIT.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")

    spec = f"""# Phase 5 frozen adapter export for GPU validation

Artifact: `results/phase6/ple_sensitive_coding/PHASE5_FROZEN_ADAPTERS_BF16.npz`
SHA256: `{file_sha}`
Bytes: {out_npz.stat().st_size}

Every array is stored as `uint16` high bits of the exact deployment BF16 tensor. To reconstruct:

```python
bits = array.astype(np.uint32) << 16
f32 = bits.view(np.float32)
```

Recommended first candidate: `embed_lowrank16_row`.

```python
corrected = quantized_embedding + (quantized_embedding @ v) @ u
```

Shapes: `v` `(2048,16)`, `u` `(16,2048)`. Both are BF16 deployment values. Apply correction independently to every token concatenated PLE embedding before `key_proj`/`value_proj`. Do not use validation for further tuning.

Negative/control exports are also included: `embed_lowrank16_out` and `lora4_affine`. Dense projection replacement is intentionally not exported because PR #19 classified it as memorization/overfitting control failure.

Detailed tensor hashes and training audit: `results/phase6/ple_sensitive_coding/PHASE5_ADAPTER_EXPORT_AUDIT.json`.
"""
    (ROOT / "research" / "phase6" / "ple_sensitive_coding" / "GPU_VALIDATION_SPEC.md").write_text(spec)
    print(json.dumps({"event": "phase5_adapter_export_complete", "sha256": file_sha, "wall_time_s": time.time() - t0}))


if __name__ == "__main__":
    main()
