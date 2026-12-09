#!/usr/bin/env python3
"""Fetch only layer-10 expert/router BF16 tensors through HTTP range reads."""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from qwen4boom.hf_stream import HfStreamingCheckpoint

REVISION = "e45bb9529f2e6c3f4c2c91984926a3e1619f296d"
CACHE = Path("/home/ubuntu/data/phase5_hf_cache")
OUTCACHE = Path("/home/ubuntu/data/phase5_bf16_layer10")
OUT = ROOT / "results/phase5/gpu_functional_qat/BF16_WEIGHTS_AUDIT.json"
TENSORS = {
    "gate_up": "model.language_model.layers.10.mlp.experts.gate_up_proj",
    "down": "model.language_model.layers.10.mlp.experts.down_proj",
    "router": "model.language_model.layers.10.mlp.gate.weight",
}

def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    t0 = time.time()
    ck = HfStreamingCheckpoint("Qwen/Qwen4-35B-A3B", revision=REVISION, cache_dir=CACHE)
    tensors = ck.tensors()
    OUTCACHE.mkdir(parents=True, exist_ok=True)
    meta = {"revision": REVISION, "method": "HTTP range reads of layer-10 tensors only; no full checkpoint download", "tensors": {}, "files": {}}
    for key, name in TENSORS.items():
        info = tensors[name]
        pieces = []
        if key == "router":
            data = ck.read_tensor(name, max_bytes=8 * 1024 * 1024)
            out = OUTCACHE / f"layer10_{key}.bf16.bin"
            if not out.exists() or out.stat().st_size != len(data):
                out.write_bytes(data)
            pieces.append(str(out))
        else:
            for start in range(0, 256, 16):
                data = ck.cached_first_dim(name, start, 16, namespace="phase5_layer10")
                out = OUTCACHE / f"layer10_{key}_experts_{start:03d}_{start+15:03d}.bf16.bin"
                if not out.exists() or out.stat().st_size != len(data):
                    out.write_bytes(data)
                pieces.append(str(out))
        combined = b"".join(Path(p).read_bytes() for p in pieces)
        digest = hashlib.sha256(combined).hexdigest()
        arr = np.frombuffer(combined, dtype="<u2")
        meta["tensors"][key] = {
            "name": name, "file": info.file, "dtype": info.dtype, "shape": list(info.shape),
            "bytes": len(combined), "expected_bytes": info.nbytes, "sha256": digest,
            "pieces": pieces, "zero_u16_count": int((arr == 0).sum()), "numel": int(arr.size),
        }
        if len(combined) != info.nbytes:
            raise RuntimeError((key, len(combined), info.nbytes))
    meta["download_or_cache_seconds"] = time.time() - t0
    meta["cache_bytes"] = sum(p.stat().st_size for p in OUTCACHE.glob("*.bin"))
    OUT.write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({"out": str(OUT), "cache_bytes": meta["cache_bytes"], "seconds": meta["download_or_cache_seconds"]}))

if __name__ == "__main__":
    main()
