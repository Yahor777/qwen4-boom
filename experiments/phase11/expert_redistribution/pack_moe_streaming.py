#!/usr/bin/env python3
"""Phase 11 — streaming MoE packer.

Streams expert slices layer by layer, quantizes and packs them in MQE1 format
without materializing the full checkpoint. Recovery (EWU weight update) is only
possible for layers with captured routed activations (currently 0/10/20/39);
other layers can only be selection+quantization packed, which is explicitly
marked in the manifest and is NOT quality-validated.

Usage (bounded slice example):
  python3 pack_moe_streaming.py --layers 10 --k 120 --bits 2 --out packed_rc1/

The full-model run is input-limited, not compute-limited: redistribution
requires per-layer routed activations, which exist only for captured layers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/phase8/width_adaptive"))
sys.path.insert(0, str(ROOT / "experiments/phase11/expert_redistribution"))

import moe_codec  # noqa: E402
import run_phase8_width_oracle as p8  # noqa: E402
from qwen4boom.hf_stream import HfStreamingCheckpoint  # noqa: E402

CAPTURED_LAYERS = [0, 10, 20, 39]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-cache", default=str(ROOT / "data/phase5_hf_cache"))
    ap.add_argument("--out", default=str(ROOT / "results/phase11/expert_redistribution/packed_rc1"))
    ap.add_argument("--layers", default="10")
    ap.add_argument("--k", type=int, default=120)
    ap.add_argument("--bits", type=int, default=2)
    ap.add_argument("--candidate", default=str(ROOT / "results/phase11/expert_redistribution/MOE_CANDIDATE.json"),
                    help="candidate json with kept_experts list (currently single-layer)")
    args = ap.parse_args()
    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ck = HfStreamingCheckpoint(p8.REPO_ID, p8.REVISION, args.hf_cache)
    layers_req = [int(x) for x in args.layers.split(",")]
    kept_by_layer = None
    if Path(args.candidate).exists():
        raw = json.loads(Path(args.candidate).read_text())
        if "kept_experts" in raw:
            kept_by_layer = {l: raw["kept_experts"] for l in layers_req}
        else:
            cands_all = list(raw.get("candidates", {}).values())
            kmatch = [c for c in cands_all if int(c.get("k", -1)) == args.k]
            primary_layer = layers_req[0]
            def kept_for(layer):
                exact = [c for c in kmatch if int(c.get("layer", -1)) == layer]
                if len(exact) == 1:
                    return exact[0].get("kept_experts")
                if len(exact) > 1:
                    raise RuntimeError(f"candidate registry has {len(exact)} entries for k={args.k} layer={layer}; need exactly 1")
                # no candidate for this layer: reuse the primary requested layer's
                # candidate (documented cross-layer heuristic), else a unique k-match
                primary = [c for c in kmatch if int(c.get("layer", -1)) == primary_layer]
                pool = primary if len(primary) == 1 else kmatch
                if len(pool) != 1:
                    raise RuntimeError(f"candidate registry has {len(pool)} fallback entries for k={args.k} layer={layer}; need exactly 1")
                return pool[0].get("kept_experts")
            kept_by_layer = {l: kept_for(l) for l in layers_req}

    manifest_layers = []
    for layer in layers_req:
        if kept_by_layer is None:
            raise RuntimeError("kept expert list required: run run_phase11_physical.py --pack first or pass --candidate")
        kept = kept_by_layer[layer]
        layer_entries = []
        total = 0
        blob_path = out / f"moe_l{layer}.mqepack"
        with open(blob_path, "wb") as fout:
            for e in kept:
                g, u, d, hg, hd = p8.load_bf16_expert(ck, layer, e)
                buf = moe_codec.encode_expert(g.astype(np.float32), u.astype(np.float32), d.astype(np.float32), args.bits)
                fout.write(buf)
                total += len(buf)
                layer_entries.append({"expert": e, "offset": total - len(buf), "bytes": len(buf)})
        manifest_layers.append({
            "layer": layer,
            "blob": blob_path.name,
            "blob_sha256": sha(blob_path.read_bytes()),
            "total_bytes": total,
            "experts": len(layer_entries),
            "recovery": "none-streaming-quantize-only" if layer not in CAPTURED_LAYERS else "recovery-possible-but-not-applied-in-streaming-mode",
            "entries_head": layer_entries[:4],
        })
        print(f"layer {layer}: packed {len(layer_entries)} experts, {total} bytes", flush=True)

    manifest = {
        "format": "MQE1-concatenated experts per layer blob",
        "bits": args.bits,
        "k_per_layer": args.k,
        "layers": manifest_layers,
        "runtime_s": time.time() - t0,
        "limitation": "streaming mode applies quantization only; EWU recovery requires the calibration pipeline (run_phase11_physical)",
    }
    (out / "PACK_MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    print(f"packing done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
