"""Phase 15: exact all-256 all-40-layer expert tensor inventory from GSQ-RCO GGUF metadata.

Bytes from actual GGUF tensor offsets (sorted offset diffs within shard), not extrapolation.
Output: results/phase15/moe/MOE20_INVENTORY.json
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'phase12/gsq_extract'))
from gguf_remote import Reader, GGML_TYPE_SIZE

URL = "https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"
TYPES = {16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 29: "IQ1_M",
         8: "Q8_0", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 0: "F32", 1: "F16", 2: "Q4_0", 7: "Q8_0alt"}

def main():
    r = Reader(URL)
    tensors = r.meta["tensors"]
    # exact bytes: sort by offset, diff to next; last tensor -> file size unknown, use type-size math
    items = sorted(tensors.items(), key=lambda kv: kv[1]["offset"])
    inv = {}
    for i, (name, t) in enumerate(items):
        if i + 1 < len(items):
            nbytes = items[i + 1][1]["offset"] - t["offset"]
        else:
            bs, ts = GGML_TYPE_SIZE.get(t["type"], (1, 0))
            n_el = 1
            for d in t["dims"]:
                n_el *= d
            nbytes = (n_el // bs) * ts if bs else 0
        inv[name] = {**t, "bytes": int(nbytes)}
    # classify
    expert = {n: v for n, v in inv.items() if "exps" in n}
    router = {n: v for n, v in inv.items() if ".mlp.gate.weight" in n or "shared_expert" in n}
    rest = {n: v for n, v in inv.items() if n not in expert and n not in router}
    def agg(d):
        return {"count": len(d), "bytes": sum(v["bytes"] for v in d.values()),
                "types": sorted({TYPES.get(v["type"], str(v["type"])) for v in d.values()})}
    layers = {}
    for n, v in expert.items():
        # blk.{L}.ffn_{gate,up,down}_exps.weight
        parts = n.split(".")
        l = int(parts[1])
        role = parts[2].replace("ffn_", "").replace("_exps", "")
        layers.setdefault(l, {}).setdefault(role, {"bytes": 0, "type": None})
        layers[l][role] = {"bytes": v["bytes"], "type": TYPES.get(v["type"], str(v["type"])), "dims": v["dims"], "offset": v["offset"]}
    per_layer = {l: sum(x["bytes"] for x in roles.values()) for l, roles in layers.items()}
    out = {
        "source": {"url": URL, "shard": "00001-of-00002", "note": "backbone shard; expert tensors contiguous per layer"},
        "kv_arch": {k: r.meta["kv"].get(k) for k in list(r.meta["kv"])[:0]},
        "totals": {
            "expert_tensors": agg(expert),
            "router_shared_tensors": agg(router),
            "other_tensors": agg(rest),
            "all_tensors_in_shard": {"count": len(inv), "bytes": sum(v["bytes"] for v in inv.values())},
        },
        "per_layer_expert_bytes": {str(l): b for l, b in sorted(per_layer.items())},
        "expert_bytes_sum": sum(per_layer.values()),
        "tensor_list_sample": dict(list(inv.items())[:3]),
    }
    OUT = Path('results/phase15/moe'); OUT.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT / 'MOE20_INVENTORY.json', 'w'), indent=1)
    json.dump(inv, open(OUT / 'MOE20_TENSORS_FULL.json', 'w'))
    print("expert tensors:", agg(expert))
    print("router+shared:", agg(router))
    print("other:", agg(rest))
    print("per-layer bytes sample:", dict(list(sorted(per_layer.items()))[:4]))
    print("expert bytes total:", sum(per_layer.values()))

if __name__ == '__main__':
    main()
