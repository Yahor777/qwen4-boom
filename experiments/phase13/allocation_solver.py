"""Family A: non-uniform per-layer expert-count allocation at fixed byte budget.

Byte math (exact, per layer):
  bytes(layer, k) = k/256 * bytes256(layer), where bytes256 from RCO IQ2_S tensor types.
  bpw(type) table from ggml block sizes.

Error model:
  measured prune curves for layers 0/10/20/39 (validation relL2 delta from k256 floor).
  unmeasured layers: error curve of the measured layer with nearest RCO sensitivity proxy
  (mean expert bpw of the layer). Marked PROJECTED.

Solver: discrete Lagrangian-ish greedy — marginal error reduction per byte, exact budget enforcement.
"""
import json
import sys
from pathlib import Path

BPW = {  # bits per weight from ggml type sizes (256-el blocks)
    "IQ1_S": 50 * 8 / 256, "IQ1_M": 56 * 8 / 256, "IQ2_XXS": 66 * 8 / 256,
    "IQ2_XS": 74 * 8 / 256, "IQ2_S": 82 * 8 / 256, "IQ3_XXS": 98 * 8 / 256,
    "IQ3_S": 110 * 8 / 256, "IQ4_NL": 128 * 8 / 256, "Q4_K": 4.5, "Q8_0": 8.5,
}
PARAMS = {"gate": 512 * 2048, "up": 512 * 2048, "down": 2048 * 512}

# measured prune curves: validation relL2 by layer and k (phase13 extended screen, IQ2_S base)
MEASURED = {
    0: {256: 0.2450, 224: 0.2453, 192: 0.2507, 160: 0.2642, 128: 0.2958, 96: 0.3607},
    10: {256: 0.2474, 224: 0.2537, 192: 0.2645, 160: 0.2956, 128: 0.3419, 96: 0.4109},
    20: {256: 0.1739, 224: 0.1942, 192: 0.2103, 160: 0.2357, 128: 0.2785, 96: 0.3454},
    39: {256: 0.1277, 224: 0.1289, 192: 0.1370, 160: 0.1655, 128: 0.2151, 96: 0.2818},
}
KS = [96, 128, 160, 192, 224, 256]


def load_alloc(path="/tmp/p12/alloc_IQ2_S.txt"):
    alloc = {}
    for line in open(path):
        line = line.strip()
        if line.startswith("blk.") and "exps.weight" in line and "shexp" not in line:
            name, typ = line.split(":")
            typ = typ.strip()
            parts = name.split(".")
            layer = int(parts[1])
            if layer >= 40:
                continue  # blk.40 is the MTP speculative head, not one of the 40 MoE layers in the joint budget
            proj = parts[2].replace("ffn_", "").replace("_exps", "")
            alloc.setdefault(layer, {})[proj] = typ
    return alloc


def layer_bytes256(layer, alloc):
    return int(sum(PARAMS[p] * BPW[t] / 8 * 256 for p, t in alloc[layer].items()))


def interp_error(meas_curve, k):
    if k in meas_curve:
        return meas_curve[k]
    for a, b in zip(KS, KS[1:]):
        if a <= k <= b:
            fa, fb = meas_curve.get(a), meas_curve.get(b)
            if fa is None or fb is None:
                break
            return fa + (fb - fa) * (k - a) / (b - a)
    return meas_curve[min(meas_curve, key=lambda kk: abs(kk - k))]


def solve(budget_bytes, alloc, measured=MEASURED):
    """greedy marginal allocation over layers 0-39."""
    # sensitivity proxy: mean expert bpw of layer -> nearest measured layer curve
    layer_bpw = {l: sum(BPW[t] for t in alloc[l].values()) / 3 for l in alloc}
    meas_bpw = {l: sum(BPW[t] for t in alloc[l].values()) / 3 for l in measured}
    proxy = {}
    for l in alloc:
        if l in measured:
            proxy[l] = l
        else:
            proxy[l] = min(meas_bpw, key=lambda m: abs(meas_bpw[m] - layer_bpw[l]))
    # candidate k values per layer, marginal analysis
    per_layer = {}
    for l in alloc:
        curve = measured[proxy[l]]
        per_layer[l] = []
        for k in KS:
            per_layer[l].append({
                "k": k,
                "bytes": int(layer_bytes256(l, alloc) * k / 256),
                "err": interp_error(curve, k),
                "floor": curve[256],
            })
    # start from k96 everywhere, greedily upgrade the best marginal (err reduction / byte)
    state = {l: 0 for l in alloc}  # index into KS
    def total_bytes():
        return sum(per_layer[l][state[l]]["bytes"] for l in alloc)
    def total_err():
        return sum(per_layer[l][state[l]]["err"] - per_layer[l][state[l]]["floor"] for l in alloc)
    while True:
        best = None
        for l in alloc:
            i = state[l]
            if i + 1 >= len(KS):
                continue
            cur, nxt = per_layer[l][i], per_layer[l][i + 1]
            dbytes = nxt["bytes"] - cur["bytes"]
            derr = cur["err"] - nxt["err"]
            if total_bytes() + dbytes > budget_bytes:
                continue
            gain = derr / max(dbytes, 1)
            if best is None or gain > best[0]:
                best = (gain, l)
        if best is None:
            break
        state[best[1]] += 1
    alloc_out = {str(l): {"k": per_layer[l][state[l]]["k"], "bytes": per_layer[l][state[l]]["bytes"],
                          "proxy_layer": proxy[l], "measured": l in measured} for l in alloc}
    return alloc_out, total_bytes(), total_err()


def solve_uniform(budget_bytes, alloc):
    """Uniform-k control with the SAME per-layer proxy weighting as solve()."""
    layer_bpw = {l: sum(BPW[t] for t in alloc[l].values()) / 3 for l in alloc}
    meas_bpw = {l: sum(BPW[t] for t in alloc[l].values()) / 3 for l in MEASURED}
    best = None
    for k in KS:
        tb = sum(int(layer_bytes256(l, alloc) * k / 256) for l in alloc)
        if tb <= budget_bytes:
            err = 0.0
            for l in alloc:
                m = l if l in MEASURED else min(meas_bpw, key=lambda mm: abs(meas_bpw[mm] - layer_bpw[l]))
                err += interp_error(MEASURED[m], k) - MEASURED[m][256]
            if best is None or err < best[1]:
                best = (k, err, tb)
    return best


def main():
    alloc = load_alloc()
    total256 = sum(layer_bytes256(l, alloc) for l in alloc)
    print(f"total expert bytes at k256 IQ2_S: {total256/1e9:.3f} GB")
    budget = int(4_269_091_232)
    for frac, tag in ((budget, "budget_4.269GB"),):
        alloc_out, tb, te = solve(frac, alloc)
        uni = solve_uniform(frac, alloc)
        print(f"\n{tag}: nonuniform bytes {tb/1e9:.3f}GB sumMarginalErr {te:.3f}")
        ks = sorted((int(l), v["k"]) for l, v in alloc_out.items())
        print("per-layer k:", [k for _l, k in ks])
        print(f"uniform best: k{uni[0]} err {uni[1]:.3f} bytes {uni[2]/1e9:.3f}GB")
        out = {
            "budget_bytes": frac, "nonuniform": {"layers": alloc_out, "total_bytes": tb, "proxy_sum_marginal_err": te},
            "uniform_control": {"k": uni[0], "total_bytes": uni[2], "proxy_sum_marginal_err": uni[1]},
            "notes": "errors are validation relL2 marginal-over-floor proxies; unmeasured layers use nearest-RCO-bpw measured layer curve (PROJECTED)",
            "evidence": "MEASURED layers 0/10/20/39; PROJECTED others",
        }
        Path("results/phase13/moe_quality").mkdir(parents=True, exist_ok=True)
        Path("results/phase13/moe_quality/LAYER_ALLOCATION.json").write_text(json.dumps(out, indent=2))
        print("written")


if __name__ == "__main__":
    main()
