"""Family B ceiling test: how much of expert weight variance is shared cluster structure?

Decisive cheap measurement BEFORE any clustering pipeline:
1. mean-expert residual energy ratio ||W_e - mean||^2 / ||W_e||^2 per projection type
2. singular spectrum of the expert population: stack residuals, how much energy in top-k shared directions
3. oracle ceiling: best-case reconstruction at byte budget = cluster base (shared) + per-expert rank-r delta
   vs independent quantization baseline at same bytes.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/phase8/width_adaptive"))
import run_phase8_width_oracle as p8  # noqa: E402


def load_all_experts(ck, layer, proj, n_experts=256):
    mats = []
    for e in range(n_experts):
        g, u, d, _h1, _h2 = p8.load_bf16_expert(ck, layer, e)
        m = {"gate": g, "up": u, "down": d}[proj]
        mats.append(np.asarray(m, dtype=np.float32))
    return np.stack(mats)  # (256, rows, cols)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, default=10)
    ap.add_argument("--hf-cache", default="data/phase5_hf_cache")
    ap.add_argument("--out", default="results/phase13/cluster_delta")
    ap.add_argument("--max-experts", type=int, default=64)
    args = ap.parse_args()
    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    from qwen4boom.hf_stream import HfStreamingCheckpoint
    ck = HfStreamingCheckpoint(p8.REPO_ID, p8.REVISION, args.hf_cache)

    import json
    report = {}
    ne = args.max_experts
    for proj in ("gate", "up", "down"):
        W = load_all_experts(ck, args.layer, proj, ne)  # (E, R, C)
        E, R, C = W.shape
        mean_w = W.mean(axis=0, keepdims=True)
        resid = W - mean_w
        e_w = (W ** 2).sum(axis=(1, 2))
        e_r = (resid ** 2).sum(axis=(1, 2))
        ratio = e_r / np.maximum(e_w, 1e-12)
        # shared-direction structure: SVD of stacked residuals (flatten experts into rows)
        X = resid.reshape(E, -1)  # (E, R*C)
        # covariance across experts: how aligned are residuals?
        norms = np.sqrt((X ** 2).sum(axis=1, keepdims=True)) + 1e-12
        Xn = X / norms
        G = Xn @ Xn.T
        off = G[~np.eye(E, dtype=bool)]
        # population mean matrix SVD — how compressible is the shared part
        sv_mean = np.linalg.svd(mean_w[0], compute_uv=False)
        tot = (sv_mean ** 2).sum()
        cum = np.cumsum(sv_mean ** 2) / tot
        rank90 = int(np.searchsorted(cum, 0.9)) + 1
        # oracle: per-expert residual low-rank compressibility — mean over experts of rank-r energy capture
        caps = {}
        for r in (8, 16, 32, 64):
            vals = []
            for i in range(min(E, 16)):
                sv = np.linalg.svd(resid[i], compute_uv=False)
                vals.append(float((sv[:r] ** 2).sum() / max((sv ** 2).sum(), 1e-12)))
            caps[f"residual_rank{r}_capture_mean"] = float(np.mean(vals))
        report[proj] = {
            "residual_energy_ratio_mean": float(ratio.mean()),
            "residual_energy_ratio_p10": float(np.quantile(ratio, 0.1)),
            "residual_energy_ratio_p90": float(np.quantile(ratio, 0.9)),
            "residual_cosine_offdiag_mean": float(off.mean()),
            "residual_cosine_offdiag_absmax": float(np.abs(off).max()),
            "mean_matrix_rank90": rank90,
            "matrix_shape": [int(R), int(C)],
            **caps,
        }
        print(proj, json.dumps(report[proj], indent=1)[:400], flush=True)
        del W, resid, X, Xn, G

    (out / f"CEILING_TEST_layer{args.layer}.json").write_text(json.dumps({
        "layer": args.layer, "n_experts": ne, "runtime_s": time.time() - t0, **report}, indent=2))
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
