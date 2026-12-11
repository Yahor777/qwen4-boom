"""Recovery pilot: is compressed-model error systematically recoverable from inputs?

Uses exact PR47 handoff layer-10 data (3584 rows fp32):
  reference_input, reference_moe_output (teacher), qmoe_replacement_delta (compressed - native).
Test: ridge regression x -> delta on calibration chunks 0-3, validate on chunks 4-6.
If a full-rank linear map cannot reduce heldout error, low-rank nonlinear adapters
(already negative in PR47) are not the bottleneck — recovery needs data scale, not capacity.
Also compare per-domain and report learning curve at 25/50/100% calibration data.
"""
import json
import time
from pathlib import Path

import numpy as np

H = Path("/tmp/p13/handoff_layer10")


def main():
    t0 = time.time()
    x = np.fromfile(H / "reference_input.f32", dtype=np.float32).reshape(3584, 2048)
    delta = np.fromfile(H / "qmoe_replacement_delta.f32", dtype=np.float32).reshape(3584, 2048)
    ref_out = np.fromfile(H / "reference_moe_output.f32", dtype=np.float32).reshape(3584, 2048)
    cal = np.concatenate([np.arange(c * 512, (c + 1) * 512) for c in range(4)])
    val = np.concatenate([np.arange(c * 512, (c + 1) * 512) for c in range(4, 7)])

    def rel_err(pred_delta, rows):
        est = delta[rows] - pred_delta[rows]
        rn = np.sqrt((ref_out[rows] ** 2).sum(axis=1))
        en = np.sqrt((est ** 2).sum(axis=1))
        return float((en / np.maximum(rn, 1e-9)).mean())

    # baseline: no recovery — delta magnitude relative to reference output
    base_val = rel_err(np.zeros_like(delta), val)
    base_cal = rel_err(np.zeros_like(delta), cal)
    print(f"baseline relL2 cal {base_cal:.4f} val {base_val:.4f}", flush=True)

    results = {"baseline": {"cal": base_cal, "val": base_val}, "curves": []}
    for frac in (0.25, 0.5, 1.0):
        n = int(len(cal) * frac)
        sub = cal[:n]
        for lam in (1e-2, 1e0, 1e2):
            X = x[sub].astype(np.float64)
            Y = delta[sub].astype(np.float64)
            A = X.T @ X + lam * np.eye(2048)
            W = np.linalg.solve(A, X.T @ Y).astype(np.float32)  # (2048, 2048)
            pred = x @ W
            res = {"frac": frac, "lambda": lam, "n_train_rows": n,
                   "cal": rel_err(pred, cal), "val": rel_err(pred, val),
                   "w_norm": float(np.abs(W).max())}
            results["curves"].append(res)
            print(f"frac {frac} lam {lam}: cal {res['cal']:.4f} val {res['val']:.4f}", flush=True)
    out = Path("results/phase13/recovery")
    out.mkdir(parents=True, exist_ok=True)
    (out / "RECOVERY_PILOT.json").write_text(json.dumps({**results, "runtime_s": time.time() - t0}, indent=1))
    print("done", time.time() - t0, flush=True)


if __name__ == "__main__":
    main()
