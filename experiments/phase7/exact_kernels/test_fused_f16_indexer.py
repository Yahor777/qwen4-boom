#!/usr/bin/env python3
"""Reference correctness tests for direct-F16 pooled-key lightning indexing.

These tests prove the key type-conversion invariant and exercise deterministic
reference top-k selection. They are not Vulkan hardware execution evidence.
"""
import json
import numpy as np
from pathlib import Path

OUT = Path(__file__).resolve().parents[3] / "results/phase7/exact_kernels/FUSED_INDEXER_TESTS.json"


def finite_f16_values():
    bits = np.arange(65536, dtype=np.uint16)
    vals = bits.view(np.float16)
    return vals[np.isfinite(vals)]


def conversion_roundtrip_pass():
    vals = finite_f16_values()
    rt = vals.astype(np.float32).astype(np.float16)
    return bool(np.all(rt.view(np.uint16) == vals.view(np.uint16))), int(vals.size)


def score_reference(k16, q32, weights, mask):
    # Simulate the shader-visible inputs: current path upconverts F16 keys to F32
    # in get_rows then converts back to F16 in the shader; direct path reads F16.
    k_current = k16.astype(np.float32).astype(np.float16)
    k_direct = k16.copy()
    q16 = q32.astype(np.float16)
    scores = []
    for kk in (k_current, k_direct):
        s = np.zeros((kk.shape[0], q16.shape[0]), dtype=np.float32)
        for t in range(q16.shape[0]):
            for h in range(q16.shape[1]):
                qk = np.sum((kk * q16[t, h][None, :]).astype(np.float32), axis=1)
                s[:, t] += np.maximum(qk, np.float32(0.0)) * weights[h]
        scores.append(s + mask.astype(np.float32)[:, None])
    return scores


def stable_topk(scores, k):
    # deterministic reference tie-break: descending score, then ascending index
    return np.array(sorted(np.argsort(-scores, kind="stable"), key=lambda i: (-scores[i], i))[:k], dtype=np.int32)


def iterative_topk(scores, k):
    # Independent selection implementation: scan ascending and replace only on strict improvement,
    # so exact ties retain the lowest index. This cross-checks the sort-based reference.
    remaining = np.ones(scores.shape[0], dtype=bool)
    out = []
    for _ in range(k):
        best = -1
        best_score = -np.inf
        for i, score in enumerate(scores):
            if remaining[i] and (best < 0 or score > best_score):
                best = i
                best_score = score
        if best < 0:
            break
        remaining[best] = False
        out.append(best)
    return np.array(out, dtype=np.int32)


def run_case(name, n_kv=64, n_tokens=8, n_heads=4, dim=128, k=16, mode="random", seed=0):
    rng = np.random.default_rng(seed)
    k16 = rng.normal(size=(n_kv, dim)).astype(np.float16)
    q32 = rng.normal(size=(n_tokens, n_heads, dim)).astype(np.float32)
    weights = rng.random(n_heads).astype(np.float32) + 0.01
    mask = np.zeros(n_kv, dtype=np.float32)
    if mode == "ties":
        k16[:] = np.float16(0.25)
        q32[:] = 0.5
        weights[:] = 1.0
    elif mode == "near_equal":
        k16[:] = np.float16(0.25)
        q32[:] = 0.5
        weights[:] = 1.0
        # one half-ulp input difference near the center
        k16[n_kv // 2, 0] = np.nextafter(np.float16(0.25), np.float16(1.0), dtype=np.float16)
    elif mode == "masked":
        mask[: max(1, n_kv // 3)] = -np.inf
    elif mode == "boundary":
        pass
    cur, direct = score_reference(k16, q32, weights, mask)
    idx_cur = stable_topk(cur[:, 0], min(k, n_kv))
    idx_direct = iterative_topk(direct[:, 0], min(k, n_kv))
    return {
        "name": name,
        "n_kv": n_kv,
        "n_tokens": n_tokens,
        "scores_bitwise_equal": bool(np.all(cur.view(np.uint32) == direct.view(np.uint32))),
        "topk_identical": bool(np.array_equal(idx_cur, idx_direct)),
        "sort_reference_topk": idx_cur.tolist(),
        "iterative_direct_topk": idx_direct.tolist(),
    }


def main():
    conversion_ok, finite_count = conversion_roundtrip_pass()
    cases = [
        run_case("random_baseline"),
        run_case("exact_ties", mode="ties"),
        run_case("near_equal_half_ulp", mode="near_equal"),
        run_case("minus_inf_mask", mode="masked"),
        run_case("boundary_nkv_65", n_kv=65, mode="boundary", seed=3),
        run_case("boundary_tokens_1", n_tokens=1, mode="boundary", seed=4),
        run_case("boundary_tokens_9", n_tokens=9, mode="boundary", seed=5),
    ]
    result = {
        "evidence": "MEASURED reference test on this VM; not Vulkan execution evidence",
        "finite_f16_to_f32_to_f16_bitwise_roundtrip": conversion_ok,
        "finite_f16_values_tested": finite_count,
        "cases": cases,
        "pass": conversion_ok and all(c["scores_bitwise_equal"] and c["topk_identical"] for c in cases),
        "interpretation": "For finite values, F16 -> F32 -> F16 is bit-exact. If direct indexing preserves the same F16 arithmetic, layout, masks, and deterministic top-k implementation, selected indices are identical. Hardware shader execution remains unmeasured.",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2))
    print(json.dumps({"pass": result["pass"], "path": str(OUT)}, indent=2))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
