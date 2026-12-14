"""Model-free CPU exactness tests for speculative verification semantics."""
import math
import random


def rejection_output_distribution_exact(p, q):
    """Closed-form output distribution of the upstream one-token rejection rule.

    q must be the actual normalized conditional distribution from which the draft
    token was sampled. The rule accepts x~q with min(1,p/q), then samples the
    positive residual max(0,p-q). This is the standard speculative-sampling identity.
    """
    assert all(x >= 0.0 for x in p + q)
    assert math.isclose(sum(p), 1.0, rel_tol=0.0, abs_tol=1e-9)
    assert math.isclose(sum(q), 1.0, rel_tol=0.0, abs_tol=1e-9)
    accepted = [min(px, qx) for px, qx in zip(p, q)]
    residual = [max(0.0, px - qx) for px, qx in zip(p, q)]
    z = sum(residual)
    if z == 0.0:
        return accepted
    return [a + r / z * (1.0 - sum(accepted)) for a, r in zip(accepted, residual)]


def test_greedy_match_verification_is_target_equivalent_even_for_bad_draft():
    rng = random.Random(10)
    for _ in range(200):
        width = 8
        target = [rng.randrange(50) for _ in range(width + 1)]
        draft = [rng.randrange(50) for _ in range(width)]
        out = []
        for i in range(width):
            if draft[i] == target[i]:
                out.append(draft[i])
            else:
                out.append(target[i])
                break
        else:
            out.append(target[width])
        mismatch = next((i for i in range(width) if draft[i] != target[i]), width)
        assert len(out) == mismatch + 1
        assert all(x == y for x, y in zip(out, target))


def test_rejection_identity_holds_for_arbitrary_normalized_topk_proposal():
    # A top-k-only proposal is mathematically valid if it is normalized and the
    # sampler really uses those top-k probabilities. Missing target mass is emitted
    # through the residual distribution. It need not cover the full vocabulary.
    p = [0.20, 0.20, 0.60]
    q_topk_renormalized = [0.50, 0.50, 0.0]
    out = rejection_output_distribution_exact(p, q_topk_renormalized)
    assert max(abs(a - b) for a, b in zip(out, p)) < 1e-12


def test_unnormalized_or_inconsistent_q_breaks_the_identity():
    # This is why selector normalization matters: the actual sampling law is the
    # normalized top-k vector, so reporting raw scores or an unnormalized subset as
    # q makes the verifier solve a different problem than the sampler generated.
    p = [0.20, 0.20, 0.60]
    actual_sampling_law = [0.50, 0.50, 0.0]
    reported_raw_q = [1.0, 1.0, 0.0]
    accepted = [sx * min(1.0, px / qx) if qx else 0.0
                for px, qx, sx in zip(p, reported_raw_q, actual_sampling_law)]
    residual = [max(0.0, px - qx) for px, qx in zip(p, reported_raw_q)]
    z = sum(residual)
    out = [a + r / z * (1.0 - sum(accepted)) for a, r in zip(accepted, residual)]
    assert max(abs(a - b) for a, b in zip(out, p)) > 0.05


def test_upstream_selector_normalization_shape_is_a_probability_vector():
    # Mirror the upstream loop: softmax over exactly the retained top-k transition
    # scores, then use the same vector both for sampling and for rejection q.
    scores = [3.0, 1.5, -0.5, -2.0]
    mx = max(scores)
    probs = [math.exp(x - mx) for x in scores]
    z = sum(probs)
    probs = [x / z for x in probs]
    assert math.isclose(sum(probs), 1.0, rel_tol=0.0, abs_tol=1e-12)
    assert all(x > 0.0 for x in probs)
    # Zero mass outside top-k is not itself an exactness violation; it only lowers acceptance.
