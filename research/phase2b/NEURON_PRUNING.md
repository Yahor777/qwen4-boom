# Phase 2B: functional neuron pruning

## Experimental setup

`experiments/phase2b_expert_functional.py` evaluates structured SwiGLU intermediate-neuron pruning. For each neuron j the corresponding gate row, up row and down-projection column are removed consistently.

Reference: dequantized IQ3_XXS routed expert outputs using real captured expert inputs. Routing ids exactly match router top-8 in the validated layer-0 sample. Router weights are normalized over selected top-8 as in llama.cpp.

Important limitations:

- layer-level routed-output error only;
- shared expert excluded;
- no downstream logit/PPL measurement;
- calibration/evaluation split inside bounded teacher-forced WikiText activations;
- reference is compressed IQ3_XXS runtime, not original BF16 checkpoint.

## Layer 0, 1024 tokens

Train/evaluation split: 512/512 positions. Unique active experts in the full sample: 225. Even with 1024 tokens, mean train occurrences per active expert are only about 18.7, so dense down-projection refit is statistically difficult for wide retention widths.

### Width scaling, output-contribution saliency

| retained width | parameter fraction | direct pruning error | independent refit error |
|---:|---:|---:|---:|
| 448 | 87.5% | 0.155 | 0.154 |
| 384 | 75.0% | 0.242 | 0.239 |
| 256 | 50.0% | 0.393 | 0.382 |
| 192 | 37.5% | 0.466 | 0.448 |
| 128 | 25.0% | 0.553 | 0.523 |
| 64 | 12.5% | 0.653 | 0.600 |

These are mean relative errors of the routed MoE component. They are large even before downstream nonlinear propagation. A 2× width reduction (256/512) leaves ~38–39% routed-component error; a 4× reduction leaves ~52–55%.

### Saliency comparison at width 256

| saliency | direct error | refit error |
|---|---:|---:|
| activation magnitude | 0.392 | 0.381 |
| output contribution | 0.393 | 0.382 |
| routing-weighted activation | 0.394 | 0.384 |
| weight magnitude | 0.623 | 0.489 |
| random | 0.569 | 0.456 |

Activation/output-contribution criteria clearly outperform weight magnitude and random. Independent refit gives only a small improvement once regularized toward original weights; it does not change the qualitative conclusion.

## Interpretation

The pruning direction is real: informative neurons exist and saliency is much better than random. Related work (AGC pruning, TENP, Fisher-MoE) therefore remains relevant. However the measured layer-level error is too large for the aggressive 2–4× width reduction needed by the storage target, at least without sophisticated compensation/training.

This is not a full falsification of all compensation-aware methods. It is a falsification of the cheap hypothesis that simple pruning plus small least-squares refit is sufficient in the available calibration regime.

## Decision

**NO-GO for simple functional neuron pruning as a cheap path to 2–4× expert width reduction. INCONCLUSIVE for advanced attribution/Fisher/coverage methods with larger calibration and task-specific evaluation.** The next meaningful experiment must use a stronger existing method rather than another naive SVD/magnitude variant.

## Layer 10, 512 tokens

Layer 10 is materially harder to prune than layer 0. Unique active experts: 183.

| retained width | direct error | independent refit error |
|---:|---:|---:|
| 448 | 0.259 | 0.261 |
| 384 | 0.378 | 0.382 |
| 256 | 0.570 | 0.576 |
| 192 | 0.649 | 0.657 |
| 128 | 0.734 | 0.744 |
| 64 | 0.832 | 0.845 |

Even 12.5% pruning (width 448/512) gives ~26% routed-component error. Refit does not help in this smaller sample. This cross-layer variation is critical: layer-0-only optimism would be misleading.

## Layer 39, 512 tokens

Layer 39 resembles layer 0 more than layer 10 but still shows large errors. Unique active experts: 202.

| retained width | direct error | independent refit error |
|---:|---:|---:|
| 448 | 0.148 | 0.149 |
| 384 | 0.237 | 0.236 |
| 256 | 0.399 | 0.390 |
| 192 | 0.489 | 0.475 |
| 128 | 0.584 | 0.563 |
| 64 | 0.709 | 0.679 |

## Cross-layer conclusion

Для width 256 (2× reduction) routed-output error составляет approximately 0.39, 0.57 и 0.40 в layers 0/10/39. Для width 128 (4× reduction): 0.55, 0.73 и 0.58. Это layer-level measurement до downstream propagation. Поэтому cheap structured neuron pruning не проходит screening для 2–4× reduction. Более advanced attribution/coverage methods остаются возможными, но требуют доказательства именно на held-out downstream quality.
