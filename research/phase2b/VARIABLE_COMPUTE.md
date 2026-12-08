# Phase 2B: variable compute experts

## Layer-level fixed top-k screen

Using real activations, exact routing ids and normalized router weights for layer 0, reference is full top-8 dequantized IQ3_XXS routed expert output. Shared expert is excluded because it is constant across compared variants; therefore errors are relative to the routed component only and are not end-to-end quality measurements.

| retained k | unnormalized joint relative error | renormalized joint relative error |
|---:|---:|---:|
| 1 | 0.628 | 1.418 |
| 2 | 0.416 | 0.870 |
| 4 | 0.181 | 0.427 |
| 6 | 0.093 | 0.185 |
| 8 | ~0 | ~0 |

If runtime reduces `n_expert_used`, llama.cpp-style weight normalization would renormalize retained weights; hence the renormalized column is the more relevant approximate runtime comparison. Even top-6 already has 18.5% routed-output error in this layer-level bounded sample. Top-4 has 42.7%.

## Interpretation

Router weights are small evidence by themselves, but direct output reconstruction shows that low-k approximation materially changes routed output. There is no support here for casually reducing active experts to 1–4 without compensation.

Dynamic top-k may still be useful when it occasionally selects k=8 for critical tokens and lower k only where sensitivity is low. However this experiment does not yet implement a reliable importance oracle or shared correction module. Super Experts literature also warns that rare experts can be critical even when aggregate contribution is small.

## Storage/computation distinction

Dynamic top-k can reduce active computation and potentially active memory traffic, but it does not reduce total stored expert bytes. It is therefore not a path to the ≤10 GB storage target by itself.

## Decision

**NO-GO for aggressive fixed low top-k without compensation. INCONCLUSIVE for adaptive top-k with critical-expert protection.** The next cheap experiment would be contribution-norm or output-sensitivity adaptive k evaluated on disjoint samples, but current evidence does not justify large implementation effort.

## Router mass concentration

Для 2048 captured tokens normalized top-k mass mean:

| layer | top1 | top2 | top4 | top6 |
|---|---:|---:|---:|---:|
| 0 | 0.259 | 0.437 | 0.682 | 0.853 |
| 10 | 0.209 | 0.364 | 0.612 | 0.817 |
| 39 | 0.205 | 0.360 | 0.612 | 0.819 |

Top1 превышает 50% normalized mass менее чем в 0.6% tokens; top4 никогда не достигает 90% в этих samples. Router mass intrinsically diffuse, что согласуется с большой reconstruction error low-k. Даже adaptive selection по router mass вряд ли сможет часто выбирать very low k без заметной ошибки.

## Cross-layer fixed top-k output error

Renormalized routed-output relative errors:

| layer | k=1 | k=2 | k=4 | k=6 |
|---|---:|---:|---:|---:|
| 0 | 1.343 | 0.859 | 0.423 | 0.182 |
| 10 | 2.186 | 1.328 | 0.661 | 0.328 |
| 39 | 1.878 | 1.163 | 0.566 | 0.262 |

Вывод усиливается: even k=6 causes 18–33% routed-component error. Low-k variable compute is not a viable unconditioned approximation.
