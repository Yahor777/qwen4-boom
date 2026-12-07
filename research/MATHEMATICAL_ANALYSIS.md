# Mathematical analysis

This document separates algebraic identities, exact compression bounds, and approximate structure hypotheses.  Raw measurements are in `results/*.json`.

## 1. Exact lossless compression bound

For independent BF16 weight elements treated as uint16 symbols, the zero-order Shannon entropy measured on representative samples was approximately:

- routed experts: **10.48–10.54 bits/value**
- linear/full attention: **10.56–10.59 bits/value**
- token embeddings/output head: **10.54–10.70 bits/value**
- n-gram rows: **10.47 bits/value**
- vision sample: **11.04 bits/value**

Since the source representation uses 16 bits/value, the corresponding zero-order entropy ratios are approximately **0.654–0.690**.  This means an ideal zero-order entropy coder could plausibly reach about 31–35% storage reduction before considering metadata, but **not** an order-of-magnitude reduction.

Measured exact codecs:

- raw zstd-3: about 0.777–0.805 of original bytes;
- raw zstd-19: about 0.767–0.798;
- bit-plane separation plus zstd-9: about 0.695–0.748 excluding container metadata;
- delta coding followed by zstd was worse than direct zstd;
- 4 KiB block deduplication found no useful duplicates.

All zstd roundtrips and all bit-plane/delta inverse transforms in the final audit were verified exactly by byte equality and SHA-256.  See `results/compression_audit.json`.

Interpretation: BF16 weights really do have low entropy, primarily because exponent/sign bits are highly nonuniform.  This confirms part of the DFloat11 motivation.  However, even the ideal zero-order entropy ratio near 0.65 is nowhere near sufficient for 105.842 GiB → <=10 GB.  Exact compression alone leaves tens of GiB.

## 2. Shared expert factorization

The target form is

\[
W_i = \sum_j A_{ij} B_j + R_i .
\]

For a matrix-valued shared input subspace, Phase 1 used

\[
W_i \approx C_i V,\quad C_i\in\mathbb{R}^{m\times r},\quad V\in\mathbb{R}^{r\times n},
\]

and for a shared output subspace

\[
W_i \approx B C_i,\quad B\in\mathbb{R}^{m\times r},\quad C_i\in\mathbb{R}^{r\times n}.
\]

Randomized SVD was used to construct common bases across eight seeded experts from layer 0.  Tensor-level findings:

- pairwise expert cosine similarity was near zero (absolute mean about \(7–9\times10^{-4}\));
- mean-expert prediction left relative Frobenius error about **0.935**;
- independent rank-128 approximations still left mean relative error about **0.739** (`down_proj`) and **0.786** (`gate_up_proj`);
- shared input rank-128 error was about **0.832** (`down_proj`) and **0.911** (`gate_up_proj`);
- shared output rank-128 error was about **0.898** (`down_proj`) and **0.896** (`gate_up_proj`).

Crucially, the residuals were not compressible enough to rescue the representation.  BF16 residual zstd ratios remained around **0.775**.  Including compressed residuals made total approximate encoded size approach or exceed the original tensor bytes at moderate/high ranks.

This does **not** prove that all expert structure is absent.  It does disprove the cheap version of the hypothesis for the sampled tensors: obvious global low-rank/shared-subspace redundancy is not present at a magnitude useful for extreme compression.

## 3. Shared expert co-compute identity

For output-like projections, define

\[
D_i = B C_i + R_i.
\]

Then for weights \(p_i\) and inputs \(h_i\),

\[
\sum_i p_i D_i h_i
= B\left(\sum_i p_i C_i h_i\right) + \sum_i p_i R_i h_i .
\]

The implementation numerically validated this identity on sampled `down_proj` experts:

- rank: 64
- max absolute difference: \(3.43\times10^{-7}\)
- relative L2 difference: \(3.21\times10^{-7}\)

The identity is correct, but with dense residuals it increases rather than decreases arithmetic:

- dense direct approximate FLOPs: 16,777,216 per evaluation for the sample configuration
- factorized plus dense residual: 17,563,648
- ratio: **1.046875**

Measured CPU time was consistent with this: factorized plus residual execution was slightly slower, not faster.  Therefore co-compute is only useful if the residual is extremely sparse/cheap **and** quality remains acceptable.  Sparse residual measurements were unfavorable: keeping only 10% of rank-64 residual entries still lost about 72.8% of residual Frobenius energy/error magnitude, while COO-like storage of even 25% density cost about 75% of the raw residual bytes before metadata overheads.

## 4. Dictionary/direct-LUT execution

For a block \(w_g\),

\[
w_g = \sum_j s_{gj}D_j[c_{gj}] + r_g
\]

implies

\[
\langle w_g,x_g\rangle =
\sum_j s_{gj}\,\mathrm{LUT}_j[c_{gj}] + \langle r_g,x_g\rangle,
\qquad
\mathrm{LUT}_j[c]=\langle D_j[c],x_g\rangle .
\]

The algebra is valid.  The engineering problem is cost.  Phase 1 measured a single expert matrix using NumPy/OpenBLAS on the VM CPU:

| block size | additive stages | relative Frobenius error | size ratio without residual | LUT slowdown vs dense |
|---:|---:|---:|---:|---:|
| 4 | 1 | 0.327 | 0.123 | 27.1× |
| 4 | 2 | 0.115 | 0.244 | 97.2× |
| 8 | 1 | 0.576 | 0.064 | 22.7× |
| 8 | 2 | 0.337 | 0.127 | 44.4× |
| 16 | 1 | 0.758 | 0.034 | 15.4× |
| 16 | 2 | 0.579 | 0.067 | 27.3× |

These are not GPU conclusions and not proof that a specialized kernel cannot help.  They are strong evidence that direct-LUT execution is **not automatically faster** than optimized matrix multiplication.  LUT construction is token-dependent and can dominate the nominal arithmetic saving.

## 5. N-gram embedding structure

Measured exact compression of the sampled n-gram rows was slightly better than other tensors but still limited:

- raw zstd-3 ratio about **0.777**;
- uint16 zero-order entropy ratio about **0.654**;
- no duplicate rows in a 4,096-row sample.

Approximate structure experiments were weak:

- product quantization at subdimension 16 had relative error **0.692** at estimated sample size ratio **0.096**;
- low-rank rank 32 had relative error **0.822** at an optimistic full-table ratio near **0.25**;
- low-rank rank 64 still had relative error **0.652**;
- a tiny learned index predictor explained only about **1.7%** of variance and reduced residual zstd size by only about **0.004%**.

The index predictor form

\[
E_i = f_\theta(i) + D[c_i] + R_i
\]

is not supported by the bounded evidence.  The measured rows behave as high-dimensional, weakly predictable vectors.  This does not eliminate the possibility of semantic/hash-structure-aware predictors, but a naive index-only predictor is not enough.

## 6. Performance-model implications

Using the measured checkpoint inventory, BF16 text generation reads approximately **6.15 GiB of active weights per token** if dense active weights, 8/256 routed experts per layer, and the output head are read once per token.  Components are in `results/performance_model.json`.

First-order upper bounds on the RX-570-class target are extremely unfavorable in the extreme streaming mode:

- exact BF16 streaming: about **0.015 token/s** at 100 MB/s SSD;
- uniform 4-bit hypothetical weights: about **0.061 token/s**;
- uniform 2-bit hypothetical weights: about **0.121 token/s**.

Even RAM-resident hypothetical 4-bit execution is only about **4.5 token/s** in the upper-bound model, before real-world inefficiency.  A hypothetical VRAM-resident low-bit model can cross 100 token/s only under assumptions that are not compatible with the measured total model size and the <=3 GiB runtime-VRAM target.

Therefore the 100+ token/s requirement is not merely a compression problem.  It requires a large reduction in bytes actually read per token, not just smaller total storage, plus an execution format whose decode overhead does not consume the savings.

## 7. What Phase 1 disproved or weakened

Disproved/weakened as cheap solutions:

1. exact byte compression alone reaching <=10 GB;
2. block deduplication as a meaningful source of savings;
3. delta coding improving over direct entropy compression;
4. obvious cross-expert mean/low-rank redundancy at useful strength;
5. dense-residual co-compute reducing arithmetic;
6. direct LUT execution being inherently fast;
7. naive n-gram index prediction materially reducing residual storage.

Not disproved:

1. custom order-0/conditional entropy coders approaching the measured uint16 entropy bound;
2. quality-losing quantization in the 1–2 bit regime;
3. architecture-aware n-gram pruning, swapping, retraining, or replacement;
4. expert merging/pruning with full-model quality evaluation;
5. distribution-preserving algorithmic execution that avoids reading inactive weights;
6. hardware-specific low-bit kernels that differ substantially from naive LUT gathering.
