# Phase 9 — DECISION: Context-Gated PLE Functional Representation

## Вердикт

**NO-GO для deployable quality claim и NO-GO для naive low-rank/context-gated representation как доказанной замены PLE. INCONCLUSIVE/BLOCKED для exact end-to-end quality compact mixed6 candidate, потому что controlled downstream evaluation ещё не выполнена, а локальная validation не является representative multi-document evidence.**

Есть ограниченный positive mechanism result: contextual gate действительно в основном сохраняется one-bit/compact representation, а функциональная ошибка dominantly concentrated in value reconstruction. На этом основании удалось построить физически exact compact mixed6 layout на **2.894923104 GB**, который локально лучше Scalar1 и equal-byte random control. Однако unseen improvement small, PR30 downstream mixed10 уже катастрофически выше KLD target, поэтому compact mixed6 — только cheapest falsification candidate, не GO.


## Prior-art constraints actually applied

Phase9 не повторяет уже закрытые направления: PR7 нашёл 0 exact duplicates и covariance rank90 109/128, поэтому broad lossless/duplicate compression не повторялся; PR10 установил, что independent row quantization baseline Scalar1 уже fits arithmetic но degrades heldout quality, а metadata/random-access accounting обязателен; PR11 закрыл zero-PLE, exact retention и compositional replacement для general domains; PR12 закрыл exact hot rows + sparse reconstruction для rare/unseen; PR15 закрыл bounded additive dictionaries и deterministic multi-hash shared tables. Поэтому Phase9 тестирует именно computational function K/V/gate/convolution и exact nested byte layout, а не повторяет эти replacement schemes.

## Exact operator verification

Local exact reference reproduces teacher artifacts bitwise for key/value/output на всех 14 sequences: max abs error **0.0**. Architecture confirmed: 16×128 rows -> width2048; `Wk [8192,2048]`, `Wv [2048,2048]`; 4 hyper-connection streams of width2048; zero-centered RMSNorm `(1+weight)`; signed square-root gate; sigmoid; grouped norm; causal depthwise convolution kernel4 dilation3; output is delta added downstream to hidden residual. PLE tensor lives at decoder layer index1 (`layers.1.ple`) after full layer0.

## 1. Does one-bit PLE preserve the gate?

**Mostly yes locally, but not perfectly and this does not imply quality.**

Validation gate-value metrics for Scalar1:

- Pearson **0.998207**, Spearman **0.992326**
- top-10% absolute-gate overlap **0.934449**
- position-level importance overlap from component analysis **0.902235**

Scalar2 validation: Pearson **0.999648**, top10 **0.976290**. Mixed7 combined validation: Pearson **0.998749**, top10 **0.942817**.

Gate errors are context-dependent: Spearman between query norm and Scalar1 D gate absolute error **-0.389223**. Count↔gate correlation is weak positive, not GateRQ-style negative: exact count Spearman **0.071694** on this bounded Qwen4 corpus.

## 2. Which component dominates functional error?

**Value reconstruction dominates.** For Scalar1, mean output error decomposition over all bounded sequences:

- full D quantK+quantV **0.433189**
- quantK+exactV **0.091083** (**21.03%** of D)
- exactK+quantV **0.436243** (**100.71%** of D)

These shares are nonlinear diagnostics, not additive proof; B/F and C/E mathematically collapse because V does not enter the gate. Convolution does not create the dominant error: mean conv/preconv error ratio **0.495818** for Scalar1, with strongest same-position propagation correlation **0.831783** and weaker lag3/6/9 correlations.

Per-head linear attribution for Scalar1 validation: bigram heads carry **54.28%** of key error energy and **65.50%** of value error energy; trigram heads carry the remainder.

## 3. Is there a physically feasible alternative representation?

**Physically yes; quality-proven no.**

Best exact-layout candidate:

| candidate | bytes GB | validation mean | unseen mean | worst-domain mean |
|---|---:|---:|---:|---:|
| Scalar1 canonical scale | 2.880064512 | 0.426284 | 0.430549 | 0.443429 |
| compact mixed6 frequency+joint | **2.894923104** | **0.370924** | **0.407928** | **0.418909** |
| compact mixed6 random equal-byte | 2.894923104 | 0.415955 | 0.419948 | 0.432408 |

Scale compression is the real enabler: 2-byte BF16 scale ->1-byte per-head codebook index costs essentially no local quality (`0.426284` -> `0.426275`) and frees **160,003,584 bytes**, enough for 6.25% Scalar2 upgrades.

Naive low-rank/shared latent compression is closed analytically for strict fidelity: context-joint mean rank99 **125.6/128**, mean rank99.9 **128.00/128**, max **128/128**. Corrected normalized cross-head bilinear interaction is substantial: mean off-diagonal **0.261**, max **0.540**. This coupling does not make independent row coding impossible by itself, but it means independent per-head error metrics cannot be treated as independent output-error evidence. Because each sigmoid gate stream is scalar across all 2048 value channels, gate amplification is channel-uniform; it scales the whole value projection rather than selecting value channels.

## Context-gated dynamic decoding

GateRQ paper arXiv:2610.35985 verified; no official implementation/repository link found in arXiv HTML, no code copied. Its GPU/host tiered memory claims are not serialized total storage evidence here.

On Qwen4 bounded data, dynamic top-7%-positions-by-gate upgrading gives mean **0.416970** (scalar1 gate) and **0.416913** (exact oracle gate), barely better than Scalar1 and close to random static **0.414138**, while static frequency+joint mixed7 gives **0.368759**. Since exact-oracle gate does not materially help, the limitation is not merely one-bit gate estimation. Moreover, any residual bitplanes that may be read dynamically still count in serialized storage; dynamic reads cannot recreate missing information.

## 4. Does it generalize to unseen rows?

**Only weakly; representative validation is BLOCKED.**

Compact mixed6 frequency+joint improves validation mean vs equal-byte random by **10.83%**, but majority-unseen improvement is only **2.86%**. Unseen error remains **0.407928** and worst-domain **0.418909**.

Bootstrap is intentionally wide because there are only two chunks per domain: mixed7 combined output mean CI95 **0.2568651544196265–0.3500473350286484**. These chunks are not independent documents, so PASS cannot be claimed.

## 5. What information is irreversibly discarded?

- Fine value magnitudes/directions, especially for rare/unseen rows; this is the dominant functional loss.
- Cross-head coupled sensitivity: shared-output interference means independent row-wise error guarantees do not directly bound functional output error.
- Exact low-probability sign/magnitude details near quantization boundaries. Scale metadata is comparatively cheap to compress and is not the main loss.
- Once deep magnitude bits were never serialized, no contextual decoder, gate, or adapter can reconstruct them for free.

## 6. Robust adaptation result

Calibration-only analytic adapters do not rescue the representation:

| adaptation | validation mean | delta vs no adaptation |
|---|---:|---:|
| no adaptation | 0.370924 | 0 |
| value rank16 analytic | 0.389298 | +0.018375 |
| key rank16 analytic | 0.374167 | +0.003243 |
| gate affine8 | 0.372877 | +0.001954 |
| output bias8192 | 0.362025 | -0.008899 |

Only output bias gives a small improvement (~2.4% mean), insufficient and not independently validated. Dense/low-rank projection adaptation overfits or amplifies error.

## 7. Next cheapest falsification experiment

Implement compact nested mixed6 in the existing Agent4 runtime hook and run the PR30 independent-domain evaluation for compact mixed6 frequency_joint vs equal-byte random. Expected outcome is failure relative to mean/max KL 0.03/0.05 because stronger Mixed10 already measured **0.343892/1.132273** in PR30. If it unexpectedly passes, run tail/unseen/router analysis; if it fails, close compact mixed-rate PLE as a quality candidate.

## Evidence separation

- **MEASURED**: exact local operator reproduction, component/gate/scale/compact/adaptation metrics on bounded teacher rows, artifact sizes/hashes.
- **ANALYTICAL**: exact serialized byte layout, low-rank implications from operator spectra, dynamic-storage counting argument.
- **PROJECTED**: full-table byte totals under exact quota allocation.
- **NOT MEASURED**: downstream KLD/PPL of compact mixed6, independent multi-document generalization, reasoning equality.
