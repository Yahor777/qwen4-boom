# Phase 10 — Direct Value-Metric Discrete Coding

## Цель

Проверить, может ли тот же физический бюджет **17 bytes/row** дать существенно лучшую реконструкцию PLE Value, если оптимизировать сам дискретный код непосредственно в функциональной метрике

\[
L_h(x,q)=(x-q)^\top G_h(x-q),\qquad G_h=W_{v,h}^\top W_{v,h},
\]

а не только scalar scale/Euclidean distortion. Это research gate, не доказательство end-to-end качества модели.

## Ограничения и evidence policy

- CPU only; GPU не использовался.
- Полный BF16 checkpoint не скачивался.
- Validation/test не использовались для обучения codebooks, selector, thresholds или tuning.
- Каждая строка кодируется только из собственного original row value; validation usage statistics не используются.
- Teacher quantities являются diagnostic oracle, не deployable inference features.
- Все coordinate-descent результаты являются локальными оптимумами/fixed points, не global optimality proof.
- В таблицах явно различаются MEASURED, ANALYTICAL и diagnostic-oracle результаты; downstream KLD/PPL не заявляются.

## Experiment 1 — binary sign/scale codeword

Физический формат: **16 packed sign bytes + 1 scale-index byte = 17 bytes/row**.

Сравнивались:

- `A` canonical Scalar1 BF16 scale;
- `A2` canonical Scalar1 с existing Phase9 per-head scale codebook;
- `B` Euclidean-optimal sign scale, continuous diagnostic;
- `B2` Euclidean-optimal sign scale, exact 256-entry scale index;
- `C` value-metric optimal scale при original signs, continuous diagnostic;
- `D` value-metric optimized signs + continuous scale;
- `E` value-metric optimized signs + exact metric-fitted 256-entry scale index;
- `E2` value-metric optimized signs + existing Phase9 scale codebook;
- `F` joint value+small-key objective для \(\lambda\in\{0.01,0.03,0.1\}\); λ выбирается только по calibration output error;
- diagonal-Gram controls для разделения coordinate scaling и cross-coordinate interaction.

Для fixed scale использовался exact Gauss-Seidel coordinate descent:

\[
d=-2as_i,\qquad
\Delta L=2d(G_hr)_i+d^2G_h[i,i],\qquad r=q-x.
\]

Flip принимается только при \(\Delta L<0\). Аналитическое обновление проверено brute-force recomputation на sampled rows для каждого head. Использовались три deterministic initializations: original signs, signs of the metric-projected vector, and deterministic row-dependent random signs; выбирался лучший final objective. Scale selection по 256-entry codebook выполнялся exact exhaustive evaluation всех 256 candidates.

## Experiment 2 — small product vector codebooks

Так как binary coding оставляет большую Value error, проверен bounded small-block product/lattice diagnostic. Основной equal-byte candidate:

- block width 8;
- 16 blocks/row;
- 256 entries/block;
- 8 bits/block = 16 bytes/row shape indices;
- 1 byte/row scale index;
- total **17 bytes/row** plus shared BF16 codebooks.

Кодовые книги обучаются только на calibration-observed unique rows. Initial assignment — block-diagonal Mahalanobis nearest centroid; затем exact full-Gram block coordinate refinement. Scale выбирается exact exhaustive search по calibration-fitted 256-entry log-scale codebook под фактическим BF16-rounded decode `BF16(scale*shape)`, а не по unrounded continuous product. Controls: block4/K16 equal-byte, block8/K64 lower-rate, block-diagonal assignment without full-Gram refinement.

## Experiment 3 — cross-head error decomposition

Для каждого position вычислен exact linear residual

\[
\Delta V=\sum_h W_{v,h}(q_h-x_h).
\]

Отдельно измерены diagonal energy \(\sum_h\|W_{v,h}e_h\|^2\) и signed off-diagonal/cross terms \(\|\sum_hW_{v,h}e_h\|^2-\sum_h\|W_{v,h}e_h\|^2\). Для calibration-only coordination проверен exact first-flip oracle complement orientation целого serialized row code. Одна row сохраняет один код во всех contexts; validation co-occurrence не используется.

## Experiment 4 — full bounded PLE functional validation

Использован exact decomposed Qwen4 PLE path из Phase9: key/value projections, grouped RMSNorm `(1+weight)`, normalized dot gate, signed square-root gate, sigmoid, grouped normalization, causal depthwise convolution kernel4 dilation3. Измерены value/key/gate/gated/post-convolution error, p90/p99/max, per-domain и majority-unseen validation strata. Дополнительно использован PR34 compact independent capture как reduced-precision diagnostic: его embedding tensors имеют только F16 precision, query tensors отсутствуют, поэтому это не full causal validation.

## Предустановленный gate

Intermediate research gate: минимум **20% heldout functional-error reduction** против equal-byte optimized Scalar1. Это не final quality certification. Даже при прохождении gate потребовалась бы controlled Agent4 downstream evaluation; без неё KLD/PPL и quality GO запрещены.
