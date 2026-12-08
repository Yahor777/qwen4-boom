# Phase 3 GPU output-aware decision

## Вердикт

**NO-GO / STOP.**

Output-aware `g²`-weighted GPTQ даёт небольшое consistent улучшение относительно unweighted official-QMoE-core baseline при практически одинаковом physical size, но улучшение составляет только около **1–2% relative**. Абсолютное качество остаётся катастрофически ниже experimental gate. Направление в tested form не оправдывает продолжения compression work.

## Gate

Требование: candidate не проходит, если mean mixture error >5% или p99 >10%.

Лучший измеренный candidate:

- `g2_weighted_2bit_g64`;
- mean mixture error: **42.96%**;
- max p99: **74.89%**;
- mean individual expert output error: **62.93%**;
- physical size: **2.310–2.391 bits/parameter**.

Ternary candidate ближе к целевому размеру, но намного хуже по качеству:

- `g2_weighted_ternary_g64`;
- mean mixture error: **66.85%**;
- max p99: **120.16%**;
- physical size: **1.773–1.893 bits/parameter**.

Даже без учёта storage target качество не проходит gate примерно на порядок.

## Ответ на главный вопрос

**Нет.** В tested form output-aware weighting не даёт существенно лучшего качества при том же physical size.

Наблюдаемый эффект:

- ternary/group128 mean mixture improvement: **1.94% relative**;
- ternary/group64: **1.96% relative**;
- 2-bit/group128: **1.29% relative**;
- 2-bit/group64: **1.37% relative**;
- paired expert-level win rate: **70.2–86.4%** depending on config.

Это не noise-like inversion: большинство experts действительно немного улучшаются. Но размер эффекта слишком мал и не меняет практическое решение.

## Scope

Проверены layers 10 и 39, все 256 experts per layer были классифицированы по sample gate. Quantitative evaluation выполнена только для experts с достаточными samples:

- layer 10: 85/256 eligible, coverage 74.40% validation routed slots;
- layer 39: 106/256 eligible, coverage 76.15% validation routed slots.

Experts с insufficient samples не считались PASS и не заменялись. Поэтому joint mixture является simultaneous replacement всех eligible experts, а не доказательством полного all-256 compressed model. Так как blocked experts остались reference, полная замена была бы не лучше.

## Что проверено

- real routed diverse activations;
- calibration/validation split;
- correct gate/up/down inputs;
- official-QMoE-core matrix GPTQ baseline;
- direct RTN;
- route-conditioned unweighted GPTQ;
- novel `g²`-weighted GPTQ;
- ternary и 2-bit;
- group size 64/128;
- damping sensitivity 0.1 vs 0.01;
- sequential error compensation;
- packed storage, scales/zeros/metadata;
- random-access zlib blocks;
- decode overhead;
- expert output error и simultaneous weighted mixture error по domains.

## Что не проверено

- teacher KL;
- NLL;
- end-to-end downstream quality;
- exact end-to-end published QMoE;
- RX570/Vulkan performance.

Teacher KL/NLL не запускались после провала обязательного function-space gate: для них потребовался бы end-to-end quantized runtime, что является уже следующим engineering этапом, а не bounded quantization screen.

## GPU budget

Monitored primary workloads:

- activation capture: **140.63 s**;
- full all-eligible experiment: **333.37 s**;
- damping sensitivity: **52.87 s**;
- total primary: **526.87 s = 8.78 min**.

Дополнительный successful debug run: 57.12 s; короткие benchmark/positive-control runs добавляли несколько секунд. Даже conservative total остаётся ниже 15-minute budget. Peak GPU memory full run: **8.74 GiB**. Это Tesla T4 evidence, не RX570/Polaris/Vulkan evidence.

## Решение о дальнейших действиях

1. Не переходить к full-model compression.
2. Не строить production runtime на основе этого результата.
3. Не использовать `g²`-weighted GPTQ как достаточное исправление QMoE-style compression.
4. Не запускать дополнительный calibration refit: результат не intermediate, а явный STOP.
5. Любое дальнейшее исследование должно менять более фундаментальную часть подхода: training-aware quantization, joint gate/up/down error modeling, nonlinear downstream Jacobian weighting, expert-specific mixed precision или архитектурное co-design. Это уже выходит за рамки данного pilot.

`main` не изменялся. Merge не выполнялся. Full-model training не выполнялось.
