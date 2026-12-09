# Phase 6 — Projection-Sensitive PLE Transform Coding: PLAN

## Предварительно зафиксированный gate

Это CPU-only bounded local screen, не end-to-end validation. Промежуточный positive gate для transform coding:

1. physical PLE representation, включая transforms, scales, codebooks, addressing и metadata, ≤2,900,000,000 decimal bytes;
2. validation mean gated PLE-output relative L2 не хуже `0.398288 * 0.8 = 0.3186304`, то есть минимум 20% relative reduction относительно лучшего PR #19 rank16 baseline;
3. worst-domain validation mean и worst observed validation position не хуже, чем у `embed_lowrank16_row` из PR #19 (`0.423980` и `0.638008` соответственно);
4. нет catastrophic degradation на unseen/singleton strata.

Если gate не выполнен, метод не масштабируется. Независимо от local result end-to-end verdict остаётся INCONCLUSIVE без controlled runtime KLD/PPL.

## Зафиксированная методология до измерений

- Teacher artifact: real bounded teacher из PR #19 (`teacher_activations_s256_all.npz`), без synthetic Gaussian inputs.
- Calibration используется для fitting transforms/codebooks/bit allocation/compact corrections; validation — только финальная оценка.
- Codec fitting sample: deterministic split-independent random rows, stratified по 16 heads; overlap с validation измеряется, но не используется для selection.
- Random/PCA/sensitivity transforms сравниваются при одинаковом row payload: 2 bytes BF16 RMS scale + 128 quantized bits = 18 bytes/row.
- Mixed allocation использует биты 0/1/2/3 на transformed dimension при сумме ровно 128 bits/row. 0-bit dimensions reconstructed through shared per-head mean only; это явно валидируется, а не скрытое удаление.
- Все shared transforms, means, codebooks, allocation tables, row addressing и alignment включаются в physical accounting.
- Direct random-access lookup сохраняется: decoding одной row не требует чтения neighbouring rows или всей таблицы.
- Не используются Multi-Hash, sparse reconstruction, обычное RVQ и dense projection overfitting.

## Анализ

1. Разложить projection Gram `P^T P` на within-head blocks и cross-head interactions для key/value projections.
2. Сравнить аналитическую sensitivity с calibration functional gain: relation between predicted projection-space error и measured gated output error.
3. Построить oracle curves: fraction of Scalar1/Scalar2 output-weighted quantization error removed by exact protection of top-k sensitive directions.
4. Оценить, почему global 2048-dimensional transform несовместим с independent row random access, и какая часть sensitivity доступна per-head transforms.

## Evidence labels

- MEASURED: реальные rows/weights/teacher bounded local evaluation.
- PROJECTED: full-table physical byte accounting по точной формуле.
- ANALYTICAL: Gram/eigen/block algebra.
- SURROGATE/BLOCKED: выводы о end-to-end KLD/PPL.
