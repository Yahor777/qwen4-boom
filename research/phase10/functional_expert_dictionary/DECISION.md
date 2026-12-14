# Phase 10 — Functional Mixture Reconstruction and Expert Dictionary Surgery: DECISION

## Вердикт

**NO-GO для expert-dictionary reduction семейства; Experiment 3/4/5 остановлены по pre-registered STOP-gate; GPU handoff не обоснован.**

Решающий измеренный факт: даже **non-deployable oracle с per-token оптимальными коэффициентами** почти не улучшает trivial dropping. На layer 10 (224 union experts, 96 validation + 96 test probe rows, exact BF16 expert outputs):

| k (dictionary) | restricted router | NNLS oracle (все k атомов) | OMP≤8+NNLS | unconstrained lstsq |
|---:|---:|---:|---:|---:|
| 62 | 0.389 | 0.378 | 0.381 | 0.375 |
| 125 | 0.195 | 0.188 | 0.191 | 0.184 |
| 172 | 0.099 | 0.095 | 0.097 | — |

(frequency selection, validation mean relative L2; p90 в 2–3 раза выше mean)

Разница между простым отбрасыванием missing experts и **оптимальной линейной рекомбинацией** оставшихся — всего 2–6% relative. Даже unconstrained least squares с отрицательными коэффициентами почти не помогает. Это значит: вклады missing experts **линейно невосстановимы** из функций других экспертов на тех же входах — эксперты функционально не-редундантны. Ошибка определяется irreducible missing coverage, а не выбором коэффициентов или router.

## Gate analysis

Бюджетные размеры словаря (coordinator): ~125 экспертов при 2bpw, ~83 при 3bpw, ~62 при 4bpw.

| k | budget context | validation mean/p90 (лучший oracle, frequency) | gate 0.05/0.10 |
|---:|---|---|---|
| 62 (quarter, ~4bpw) | fits 4bpw | 0.378/0.703 | fail в 7.6x |
| 83 (~3bpw) | fits 3bpw | 0.301/0.655 | fail в 6x |
| 125 (half, ~2bpw) | fits 2bpw | 0.188/0.557 | fail в 3.8x |
| 172 (67%) | exceeds budget even at 2bpw | 0.095/0.330 | fail в 1.9x |

**Minimum required expert count**: даже k=172 (67% экспертов) не достигает gate до квантизации; экстраполяция кривой требует k≳220 для mean~0.05, что при 2bpw стоит ~7.0 GB — в 1.8 раза выше бюджета 3.94 GB, и это до quantization error и metadata. Validation→test transfer стабилен (test немного лучше на высоких k), значит это не overfitting артефакт.

## Сравнение selection strategies (validation, nnls_full)

| selection | k=62 | k=125 | вывод |
|---|---:|---:|---|
| output_influence | 0.388 | 0.180 | лучший |
| frequency | 0.378 | 0.188 | практически равен |
| cooperative_omp (OMP-MoE-style) | 0.432 | 0.202 | хуже frequency |
| diversity_kcenter | 0.846 | 0.587 | catastrophic |
| random_control | 0.694 | 0.429 | намного хуже |

Functional-diversity selection catastrophic — разнообразие экспертов антикоррелирует с coverage routing mass. Cooperative greedy reconstruction selection не beats frequency на реальных Qwen4 функциях. Это прямая проверка premise OMP-MoE/DPMA-подобных методов на functional level: paper claims про downstream accuracy при 50% pruning не противоречат нашему результату — downstream accuracy tolerant к 0.1–0.2 relative function error, но наш target (0.05/0.10 pre-quantization) недостижим.

Дополнительные измерения:
- renormalized routing **хуже** restricted во всех конфигурациях (усиливает оставшихся экспертов сверх их истинного вклада);
- nnls_full ≈ omp8_nnls — oracle решения практически разрежены, ограничение в 8 атомов ничего не стоит, потому что дополнительные атомы всё равно не помогают;
- simplex-constrained ≈ nnls — простx-ограничение не является bottleneck.

## Почему семейство остановлено

Experiment 3 (structural surgery), Experiment 4 (deployable router), Experiment 5 (quantization) не запускались: обучать router имитировать недостаточный oracle бессмысленно (oracle gap уже catastrophic), а квантизация структурного кандидата, который fails до квантизации, запрещена инструкцией. Если бы deployable router даже идеально воспроизвёл oracle coefficients, ошибка осталась бы 0.18–0.38 на бюджетных k.

## Согласованность с предыдущими фазами

Это четвёртое независимое направление, закрытое одним и тем же свойством Qwen4 experts — функциональной нередундантностью высокой размерности: Phase 5 (permutation/weight sharing), Phase 8 (output width rank), Phase 9 (input subspace tail dependence), Phase 10 (cross-expert mixture replaceability). Общий механизм: каждый эксперт кодирует уникальную нелинейную функцию, зависящую от high-dimensional input detail, и её вклад не восстанавливается ни сжатием входа, ни сжатием ширины, ни рекомбинацией других экспертов.

## Следующая materially different гипотеза

Остающиеся незакрытые направления, не противоречащие измерениям: (1) merging/слияние экспертов с совместным retraining (DPMA-style learned prune-merge-absorb требует gradient training на calibration — за пределами CPU screen, но oracle ceiling из Phase 10 ограничивает и его: merge не может восстановить больше, чем optimal linear recombination, если merging линеен в output space; нелинейное merging — отдельный вопрос); (2) cross-layer allocation — перераспределение бюджета между слоями по sensitivity (water-filling в OMP-MoE), но layer-10 результат типичен и ceiling вряд ли качественно иной; (3) честный вывод программы: при 0.9–2 bpw и half/quarter expert count функциональная ошибка 0.1–0.4 неизбежна в любом из протестированных representation family — complete-model target ≤10 GB при сохранении качества требует либо fundamentally иного класса моделей (distilled dense small model), либо пересмотра бюджета/quality target.

## Ограничения evidence

- Surrogate GGUF capture activations, не full-BF16 teacher (наследуется от Phase 8).
- Только layer 10; full-MoE PASS — BLOCKED по инструкции, но вердикт не требует expansion: oracle failed на стартовом срезе.
- Probe rows внутри chunks каузально зависимы; splits contamination-safe на уровне chunks/documents, но positive certification в любом случае была бы BLOCKED.
- Oracle coefficients — non-deployable diagnostic по построению.
- Rows stratified random внутри splits; sample correlation не устранена полностью.

## Воспроизведение

См. `research/phase10/functional_expert_dictionary/REPRODUCE.md`. Canonical audit: `results/phase10/functional_expert_dictionary/DATA_AUDIT.json` (runtime ~299 с, peak RSS 2.45 GB, CPU-only, GPU не использовался, полный checkpoint не скачивался — 224 pinned expert slices layer 10).
