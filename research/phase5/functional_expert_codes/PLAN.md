# Phase 5 PLAN — Functional Expert Factorization and Shared Residual Codes

Дата: 2026-12-09. Ветка: `devin/phase5-functional-expert-codes`. Режим: CPU-only, GPU запрещён.

## Цель

Проверить, может ли представление expert functions через shared bases и compact residual codes сохранить expert identities/top-8 routing и дать путь к ≤1.12 effective bits/original expert parameter при mean routed relative L2 error ≤5%, p90 ≤10%.

Это bounded feasibility screen, а не end-to-end validation полной модели.

## Заранее зафиксированные gates

### STOP gate

Если moderate 2x parameter compression даёт mean routed relative L2 error >20% или p90 >40% на validation в дешёвом subset screen, дорогие варианты и expansion до полного MoE layer не запускаются. Вердикт для гипотезы в tested form: NO-GO.

### GO gate

Кандидат считается перспективным только если одновременно:

1. physical effective bits/original expert parameter ≤1.12 или убедительно приближается к этому уровню;
2. mean routed relative L2 error ≤5%;
3. p90 routed relative L2 error ≤10%;
4. нет catastrophic domain regressions;
5. validation не используется для training, clustering, initialization, quantization calibration или threshold tuning;
6. coverage достаточен для заявленного вывода.

Если покрытие экспертов/доменов недостаточно, результат обозначается BLOCKED, а не PASS.

### Интерпретация subset screen

Положительный subset screen не является GO. Он только разрешает expansion. Отрицательный subset screen достаточен для STOP tested implementation, но не доказывает универсальную невозможность всех functional factorization методов.

## Методы

1. Exact independent expert baseline из original BF16 checkpoint.
2. Published-style SLBF: shared low-rank bases, per-expert adapters/mixing coefficients, weight-space reconstruction loss.
3. Functional SLBF: тот же класс представления, но joint nonlinear SwiGLU output loss.
4. ResCode-style residual restoration: cluster-shared dense restoration bases, cluster-shared low-rank residual factors, per-expert diagonal codes, output-guided fitting.
5. Quantization факторов после обучения: uniform affine 8-bit и 4-bit физическая упаковка.

Naive SVD, mean-expert averaging как самостоятельное решение и simple weight-space clustering не используются. Clustering в ResCode-style варианте строится по output distance на calibration slots, как описано в paper, а не по простой weight-space близости.

## Данные и leakage control

- Original expert weights: `Qwen/Qwen4-35B-A3B`, pinned revision `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`, HTTP range reads, без скачивания полного checkpoint.
- Routed activations: bounded CPU-only capture из локального llama.cpp IQ3_XXS surrogate runtime с BF16 n-gram table. Это реальные routed activations surrogate deployment, но не BF16 teacher activations; поэтому качество входного распределения помечается SURROGATE.
- Split по token rows: первые 512 rows calibration, следующие 512 rows validation.
- Validation не используется для обучения, clustering, quantization calibration или выбора гиперпараметров.
- Одна и та же activation/routing split используется для всех методов.

## Subset screen

Первичный cheap screen: layer 0, top-32 routed experts по calibration-only frequency только для выбора measurement subset. Это не достаточное coverage для полного вывода; full-layer claim будет BLOCKED, если expansion не выполнен. Frequency используется не как importance metric и не как compression allocation, а только для выбора дешёвого measured subset. Validation frequency и validation outputs не участвуют в выборе subset.

Compression targets: 2x и 4x parameter compression до quantization. Physical accounting включает bases, residuals, codes, coefficients, scales, indices, alignment и container metadata. Effective bits считаются относительно original BF16 expert parameter count того же measured expert scope.

## Метрики

Для каждого candidate:

- mean/median/p90/max routed relative L2 error;
- simultaneous routed mixture relative L2 error на rows, где все top-8 experts входят в measured subset;
- active expert slot error;
- compounded gate/up/down nonlinear SwiGLU error;
- physical bytes и effective bits/original parameter;
- active FLOPs по сравнению с exact expert execution;
- возможность execution без materialization полных исходных матриц.

Evidence labels: MEASURED, PROJECTED, ANALYTICAL, SURROGATE. Результаты на IQ3 activation distribution не называются BF16 end-to-end validation.

## Известные ограничения заранее

- Нет BF16 teacher runtime end-to-end на доступном CPU/RAM.
- Нет multi-domain separated activation capture в cheap screen; catastrophic domain regressions не могут быть полностью исключены.
- Полный checkpoint не скачивается.
- Если 2x STOP сработает, 4x/quantization не оптимизируются расширенно; могут быть выполнены только уже дешёвые accounting/control measurements.
