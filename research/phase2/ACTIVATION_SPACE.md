# Phase 2: activation-space compression

## Сбор реальных активаций

Локально модифицированный `llama-imatrix` использовал eval callbacks llama.cpp. Патч сохранён как `experiments/llama_cpp_activation_dump.patch`; upstream llama.cpp не изменялся и не коммитился.

Источник активаций:

- core: ISTA GSQ-RCO IQ3_XXS;
- PLE: BF16;
- input: `calibration_2048.txt`;
- 2048 tokens, 4 chunks по 512;
- до 512 routed input vectors на tensor;
- routing ids для первого 512-token chunk;
- standard imatrix output `/home/ubuntu/data/qwen4_imatrix_calibration.gguf` (372 MiB, вне git).

Это реальные активации выбранного compressed runtime, но не точные активации BF16 reference checkpoint.

## Проверка структуры входов

Для layer 0 входы `ffn_gate_exps` и `ffn_up_exps` полностью совпали:

- max abs difference = 0;
- relative L2 difference = 0.

Это подтверждает, что gate/up получают один и тот же hidden input, а различия между expert imatrix rows в основном отражают routing frequency, а не разные входные распределения.

## Covariance spectrum bounded samples

Медианы по 40 layers:

| input | effective rank* | rank for 90% covariance energy | near-zero fraction |
|---|---:|---:|---:|
| gate/up input, dim 2048 | 97.1 | 254.5 | 0.00020 |
| down-proj input, dim 512 | 81.1 | 183.5 | 0.00212 |

\* rank spectrum ограничен 512 samples; это bounded estimate, не full covariance proof.

Вывод: активации не white-noise full-rank; есть measurable low-dimensional structure. Но сохраняются сотни effective directions, поэтому очень низкоранговая проекция входа не выглядит безопасной.

## Activation-aware down-proj SVD

Для selected experts использовалась covariance whitening. Важное методологическое исправление: covariance fitting и evaluation выполнены на disjoint halves calibration sample. Это предотвращает очевидное in-sample завышение результата.

Типичные activation-weighted relative errors:

| layer/expert | rank 32 | rank 64 | rank 128 |
|---|---:|---:|---:|
| 0/0 | 0.765 | 0.664 | 0.518 |
| 0/1 | 0.772 | 0.666 | 0.522 |
| 10/0 | 0.833 | 0.739 | 0.593 |
| 39/0 | 0.845 | 0.741 | 0.591 |

Rank 128 для down-proj input dim 512 уже стоит примерно 31.25% factor size без residual/metadata, но error остаётся около 52–60%. Rank 64 при 15.6% size даёт 66–75% error.

## Вывод

Activation-aware weighting улучшает low-rank approximation по сравнению с naive unweighted SVD, но недостаточно для quality-preserving aggressive compression. Дешёвый вывод: independent low-rank expert factorization как основной путь к 10 GB **не подтверждён**. Возможны более сложные activation-aware quantization/pruning methods, но low-rank alone выглядит непригодным.

## Ограничения

1. Только 512 samples/tensor и 2048 calibration tokens.
2. Активации зависят от уже квантованного core.
3. Diagonal imatrix — не covariance; covariance здесь оценена только по bounded raw samples.
4. Не выполнялся end-to-end PPL после activation-aware expert compression; cheap evidence уже показывает слишком большую error для приоритетного пути.
