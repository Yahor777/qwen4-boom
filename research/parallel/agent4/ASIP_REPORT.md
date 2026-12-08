# Agent 4: ASIP Stage A validation

## Что проверялось

Проверен единственный выбранный CPU-agent candidate из Agent 3: **activation-aware shared input projection plus quantized coefficients (ASIP-Q)**. Stage A ограничен projection-only BF16 factors; coefficient quantization и downstream quality не запускались, потому что primary stop criterion сработал уже на projection-only approximation.

Reference: dequantized mixed IQ2/IQ3 GGUF, не original BF16. Activations: существующие real teacher-forced English WikiText captures, 2048 rows/layer. Split: rows 0–1023 calibration, rows 1024–2047 validation. Domains: только English; multi-domain activation capture для ASIP не существовал и не собирался из-за budget/scope.

## Главный результат

**NO-GO для ASIP Stage A.** Даже самый широкий P2 config (`rg=1016`, `rd=255`) имеет mean routed validation error **50–74%** в зависимости от layer. Более compressed configs хуже. Это на два порядка выше stop threshold 5%.

| layer | config | captured input variance gate/up | captured input variance down | mean routed validation error | p99 routed error | mean active expert output error | random basis mean error |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | P2 | 1.000 | 0.794 | **0.503** | 0.910 | 0.637 | 0.880 |
| 0 | P3 | 0.994 | 0.655 | 0.622 | 0.960 | 0.751 | 0.962 |
| 0 | P4 | 0.957 | 0.696 | 0.637 | 0.975 | 0.754 | 0.985 |
| 0 | P6 | 0.913 | 0.563 | 0.723 | 0.990 | 0.828 | 0.995 |
| 10 | P2 | 1.000 | 0.704 | **0.740** | 0.903 | 0.774 | 0.901 |
| 10 | P3 | 0.978 | 0.552 | 0.832 | 0.970 | 0.864 | 0.967 |
| 10 | P4 | 0.909 | 0.595 | 0.856 | 0.998 | 0.880 | 0.987 |
| 10 | P6 | 0.845 | 0.460 | 0.893 | 1.005 | 0.919 | 0.995 |
| 39 | P2 | 1.000 | 0.779 | **0.593** | 0.875 | 0.723 | 0.909 |
| 39 | P3 | 0.986 | 0.653 | 0.685 | 0.946 | 0.812 | 0.968 |
| 39 | P4 | 0.938 | 0.689 | 0.697 | 0.969 | 0.820 | 0.990 |
| 39 | P6 | 0.889 | 0.573 | 0.750 | 0.983 | 0.866 | 0.997 |

## Interpretation по failure taxonomy

1. Activation covariance действительно содержит сигнал: activation-aware basis заметно лучше random orthonormal control.
2. Но этот сигнал недостаточен для function preservation. Даже почти полное input variance в sample covariance не сохраняет nonlinear expert output.
3. Shared down-input basis дополнительно теряет 20–55% variance в зависимости от layer/config.
4. Failure не является только coefficient quantization problem: coefficients не quantizeировались в Stage A, а ошибка уже catastrophic.
5. Следовательно, Stage B/C не имеют смысла в tested form.

## Sample-rank caveat

Calibration covariance построена по 1024 rows, поэтому rank максимум 1023. Для `rg=1016` captured variance gate/up равен 1.000 частично из-за sample-limited covariance. Это **не** использовалось как positive evidence; validation error всё равно измерялся на disjoint rows и остаётся catastrophic.

## Storage implication

Projection-only BF16 factors уже часто больше current mixed-quantized GGUF layer:

- layer 0 ratio vs current: P2 3.17×, P6 1.06×;
- layer 10 ratio: P2 2.93×, P6 0.981×;
- layer 39 ratio: P2 2.33×, P6 0.779×.

Только P6 в layer39 немного меньше current compressed bytes, но его routed error 75%. Более широкие configs требуют coefficient quantization просто чтобы стать storage-positive. Поскольку projection уже failed, quantization не тестировалась.

## Decision

**ASIP-Q: NO-GO в tested post-hoc projection-only form.** Это не доказывает impossibility trained/co-designed activation-aware factorization, но cheap post-hoc shared input projection не проходит even первый quality gate.

Raw: `results/parallel/agent4/asip_stageA_projection.json`, `asip_capture_manifest.json`, monitor `asip_run.json`.
