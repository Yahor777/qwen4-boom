# Phase 5 GPU Sub-1-Bit Functional Quantization — предварительный план

Ветка: `devin/phase5-gpu-functional-qat`, база `devin/phase2c-sensitivity-codec`. `main` не изменяется, merge не выполняется.

## Цель и граница вывода

Проверить, может ли functional quantization всех 256 routed experts representative layer 10 сохранить routed mixture при effective storage не более 1.12 bit/original expert parameter. Это isolated-layer research screen, а не полная репликация end-to-end QMoE и не production runtime.

Tesla T4 используется только как research GPU. Результаты скорости/памяти T4 не являются evidence для RX570.

## Предварительно зафиксированные gates

G1 storage: физический размер quantized expert representation, включая min/max scales, UINT16 dictionary payload, row offsets, dictionary и serialization metadata, должен быть ≤1.12 effective bits/original expert parameter.

Для одного Qwen expert: 3 × 512 × 2048 = 3,145,728 parameters; budget = 440,401.92 bytes/expert. Baseline row offsets + BF16 min/max + amortized shared dictionary overhead составляет около 0.06266 bit/parameter до payload. Для независимого ternary entropy payload это требует zero fraction примерно ≥0.7515; реальный fixed-to-variable dictionary может отличаться от entropy bound и измеряется отдельно.

G2 quality: на disjoint validation mean routed mixture relative L2 ≤5%, p90 ≤10%. Оценивается joint routed mixture с router-weighted top-8 contributions.

G3 coverage: full-layer GO возможен только при достаточной поддержке всех 256 experts. Validation support <8 считается BLOCKED; 8–31 low-confidence; ≥32 sufficient для subset screen. Success subset не считается full-layer success.

G4 domains: не должно быть catastrophic regression в отдельных доменах. Любой доменный p90 >25% считается catastrophic regression для этого screen независимо от aggregate mean.

G5 expansion: expansion или full compression разрешены только при одновременном G1+G2+G3+G4. При провале full compression не запускается.

## Experiment 0 — CPU preparation

1. Зафиксировать GPU/driver/CUDA/free VRAM/torch availability/processes/RAM/disk в `GPU_ENVIRONMENT.json`.
2. Проверить наличие оригинальных BF16 expert weights pinned revision `e45bb9529f2e6c3f4c2c91984926a3e1619f296d` через HTTP range reads без скачивания полного checkpoint.
3. Проверить и при необходимости заново получить runtime routed activations layer 10. Зафиксировать, что они являются runtime activations controlled surrogate runtime, если BF16 teacher inference недоступен.
4. Построить disjoint calibration/validation/test corpus из локальных domain files. Calibration используется для Hessians/training; validation — только для decision metrics; test резервируется и не используется для выбора метода.
5. Проверить exact token-level overlap calibration/validation/test. Любое пересечение делает split invalid для quality gate.
6. Весь download/documentation/preprocessing выполняется на CPU.

## Experiment 1 — Correct QMoE baseline

Scope: representative layer 10, routed experts only, shared expert не сжимается, E256 и top-8 сохраняются.

Метод:

1. Original BF16 expert weights `model.language_model.layers.10.mlp.experts.gate_up_proj` и `down_proj`; fused gate_up разделяется на первые 512 rows gate и вторые 512 rows up после проверки architecture convention.
2. Routed conditional Hessians только по calibration tokens, где expert входит в runtime top-8.
3. QMoE cap tokens per expert: не более `4 * mean_slots`, где `mean_slots = 8*T/256`; deterministic первые routed rows в calibration order.
4. Full-row asymmetric ternary `{row_min,0,row_max}` без alpha search/clipping.
5. `percdamp=0.1`, GPTQ blocksize128, actorder off, correct compensation от dequantized ternary value.
6. gate/up используют один input Hessian; down использует intermediate activations uncompressed reference expert.
7. Actual QMoE fixed-to-variable UINT16 dictionary coding из официального репозитория commit `9110baa9466f2a7d8590e3c5dc3a5e11f7446604`; roundtrip/lossless проверка на sample rows.
8. Отдельно измеряются raw fixed 2-bit payload, independent ternary entropy lower bound, actual dictionary payload, row offsets, scales, dictionary/metadata и total bits/original parameter.
9. Сравнение с существующими Q2/Q3 baseline из Phase 3 только как контекст; они не считаются sub-1-bit candidates.

Метрики:

- conditional per-expert nonlinear output relative L2 на validation rows;
- router-weighted joint routed mixture relative L2 после замены quantized contributions;
- mean/p90/max и per-domain статистики;
- support counts для всех 256 experts;
- fallback/insufficient-support counts;
- peak VRAM и GPU seconds для каждой стадии.

## Experiment 2 — functional QAT только при условии

Запускается только если Experiment 1 имеет storage ≤1.12 bits/parameter, но не проходит quality gate. Это принципиально отличается от повторения failed post-hoc ternary: optimization target — nonlinear expert output и router-weighted mixture на real routed activations, а не независимая matrix error.

Bounded subset: не более 8 representative experts из different frequency/domain strata, не более 5 минут GPU compute дополнительно и только внутри общего initial 15-minute GPU budget. Validation/test не используются для training.

Сравнение untrained vs trained строго при одинаковом physical byte format. E256/top-8 сохраняются, experts не удаляются.

## Evidence labels

- MEASURED: фактический эксперимент на текущих original BF16 expert weights и captured runtime activations.
- SURROGATE: любое использование activations/router/runtime, полученных из IQ3_XXS controlled runtime вместо full BF16 teacher.
- PROJECTED: масштабирование measured layer10 subset на layer/model.
- ANALYTICAL: theoretical entropy/storage estimates.

## Запреты

- Не скачивать полный checkpoint.
- Не коммитить weights, activations, большие binaries, secrets или caches.
- Не использовать validation/test для Hessians, calibration, training, selection или tuning.
- Не удалять experts и не менять E256/top-8.
- Не запускать production runtime/full compression после failure.
- Не выдавать T4 за RX570.
