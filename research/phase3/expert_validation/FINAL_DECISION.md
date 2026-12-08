# FINAL DECISION — Phase 3 GPU Expert Validation

Дата: 2026-12-08
Ветка: `devin/phase3-gpu-expert-validation`

## Однозначный вердикт

**NO-GO для достижения complete standalone 10 GB модели без существенной потери качества с помощью проверенных структурных вариантов E160/E128 и текущей mixed precision.**

Ни один реально измеренный вариант не удовлетворяет одновременно:

1. полному размеру ≤10 decimal GB;
2. сохранению качества на разнородных доменах;
3. целевой скорости и памяти;
4. отсутствию calibration/validation leakage.

## Однозначный ответ на главный вопрос

**Реально работающего варианта, который обеспечивает максимальное сжатие при минимальной потере качества в рамках целевой постановки, нет.**

Если смотреть только на измеренные trade-off точки:

- **E160 PR8 output-influence** — лучший leakage-free measured quality candidate: mean PPL ratio 1.300, max ratio 1.941, но core уже **10.794943 GB** без PLE, то есть сам по себе превышает 10 GB.
- **E128 PR8 output-influence** — лучший полностью leakage-free strict-core-size candidate по размеру: core **9.213952 GB**, но качество неприемлемое: mean PPL ratio 1.840, max ratio 3.178, Polish PPL 16.69 против 5.25 baseline.
- **E128 local-frequency** выглядит лучше всех по качеству при том же размере, но результат **нельзя принять**, потому что обнаружены exact validation chunks в calibration для Python/math/JSON/Russian. Даже если временно принять его face value, English PPL всё равно 8.56 против 4.47 baseline, а complete model с even projected VQ4D PLE занимает примерно 11.77 GB.
- **E128 public-frequency** является leakage-free frequency control и сильно хуже local-frequency: mean PPL ratio 2.164, max ratio 3.453. Это показывает, что apparent success local-frequency в значительной степени связан с leakage/distribution match, а не с надёжным общим улучшением.

Следовательно, практический вывод такой: **структурное удаление половины или трети experts разрушает domain-specific функции модели раньше, чем достигается полный 10 GB бюджет.**

## Почему 10 GB математически не достигается проверенным путём

Физически построенный E128 core занимает **9.213952 GB** и уже почти исчерпывает бюджет без PLE. Но complete standalone модель должна включать PLE/context subsystem:

- E128 core + projected VQ4D PLE ≈ **11.774009 GB**;
- превышение бюджета: **1.774009 GB**;
- для strict 10 GB core нужно уменьшить ещё на **19.25%**;
- E160 core уже **10.794943 GB** даже без PLE.

При этом projected VQ4D PLE сам не является полностью validated quality-preserving component. Следовательно, даже идеальное сохранение текущего E128 quality — чего нет — всё равно не закрывает бюджет.

## Почему качество не сохраняется

End-to-end результаты показывают сильную expert specialization:

- JSON/tool почти не деградирует;
- Python деградирует умеренно;
- English/Polish/Russian деградируют сильно;
- degradation не виден, если смотреть только aggregate или JSON-like data.

Примеры physical end-to-end PPL:

| candidate | English | Polish | Russian | math | mean ratio | max ratio |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 4.465 | 5.251 | 7.287 | 3.552 | 1.000 | 1.000 |
| E160 PR8 | 8.668 | 7.552 | 7.733 | 4.935 | 1.300 | 1.941 |
| E128 PR8 | 12.253 | 16.687 | 12.372 | 6.210 | 1.840 | 3.178 |
| E128 public-freq | 11.061 | 14.365 | 10.529 | 7.477 | 2.164 | 3.453 |

Logits KL подтверждает, что это реальное изменение распределения, а не артефакт PPL.

## Почему mixed precision не спасает текущий результат

Новая exact mixed-precision allocation не была измерена, потому что original BF16 checkpoint отсутствует, а локальный GGUF уже lossy IQ2/IQ3. Из него нельзя восстановить высокую precision для важных experts. Даже если бы additional compression была возможна, она должна была бы уменьшить E128 core ещё на 19.25% только для бюджета, при уже наблюдаемой потере качества от pruning. Нет evidence, что дальнейшее снижение precision компенсирует missing experts; предыдущие ternary/GPTQ experiments давали NO-GO.

## Почему router recalibration/retraining не меняет решение сейчас

Router recalibration не была полноценно выполнена и поэтому не может считаться опровергнутой universally. Однако:

1. zero-shot structural pruning уже удаляет функционально специализированные experts;
2. предыдущие measurements показали низкую cross-expert redundancy;
3. router может перераспределить выбор только среди survivors, но не восстановить отсутствующие expert functions;
4. полноценная adaptation требует original/high-quality checkpoint и training pipeline, выходящих за разрешённый scope.

Поэтому retraining остаётся гипотезой, а не validated путём к 10 GB.

## Скорость и память

Physical E128 ускоряет prompt processing с 44.24 до 60.98 tok/s на T4 hybrid, но generation остаётся около **13.43 tok/s** против целевых 100+. Peak VRAM около **2.996 GiB**, RSS около **10.44 GB** в текущем pipeline. Это не RX570 measurement, но целевой разрыв слишком велик, чтобы считать производительность доказанной.

## Final decision

**NO-GO.**

Не рекомендуется переходить к production runtime или полной компрессии на основе E128/E160 pruning. Единственное направление, которое ещё имеет исследовательский смысл, — честная leakage-free activation-aware selection plus retraining/adaptation на original или high-quality checkpoint с последующей mixed-precision compression. Но это уже новый training-aware research project, а не validated post-hoc compression path.

Основные artifacts:

- `research/phase3/expert_validation/GPU_EXPERIMENTS.md`
- `results/phase3/expert_validation/GPU_RESULTS.csv`
- `results/phase3/expert_validation/local_expert_error.json`
- `results/phase3/expert_validation/leakage_check.json`
- reproducible scripts в `experiments/phase3/expert_validation/`
