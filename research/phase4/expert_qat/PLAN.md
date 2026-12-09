# Phase 4 expert_qat PLAN

## Цель и границы

Исследовать, можно ли сохранить архитектуру E256/top-8 и обучить expert weights работать в существенно более компактном quantized формате. Это research feasibility screen, не production implementation.

Базовая модель: `Qwen/Qwen4-35B-A3B`, pinned revision `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`. Полный BF16 checkpoint не скачивается. Используются HTTP range reads и ограниченный cache. Запланированный cache budget: максимум 2 GiB, включая imatrix и expert slices.

Эта ветка создана от `devin/phase2c-sensitivity-codec`. Ветки Phase 3 используются только как read-only источники результатов; main не изменяется.

## Pre-registered evidence labels

Каждый результат помечается одним типом:

- **MEASURED**: реально выполненное измерение на конкретных fetched bytes/data.
- **PROJECTED**: экстраполяция measured sample на полную модель.
- **ANALYTICAL**: математическая оценка без прямого измерения quality.
- **SURROGATE**: приближённая метрика, которая не является end-to-end validation.

PROJECTED/SURROGATE никогда не называются доказательством качества полной модели.

## Pre-registered final GO gate

GO для полной модели допускается только при одновременном выполнении всех условий на heldout data относительно качественного BF16 teacher:

1. Complete target artifact <= 10,000,000,000 bytes decimal, включая scales/zero-points/indices/alignment/container metadata.
2. E256 и top-k=8 сохранены для primary experiment.
3. Mean token-level KL <= 0.03 nats/token в каждом обязательном домене.
4. p90 token-level KL <= 0.10 nats/token в каждом домене; max KL не может быть катастрофическим outlier без отдельного объяснения.
5. Mean delta NLL <= 0.02 nats/token и ни один домен не хуже 0.05 nats/token.
6. Top-1 agreement >= 95% и same-top-p agreement >= 95% в каждом домене.
7. Домены: English, Russian, Polish, math, Python, JavaScript, structured JSON/tool calling.
8. Одинаковые tokenizer, prompts, chunk boundaries и scoring methodology у teacher и candidate.
9. Physical artifact size, peak RSS/VRAM, load time, prefill tok/s, decode tok/s и random-access latency измерены или явно помечены unavailable.
10. Quality validation не использует validation/test для training, threshold tuning или expert selection.

Если BF16 teacher end-to-end недоступен, максимально допустимый verdict — **INCONCLUSIVE**, даже при хороших local/surrogate метриках.

## Pre-registered bounded feasibility gates

Bounded screen считается полезным, только если выполняются следующие условия:

1. Physical packing roundtrip восстанавливает quantized payload bit-exactly для выбранного format.
2. Byte accounting включает packed indices, scales, zero-points/mins, alignment, per-tensor/per-expert metadata и serializable allocation table.
3. QAT/fake-quant optimization сравнивается с PTQ при одинаковом serialized byte budget и одинаковых inputs.
4. Calibration и validation разделены до обучения; validation не используется для выбора hyperparameters.
5. Улучшение QAT над PTQ измеряется на validation по заранее выбранной activation-weighted output error, а не только на training sample.
6. Результат считается encouraging при >=20% снижении validation squared output error относительно PTQ при том же format; это не quality GO.
7. Если используются synthetic inputs, результат автоматически SURROGATE и не может быть доказательством сохранения качества.
8. Если используются aggregate imatrix second moments без per-token rows, результат автоматически SURROGATE для nonlinear SwiGLU и MEASURED только для linear-output diagonal-weighted approximation.

## План experiments

### Experiment 0 — resources/teacher/data audit

- Проверить CPU/RAM/GPU/disk/torch availability.
- Проверить доступ к pinned HF metadata и selective expert ranges.
- Проверить наличие качественного BF16 teacher runtime.
- Проверить доступность public aggregate imatrix и его sha256.
- Явно зафиксировать, какие end-to-end метрики unavailable.

### Experiment A — uniform local QAT screen на representative expert slices

Scope: небольшое число representative experts/layers, fetched selectively. Primary: E256 не pruning; local screen не изменяет архитектуру.

Formats:

- affine Q2/Q3/Q4, group sizes 64/128/256;
- nonuniform Q2/Q3/Q4 Lloyd-style codebooks, group sizes 64/128/256;
- ternary только negative/reference baseline, не candidate winner.

Implementation:

1. Fetch exact BF16 expert tensors через HTTP ranges.
2. Decode teacher tensors locally.
3. Implement fake quantization modules with straight-through/continuous relaxation where applicable.
4. Implement deterministic calibration/validation input generation только если real per-token activations unavailable; label SURROGATE.
5. Use public aggregate imatrix second moments for activation-aware weighting where verified.
6. Compare PTQ vs QAT at identical physical bytes.
7. Measure local expert output error, package roundtrip and decode cost.

### Experiment B — precision allocation prototype

- Использовать activation-weighted sensitivity, output influence и layer-relative importance из Phase 3 как input, но не frequency-only.
- Построить allocation scripts for uniform Q3/Q4, mixed Q2/Q3, mixed Q2/Q3/Q4.
- Physical byte accounting сравнивает candidates at equal serialized budget.
- Не выполнять full-model claims без end-to-end validation.

### Experiment C — quantization-aware recovery prototype

- Optimize per-group scales/zero-points and, where memory позволяет, quantized weight adaptations with fake quantization.
- Losses: weighted linear output matching; SwiGLU output matching only if real/plausible inputs available, otherwise explicitly SURROGATE.
- Hidden-state/logits KL не обещаются без full teacher runtime.

### Experiment D — GGUF/storage/decode feasibility

- Physical packing implementation independent of llama.cpp integration.
- Analyze whether chosen layouts map to existing GGUF quantization types or need custom types.
- Measure CPU decode overhead on packed local samples.
- Do not claim GGUF compatibility unless an actual serialization parser/layout is implemented.

## Ожидаемые ограничения

1. На текущей VM нет GPU; CPU 8 cores, RAM около 31 GiB.
2. Полный BF16 teacher для logits end-to-end недоступен в этом environment без загрузки >105 GiB и нереалистичного CPU inference cost.
3. Доступный IQ3 GGUF runtime не является BF16 teacher; результаты относительно него не доказывают сохранение качества оригинальной модели.
4. Aggregate imatrix содержит counts/sums/second moments, но не per-token rows, router probabilities или domain labels.
5. Поэтому Phase 4 expert_qat может честно проверить local QAT feasibility и physical storage, но не final quality GO.

## Deliverables

- `experiments/phase4/expert_qat/` — implementation и reproducible scripts.
- `results/phase4/expert_qat/` — JSON/CSV measurements.
- `research/phase4/expert_qat/DECISION.md` — verdict и сравнение с Phase 3.
- tests для packing, quantization, allocation и split discipline.
