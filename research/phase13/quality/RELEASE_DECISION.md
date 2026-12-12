# Phase 13 — RELEASE_DECISION

Классификация: **MEASURED controlled-surrogate screen + ANALYTICAL release assessment**. Это не full-BF16 parity и не RX570 evidence.

## Вердикт

**RELEASE_NO_GO.**

Работающего standalone packed artifact ≤10GB нет. Ни один кандидат не проходит одновременно size и quality screen даже в controlled surrogate. Поэтому `RELEASE_GO` запрещён.

## Release matrix

| Критерий | Статус | Evidence |
|---|---:|---|
| RUNNABLE | PARTIAL_ONLY | controlled IQ3_XXS core + external PLE replacement запускается и генерирует текст; standalone packed модель отсутствует |
| SIZE_PASS | FAIL | quality-passing IQ4_NL PLE table занимает 11,520,258,048 bytes до core/runtime overhead |
| QUALITY_SCREEN | FAIL_FOR_SIZE_FEASIBLE_CANDIDATES | Scalar4/3/2 и PVQ17 проваливают gates; IQ4 проходит point-estimate screen, но не влезает в size budget |
| ORIGINAL_PARITY | BLOCKED | полный BF16 checkpoint отсутствует; controlled surrogate не является parity evidence |
| SPEED_PASS | BLOCKED | integrated packed runtime отсутствует; T4 diagnostic нельзя переносить на RX570 |
| VISION_PASS | BLOCKED | packed multimodal runtime отсутствует |

## Главный measured quality-size blocker

Controlled teacher-forced screen, gates: mean-domain KLD ≤0.03 и worst-domain KLD ≤0.05:

| PLE codec | bytes/row | PLE table bytes | mean-domain KLD | worst-domain KLD | top1 | verdict |
|---|---:|---:|---:|---:|---:|---|
| BF16 exact control | 256 | 40,960,917,504 | -0.000000334 | 0.000000273 | 1.000000 | identity pass |
| GGUF Q8_0 | 136 | 21,760,487,424 | 0.017997 | 0.042131 | 0.974230 | quality pass, size impossible |
| GGUF IQ4_NL | 72 | 11,520,258,048 | 0.026823 | 0.047703 | 0.955742 | quality pass point estimate, size impossible |
| Scalar Lloyd4 RMS | 66 | 10,560,236,544 | 0.032956 | 0.059622 | 0.948459 | quality fail даже без core budget |
| Scalar Lloyd3 RMS | 50 | 8,000,179,200 | 0.060527 | 0.163660 | 0.933333 | quality fail |
| Scalar Lloyd2 RMS | 34 | 5,440,121,856 | 0.147442 | 0.424861 | 0.908683 | quality fail |
| PVQ17/M17 | 17 | 2,720,060,928 | 0.376086 | 1.191137 | 0.834174 | catastrophic quality fail |

Exact identity control: mean-domain KLD `-3.344e-07`, top1 `1.0`. Следовательно harness не объясняет degradation.

Paired cluster bootstrap vs BF16 exact (диагностические 7 domain chunks):
- Q8 mean-domain difference `0.017997`, CI95 `[0.010045, 0.027385]`;
- IQ4 mean-domain difference `0.026823`, CI95 `[0.018169, 0.035595]`;
- PVQ17 difference `0.376086`, CI95 `[0.142008, 0.687003]`.

Даже если IQ4 point estimate проходит mean gate, CI upper уже выше `0.03`; это small diagnostic screen, не final quality proof. Главный вывод всё равно conservative: качество сохраняется только у вариантов, чья одна PLE table уже превышает 10GB или почти весь бюджет без core.

## Consecutive hidden propagation layers 9-12

Captured controlled hidden states for consecutive layers 9,10,11,12 (`CONSECUTIVE_CAPTURES_9_12.json`). Sampled relative L2 vs exact control:

| codec | layer9 | layer10 | layer11 | layer12 |
|---|---:|---:|---:|---:|
| IQ4_NL | 0.06657 | 0.06672 | 0.06919 | 0.07544 |
| PVQ17/M17 | 0.45089 | 0.44185 | 0.42631 | 0.42039 |

IQ4 error is not catastrophically amplified through 9-12, но остаётся measurable; PVQ error stays catastrophic and is not compensated downstream.

## Реальная генерация

Controlled autoregressive generation выполнена с full-coverage external rows и strict final run: см. `results/phase13/quality/GENERATION_SCREEN.json` и logs. Это реальная генерация, но не integrated packed codec evidence.

Ключевое ограничение: toy prompts проходят даже у PVQ17 несмотря на catastrophic KLD. Поэтому generation spot-check необходим, но недостаточен и не отменяет downstream screen.

## Data/contamination status

`CONTAMINATION_AUDIT.json` found zero exact 160-character shingle overlap between the diagnostic Phase8 screen and `data/phase2/calibration.txt` under the documented stride approximation. Но Phase8 corpus уже использовался в предыдущих research phases, поэтому он не является closed final test. Pretraining contamination unknown because Qwen4 training corpus unavailable. Closed final test not created: он не влияет на release decision, потому что ни один size-feasible candidate не дошёл до quality gate.

## Recovery/distillation

SlimQwen изучен: published recovery использует 120B/400B high-quality continual-pretraining tokens и производит 23A2B, не ≤10GB edge model. Это невозможно масштабировать на текущий T4 budget. Independent recovery pilot Agent2 на corrected handoff имеет negative validation slope: train fitting улучшается, validation ухудшается; положительной learning curve для scaling нет.

## Что является текущим лучшим runnable checkpoint

Лучший runnable evidence — diagnostic controlled surrogate: IQ3_XXS core + externally replaced PLE rows. Он не standalone, не packed, не ≤10GB, не original parity. Release artifact отсутствует.

## Exact quantitative blocker

Даже до core/MoE/runtime overhead quality-passing IQ4_NL PLE table требует **11.520GB decimal**, уже превышая total target **10GB**. Ближайший smaller Scalar4 вариант занимает **10.560GB** и при этом проваливает оба quality gates (`0.032956/0.059622`). Реально compact PVQ17 (`2.720GB`) catastrophic (`0.376086/1.191137`). Следовательно текущий same-architecture PLE approach не имеет feasible quality-size intersection.
