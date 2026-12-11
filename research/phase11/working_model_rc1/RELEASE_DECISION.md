# Phase 11 — RELEASE_DECISION

## Вердикт

**RELEASE_NO_GO. RC1 не существует.** Нет интегрированного packed artifact, который можно загрузить как единую compact модель; имеющиеся compression components либо diagnostic/oracle, либо уже провалили quality screening. Byte-fitting ledgers не являются working model.

## Release gates

| gate | status | основание |
|---|---|---|
| RUNNABLE | **FAIL** | нет integrated packed loader/model artifact от Agent1+Agent2+Agent3; controlled research runtime — surrogate, не RC1 |
| SIZE_PASS | **UNVERIFIED** | hypothetical mixed6+QMoE+Q4_K_M DFlash2 ledger = 9,558,427,312 bytes, но exact integrated artifact отсутствует |
| QUALITY_SCREEN_PASS | **FAIL** | joint surrogate mean domain KLD 0.144842 >0.03, worst-domain mean KLD 0.289451 >0.05 |
| ORIGINAL_PARITY_PASS | **UNVERIFIED** | полный BF16 checkpoint не скачан/не использован; surrogate KLD не доказывает parity |
| SPEED_PASS | **UNVERIFIED** | нет end-to-end accepted tokens/s на Ryzen5600+RX570; T4 не является RX570 evidence |
| VISION_PASS | **UNVERIFIED** | интегрированный vision runtime/artifact не проверен |
| RELEASE_GO | **NO-GO** | обязательные RUNNABLE/QUALITY отсутствуют или провалены |

## Главный measured causal interaction result

В одном aligned controlled surrogate stream:

| arm | mean domain KLD | worst-domain mean KLD | top1 | PPL ratio |
|---|---:|---:|---:|---:|
| exact reference | 0.000001258 | 0.000003425 | 1.000000 | 0.9999997 |
| compressed PLE only | 0.099274731 | 0.196872641 | 0.905882 | 1.012420 |
| compressed MoE only | 0.081908692 | 0.173105069 | 0.910588 | 1.031092 |
| compressed PLE + MoE | 0.144841535 | 0.289450966 | 0.895686 | 1.046497 |

Joint error ниже additive prediction (`0.181182165`) на `0.036340630` mean domain KLD: joint/additive ratio `0.799425`. Это limited evidence частичной subadditive compensation, но **не recovery**: joint всё равно хуже каждого компонента отдельно и на порядок хуже gates. Paired block-bootstrap differences joint-vs-PLE и joint-vs-MoE положительны даже при широких интервалах из-за только пяти chunks.

Cross-layer propagation подтверждает отсутствие самовосстановления: joint mean hidden relative L2 `0.253831` на layer11, `0.339618` на layer20 и `0.330944` на layer30. Ошибка доходит до downstream layers и не исчезает.

PPL ratio joint `1.046497` формально ниже release threshold `1.05`, но это **не quality pass**: small corpus, teacher-forced clipped reference logprobs и insensitive aggregate PPL не отменяют catastrophic KLD/top1/domain degradation.

## Почему нет RC1

1. Agent1: DFlash2 integration — audit/projection, not integrated runtime; end-to-end target+draft acceptance отсутствует.
2. Agent2: packed compact MoE/recovery artifact отсутствует; PR36 oracle ceiling failed.
3. Agent3: PR39 PVQ — лучший known compact PLE codec, но pre-registered CPU gate failed (12.20% validation output-error reduction <20%; 7.41% majority-unseen). GPU не потрачен на заведомо слабый кандидат.
4. Joint compensation artifact отсутствует. Phase11 не выдумывает synthetic compensation.

## Ближайшая работающая конфигурация

Единственная реально запускаемая конфигурация в этом репозитории — controlled research surrogate `IQ3_XXS core + exact BF16 PLE` в instrumented llama.cpp. Она не является compact ≤10GB complete model, не является original BF16 и не является RC1.

Ближайшая byte-fitting hypothetical configuration — `mixed6 PLE + QMoE experts + Q4_K_M DFlash2` = **9,558,427,312 bytes**, но она не runnable integrated artifact и не quality-approved. Поэтому она не может быть experimental RC1.

## Evidence boundary

Phase11 causal interaction measurement — isolated teacher-forced surrogate diagnostic on Phase6 aligned corpus. Domains share 512-token chunks; это не final independent-domain release validation, не integrated codec validation и не autoregressive validation. Полный BF16 parity, vision, long context, RX570 speed и speculative correctness остаются unverified.
