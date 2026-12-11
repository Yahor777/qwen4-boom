# Phase 12 — RELEASE_DECISION

Классификация: **MEASURED controlled-surrogate research decision**. Это не full-BF16 parity proof и не RX570 evidence.

## Решение

**RELEASE_NO_GO. Основной integrated candidate не выбран, потому что качественного упакованного кандидата не существует.**

Diagnostic build для инженерной интеграции не блокируется: controlled surrogate загружается и генерирует текст. Однако его нельзя распространять как release candidate или как компактную модель: физическое хранилище остаётся около **56.5 GB**, а quality gates катастрофически провалены.

## Статусы

| status | result | основание |
|---|---:|---|
| RUNNABLE | PARTIAL_CONTROLLED_SURROGATE_ONLY | `llama-cli` генерирует текст на T4; нет packed compressed checkpoint |
| SIZE_PASS | FAIL/UNVERIFIED | controlled surrogate физически `56,498,831,840` bytes; byte ledgers других агентов не являются моделями |
| QUALITY_SCREEN_PASS | FAIL | Phase12 joint mean domain KLD `0.416696512`, worst-domain math `1.211241768` при gates `0.03/0.05` |
| ORIGINAL_PARITY_PASS | UNVERIFIED | полный BF16 checkpoint отсутствует и не скачивался |
| SPEED_PASS | UNVERIFIED/ADVERSE | только `11.5–12.0 tok/s` на NVIDIA T4 controlled surrogate; нет RX570/Vulkan measurement |
| VISION_PASS | UNVERIFIED | controlled runtime text-only |
| LONG_CONTEXT_PASS | UNVERIFIED | тесты используют chunks по 512 tokens |
| RELEASE_GO | FORBIDDEN | нет quality-approved integrated artifact |

## Ключевые measured результаты Phase12

1. Sequential exact control прошёл alignment control: mean KLD `-3.344074e-07`, top1 `1.0`; значит regenerated sequential reference и positions согласованы.
2. Joint compressed PLE Scalar1 + layer10 QMoE residual на том же protocol: mean domain KLD `0.416696512`, worst-domain mean KLD `1.211241768` (math), top1 `0.836415`. Paired cluster bootstrap student-minus-exact: mean difference `0.416697`, CI95 `[0.181143, 0.724512]`; interval wide из-за 7 chunks, но далеко выше gate. Это хуже canonical Phase11 diagnostic (`0.144841535/0.289450966`), но protocol и corpus отличаются; оба результата катастрофический NO-GO.
3. Hidden-state damage не компенсируется downstream: mean relative L2 растёт `0.279323` на layer9 → `0.320898` на layer10 → `0.344333` на layer11.
4. Routed mixture damage layer10 максимален среди 9/10/11: mean relative L2 `1.298352`; layer11 остаётся `0.663046`.
5. Rank16 recovery не улучшает heldout:
   - independent validation endpoint: baseline rel-L2 `1.179378` → corrected `1.231167` (**-4.39%**, хуже);
   - progressive validation endpoint: baseline rel-L2 `1.303678` → corrected `1.393669` (**-6.90%**, хуже).
   Поэтому runtime injection не запускался: не было positive held-out signal.
6. Короткая generation diagnostic на T4 работает: exact `11.9 tok/s`, joint residual-replay `12.0 tok/s` в code prompt с `--reasoning off`. Это не RX570 evidence и не quality parity.

## Canonical Phase11 metrics, которые нельзя заменять Phase12 числами

- PLE-only mean domain KLD `0.099274731`
- MoE-only `0.081908692`
- joint `0.144841535`
- joint worst-domain `0.289450966`
- joint PPL ratio `1.046497`

Phase12 не опровергает эти числа; он добавляет independent-domain consecutive-layer screen и negative recovery evidence.

## Практический вывод для Agent1/2/3

Нельзя масштабировать rank16 independent/progressive recovery и нельзя считать joint compression близким к release. Следующий кандидат должен сначала показать held-out improvement локально, затем paired downstream improvement при одинаковых bytes/training compute. Инженерную интеграцию можно продолжать, но только как diagnostic/runtime plumbing, без release claim.
