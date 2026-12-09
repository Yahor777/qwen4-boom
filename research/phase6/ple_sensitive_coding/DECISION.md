# Phase 6 — Projection-Sensitive PLE Transform Coding: DECISION

## Вердикт

**INCONCLUSIVE для end-to-end GO; sensitivity-aware transform coding не превосходит random/centered controls при равных байтах и не проходит predeclared 20% gate**

## Количественное основание

- Лучший transform codec без correction: `random_orth_uniform` validation mean **0.414192**, worst-domain **0.435469**, worst position **0.636508**.
- Исходный Scalar1: validation mean **0.426284**.
- Frozen PR #19 rank16 control: validation mean **0.398288**, worst-domain **0.423980**, worst position **0.638008**.
- Уменьшение mean от rank16 correction на Scalar1: **0.027996**; на sensitivity-mixed codec: **0.022186**. Это разделяет эффект самого codec и generic downstream correction.
- Sensitivity-aware codec лучше random control: uniform **False**, mixed **False**; sensitivity-mixed улучшает worst-position tail относительно random control: **True**.
- Centered original-coordinate control mean **0.416724** vs random orthogonal **0.414192**, sensitivity uniform **0.429616**, sensitivity mixed **0.427514**.
- Sensitive rank1/head correction: Scalar1 mean **0.417403**, sensitivity-mixed mean **0.423069**. Это один прямой test rank-16 correction с measurement subspace, restricted to top1 sensitivity eigenvector per head; он слабее generic rank16 и ухудшает Scalar1 worst-domain p90 до **0.569904** против **0.563795**.
- Предварительно зафиксированный 20% gate mean threshold: **0.3186304**; any pass **False**, uncorrected pass **False**, correction-combination pass **False**.
- Лучший метод overall: `scalar1_plus_rank16_rowfrozen` validation mean **0.398288**.
- Global top16 projection energy fraction: **0.129778** vs uniform **0.007812**; within-head mean top16 eigenvalue fraction **0.235022** vs uniform **0.125000**.
- Cross-head Frobenius fraction: **0.844457**; это доля cross-block matrix interactions, а не direct quality share. Она показывает, что global sensitivity не сосредоточена в independent per-head blocks.

## GO/NO-GO/INCONCLUSIVE

| вопрос | verdict | причина |
|---|---|---|
| End-to-end GO | **INCONCLUSIVE** | нет controlled runtime KLD/PPL compensated measurements |
| Scaling transform coding без end-to-end validation | **NO-GO по predeclared local gate** | uncorrected gate: False; correction-combination gate: False |
| Sensitivity-aware direction protection как гипотеза | **INCONCLUSIVE** | oracle/sensitivity неоднородны, но implementable equal-byte codec должен доказать functional gain |
| GPU validation следующим шагом | **только frozen rank16 candidate из PR #19** | transform codecs не масштабировать после failed gate; использовать exported artifacts без retraining validation |

## Рекомендация

Не заявлять end-to-end качество. Передать GPU-агенту `PHASE5_FROZEN_ADAPTERS_BF16.npz`, `TRANSFORM_CODEC_PARAMS.npz`, `PHYSICAL_ACCOUNTING.json` и `GPU_VALIDATION_SPEC.md`. Поскольку local gate не passed, не масштабировать transform coding дальше без нового математического обоснования; GPU validation имеет смысл прежде всего для frozen rank16 candidate из PR #19, а не для rejected sensitivity codec.

Подробный report: `PLE_TRANSFORM_CODEC.md`.
