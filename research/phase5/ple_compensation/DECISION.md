# Phase 5 — Training-Aware PLE Error Compensation: DECISION

## Вердикт

**INCONCLUSIVE для end-to-end GO; bounded screen даёт только слабый positive signal для compact input-side low-rank correction и negative signal для dense/projection-side adaptation**.

Лучший scalar1 candidate по validation mean local PLE-output error: `embed_lowrank16_row` (0.398288 против 0.426284 у `none`, снижение mean error на 6.57%). На probe-singleton stratum: 0.396080 против 0.419966 (снижение на 5.69%).

## Количественное основание

- Target physical gate: scalar1 base PLE = **2.880064576 GB**; compact compensation добавляет не более **172,096 bytes** в evaluated adapter accounting и потому размер не является bottleneck. Scalar2 base уже **5.44012192 GB**, поэтому Scalar2 не может пройти целевой PLE budget ≤2.9 GB независимо от качества.
- End-to-end quality gate не проверен: controlled harness отсутствует, full BF16 inference невозможен без полного checkpoint, а retrained projections требуют core-weight patching.
- Best local scalar1 validation mean PLE-output error: **0.398288** (`embed_lowrank16_row`) против **0.426284** без compensation.
- Probe-singleton scalar1 local error: **0.396080** против **0.419966**.
- Это всё ещё далеко от Scalar2 no-compensation local error **0.225580**: лучший scalar1 candidate имеет примерно **1.77x** больший error. Compensation не закрывает основной quality gap.
- Dense retraining — clear overfitting/control failure: calibration error **0.030156**, validation **0.633853**, singleton **0.715327** против **0.419966** у `none`.
- Output-trained low-rank имеет похожее mean improvement (**0.399214**), но worst observed validation position **0.875613** хуже **0.734477** у `none`; поэтому downstream-output objective не доказал tail safety.
- LoRA+affine adaptation хуже baseline: validation **0.478347**, singleton **0.482756**.
- One-parameter scaling controls не дают material mean improvement (лучший reduction ~1.2e-5 против 2.8e-2 у rank-16), значит weak-positive low-rank effect не является trivial attenuation artifact.
- PR #15 controlled-surrogate references только для no-compensation: scalar1 mean/max domain KLD **0.095/0.186**, scalar2 **0.042/0.078**. Compensated candidates не имеют KLD measurements.

## GO/NO-GO/INCONCLUSIVE

| вопрос | verdict | причина |
|---|---|---|
| End-to-end GO при mean KLD ≤0.03/max ≤0.05 | **INCONCLUSIVE** | нет compensated end-to-end KLD/PPL evidence |
| Training-aware compensation как направление | **INCONCLUSIVE / weak positive только для compact input-side low-rank** | mean/rare local error немного уменьшается, но gap к Scalar2 остаётся большим и end-to-end evidence отсутствует |
| Scalar2 как student для target ≤2.9GB | **NO-GO by size** | base 5.440 GB до compensation |
| Dense projection retraining в проверенной форме | **NO-GO (bounded evidence)** | calibration error почти нулевой, но validation/singleton catastrophic — memorization, не generalization |
| Scaling compute без нового harness | **NO-GO** | дальнейшее обучение не отвечает на главный quality gate |

## Что именно выполнено

1. Изучены PR #11/#12/#15, архитектура PLE injection и surrounding layer0/layer1 hyper-connections.
2. Построен real teacher bounded functional extraction без synthetic Gaussian inputs.
3. Сравнены `none`, dense retrained projections, rank-16 row/output corrections и rank-4 LoRA+affine adaptation на Scalar1/Scalar2.
4. Проверены seven domains и unseen/singleton strata.
5. Выполнен projection sensitivity analysis и точный byte accounting.
6. Подготовлены `PLE_COMPENSATION.md`, `COMPENSATION_PARETO.csv`, `DOMAIN_RESULTS.csv`, `TRAINING_AUDIT.json`, `DECISION.md`.

## Рекомендация

Не объявлять GO и не масштабировать обучение до появления controlled end-to-end harness, который умеет patch'ить не только PLE rows, но и replacement/adapted projection weights. Текущий weak-positive signal слишком мал, чтобы сам по себе оправдать дорогой scaling. Если controlled harness появится без больших затрат, первым bounded candidate следует проверить `embed_lowrank16_row` на Scalar1; dense projection retraining использовать только как overfitting/control case. Без такого harness training-aware compensation в проверенной restricted post-hoc формулировке следует deprioritize относительно full-model distillation/retraining.

Подробный evidence report: `PLE_COMPENSATION.md`.
