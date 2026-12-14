# Phase 2C: анализ математической деградации PLE

## Метод

Построены три раздельных probe типа:

1. **Correct-solution corpus**: 120 deterministic synthetic tasks, короткие correct statements для arithmetic, fractions, equations, percentages, simple algebra, multi-step и boundary text. Использовался для paired token-level NLL/KL. Это не benchmark free-form solving.
2. **Answer-selection probe**: те же вопросы с 4 answer variants; сравнение teacher-forced logprob вариантов. Это constrained selection accuracy, не полноценная генерация решения.
3. **Controlled single-head patching**: отдельные heads 0/4/8/12/15 квантизировались в 1 bit, все остальные rows оставались BF16.

Reference — IQ3_XXS core + BF16 PLE surrogate, не original BF16 model. Сравнение paired на одинаковых токенах. KL измерен локальным instrumentation `KLD_TOKEN_DUMP_PATH`; `p_diff = p_quantized - p_base` для target token.

## Важные ограничения probes

- Correct-solution corpus очень repetitive. Маленький mean ΔNLL иногда отрицателен, то есть quantized model случайно assigns чуть больше probability repetitive target tokens. Это нельзя интерпретировать как quality improvement.
- Built-in multiple-choice в llama.cpp несовместим с текущим PLE implementation из-за shared prefixes: `PLE n-gram embeddings do not support tokens shared by multiple sequences`. Поэтому использовался teacher-forced answer-variant protocol.
- Первая версия answer probe теряла positions из-за того, что llama.cpp perplexity не оценивает первую половину каждого 512-token window. Она дала только 11 полных tasks; confidence intervals широкие. Дополнительный aligned probe описан ниже.
- Эти probes не использовались для подбора quantization precision или других параметров.

## Correct-solution token-level results

| method | mean ΔNLL | mean KLD | p99 KLD |
|---|---:|---:|---:|
| scalar 1-bit PLE | -0.001713 | 0.003002 | 0.04651 |
| scalar 2-bit PLE | -0.000302 | 0.001805 | 0.02713 |

Negative mean ΔNLL не означает improvement: KL положителен и token distribution изменяется. Корпус repetitive, поэтому aggregate NLL нечувствителен к многим downstream errors.

### Token-type heterogeneity

| category | 1-bit mean ΔNLL | 1-bit mean KLD | 2-bit mean ΔNLL | 2-bit mean KLD |
|---|---:|---:|---:|---:|
| digits | -0.00613 | 0.00572 | -0.00388 | 0.00322 |
| math operations | +0.00115 | 0.00158 | +0.00413 | 0.00183 |
| special symbols | -0.00144 | 0.00047 | -0.00073 | 0.00031 |
| ordinary words | +0.00055 | 0.00252 | +0.00285 | 0.00148 |
| math terms | +0.02431 | 0.00806 | +0.00928 | 0.00459 |
| reasoning-like tokens | -0.00025 | 0.00029 | +0.00036 | 0.00023 |

Наибольший mean KLD и positive NLL degradation в этом corpus наблюдается у sparse math terms, а не у всех digits uniformly. Digits имеют высокий KL, но их target NLL часто смещается в обратную сторону из-за repetitive structure. Поэтому frequency/access count не является functional importance.

### Task-type heterogeneity

1-bit mean ΔNLL по task categories:

- arithmetic: +0.00478
- fractions: -0.00360
- equations: -0.00748
- percentages: -0.00518
- simple algebra: +0.00369
- multi-step: -0.00031
- boundary: -0.00014

Знак зависит от категории, поэтому aggregate corpus mean не является достаточной метрикой reasoning degradation.

## Answer-selection results, small positional probe

Первый paired answer probe содержал только 11 complete tasks из-за non-overlapping 512-token windows.

| method | base acc | quantized acc | Δacc | mean correct-answer ΔLP | CI95 |
|---|---:|---:|---:|---:|---|
| 1-bit | 7/11 | 7/11 | 0 | -0.0474 | [-0.1655, +0.0278] |
| 2-bit | 7/11 | 6/11 | -1/11 | -0.2214 | [-0.5418, -0.0162] |

Accuracy changes mask individual flips. Например scalar1 одновременно improved one equation и degraded one multi-step task; scalar2 degraded one multi-step и one percentages task. Поэтому aggregate accuracy alone скрывает перестановки предпочтений.

Это не evidence free-form solving accuracy. Это только constrained answer preference.


## Aligned answer-selection probe, 22 equal-length tasks

Чтобы исправить потерю positions в первой версии, был создан aligned corpus: каждая группа из четырёх answer variants размещена так, чтобы answer tokens попадали во вторую, реально оцениваемую половину 512-token perplexity windows. Это даёт 120/120 lines с answer positions и 22 tasks, где все четыре variants имеют одинаковое число answer tokens; 8 tasks с разной длиной исключены из sum-logprob comparison. Filler context состоит из повторяющихся `x` tokens, поэтому absolute accuracy не является natural-task benchmark; paired comparison всё ещё валиден как controlled probe.

| method | mean KLD | mean ln(PPL ratio) | base acc | quantized acc | mean correct-answer ΔLP | CI95 | mean margin Δ | CI95 |
|---|---:|---:|---:|---:|---:|---|---:|---|
| 1-bit | 0.016626 | +0.003310 | 19/22 | 20/22 | -0.1689 | [-0.3659, +0.0081] | -0.2068 | [-0.3965, -0.0071] |
| 2-bit | 0.010268 | -0.003557 | 19/22 | 19/22 | +0.0421 | [-0.0705, +0.1428] | -0.0698 | [-0.2541, +0.1031] |

Interpretation deliberately limited:

- 1-bit significantly reduces margin of the correct answer in this paired probe, но aggregate constrained accuracy не падает; одна arithmetic task flips from wrong to right. Это не quality improvement claim.
- 2-bit does not show significant mean correct-answer degradation in this aligned probe, но individual flips occur in both directions.
- Worst correct-answer degradations concentrate in isolated tasks: fraction task 20 for 1-bit (-1.67 LP), multi-step task 104 for both methods, equation task 43/44 depending on method.
- Positive/negative mean NLL or PPL ratios on this repetitive aligned corpus are not monotonic quality indicators. KL confirms distributional change even when mean NLL moves in the opposite direction.

## Controlled single-head results, small answer probe

| patched head | mean correct-answer ΔLP | CI95 | quantized acc |
|---:|---:|---|---:|
| 0 | -0.0275 | [-0.0768, +0.0128] | 7/11 |
| 4 | -0.0280 | [-0.1081, +0.0553] | 8/11 |
| 8 | -0.0436 | [-0.1152, +0.0214] | 7/11 |
| 12 | -0.1102 | [-0.2632, -0.0066] | 6/11 |
| 15 | -0.0277 | [-0.0698, +0.0068] | 7/11 |

Head 12 показал наибольший mean correct-answer degradation и единственный CI, не crossing zero, но probe очень мал. Head 4 иногда увеличил accuracy из-за compensating flips; это нельзя считать quality improvement.

Token-level mean KLD для single-head patching:

| head | mean ln(PPL ratio) | mean KLD |
|---:|---:|---:|
| 0 | -0.000578 | 0.002988 |
| 4 | +0.000817 | 0.003388 |
| 8 | -0.001572 | 0.002647 |
| 12 | -0.000319 | 0.003438 |
| 15 | -0.001368 | 0.003426 |

Эти controlled runs показывают heterogeneity, но не единственный dominant head. Сумма single-head effects не равна all-rows effect: взаимодействия и nonlinear compensation существенны. Старые row/head aggregates из Phase 2B/раннего Phase 2C не являются causal attribution и не используются как ranking evidence.

## Ответы на пять вопросов Phase 2C

1. **Сосредоточена ли деградация в математических типах токенов?** Частично: math terms и digits имеют повышенный KL, но effects highly nonuniform. Нет evidence, что все digit tokens или весь mathematical text деградируют одинаково.
2. **Есть ли один или несколько dominant heads?** Нет убедительного single dominant head. Head12 выглядит наиболее harmful в маленьком answer probe, heads4/12/15 имеют higher mean KL, но interactions/compensation велики.
3. **Есть ли конкретные hash rows?** Надёжного causal row ranking нет. Frequency-based row attribution отклонён; controlled row-level patching для 160M rows невозможен в бюджете. Можно утверждать только row heterogeneity в reconstruction/downstream surrogate, не конкретную functional важность rows.
4. **Может ли модель фактически решать задачи после квантизации?** Недостаточно evidence. Constrained selection показывает preference flips, особенно multi-step/percentages, но sample мал и это не free-form generation. Вывод: INCONCLUSIVE/BLOCKED, не NO/YES.
5. **Объясняют ли downstream embedding errors деградацию?** Projection-sensitive error и token-level KL correlated концептуально, но cheap tensor screen не доказал большого sensitivity advantage. PLE error проходит через nonlinear gating/convolution, поэтому direct causal chain не измерен.

## Вывод

Phase 2B Wikipedia math PPL degradation остаётся valid в своём scope. Phase 2C показывает, что degradation не является uniform math-wide collapse и что synthetic correct statements могут скрывать его в aggregate NLL. Однако constrained answer evidence указывает на реальные preference flips и нестабильность correct-answer margins. Наиболее robust aligned result — отрицательный margin shift для 1-bit, а не monotonic accuracy collapse. Для strong claim о actual math-solving ability требуется larger natural-context answer/generation benchmark; он не может быть заменён perplexity.
