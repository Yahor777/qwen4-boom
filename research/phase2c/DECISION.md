# Phase 2C Decision Gate

## Итоговое решение

**NO-GO для production Phase 3 и NO-GO для исходной цели 10 GB / 100+ accepted tokens/s при заданных ограничениях.**

Phase 2C не нашёл принципиально нового sensitivity-aware compression advantage. Текущую серию экспериментов следует прекратить. Дальнейшее meaningful progression потребовало бы не post-hoc codec tuning, а дорогостоящего переобучения/дистилляции/архитектурного restructuring модели. Такое обучение не начиналось.

## Decision table

| direction | measured result | baseline | bytes | quality evidence | compute/bandwidth | verdict |
|---|---|---|---|---|---|---|
| sensitivity-weighted scalar scaling | best mean improvement 1.317% | existing RMS scalar | same 18/34 bytes/row | tensor surrogate only | negligible decode change | **NO-GO as breakthrough** |
| low-rank sensitivity | worse than full blockdiag; rank32 still 1.8–2.4% worse | full projection blockdiag | same | tensor surrogate only | negligible | **NO-GO** |
| group/vector quantization | VQ4D improvement 1.56% vs scalar1, 4.68% vs scalar2 | scalar Lloyd | 16/32 bytes/row | tensor surrogate only | small table lookup cost | **NO-GO by 20% screen** |
| adaptive mixed-bit rows | projection-energy allocation 0.2% worse than random | random mixed allocation | mean 21.83 bytes/row | no functional validation | offset/index overhead | **NO-GO cheap deterministic version** |
| PLE candidate ≤3.5 GB | scalar1/VQ4 fit storage, but no sufficient quality evidence | BF16 PLE | 2.56–2.88 GB logical | math instability, no losslessness | lookup bandwidth not main bottleneck | **NO-GO as validated candidate** |
| warm cache + batching | LRU 89.6 MB/token at 1GiB batch32; 33.2 MB/token at 4GiB | unbatched demand traffic | exact compressed object sizes | not quality-related | 1.1–3.0 tok/s bandwidth-only | **NO-GO** |
| routed expert compression | no new positive evidence | Phase2B negative low-rank/top-k | current experts 12.562 GB compressed | prior severe errors | bandwidth deficit remains | **NO-GO / no new path** |
| math-solving capability | preference flips, 1-bit margin degradation; no free-form generation benchmark | BF16 PLE surrogate | unchanged | small aligned constrained probe | N/A | **INCONCLUSIVE/BLOCKED** |
| full original target | best confirmed size still ~20.97 GB; bandwidth 1–3 tok/s optimistic class | original BF16 impossible | target ≤10 GB | no complete capability proof | target 100+ tok/s impossible | **NO-GO** |

## Ответы на 10 вопросов

1. **Подтвердилась ли концентрация математической деградации?** Частично. Деградация не uniform: math terms/digits имеют повышенный KL, isolated tasks показывают большие correct-answer LP shifts. Но нет доказанного compact causal class, который можно защитить small high-precision subset.
2. **Улучшает ли sensitivity-weighted scaling качество?** В tensor surrogate — да, но только до ~1.3%. Это статистически consistent small effect, не breakthrough. Downstream quality improvement не доказано.
3. **Улучшает ли новый codec качество при одинаковом размере?** Cheap VQ slightly улучшает surrogate error: ~1.6% против scalar1 и ~4.7% против scalar2. Порог 20% не достигнут; surrogate inference не оправдан.
4. **Получен ли убедительный PLE candidate ≤3.5 GB?** Нет. Scalar1 и VQ4D4 fit budget, но quality evidence недостаточно и mixed allocation не работает. Нет validated non-inferior candidate.
5. **Существует ли новый обоснованный путь к сжатию routed experts?** Нет. Phase2C не дал нового пути. Для 10GB total после PLE и current dense weights experts должны опуститься примерно к **1.03–1.11 effective bits/parameter**, при current compressed estimate ~3.12 bits/parameter; evidence for lossless quality at таком уровне отсутствует.
6. **Меняет ли прогретый совместный cache/batching bandwidth conclusion?** Нет. Cross-window retention и ideal batching не закрывают deficit. Даже repeated workload остаётся порядка 30–89 MB/token при 4/1 GiB LRU; нужно <1 MB/token.
7. **Есть ли основания продолжать original 10 GB / 100 tok/s research?** Для текущего набора post-hoc compression hypotheses — нет. Продолжение без новой архитектурной/обучающей идеи будет повторением negative results.
8. **Можно ли выделить полезную самостоятельную технологию PLE?** Только как research artifact/instrumentation: exact PLE patching, token-level KL dump, sensitivity screening и reproducible negative results. Это не production technology и не independent runtime.
9. **Что можно опубликовать как воспроизводимый research result?** Честный negative/limits result: BF16 entropy limits, PLE scalar/vector/sensitivity tournament, domain heterogeneity math probes, exact-object bandwidth/cache accounting и documentation why aggregate WikiText PPL hides domain degradation.
10. **Какие направления окончательно не стоит повторять без нового математического основания?** scalar Lloyd variants, head-level mixed precision, simple projection-energy row allocation, cheap low-rank expert refit, fixed top-k reduction, non-cross-window speculative traffic models, aggregate-only PPL quality claims, cached replay как evidence generation throughput.

## Оставшиеся blockers

- free-form math/code execution accuracy не измерена; constrained answer probes insufficient;
- full nonlinear Jacobian sensitivity недоступен в бюджете;
- exact long-horizon byte-weighted cache optimum BLOCKED by scalability, но scalable evidence already far above target;
- no RX570/Vulkan measurement; все performance conclusions являются bandwidth/architecture bounds, не device benchmark;
- original BF16 comparison отсутствует; reference is IQ3_XXS core + BF16 PLE surrogate.

## Final recommendation

Прекратить текущую серию post-hoc compression experiments. Не начинать Phase 3. Любое будущее возобновление должно начинаться с explicitly new training-aware/architecture-level hypothesis и отдельного budget/quality protocol, а не с ещё одного варианта scalar quantization или cache policy.
