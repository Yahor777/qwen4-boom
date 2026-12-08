# PLE storage-quality Pareto frontier

Качество здесь — teacher mean KLD на exact 512-token heldout probes при неизменном core. `max KLD` — максимум среди четырёх controlled domains: math, Russian, English, structured JSON. Это conservative scalar, а не claim единственной acceptable threshold.

| method | PLE GiB | saved GiB vs BF16 PLE | math KLD | Russian KLD | English KLD | JSON KLD | max KLD | Pareto? |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `zero_ple` | 0.0000 | 38.148 | 2.079 | 3.685 | 2.469 | 0.084 | 3.685 | yes |
| `compositional_linear_ridge` | 0.0001 | 38.148 | 0.524 | 1.632 | 0.543 | 0.008 | 1.632 | yes |
| `random_retain1_exact` | 0.3874 | 37.760 | 2.083 | 3.459 | 2.483 | 0.069 | 3.459 | no |
| `retain1pct_combined_exact` | 0.3874 | 37.760 | 1.711 | 3.495 | 2.100 | 0.004 | 3.495 | no |
| `retain10pct_combined_exact` | 3.8336 | 34.314 | 0.960 | 2.205 | 0.980 | 0.003 | 2.205 | no |
| `random_retain10_exact` | 3.8336 | 34.314 | 1.271 | 2.552 | 1.195 | 0.033 | 2.552 | no |
| `zstd64_scalar_affine_row3` | 7.6348 | 30.513 | 0.117 | 0.052 | 0.031 | 0.002 | 0.117 | yes |
| `scalar_affine_row3` | 7.7488 | 30.399 | 0.117 | 0.052 | 0.031 | 0.002 | 0.117 | no |
| `zstd64_scalar_affine_row4` | 9.5140 | 28.634 | 0.032 | 0.032 | 0.017 | 0.002 | 0.032 | yes |
| `random_retain25_exact` | 9.5557 | 28.592 | 0.523 | 1.382 | 0.552 | 0.012 | 1.382 | no |
| `retain25pct_combined_exact` | 9.5557 | 28.592 | 0.381 | 1.516 | 0.208 | 0.002 | 1.516 | no |
| `scalar_affine_row4` | 10.1330 | 28.015 | 0.032 | 0.032 | 0.017 | 0.002 | 0.032 | no |
| `retain50pct_combined_exact` | 19.0927 | 19.055 | 0.262 | 0.231 | 0.061 | 0.001 | 0.262 | no |
| `random_retain50_exact` | 19.0927 | 19.055 | 0.342 | 0.990 | 0.187 | 0.007 | 0.990 | no |

## Интерпретация frontier

1. `zero_ple` и compositional replacement почти бесплатны по storage, но general-domain quality разрушена. Они остаются на формальном frontier только потому, что у них экстремально маленький размер; это не quality success.
2. Exact retention 50/75/90/99% не попадает в практический frontier: scalar4 одновременно занимает меньше или сопоставимо и даёт на порядок меньший KL на math/Russian/English.
3. При relaxed gate, допускающем math KLD около 0.1 nats/token, минимальный measured general-purpose вариант — `zstd64_scalar_affine_row3` около 7.64 GiB. При более строгом gate около 0.03–0.05 nats/token минимальный measured вариант — `zstd64_scalar_affine_row4` около 9.51 GiB.
4. Если требуется statistically indistinguishable quality, ни один measured post-hoc вариант не проходит gate: даже scalar4 имеет measurable KL/RMS probability changes.

## Экономия в полном checkpoint

BF16 logical PLE table занимает 38.148 GiB. Полный checkpoint payload inventory — 105.842 GiB. Поэтому `scalar_affine_row4` fixed-layout экономит 28.015 GiB, а `zstd64_scalar_affine_row4` projection экономит 28.634 GiB (27.05% полного checkpoint payload). Это реальная экономия serialized bytes при замене PLE table; runtime RAM дополнительно зависит от core, page cache, KV и decoder implementation.

Ограничения: zstd bytes/row измерены на heldout sample order и являются projection для полной таблицы; retention thresholds для importance-aware variants калиброваны на 4,096 uniform random rows, поэтому физический процент полной таблицы является sample-estimated, а не результатом полного scan 160M rows. Quality measurements являются exact end-to-end measurements на controlled probes.
