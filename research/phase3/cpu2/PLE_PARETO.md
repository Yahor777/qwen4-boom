# PLE storage-quality Pareto frontier

Качество здесь — teacher mean KLD на exact 512-token heldout probes при неизменном core; агрегируется вторая половина каждого 256-token chunk. `max KLD` — максимум среди четырёх controlled domains: math, Russian, English, structured JSON. Это conservative scalar, а не claim единственной acceptable threshold.

| method | PLE GiB | saved GiB vs BF16 PLE | math KLD | Russian KLD | English KLD | JSON KLD | max KLD | Pareto? |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `zero_ple` | 0.0000 | 38.148 | 1.619 | 3.777 | 2.881 | 0.114 | 3.777 | yes |
| `compositional_linear_ridge` | 0.0001 | 38.148 | 0.361 | 1.202 | 0.575 | 0.022 | 1.202 | yes |
| `compositional_head_linear_ridge` | 0.0006 | 38.147 | 0.246 | 0.888 | 0.332 | 0.009 | 0.888 | yes |
| `retain1pct_combined_exact` | 0.3874 | 37.760 | 1.316 | 3.475 | 2.114 | 0.004 | 3.475 | no |
| `random_retain1_exact` | 0.3874 | 37.760 | 1.651 | 3.664 | 2.808 | 0.099 | 3.664 | no |
| `retain10pct_combined_exact` | 3.8336 | 34.314 | 0.580 | 1.813 | 0.943 | 0.003 | 1.813 | no |
| `random_retain10_exact` | 3.8336 | 34.314 | 0.904 | 2.480 | 1.408 | 0.042 | 2.480 | no |
| `zstd64_scalar_affine_row3` | 7.6348 | 30.513 | 0.070 | 0.042 | 0.038 | 0.002 | 0.070 | yes |
| `scalar_affine_row3` | 7.7488 | 30.399 | 0.070 | 0.042 | 0.038 | 0.002 | 0.070 | no |
| `zstd64_scalar_affine_row4` | 9.5140 | 28.634 | 0.021 | 0.032 | 0.040 | 0.002 | 0.040 | yes |
| `zstd64_adaptive_scalar4_recurrent_exact` | 9.5157 | 28.632 | 0.020 | 0.036 | 0.032 | 0.002 | 0.036 | yes |
| `retain25pct_combined_exact` | 9.5557 | 28.592 | 0.220 | 0.966 | 0.234 | 0.003 | 0.966 | no |
| `random_retain25_exact` | 9.5557 | 28.592 | 0.359 | 1.333 | 0.547 | 0.016 | 1.333 | no |
| `scalar_affine_row4` | 10.1330 | 28.015 | 0.021 | 0.032 | 0.040 | 0.002 | 0.040 | no |
| `scalar_affine_row5` | 12.5173 | 25.631 | 0.012 | 0.025 | 0.033 | 0.002 | 0.033 | yes |
| `scalar_affine_row6` | 14.9015 | 23.246 | 0.007 | 0.022 | 0.029 | 0.001 | 0.029 | yes |
| `retain50pct_combined_exact` | 19.0927 | 19.055 | 0.131 | 0.185 | 0.114 | 0.001 | 0.185 | no |
| `random_retain50_exact` | 19.0927 | 19.055 | 0.181 | 0.614 | 0.168 | 0.007 | 0.614 | no |

## Интерпретация frontier

1. `zero_ple` и compositional replacement почти бесплатны по storage, но general-domain quality разрушена. Они остаются на формальном frontier только потому, что у них экстремально маленький размер; это не quality success.
2. Exact retention 50/75/90/99% не попадает в практический frontier: scalar4 одновременно занимает меньше или сопоставимо и даёт на порядок меньший KL на math/Russian/English.
3. При relaxed gate, допускающем math KLD около 0.1 nats/token, минимальный measured general-purpose вариант — `zstd64_scalar_affine_row3` около 7.64 GiB. При более строгом gate около 0.03–0.05 nats/token минимальный measured вариант — `zstd64_scalar_affine_row4` около 9.51 GiB.
4. Если требуется statistically indistinguishable quality, ни один measured post-hoc вариант не проходит gate: даже scalar4 имеет measurable KL/RMS probability changes.

## Экономия в полном checkpoint

BF16 logical PLE table занимает 38.148 GiB. Полный checkpoint payload inventory — 105.842 GiB. Поэтому `scalar_affine_row4` fixed-layout экономит 28.015 GiB, а `zstd64_scalar_affine_row4` projection экономит 28.634 GiB (27.05% полного checkpoint payload). Это реальная экономия serialized bytes при замене PLE table; runtime RAM дополнительно зависит от core, page cache, KV и decoder implementation.

Ограничения: zstd bytes/row измерены на heldout sample order и являются projection для полной таблицы; retention thresholds для importance-aware variants калиброваны на 4,096 uniform random rows, поэтому физический процент полной таблицы является sample-estimated, а не результатом полного scan 160M rows. Quality measurements являются exact end-to-end measurements на controlled probes.
