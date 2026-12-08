# PLE storage-quality Pareto frontier

Качество здесь — teacher mean KLD на exact 512-token heldout probes при неизменном core; агрегируется вторая половина каждого 256-token chunk. `max KLD` — максимум среди четырёх controlled domains: math, Russian, English, structured JSON. Это conservative scalar, а не claim единственной acceptable threshold.

| method | PLE GiB | saved GiB vs BF16 PLE | math KLD | Russian KLD | English KLD | JSON KLD | max KLD | Pareto? |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `zero_ple` | 0.0000 | 38.148 | 1.601 | 3.778 | 2.886 | 0.107 | 3.778 | yes |
| `compositional_linear_ridge` | 0.0001 | 38.148 | 0.360 | 1.237 | 0.559 | 0.019 | 1.237 | yes |
| `compositional_head_linear_ridge` | 0.0006 | 38.147 | 0.240 | 0.828 | 0.353 | 0.009 | 0.828 | yes |
| `retain1pct_combined_exact` | 0.3874 | 37.760 | 1.322 | 3.439 | 2.141 | 0.004 | 3.439 | no |
| `random_retain1_exact` | 0.3874 | 37.760 | 1.642 | 3.641 | 2.764 | 0.096 | 3.641 | no |
| `retain10pct_combined_exact` | 3.8336 | 34.314 | 0.580 | 1.777 | 0.995 | 0.003 | 1.777 | no |
| `random_retain10_exact` | 3.8336 | 34.314 | 0.913 | 2.492 | 1.433 | 0.043 | 2.492 | no |
| `zstd64_scalar_affine_row3` | 7.6348 | 30.513 | 0.068 | 0.047 | 0.041 | 0.002 | 0.068 | yes |
| `scalar_affine_row3` | 7.7488 | 30.399 | 0.068 | 0.047 | 0.041 | 0.002 | 0.068 | no |
| `zstd64_scalar_affine_row4` | 9.5140 | 28.634 | 0.018 | 0.038 | 0.034 | 0.002 | 0.038 | yes |
| `zstd64_adaptive_scalar4_recurrent_exact` | 9.5157 | 28.632 | 0.019 | 0.036 | 0.041 | 0.001 | 0.041 | no |
| `retain25pct_combined_exact` | 9.5557 | 28.592 | 0.223 | 0.950 | 0.236 | 0.003 | 0.950 | no |
| `random_retain25_exact` | 9.5557 | 28.592 | 0.352 | 1.327 | 0.541 | 0.015 | 1.327 | no |
| `scalar_affine_row4` | 10.1330 | 28.015 | 0.018 | 0.038 | 0.034 | 0.002 | 0.038 | no |
| `scalar_affine_row5` | 12.5173 | 25.631 | 0.011 | 0.026 | 0.027 | 0.002 | 0.027 | yes |
| `scalar_affine_row6` | 14.9015 | 23.246 | 0.009 | 0.024 | 0.034 | 0.002 | 0.034 | no |
| `retain50pct_combined_exact` | 19.0927 | 19.055 | 0.135 | 0.190 | 0.103 | 0.001 | 0.190 | no |
| `random_retain50_exact` | 19.0927 | 19.055 | 0.186 | 0.609 | 0.179 | 0.006 | 0.609 | no |

## Интерпретация frontier

1. `zero_ple` и compositional replacement почти бесплатны по storage, но general-domain quality разрушена. Они остаются на формальном frontier только потому, что у них экстремально маленький размер; это не quality success.
2. Exact retention 50/75/90/99% не попадает в практический frontier: scalar4 одновременно занимает меньше или сопоставимо и даёт на порядок меньший KL на math/Russian/English.
3. При relaxed gate, допускающем math KLD около 0.1 nats/token, минимальный measured general-purpose вариант — `zstd64_scalar_affine_row3` около 7.64 GiB. При более строгом gate около 0.03–0.05 nats/token минимальный measured вариант — `zstd64_scalar_affine_row4` около 9.51 GiB.
4. Если требуется statistically indistinguishable quality, ни один measured post-hoc вариант не проходит gate: даже scalar4 имеет measurable KL/RMS probability changes.

## Экономия в полном checkpoint

BF16 logical PLE table занимает 38.148 GiB. Полный checkpoint payload inventory — 105.842 GiB. Поэтому `scalar_affine_row4` fixed-layout экономит 28.015 GiB, а `zstd64_scalar_affine_row4` projection экономит 28.634 GiB (27.05% полного checkpoint payload). Это реальная экономия serialized bytes при замене PLE table; runtime RAM дополнительно зависит от core, page cache, KV и decoder implementation.

Ограничения: zstd bytes/row измерены на heldout sample order и являются projection для полной таблицы; retention thresholds для importance-aware variants калиброваны на 4,096 uniform random rows, поэтому физический процент полной таблицы является sample-estimated, а не результатом полного scan 160M rows. Quality measurements являются exact end-to-end measurements на controlled probes.
