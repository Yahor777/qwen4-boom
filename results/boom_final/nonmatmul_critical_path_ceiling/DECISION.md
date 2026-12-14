# Nonmatmul critical-path ceiling - FAIL CLOSED для implementation lane

## Статус

`FAIL_CLOSED_FOR_IMPLEMENTATION__NO_SINGLE_MEASURED_MECHANISM_GE_1MS_PER_TOKEN_WITH_ACCEPTABLE_RISK`

Это analysis-only разбор существующих artifacts. Новых запусков модели не было. Linux/cloud T4 Vulkan diagnostic only; это не RX570 evidence и не owner-hardware proof.

## Короткий вывод

1. Два уже существующих exact-validated fusion кандидата в сумме дают только `0.507808 ms/token` direct measured category reduction. Оптимистичная сумма их GPU-total diagnostic deltas равна `0.787457 ms/token`, но это не additive-proof и включает indirect/noise effects.
2. После direct fusion estimate остаётся `7.485968 ms/token` nonmatmul. После optimistic diagnostic upper estimate остаётся `7.206319 ms/token`.
3. Ни один механизм с exact measured A/B upside `>=1 ms/token` и приемлемым риском не найден. Поэтому implementation в этом lane не выполнен.
4. Даже физически impossible floor «все elementwise/HC бесплатны» оставляет `3.195936 ms/token` measured copy+recurrent+attention+routing+other residue. Если дополнительно impossible-zero все copies, остаются `2.182432 ms/token`. В обоих случаях measured matmul alone `15.85491 ms/token` уже превышает `10 ms/token`, необходимые для 100 tok/s. Nonmatmul reduction необходим, но недостаточен; это не RX570 inference.
5. Единственный measured aggregate, пересекающий `1 ms/token`, - QSA attention/indexer `GET_ROWS` на длинном контексте: `1006.720 us/token` median внутри attention/indexer sections at ctx32k. Это не proven removable upside: aggregate включает малые gathers, indexer всё равно обязан читать pooled keys, а exact elimination требует cache-layout или indirect-indexer redesign с sequence-edit/reuse/write-order validation. Поэтому он не удовлетворяет acceptable-risk gate в этом bounded lane.

## Исходная measured decomposition

`results/boom_final/production_vulkan_perf/nonmatmul_fusion_priorities.json` даёт medians per generated token:

| class | us/token | engineering interpretation |
|---|---:|---|
| matmul/expert matmul | 15854.910 | вне scope этого lane; alone >10 ms/token |
| elementwise/norm/HC potentially fusible | 4799.968 | raw cost не равен removable upside; много уже fused kernels |
| copy/layout | 1013.504 | heterogeneous; часть является persistent state/cache writes |
| recurrent state | 986.720 | sequential scan/state dependency |
| attention/sparse index | 571.808 | causal dependency; grows with context |
| routing/sampler | 447.904 | must precede expert selection/read |
| other | 176.000 | miscellaneous |
| nonmatmul sum of medians | 7995.904 | approximate class decomposition, not exact wall time |

Approximate invocation count in the same profile: `1581` nonmatmul kernel invocations/token vs `596` matmul. Это объясняет, почему fusion выглядит attractive, но не доказывает large upside: Vulkan batches work, а most tiny kernels separated by matmul/data dependencies. Scale fusion удалила порядка `257` small kernel instances; direct category saving был только `283.264 us` (`~1.10 us` per eliminated instance), GPU-total diagnostic saving `603.854 us` (`~2.35 us` per instance). Это calibration, не general launch-cost law.

## Mechanism-by-mechanism ceiling

| mechanism/op class | measured cost or target, us/token | exact measured removable, us/token | exactness/status | dependency / risk | verdict |
|---|---:|---:|---|---|---|
| HC split-scale + `SCALE->SIGMOID/SILU` + `HC_POST_GATE` | target categories `SCALE+SIGMOID+SILU=1622.336` | `283.264` direct; `603.854` GPU-total diagnostic | bounded ub1/ub4 logithash and greedy controls PASS | allocator/lifetime constrained; only `51/80` SCALE_SILU pairs fused; low-rank quantized matmul boundaries remain | positive candidate, below 1 ms gate |
| GDN q/k scale folded into scan-path GDN | SCALE category before mechanism `452.304` | `224.544` direct; `183.603` GPU-total diagnostic | bounded ub1/ub4 logithash PASS | legal only for in-place alias, zero bias, no non-GDN consumers, scan path `n_tokens<64`; allocator-dependent fallback | positive candidate, below 1 ms gate |
| HC `DSV4_HC_PRE/POST` core | `267.008+307.680=574.688` | 0 measured | already custom fused ops | mathematically required stream mixing; monolithic fusion through q8/q6 low-rank matmuls would be numerical rewrite, not simple glue elimination | no large legal upside proven |
| MoE routing `TOPK_MOE_EARLY_SOFTMAX_NORM` | `447.904` | 0 measured | already fused multi-op chain | routing must finish before expert selection and expert bytes/matmul; cannot overlap dependent work | even impossible full removal <1 ms |
| recurrent scan/conv state | `986.720` (`GDN 822.912 + SSM_CONV 163.808`) | 0 measured | `SSM_CONV+SILU` already fused | autoregressive recurrent state is sequential; final state must persist per token | hard dependency floor in current architecture |
| short-context copy/layout | `1013.504` total; `GET_ROWS 333.888`, `CPY 332.192`, `CONCAT 230.720`, `SET_ROWS 116.704` | 0 measured as one mechanism | heterogeneous class | substantial share is persistent recurrent/KV/indexer state or required materialization; fusing writes removes launches but not memory writes | cannot count class as removable |
| attention/QSA pooled-key layout gather | attention-section GET_ROWS median `1006.720` at ctx32k | 0 measured elimination A/B | no exact elimination control | possible contiguous-pool-view or indirect-indexer redesign, but must preserve sequence edits, shared cells, padding, multi-seq graph reuse and write ordering; indexer still reads keys | only near/above-1ms long-context candidate, but not acceptable-risk proven |
| attention flash/indexer core | `571.808` short-context class median | 0 measured | already dedicated kernels | causal attention dependency; cost grows with context | hard dependency floor for current architecture |

## Long-context GET_ROWS attribution

Section-level reparse of existing `context_scaling` perf logs separates GET_ROWS by enclosing graph section. Medians over final 3 decode forwards:

| artifact | total GET_ROWS us/token | inside attention/indexer sections | inside recurrent sections | other |
|---|---:|---:|---:|---:|
| ctx512 | 336.544 | 141.984 | 188.352 | 6.432 |
| ctx4k | 451.520 | 252.608 | 192.576 | 6.144 |
| ctx16k | 948.640 | 708.448 | 231.232 | 8.864 |
| ctx32k | 1201.664 | 1006.720 | 188.736 | 6.208 |

Interpretation:

- recurrent-side GET_ROWS stays approximately fixed around `0.18-0.23 ms/token`;
- context scaling is dominated by attention/indexer section gathers;
- at ctx32k the aggregate attention/indexer gather cost is `1.006720 ms/token`, but it is not all proven removable;
- existing descriptive fit in joint calibration is `intercept 368.277 us`, slope `0.031798 us` per effective context token per generated token, with max residual `132.645 us`; это measured-range fit, не asymptotic proof и не 128k/1M measurement;
- `top_k=2048`, `compress_ratio=4`, indexer key length `128` in the model metadata, so pooled-key traffic is architecturally real; eliminating the gather cannot eliminate the subsequent indexer read.

## Почему overlap не закрывает gap

- Expert routing must finish before expert selection/read/matmul; dependent expert work cannot start earlier without speculation, which is forbidden here.
- Recurrent GDN state is inherently sequential across tokens; final state writeback is required for exact future tokens.
- HC pipeline alternates quantized low-rank matmuls, nonlinear gates and stream mixing. Exact monolithic fusion would need reimplementation of quantized matmul accumulation order and activation composition, high risk for bitwise exactness.
- Most copies are not free launch-only work: KV/indexer/recurrent state persistence is part of the algorithm. Fusing a write into a producer can remove a kernel launch, but the same bytes still must be written.
- Cross-layer overlap is blocked by the residual/HC dependency chain. Some small branches are parallel in dataflow, but current evidence does not measure a multi-queue overlap win; on memory-bound kernels overlap does not create memory bandwidth.
- Perf-logger medians measure GPU kernel time, not host launch gaps. Therefore invocation count alone cannot be converted into removable wall time.

## DECISION

`FAIL CLOSED` для implementation в этом bounded lane.

Reason: no single mechanism has both (a) exact measured evidence suggesting `>=1 ms/token` removable upside and (b) acceptable exactness/runtime risk. The two validated fusion mechanisms are real but small (`0.508 ms/token` direct combined estimate). The only >=1 ms measured aggregate is long-context QSA gather cost, but it is a cost upper envelope, not a measured elimination delta, and its exact implementation is a separate risky cache/layout design.

Это не blanket impossibility claim. Это fail-close по текущему evidence threshold.

## Reproduction

```bash
cd /home/ubuntu/repos/qwen4-boom
python3 results/boom_final/nonmatmul_critical_path_ceiling/extract_nonmatmul_ceiling.py
python3 -m json.tool results/boom_final/nonmatmul_critical_path_ceiling/nonmatmul_ceiling_summary.json >/dev/null
```

Artifacts:

- `extract_nonmatmul_ceiling.py` sha256 `708e1d8fe511e57060b7aa0dba561351d1863ff63398c9c57f7b3ae9ad39b4d8`
- `nonmatmul_ceiling_summary.json` sha256 `befce6d586893853d0c14f7a1a40b9ebaf4740e5fd36684d02ced3a414cb80c7`

Primary source hashes:

- `nonmatmul_fusion_priorities.json` sha256 `db378d1045a5ab0fba58b9da21cadabe217bc4e47f4f62f2cb4fa66d4c3994eb`
- `joint_constraint_calibration.json` sha256 `ff3390ef400b596a84bfd9ffaec8382560c45442c41887c4c276d66ef9ee2085`
- `scale_fusion_decision_summary.json` sha256 `465c0c963a0cefe49848120a3ded701398170689ce1845c86cd6552289987f08`
- `gdn_qk_scale_fusion_decision_summary.json` sha256 `4a045a06423e7d9477ab03e5f4f810162a05eab2d676e80cc8740163fe30f3c8`
- `ctx32k/run.err` sha256 `a7f1b8bafdc013d19a8b83179a02682f637d7a0f05ebdbc2a934d19e4936ed67`
- scale fusion patch sha256 `8c7d2a650cd4d32b4829163e237f55d767161fb1536e0627009b7fd6a67059db`
- GDN q/k scale patch sha256 `27c2f29477aa7108fcc56418664cc1c08b98afa8dfdf9de6628b6d819bb01b8a`

## Limitations

- Linux/cloud T4 Vulkan polarislike diagnostics only; no RX570 inference.
- Perf-logger class sums are sums of medians, approximate decomposition rather than exact wall-clock attribution.
- Existing scale/GDN exactness controls are bounded ub1/ub4 logithash/greedy controls, not full sampling-distribution proof.
- Context scaling used only 3 decode forwards per context and padded effective positions; ctx16k shows noise/nonmonotonicity in total time.
- Attention GET_ROWS is aggregated per section; the large pooled-key gather is not separated from small member/top-k gathers by the stock perf names.
- No implementation, no canonical runtime change, no owner-instruction change.

## Next-task queue, if coordinator chooses

1. Cleanly integrate or reject the two small validated fusion candidates after broader batch/context/sampling validation. Expected upside is sub-ms, so this cannot by itself reach the speed target.
2. If long-context speed is prioritized, run a separate bounded design lane for QSA pooled-key layout: contiguous compact-row view or indirect lightning-indexer addressing, with explicit sequence-edit/shared-cell/multi-seq/graph-reuse/write-order controls and measured elimination A/B at ctx32k or longer.
3. Any path to 100 tok/s still requires matmul/model-structure reduction; nonmatmul fusion alone is mathematically insufficient under the measured T4 decomposition.
