# Phase 7 — PLE Variable-Rate Coding: DECISION

## Вердикт

**INCONCLUSIVE для end-to-end GO; positive local signal для mixed Scalar1/Scalar2 rate-distortion coding.** В отличие от Phase 6 transform coding, variable-rate coding даёт воспроизводимое улучшение bounded local gated PLE-output error на validation при exact random-access physical accounting. Это не end-to-end KLD/PPL доказательство.

## Главные measured результаты

Endpoint controls:

| method | total GB | output mean | worst-domain mean | max position | probe-singleton | majority-unseen |
|---|---:|---:|---:|---:|---:|---:|
| `random__f0` | 2.901315 | 0.426284 | 0.443429 | 0.734477 | 0.419966 | 0.422263 |
| `random__f1` | 5.461372 | 0.225580 | 0.236387 | 0.378110 | 0.221490 | 0.223166 |
| `random__f0__rank16frozen` | 2.901446 | 0.398288 | 0.423980 | 0.638008 | 0.396080 | 0.402730 |
| `random__f1__rank16frozen` | 5.461504 | 0.297187 | 0.308883 | 0.450444 | 0.293727 | 0.293455 |

Лучший uncompensated selector на каждой non-endpoint fraction:

| method | total GB | output mean | worst-domain mean | max position | probe-singleton | majority-unseen |
|---|---:|---:|---:|---:|---:|---:|
| `combined_frequency_sensitivity__f0.05` | 3.029318 | 0.373329 | 0.421824 | 0.643652 | 0.388187 | 0.401299 |
| `combined_frequency_sensitivity__f0.07` | 3.080519 | 0.368759 | 0.415789 | 0.629905 | 0.383194 | 0.396044 |
| `combined_frequency_sensitivity__f0.1` | 3.157321 | 0.361817 | 0.407413 | 0.629378 | 0.375556 | 0.387259 |
| `combined_frequency_sensitivity__f0.2` | 3.413327 | 0.342726 | 0.384488 | 0.576033 | 0.353840 | 0.363150 |
| `combined_frequency_sensitivity__f0.3` | 3.669332 | 0.326310 | 0.363509 | 0.551882 | 0.335400 | 0.342927 |
| `combined_frequency_sensitivity__f0.42` | 3.976539 | 0.307010 | 0.338618 | 0.532706 | 0.313237 | 0.319396 |

`combined_frequency_sensitivity` — лучший mean selector на всех measured non-endpoint fractions. Improvement против random allocation при той же nominal Scalar2 fraction: 5%: 10.69%, 7%: 10.96%, 10%: 11.51%, 20%: 12.06%, 30%: 12.13%, 42%: 12.00%.

## Scenario-relevant точки

| scenario | budget | max Scalar2 fraction | Scalar1 fits |
|---|---:|---:|---|
| qmoe_0.907429_text | 3.993 GB | 42.6430% | True |
| qmoe_0.907429_multimodal | 3.090 GB | 7.3703% | True |
| phase6_vq_1.111_text | 3.173 GB | 10.6125% | True |
| phase6_vq_1.111_multimodal | unknown | 0.0000% | False |

Measured точки рядом с этими budget limits:

- QMoE multimodal ~7.37% max: combined 7% занимает **3.080519 GB**, output mean **0.368759**, worst-domain **0.415789**, max position **0.629905**.
- Phase6 VQ text ~10.61% max: combined 10% занимает **3.157321 GB**, output mean **0.361817**, worst-domain **0.407413**.
- QMoE text ~42.64% max: combined 42% занимает **3.976539 GB**, output mean **0.307010**, worst-domain **0.338618**, max position **0.532706**.
- Full Scalar2 diagnostic: output mean **0.225580**, но размер **5.461372 GB**.

Для контекста: scalar1+frozen rank16 при **2.901446 GB** имеет output mean **0.398288**. Combined 7% при **3.080519 GB** improves mean до **0.368759**, но это не equal-byte comparison; это точка на rate-distortion frontier.

## Selector definitions

- `random`: deterministic splitmix64 hash of row id.
- `calibration_frequency`: all calibration-observed rows first; remaining quota backfilled by hash among unseen rows.
- `row_distortion`: Scalar1 relative row reconstruction error.
- `projected_benefit`: unweighted squared reconstruction-error reduction `(||e1||²-||e2||²)/16` per added byte.
- `combined_frequency_sensitivity`: `(1+log1p(calibration_count)) × sensitivity_proxy`, где `sensitivity_proxy` — Gram-weighted Scalar1 error normalized by row energy.
- `oracle_encoding_projection`: exact Gram/projection-weighted benefit `(e1ᵀGe1-e2ᵀGe2)/16`; diagnostic encoding/projection oracle, не validation-frequency oracle.

## Selector interpretation

- Random allocation улучшается монотонно с rate, но является weakest deployable baseline.
- Calibration frequency помогает против random, но хуже combined: validation positions enriched in Scalar2 because calibration-hot rows receive precision; это ожидаемый usage-aware effect, не leakage.
- Row distortion alone близок к random: high reconstruction error не означает high functional value.
- Unweighted projected benefit лучше random, но не лучший.
- Combined frequency+functional sensitivity лучший по mean на всех non-endpoint fractions.
- Encoding/projection oracle лучше combined по worst-domain/unseen на 42% (`0.333496`/`0.313335` vs `0.338618`/`0.319396`), но хуже mean (`0.314784` vs `0.307010`). Это diagnostic upper bound только в encoding/projection sense; validation-frequency oracle запрещён и не использовался.

Per-domain comparison at 10% Scalar2 (random vs combined; это особенно важно для multilingual/math):

| domain | random 10% mean | combined 10% mean | combined p90 | combined max |
|---|---:|---:|---:|---:|
| english | 0.409750 | 0.372676 | 0.517955 | 0.607731 |
| russian | 0.424979 | 0.407413 | 0.534399 | 0.629378 |
| polish | 0.425828 | 0.397570 | 0.526679 | 0.572809 |
| math | 0.405978 | 0.378505 | 0.509448 | 0.621193 |
| python | 0.391428 | 0.363065 | 0.525221 | 0.584535 |
| javascript | 0.378987 | 0.353137 | 0.472696 | 0.578610 |
| json_tool | 0.425317 | 0.260355 | 0.323981 | 0.584948 |

Validation-position Scalar2 enrichment (measurement, не selector input):

| selector | target | validation row-position Scalar2 | validation unique-row Scalar2 |
|---|---:|---:|---:|
| random | 5% | 4.67% | 4.91% |
| combined_frequency_sensitivity | 5% | 22.35% | 13.72% |
| oracle_encoding_projection | 5% | 11.29% | 8.33% |
| random | 10% | 9.63% | 9.84% |
| combined_frequency_sensitivity | 10% | 26.89% | 18.51% |
| oracle_encoding_projection | 10% | 17.34% | 13.87% |
| random | 42% | 41.95% | 41.76% |
| combined_frequency_sensitivity | 42% | 52.58% | 46.51% |
| oracle_encoding_projection | 42% | 47.35% | 44.25% |

## Frozen Phase5 rank16 compensation

| fraction | selector | без compensation | с frozen rank16 | delta |
|---:|---|---:|---:|---:|
| 5.00% | `combined_frequency_sensitivity` | 0.373329 | 0.384657 | +0.011327 |
| 7.00% | `combined_frequency_sensitivity` | 0.368759 | 0.383377 | +0.014618 |
| 10.00% | `combined_frequency_sensitivity` | 0.361817 | 0.381233 | +0.019415 |
| 20.00% | `combined_frequency_sensitivity` | 0.342726 | 0.373377 | +0.030651 |
| 30.00% | `combined_frequency_sensitivity` | 0.326310 | 0.365184 | +0.038874 |
| 42.00% | `combined_frequency_sensitivity` | 0.307010 | 0.353656 | +0.046645 |

Endpoint deltas: Scalar1 improves на **0.027996** (`0.426284` → `0.398288`), но full Scalar2 degrades на **+0.071607** (`0.225580` → `0.297187`). Вывод: frozen rank16 adapter не является universal correction для mixed-rate noise distribution; uniform application часто overcorrects rows с меньшей ошибкой. Его нельзя считать бесплатным improvement без rate-aware validation.

## Binary assignment diagnostic

Real per-head Gram + original PLE rows, BF16-rounded weighted scale:

- 1 sweep: weighted objective improvement **7.20%**, unweighted L2 improvement **-6.48%**.
- 5 sweeps: weighted objective improvement **9.83%**, unweighted L2 improvement **-3.84%**.

Механический weighted objective действительно снижается, но unweighted row L2 ухудшается. Поскольку независимая synthetic simulation дала только ~2.24% L2 improvement, а здесь нет положительного unweighted/functional evidence, **binary assignment не масштабировать**. Это diagnostic closed for current project unless downstream validation докажет, что weighted tradeoff переводится в quality.

## Physical random-access layout

- Scalar1 payload: 18 bytes/row; Scalar2: 34 bytes/row; добавленная стоимость Scalar2 ровно 16 bytes/row.
- Bitmap + prefix rank counters every 512 rows, включая initial/final counters: exactly **21250480 bytes**, совпадает с независимым accounting пользователя.
- Header: 64 bytes. Scalar1 total **2.901315056 GB**; full Scalar2 total **5.461372400 GB**.
- Offset formula: `header+bitmap+counters+row*18+rank_before_row*16`. Exact serialization roundtrip и block-boundary cases покрыты tests.

## GO/NO-GO/INCONCLUSIVE

| вопрос | verdict | причина |
|---|---|---|
| End-to-end quality GO | **INCONCLUSIVE** | controlled complete-model KLD/PPL не измерялся; это задача Agent4 |
| Mixed Scalar1/Scalar2 как direction | **GO для controlled follow-up validation** | consistent local frontier improvement, exact physical layout, no validation leakage in deployable selectors |
| Combined frequency+sensitivity selector | **GO для Agent4 end-to-end validation** | лучший mean на 5–42% fractions и сильные rare/unseen метрики |
| Frozen rank16 поверх mixed-rate | **NO-GO как uniform default** | улучшает Scalar1, но degrades full Scalar2 и часто mixed-rate combined selector |
| Binary sign assignment | **NO-GO для масштабирования сейчас** | weighted objective падает, но unweighted L2 ухудшается; нет positive functional evidence |

## Ограничения

1. Это bounded local PLE functional screen, не complete model quality.
2. `ROW_STATS.npz` покрывает 59,404 observed/random rows, а не все 160,003,584 rows; это measurement sample. Data-dependent thresholds калиброваны на 16,384 split-independent random rows; exact full-table selected fraction в deployment будет зависеть от offline scan, но bitmap format способен хранить любую exact allocation.
3. Validation enrichment measured and disclosed; validation statistics не использовались для threshold/selector fitting. Random sample overlap with validation/calibration is measured in `VARIABLE_RATE_AUDIT.json` and not filtered because sample selection is split-independent.
4. Oracle является encoding/projection oracle без validation usage, не true deployment quality oracle.
5. Agent4 должен измерить KLD/PPL/top-agreement/latency и подтвердить, что local gain сохраняется end-to-end.

## Agent4 handoff

Frozen adapter artifact: `results/phase6/ple_sensitive_coding/PHASE5_FROZEN_ADAPTERS_BF16.npz`
SHA256: `b09c38a5fd7d44cdd70e71d9175e22ee972ee932c7d51c39d8388888984211a0`
Branch path: `https://github.com/Yahor777/qwen4-boom/blob/devin/phase7-ple-variable-rate/results/phase6/ple_sensitive_coding/PHASE5_FROZEN_ADAPTERS_BF16.npz`
Existing specification: `research/phase6/ple_sensitive_coding/GPU_VALIDATION_SPEC.md`
Recommended first candidate: `combined_frequency_sensitivity` at 7% для multimodal budget и 10% для VQ-text budget; additionally validate 42% для QMoE-text budget. Include `oracle_encoding_projection` at the same fractions as a tail-robust encoding/projection control. Не применять frozen rank16 uniformly без отдельного ablation.
