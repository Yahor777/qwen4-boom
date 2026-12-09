# Phase 6 — Projection-Sensitive PLE Transform Coding

## Вердикт

**INCONCLUSIVE для end-to-end GO; sensitivity-aware transform coding не превосходит random/centered controls при равных байтах и не проходит predeclared 20% gate**

Предварительно зафиксированный промежуточный gate: validation mean ≤ **0.3186304** (20% reduction от 0.398288), worst-domain mean ≤ **0.423980**, worst position ≤ **0.638008**, при physical size ≤2.9 GB. Это не end-to-end quality evidence.

Лучший transform codec без correction по validation mean: `random_orth_uniform` — **0.414192**. Лучший метод overall: `scalar1_plus_rank16_rowfrozen` — **0.398288**. Frozen PR #19 rank16 control: **0.398288**.

## Sensitivity decomposition

Размеры projection matrices: key `[8192, 2048]`, value `[2048, 2048]`, concatenated `[10240, 2048]`. Combined linear metric использует `P^T P`, но не является exact nonlinear output loss.

- combined trace **7547.030269**; key fraction **0.7803**, value fraction **0.2197**;
- global top16 projection energy fraction **0.129778** против uniform 16/2048 = **0.007812**;
- within-head mean top16 eigenvalue fraction **0.235022** против uniform 16/128 = **0.125000**;
- within-head Frobenius fraction **0.155543**, cross-head fraction **0.844457**.

Concentration global eigenvectors по heads показывает, доступна ли sensitivity для independent per-head transforms:

| topk | mean max-head energy | enrichment vs uniform 1/16 | min max-head energy | mean top2-head energy |
|---:|---:|---:|---:|---:|
| 1 | 0.068889 | 1.102x | 0.068889 | 0.136142 |
| 4 | 0.093932 | 1.503x | 0.068889 | 0.184870 |
| 16 | 0.098089 | 1.569x | 0.068889 | 0.191491 |
| 64 | 0.091749 | 1.468x | 0.068889 | 0.178568 |


Global 2048-dimensional transform нельзя применять бесплатно к independent random-access rows: каждая physical row имеет только 128 dimensions, а остальные 15 heads являются другими rows и недоступны при lookup одной строки. Поэтому implementable transform является block-diagonal per-head transform. Cross-head interactions могут влиять на output error, но не дают legal joint coding basis без нарушения random-access semantics. Uniform baseline для max-head energy — 1/16=0.0625. Для top16 global eigenvectors measured mean max-head energy составляет 0.098089 (1.569x baseline), а mean top2-head energy только 0.191491; то есть concentration умеренная, но dominant head всё равно содержит лишь около 10% direction energy, поэтому per-head transform не может точно представить global sensitive directions.

Calibration functional gain для Scalar errors:

| bits | Pearson log corr | Spearman corr | mean gain | p10/p90 gain |
|---:|---:|---:|---:|---:|
| 1 | -0.233798 | -0.222794 | 0.00132196 | 0.000105418/0.00305427 |
| 2 | -0.198105 | -0.181209 | 0.00183029 | 0.000127524/0.00441759 |


Это population-level approximation связи `e^T(P^T P)e` с measured nonlinear gated output error. Оно используется для диагностики, не для validation selection.

Directional finite-difference Jacobian probe при fixed hidden state и position даёт более чистую проверку local sensitivity. Correlation между `sqrt(d^T P^T P d)` и measured directional output norm:

| domain | Pearson log | Spearman | n |
|---|---:|---:|---:|
| english | 0.860119 | 0.825217 | 24 |
| math | 0.960182 | 0.960870 | 24 |
| russian | 0.911351 | 0.929565 | 24 |
| pooled | 0.452963 | 0.494980 | 72 |

Внутри fixed positions correlation высокая, то есть projection sensitivity реально связана с local output Jacobian. Более слабая/negative population correlation выше не опровергает local sensitivity, но показывает, что projection-only metric недостаточен для cross-position prediction: hidden-state gains, nonlinear gating и context variation могут менять effective sensitivity. Это interpretation, не separately measured mechanism.

## Oracle curves

Mean fraction of within-head projection-weighted quantization error, removed by exact protection of top16 sensitive directions; cross-head terms omitted by construction:

| bits | mean | worst head | best head | uniform-random baseline |
|---:|---:|---:|---:|---:|
| 1 | 0.269598 | 0.259943 | 0.277357 | 0.125000 |
| 2 | 0.241473 | 0.233280 | 0.250368 | 0.125000 |

Полные curves по k=1..128: `results/phase6/ple_sensitive_coding/ORACLE_CURVES.csv`. Oracle является upper/diagnostic curve, не доказательством implementable codec: защита directions всё равно должна быть оплачена bits/metadata.

## Equal-byte Pareto

Все candidates используют fixed row payload **18 bytes/row**: 2 bytes BF16 scale + exactly 128 fixed-width bitpacked scalar indices. Shared transforms, means, codebooks, allocations и row-range table добавлены в metadata. `input mean` — ошибка concatenated embedding после decode и после correction, если correction применяется.

| method | total GB | metadata bytes | adapter bytes | input mean | output mean | worst domain mean | worst position | probe-singleton mean | gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `scalar1` | 2.880065 | 64 | 0 | 0.600288 | 0.426284 | 0.443429 | 0.734477 | 0.419966 | False |
| `original_centered_uniform` | 2.880083 | 18752 | 0 | 0.593872 | 0.416724 | 0.438134 | 0.651627 | 0.409341 | False |
| `random_orth_uniform` | 2.880608 | 543040 | 0 | 0.594363 | 0.414192 | 0.435469 | 0.636508 | 0.406794 | False |
| `pca_uniform` | 2.880608 | 543040 | 0 | 0.607409 | 0.424907 | 0.446605 | 0.685885 | 0.417408 | False |
| `sensitivity_uniform` | 2.880608 | 543040 | 0 | 0.600510 | 0.429616 | 0.471889 | 0.630977 | 0.421210 | False |
| `original_centered_mixed` | 2.880083 | 18752 | 0 | 0.593872 | 0.416724 | 0.438134 | 0.651627 | 0.409341 | False |
| `random_orth_mixed` | 2.880608 | 543040 | 0 | 0.594363 | 0.414192 | 0.435469 | 0.636508 | 0.406794 | False |
| `pca_mixed` | 2.880608 | 543044 | 0 | 0.634167 | 0.444747 | 0.466658 | 0.733275 | 0.437812 | False |
| `sensitivity_mixed` | 2.880608 | 543104 | 0 | 0.605904 | 0.427514 | 0.457640 | 0.607123 | 0.419371 | False |
| `scalar1_plus_rank16_rowfrozen` | 2.880196 | 64 | 131136 | 0.585849 | 0.398288 | 0.423980 | 0.638008 | 0.396080 | False |
| `sensitivity_mixed_plus_rank16_row` | 2.880739 | 543104 | 131136 | 0.591968 | 0.405328 | 0.436964 | 0.632196 | 0.402144 | False |
| `scalar1_plus_sensitive_rank1perhead` | 2.880196 | 64 | 131136 | 0.594813 | 0.417403 | 0.439068 | 0.653951 | 0.411238 | False |
| `sensitivity_mixed_plus_sensitive_rank1perhead` | 2.880673 | 543104 | 65600 | 0.602003 | 0.423069 | 0.446890 | 0.635016 | 0.416158 | False |

Compact residual control: rank16 correction снижает mean на **0.027996** для Scalar1 и на **0.022186** для `sensitivity_mixed`. В этом screen эффективность correction не зависит от специального sensitive transform; выбор codec главным образом меняет исходную ошибку.

`sensitive_rank1perhead` — compact correction с frozen measurement subspace: top1 sensitivity eigenvector на каждый head, затем calibration-only training только coefficient matrix `u`. Для `sensitivity_mixed` этот subspace уже amortized в stored transform matrix, поэтому additional bytes считаются только для `u`; для Scalar1 `v` тоже учитывается в adapter bytes. Это не symmetric direction-only scaling: output rows `u` свободны и могут проецировать correction вне исходной sensitive direction.

## Bit allocation

Counts суммированы по всем 16×128 dimensions. 0-bit dimensions восстанавливаются только через shared coefficient mean и ниже явно валидируются на domain/rare strata; это не скрытое бесплатное удаление.

Важное бюджетное ограничение: oracle говорит о top16 directions на каждый head, то есть 256 directions суммарно. Но при average rate 1 bit/row-dimension каждая extra bit сверх 1 должна быть оплачена zero-bit dimension. В measured `sensitivity_mixed` allocation enhanced-precision directions дают только **72** extra bits при **72** zero-bit dimensions; этого недостаточно для exact protection всех 256 oracle directions. Поэтому oracle curve является диагностикой concentration, а не реалистичным equal-byte codec.

| method | 0-bit | 1-bit | 2-bit | 3-bit | zero fraction |
|---|---:|---:|---:|---:|---:|
| `original_centered_uniform` | 0 | 2048 | 0 | 0 | 0.0000 |
| `random_orth_uniform` | 0 | 2048 | 0 | 0 | 0.0000 |
| `pca_uniform` | 0 | 2048 | 0 | 0 | 0.0000 |
| `sensitivity_uniform` | 0 | 2048 | 0 | 0 | 0.0000 |
| `original_centered_mixed` | 0 | 2048 | 0 | 0 | 0.0000 |
| `random_orth_mixed` | 0 | 2048 | 0 | 0 | 0.0000 |
| `pca_mixed` | 284 | 1481 | 282 | 1 | 0.1387 |
| `sensitivity_mixed` | 72 | 1920 | 40 | 16 | 0.0352 |
| `sensitivity_mixed_plus_rank16_row` | 72 | 1920 | 40 | 16 | 0.0352 |
| `sensitivity_mixed_plus_sensitive_rank1perhead` | 72 | 1920 | 40 | 16 | 0.0352 |

## Deployment transform roundtrip

BF16 rounding делает stored matrices не идеально orthogonal. Measured unquantized roundtrip error на split-independent random rows:

| codec | mean rel L2 | p99 | max |
|---|---:|---:|---:|
| `original_centered_mixed` | 0.000000 | 0.000000 | 0.000000 |
| `original_centered_uniform` | 0.000000 | 0.000000 | 0.000000 |
| `pca_mixed` | 0.002339 | 0.002696 | 0.002864 |
| `pca_uniform` | 0.002339 | 0.002696 | 0.002864 |
| `random_orth_mixed` | 0.002344 | 0.002705 | 0.002957 |
| `random_orth_uniform` | 0.002344 | 0.002705 | 0.002957 |
| `sensitivity_mixed` | 0.002343 | 0.002699 | 0.002940 |
| `sensitivity_uniform` | 0.002343 | 0.002699 | 0.002940 |

## Validation по доменам

| domain | method | mean | p90 | max |
|---|---|---:|---:|---:|
| english | `scalar1` | 0.427433 | 0.554437 | 0.610170 |
| russian | `scalar1` | 0.443429 | 0.558405 | 0.630466 |
| polish | `scalar1` | 0.443197 | 0.559556 | 0.699727 |
| math | `scalar1` | 0.422802 | 0.537450 | 0.678369 |
| python | `scalar1` | 0.409015 | 0.556159 | 0.734477 |
| javascript | `scalar1` | 0.396831 | 0.498538 | 0.725756 |
| json_tool | `scalar1` | 0.441282 | 0.563795 | 0.609148 |
| english | `original_centered_uniform` | 0.421753 | 0.544937 | 0.604203 |
| russian | `original_centered_uniform` | 0.429229 | 0.551049 | 0.613746 |
| polish | `original_centered_uniform` | 0.432148 | 0.547810 | 0.651627 |
| math | `original_centered_uniform` | 0.412295 | 0.532294 | 0.597873 |
| python | `original_centered_uniform` | 0.399509 | 0.545042 | 0.603341 |
| javascript | `original_centered_uniform` | 0.383998 | 0.495069 | 0.588270 |
| json_tool | `original_centered_uniform` | 0.438134 | 0.554602 | 0.594448 |
| english | `random_orth_uniform` | 0.418063 | 0.542366 | 0.592242 |
| russian | `random_orth_uniform` | 0.428228 | 0.550495 | 0.586684 |
| polish | `random_orth_uniform` | 0.427436 | 0.547910 | 0.628835 |
| math | `random_orth_uniform` | 0.409164 | 0.526985 | 0.590008 |
| python | `random_orth_uniform` | 0.399595 | 0.545722 | 0.636508 |
| javascript | `random_orth_uniform` | 0.381387 | 0.498855 | 0.593448 |
| json_tool | `random_orth_uniform` | 0.435469 | 0.548038 | 0.591382 |
| english | `pca_uniform` | 0.429187 | 0.555776 | 0.598771 |
| russian | `pca_uniform` | 0.439053 | 0.562612 | 0.616843 |
| polish | `pca_uniform` | 0.441910 | 0.563083 | 0.685885 |
| math | `pca_uniform` | 0.418486 | 0.543097 | 0.586251 |
| python | `pca_uniform` | 0.407125 | 0.561861 | 0.622417 |
| javascript | `pca_uniform` | 0.391983 | 0.502737 | 0.575737 |
| json_tool | `pca_uniform` | 0.446605 | 0.558962 | 0.616661 |
| english | `sensitivity_uniform` | 0.436124 | 0.550866 | 0.602717 |
| russian | `sensitivity_uniform` | 0.432612 | 0.552446 | 0.630977 |
| polish | `sensitivity_uniform` | 0.439703 | 0.555905 | 0.625165 |
| math | `sensitivity_uniform` | 0.425827 | 0.542327 | 0.604145 |
| python | `sensitivity_uniform` | 0.417707 | 0.547253 | 0.611580 |
| javascript | `sensitivity_uniform` | 0.383449 | 0.497396 | 0.587356 |
| json_tool | `sensitivity_uniform` | 0.471889 | 0.557934 | 0.594171 |
| english | `original_centered_mixed` | 0.421753 | 0.544937 | 0.604203 |
| russian | `original_centered_mixed` | 0.429229 | 0.551049 | 0.613746 |
| polish | `original_centered_mixed` | 0.432148 | 0.547810 | 0.651627 |
| math | `original_centered_mixed` | 0.412295 | 0.532294 | 0.597873 |
| python | `original_centered_mixed` | 0.399509 | 0.545042 | 0.603341 |
| javascript | `original_centered_mixed` | 0.383998 | 0.495069 | 0.588270 |
| json_tool | `original_centered_mixed` | 0.438134 | 0.554602 | 0.594448 |
| english | `random_orth_mixed` | 0.418063 | 0.542366 | 0.592242 |
| russian | `random_orth_mixed` | 0.428228 | 0.550495 | 0.586684 |
| polish | `random_orth_mixed` | 0.427436 | 0.547910 | 0.628835 |
| math | `random_orth_mixed` | 0.409164 | 0.526985 | 0.590008 |
| python | `random_orth_mixed` | 0.399595 | 0.545722 | 0.636508 |
| javascript | `random_orth_mixed` | 0.381387 | 0.498855 | 0.593448 |
| json_tool | `random_orth_mixed` | 0.435469 | 0.548038 | 0.591382 |
| english | `pca_mixed` | 0.448775 | 0.584836 | 0.653601 |
| russian | `pca_mixed` | 0.465387 | 0.595667 | 0.664388 |
| polish | `pca_mixed` | 0.466658 | 0.592266 | 0.733275 |
| math | `pca_mixed` | 0.436187 | 0.570450 | 0.621151 |
| python | `pca_mixed` | 0.421574 | 0.588687 | 0.646879 |
| javascript | `pca_mixed` | 0.415714 | 0.530410 | 0.616420 |
| json_tool | `pca_mixed` | 0.458931 | 0.588718 | 0.642329 |
| english | `sensitivity_mixed` | 0.431737 | 0.548074 | 0.606282 |
| russian | `sensitivity_mixed` | 0.437549 | 0.557883 | 0.592841 |
| polish | `sensitivity_mixed` | 0.440201 | 0.553285 | 0.593157 |
| math | `sensitivity_mixed` | 0.421333 | 0.534399 | 0.607123 |
| python | `sensitivity_mixed` | 0.414889 | 0.552128 | 0.600042 |
| javascript | `sensitivity_mixed` | 0.389250 | 0.496010 | 0.578266 |
| json_tool | `sensitivity_mixed` | 0.457640 | 0.564518 | 0.604442 |
| english | `scalar1_plus_rank16_rowfrozen` | 0.400187 | 0.548645 | 0.613318 |
| russian | `scalar1_plus_rank16_rowfrozen` | 0.423980 | 0.556982 | 0.609967 |
| polish | `scalar1_plus_rank16_rowfrozen` | 0.420038 | 0.549121 | 0.638008 |
| math | `scalar1_plus_rank16_rowfrozen` | 0.399790 | 0.535042 | 0.605782 |
| python | `scalar1_plus_rank16_rowfrozen` | 0.376430 | 0.555040 | 0.610660 |
| javascript | `scalar1_plus_rank16_rowfrozen` | 0.379880 | 0.498283 | 0.588688 |
| json_tool | `scalar1_plus_rank16_rowfrozen` | 0.387715 | 0.548105 | 0.589687 |
| english | `sensitivity_mixed_plus_rank16_row` | 0.405185 | 0.550075 | 0.613234 |
| russian | `sensitivity_mixed_plus_rank16_row` | 0.436964 | 0.563226 | 0.608508 |
| polish | `sensitivity_mixed_plus_rank16_row` | 0.431444 | 0.557877 | 0.596918 |
| math | `sensitivity_mixed_plus_rank16_row` | 0.404690 | 0.541838 | 0.632196 |
| python | `sensitivity_mixed_plus_rank16_row` | 0.384062 | 0.560758 | 0.611651 |
| javascript | `sensitivity_mixed_plus_rank16_row` | 0.390231 | 0.503541 | 0.585297 |
| json_tool | `sensitivity_mixed_plus_rank16_row` | 0.384718 | 0.553073 | 0.588189 |
| english | `scalar1_plus_sensitive_rank1perhead` | 0.421284 | 0.558735 | 0.633197 |
| russian | `scalar1_plus_sensitive_rank1perhead` | 0.439068 | 0.569904 | 0.631119 |
| polish | `scalar1_plus_sensitive_rank1perhead` | 0.436344 | 0.564018 | 0.623990 |
| math | `scalar1_plus_sensitive_rank1perhead` | 0.410629 | 0.542294 | 0.653951 |
| python | `scalar1_plus_sensitive_rank1perhead` | 0.396783 | 0.561059 | 0.639227 |
| javascript | `scalar1_plus_sensitive_rank1perhead` | 0.394670 | 0.510551 | 0.612612 |
| json_tool | `scalar1_plus_sensitive_rank1perhead` | 0.423043 | 0.559224 | 0.606974 |
| english | `sensitivity_mixed_plus_sensitive_rank1perhead` | 0.427157 | 0.560807 | 0.624884 |
| russian | `sensitivity_mixed_plus_sensitive_rank1perhead` | 0.446890 | 0.572507 | 0.625479 |
| polish | `sensitivity_mixed_plus_sensitive_rank1perhead` | 0.444077 | 0.567941 | 0.635016 |
| math | `sensitivity_mixed_plus_sensitive_rank1perhead` | 0.414935 | 0.548590 | 0.621710 |
| python | `sensitivity_mixed_plus_sensitive_rank1perhead` | 0.399639 | 0.567931 | 0.632259 |
| javascript | `sensitivity_mixed_plus_sensitive_rank1perhead` | 0.400153 | 0.513087 | 0.585003 |
| json_tool | `sensitivity_mixed_plus_sensitive_rank1perhead` | 0.428634 | 0.563162 | 0.619901 |

## Rare/unseen strata

| method | probe-singleton mean | worst domain singleton | majority-unseen mean | worst domain unseen |
|---|---:|---:|---:|---:|
| `scalar1` | 0.419966 | 0.442416 | 0.422263 | 0.449526 |
| `original_centered_uniform` | 0.409341 | 0.428049 | 0.411638 | 0.436293 |
| `random_orth_uniform` | 0.406794 | 0.426992 | 0.409738 | 0.432561 |
| `pca_uniform` | 0.417408 | 0.437901 | 0.420633 | 0.446710 |
| `sensitivity_uniform` | 0.421210 | 0.436927 | 0.422878 | 0.439324 |
| `original_centered_mixed` | 0.409341 | 0.428049 | 0.411638 | 0.436293 |
| `random_orth_mixed` | 0.406794 | 0.426992 | 0.409738 | 0.432561 |
| `pca_mixed` | 0.437812 | 0.464476 | 0.442247 | 0.474176 |
| `sensitivity_mixed` | 0.419371 | 0.437710 | 0.421724 | 0.443197 |
| `scalar1_plus_rank16_rowfrozen` | 0.396080 | 0.423804 | 0.402730 | 0.431130 |
| `sensitivity_mixed_plus_rank16_row` | 0.402144 | 0.437463 | 0.409506 | 0.443834 |
| `scalar1_plus_sensitive_rank1perhead` | 0.411238 | 0.437781 | 0.416341 | 0.444805 |
| `sensitivity_mixed_plus_sensitive_rank1perhead` | 0.416158 | 0.445491 | 0.420877 | 0.452306 |

## Physical accounting

2 bytes BF16 scale + exactly 128 fixed-width bitpacked scalar index bits = 18 bytes/row. Random access: fixed-length row payload; byte offset row_id*18; head is resolved through the stored 16-entry row-range table; no neighbouring rows or whole-table decompression required; unaligned reads are required because 18 is not machine-word aligned. Codec reproduction bundle: `results/phase6/ple_sensitive_coding/TRANSFORM_CODEC_PARAMS.npz`, SHA256 `3a42810191faf0ddc2757358b5dd12e3a24c1069bb16171dcce340a824377be7`, 5532086 bytes. Full exact accounting: `results/phase6/ple_sensitive_coding/PHYSICAL_ACCOUNTING.json`. Reference row format implemented in `pack_row_payload`/`unpack_row_payload` (2-byte little-endian BF16 scale + 16 index bytes).

Важно: artifact `TRANSFORM_CODEC_PARAMS.npz` является reproduction bundle и может содержать diagnostic values сверх minimal deployment metadata; physical accounting считает minimal required metadata по allocation tables, а не размер debug NPZ.

Fixed byte-aligned 18 bytes/row conservative format не использует весь slack до 2.9 GB: примерно 19–20 MB остаются unspent. Это не скрытое хранение информации; fractional cross-row bitstream или larger residual corrections были бы отдельными candidates и не включены в predeclared screen.

## Frozen PR #19 adapter export

Artifact: `results/phase6/ple_sensitive_coding/PHASE5_FROZEN_ADAPTERS_BF16.npz`, SHA256 `b09c38a5fd7d44cdd70e71d9175e22ee972ee932c7d51c39d8388888984211a0`. Export содержит exact BF16 bit layout, tensor hashes, semantics и GPU validation specification в `research/phase6/ple_sensitive_coding/GPU_VALIDATION_SPEC.md`.

## Ограничения

1. Нет controlled end-to-end runtime и нет compensated KLD/PPL/top-1 agreement. Вердикт end-to-end остаётся INCONCLUSIVE.
2. Metric — bounded first-injection gated PLE-output error, а не full model quality.
3. Random-row codec fitting sample: 1024 rows/head; это split-independent deterministic sample, не validation selection. Validation union overlap: 1 rows (0.0061% of random sample); overlap измерен и не фильтровался.
4. Projection Gram не учитывает exact nonlinear normalization/gating; functional gain является calibration diagnostic.
5. 0-bit dimensions validated explicitly, но означают reconstruction through shared coefficient mean и могут быть unsafe для rare rows даже при хорошем mean.
6. Transform matrices в BF16 не идеально orthogonal; roundtrip error измерен выше.
7. `original_centered_*` identity control добавлен как diagnostic ablation после первого screen, чтобы отделить effect of mean/codebook от rotation; он не использовался для fitting или изменения predeclared gate.

## Команды воспроизведения

```bash
python3 -m pip install -r experiments/phase6/ple_sensitive_coding/requirements.txt
python3 experiments/phase5/ple_compensation/extract_functional_teacher.py --seq-len 256 --workers 48
python3 experiments/phase6/ple_sensitive_coding/fetch_random_rows.py
python3 experiments/phase6/ple_sensitive_coding/export_phase5_adapters.py
python3 experiments/phase6/ple_sensitive_coding/analyze_sensitivity.py
python3 experiments/phase6/ple_sensitive_coding/analyze_functional_jacobian.py
python3 experiments/phase6/ple_sensitive_coding/run_transform_screen.py
python3 experiments/phase6/ple_sensitive_coding/validate_phase6_results.py
python3 experiments/phase6/ple_sensitive_coding/write_phase6_report.py
PYTHONPATH=.:src pytest -q
```

## Pinned inputs

- Model: `Qwen/Qwen4-35B-A3B` revision `e45bb9529f2e6c3f4c2c91984926a3e1619f296d`.
- Teacher archive: `data/phase5/ple_compensation/teacher_activations_s256_all.npz`, SHA256 `4e5d3277d899517ee84628c425c62c747c1dd6d2a6b7ac689cbee8d4cc72a9d8`.
- Random rows artifact: `data/phase6_random_rows.npz`, SHA256 `f9eead65de9f75a1b2bb166b91f5e5a80be736fc51c92ec5b0a70fc974069b68`.

## Evidence labels

- **MEASURED:** real checkpoint weights/rows, bounded teacher activation evaluation, artifact hashes.
- **PROJECTED:** full-table physical bytes для 160,003,584 rows.
- **ANALYTICAL:** Gram/eigen/block decomposition.
- **SURROGATE/BLOCKED:** любой вывод о end-to-end KLD/PPL.
