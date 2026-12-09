# Phase 6 — Projection-Sensitive PLE Transform Coding

## Вердикт

**INCONCLUSIVE для end-to-end GO; sensitivity-aware transform coding не превосходит random/centered controls при равных байтах и не проходит predeclared 20% gate**

Предварительно зафиксированный промежуточный gate: validation mean ≤ **0.3186304** (20% reduction от 0.398288), worst-domain mean ≤ **0.423980**, worst position ≤ **0.638008**, при physical size ≤2.9 GB. Это не end-to-end quality evidence.

Лучший uncorrected transform codec по validation mean: `random_orth_uniform` — **0.416295**. Лучший метод overall: `scalar1_plus_rank16_rowfrozen` — **0.398288**. Frozen PR #19 rank16 control: **0.398288**.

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
| 4 | 0.076366 | 1.222x | 0.057369 | 0.150223 |
| 16 | 0.076690 | 1.227x | 0.044079 | 0.149767 |
| 64 | 0.076754 | 1.228x | 0.050477 | 0.148975 |


Global 2048-dimensional transform нельзя применять бесплатно к independent random-access rows: каждая physical row имеет только 128 dimensions, а остальные 15 heads являются другими rows и недоступны при lookup одной строки. Поэтому implementable transform является block-diagonal per-head transform. Cross-head interactions могут влиять на output error, но не дают legal joint coding basis без нарушения random-access semantics. Within-head Frobenius fraction следует сравнивать с uniform block baseline 1/16=0.0625; а mean max-head eigenvector energy — с тем же baseline. Если эти величины близки к baseline, global sensitive directions почти полностью distributed across heads и per-head transforms структурно не могут их представить.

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
| `original_centered_uniform` | 2.880083 | 18752 | 0 | 0.593887 | 0.417647 | 0.439171 | 0.652322 | 0.410235 | False |
| `random_orth_uniform` | 2.880608 | 543040 | 0 | 0.594426 | 0.416295 | 0.437455 | 0.637715 | 0.409001 | False |
| `pca_uniform` | 2.880608 | 543040 | 0 | 0.607329 | 0.427051 | 0.448788 | 0.689030 | 0.419539 | False |
| `sensitivity_uniform` | 2.880608 | 543040 | 0 | 0.600454 | 0.431738 | 0.473946 | 0.636153 | 0.423406 | False |
| `original_centered_mixed` | 2.880083 | 18752 | 0 | 0.593887 | 0.417647 | 0.439171 | 0.652322 | 0.410235 | False |
| `random_orth_mixed` | 2.880608 | 543040 | 0 | 0.594426 | 0.416295 | 0.437455 | 0.637715 | 0.409001 | False |
| `pca_mixed` | 2.880608 | 543040 | 0 | 0.633067 | 0.445950 | 0.467840 | 0.737817 | 0.439083 | False |
| `sensitivity_mixed` | 2.880608 | 543104 | 0 | 0.605904 | 0.429830 | 0.460021 | 0.607941 | 0.421760 | False |
| `scalar1_plus_rank16_rowfrozen` | 2.880196 | 64 | 131136 | 0.585849 | 0.398288 | 0.423980 | 0.638008 | 0.396080 | False |
| `sensitivity_mixed_plus_rank16_row` | 2.880739 | 543104 | 131136 | 0.591914 | 0.407226 | 0.439020 | 0.624093 | 0.403995 | False |

Compact residual control: rank16 correction снижает mean на **0.027996** для Scalar1 и на **0.022603** для `sensitivity_mixed`. В этом screen эффективность correction не зависит от специального sensitive transform; выбор codec главным образом меняет исходную ошибку.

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
| `pca_mixed` | 275 | 1498 | 275 | 0 | 0.1343 |
| `sensitivity_mixed` | 72 | 1920 | 40 | 16 | 0.0352 |
| `sensitivity_mixed_plus_rank16_row` | 72 | 1920 | 40 | 16 | 0.0352 |

## Deployment transform roundtrip

BF16 rounding делает stored matrices не идеально orthogonal. Measured unquantized roundtrip error на split-independent random rows:

| codec | mean rel L2 | p99 | max |
|---|---:|---:|---:|
| `original_centered_mixed` | 0.000000 | 0.000000 | 0.000000 |
| `original_centered_uniform` | 0.000000 | 0.000000 | 0.000000 |
| `pca_mixed` | 0.006090 | 0.006793 | 0.007370 |
| `pca_uniform` | 0.006090 | 0.006793 | 0.007370 |
| `random_orth_mixed` | 0.006066 | 0.006767 | 0.007262 |
| `random_orth_uniform` | 0.006066 | 0.006767 | 0.007262 |
| `sensitivity_mixed` | 0.006036 | 0.006729 | 0.007292 |
| `sensitivity_uniform` | 0.006036 | 0.006729 | 0.007292 |

## Validation by domain

| domain | method | mean | p90 | max |
|---|---|---:|---:|---:|
| english | `scalar1` | 0.427433 | 0.554437 | 0.610170 |
| russian | `scalar1` | 0.443429 | 0.558405 | 0.630466 |
| polish | `scalar1` | 0.443197 | 0.559556 | 0.699727 |
| math | `scalar1` | 0.422802 | 0.537450 | 0.678369 |
| python | `scalar1` | 0.409015 | 0.556159 | 0.734477 |
| javascript | `scalar1` | 0.396831 | 0.498538 | 0.725756 |
| json_tool | `scalar1` | 0.441282 | 0.563795 | 0.609148 |
| english | `original_centered_uniform` | 0.422704 | 0.545209 | 0.604981 |
| russian | `original_centered_uniform` | 0.430028 | 0.551834 | 0.615136 |
| polish | `original_centered_uniform` | 0.433009 | 0.547929 | 0.652322 |
| math | `original_centered_uniform` | 0.413059 | 0.532645 | 0.597064 |
| python | `original_centered_uniform` | 0.400573 | 0.545363 | 0.604865 |
| javascript | `original_centered_uniform` | 0.384984 | 0.495846 | 0.588687 |
| json_tool | `original_centered_uniform` | 0.439171 | 0.555601 | 0.593913 |
| english | `random_orth_uniform` | 0.420306 | 0.543585 | 0.592684 |
| russian | `random_orth_uniform` | 0.430013 | 0.551023 | 0.586312 |
| polish | `random_orth_uniform` | 0.429445 | 0.549047 | 0.630248 |
| math | `random_orth_uniform` | 0.411166 | 0.529358 | 0.591430 |
| python | `random_orth_uniform` | 0.401725 | 0.547529 | 0.637715 |
| javascript | `random_orth_uniform` | 0.383953 | 0.500551 | 0.597125 |
| json_tool | `random_orth_uniform` | 0.437455 | 0.547934 | 0.590654 |
| english | `pca_uniform` | 0.431376 | 0.555113 | 0.600785 |
| russian | `pca_uniform` | 0.441126 | 0.562688 | 0.614647 |
| polish | `pca_uniform` | 0.443848 | 0.563428 | 0.689030 |
| math | `pca_uniform` | 0.420288 | 0.543826 | 0.587639 |
| python | `pca_uniform` | 0.409096 | 0.562131 | 0.625743 |
| javascript | `pca_uniform` | 0.394832 | 0.505414 | 0.574069 |
| json_tool | `pca_uniform` | 0.448788 | 0.559680 | 0.619331 |
| english | `sensitivity_uniform` | 0.438275 | 0.554017 | 0.601700 |
| russian | `sensitivity_uniform` | 0.434614 | 0.553473 | 0.636153 |
| polish | `sensitivity_uniform` | 0.441853 | 0.557154 | 0.629764 |
| math | `sensitivity_uniform` | 0.427796 | 0.544281 | 0.606034 |
| python | `sensitivity_uniform` | 0.420102 | 0.549982 | 0.615103 |
| javascript | `sensitivity_uniform` | 0.385582 | 0.498501 | 0.586834 |
| json_tool | `sensitivity_uniform` | 0.473946 | 0.558344 | 0.594958 |
| english | `original_centered_mixed` | 0.422704 | 0.545209 | 0.604981 |
| russian | `original_centered_mixed` | 0.430028 | 0.551834 | 0.615136 |
| polish | `original_centered_mixed` | 0.433009 | 0.547929 | 0.652322 |
| math | `original_centered_mixed` | 0.413059 | 0.532645 | 0.597064 |
| python | `original_centered_mixed` | 0.400573 | 0.545363 | 0.604865 |
| javascript | `original_centered_mixed` | 0.384984 | 0.495846 | 0.588687 |
| json_tool | `original_centered_mixed` | 0.439171 | 0.555601 | 0.593913 |
| english | `random_orth_mixed` | 0.420306 | 0.543585 | 0.592684 |
| russian | `random_orth_mixed` | 0.430013 | 0.551023 | 0.586312 |
| polish | `random_orth_mixed` | 0.429445 | 0.549047 | 0.630248 |
| math | `random_orth_mixed` | 0.411166 | 0.529358 | 0.591430 |
| python | `random_orth_mixed` | 0.401725 | 0.547529 | 0.637715 |
| javascript | `random_orth_mixed` | 0.383953 | 0.500551 | 0.597125 |
| json_tool | `random_orth_mixed` | 0.437455 | 0.547934 | 0.590654 |
| english | `pca_mixed` | 0.449967 | 0.584308 | 0.641519 |
| russian | `pca_mixed` | 0.466069 | 0.594581 | 0.664714 |
| polish | `pca_mixed` | 0.467840 | 0.592552 | 0.737817 |
| math | `pca_mixed` | 0.437355 | 0.570683 | 0.615133 |
| python | `pca_mixed` | 0.422859 | 0.590943 | 0.649132 |
| javascript | `pca_mixed` | 0.417383 | 0.530525 | 0.617531 |
| json_tool | `pca_mixed` | 0.460180 | 0.587651 | 0.642678 |
| english | `sensitivity_mixed` | 0.433908 | 0.549150 | 0.607240 |
| russian | `sensitivity_mixed` | 0.439639 | 0.560211 | 0.594382 |
| polish | `sensitivity_mixed` | 0.442300 | 0.556351 | 0.590029 |
| math | `sensitivity_mixed` | 0.423760 | 0.536102 | 0.607941 |
| python | `sensitivity_mixed` | 0.417131 | 0.555128 | 0.603087 |
| javascript | `sensitivity_mixed` | 0.392048 | 0.496921 | 0.577451 |
| json_tool | `sensitivity_mixed` | 0.460021 | 0.564632 | 0.602585 |
| english | `scalar1_plus_rank16_rowfrozen` | 0.400187 | 0.548645 | 0.613318 |
| russian | `scalar1_plus_rank16_rowfrozen` | 0.423980 | 0.556982 | 0.609967 |
| polish | `scalar1_plus_rank16_rowfrozen` | 0.420038 | 0.549121 | 0.638008 |
| math | `scalar1_plus_rank16_rowfrozen` | 0.399790 | 0.535042 | 0.605782 |
| python | `scalar1_plus_rank16_rowfrozen` | 0.376430 | 0.555040 | 0.610660 |
| javascript | `scalar1_plus_rank16_rowfrozen` | 0.379880 | 0.498283 | 0.588688 |
| json_tool | `scalar1_plus_rank16_rowfrozen` | 0.387715 | 0.548105 | 0.589687 |
| english | `sensitivity_mixed_plus_rank16_row` | 0.406815 | 0.553112 | 0.613646 |
| russian | `sensitivity_mixed_plus_rank16_row` | 0.439020 | 0.561943 | 0.608572 |
| polish | `sensitivity_mixed_plus_rank16_row` | 0.433350 | 0.562568 | 0.607198 |
| math | `sensitivity_mixed_plus_rank16_row` | 0.406529 | 0.545554 | 0.624093 |
| python | `sensitivity_mixed_plus_rank16_row` | 0.385829 | 0.562041 | 0.607796 |
| javascript | `sensitivity_mixed_plus_rank16_row` | 0.392859 | 0.504718 | 0.587085 |
| json_tool | `sensitivity_mixed_plus_rank16_row` | 0.386182 | 0.552508 | 0.594173 |

## Rare/unseen strata

| method | probe-singleton mean | worst domain singleton | majority-unseen mean | worst domain unseen |
|---|---:|---:|---:|---:|
| `scalar1` | 0.419966 | 0.442416 | 0.422263 | 0.449526 |
| `original_centered_uniform` | 0.410235 | 0.428863 | 0.412513 | 0.437088 |
| `random_orth_uniform` | 0.409001 | 0.428798 | 0.411898 | 0.434335 |
| `pca_uniform` | 0.419539 | 0.439755 | 0.422766 | 0.448478 |
| `sensitivity_uniform` | 0.423406 | 0.439024 | 0.424956 | 0.441380 |
| `original_centered_mixed` | 0.410235 | 0.428863 | 0.412513 | 0.437088 |
| `random_orth_mixed` | 0.409001 | 0.428798 | 0.411898 | 0.434335 |
| `pca_mixed` | 0.439083 | 0.465060 | 0.443431 | 0.475007 |
| `sensitivity_mixed` | 0.421760 | 0.439870 | 0.424146 | 0.445148 |
| `scalar1_plus_rank16_rowfrozen` | 0.396080 | 0.423804 | 0.402730 | 0.431130 |
| `sensitivity_mixed_plus_rank16_row` | 0.403995 | 0.439563 | 0.411424 | 0.445730 |

## Physical accounting

2 bytes BF16 scale + exactly 128 fixed-width bitpacked scalar index bits = 18 bytes/row. Random access: fixed-length row payload; byte offset row_id*18; head is resolved through the stored 16-entry row-range table; no neighbouring rows or whole-table decompression required; unaligned reads are required because 18 is not machine-word aligned. Codec reproduction bundle: `results/phase6/ple_sensitive_coding/TRANSFORM_CODEC_PARAMS.npz`, SHA256 `2c1d3db4e3dc9661074c4b97cbf985578b3c7401d83e594721f5939ead96f117`, 5532086 bytes. Full exact accounting: `results/phase6/ple_sensitive_coding/PHYSICAL_ACCOUNTING.json`.

Важно: artifact `TRANSFORM_CODEC_PARAMS.npz` является reproduction bundle и может содержать diagnostic values сверх minimal deployment metadata; physical accounting считает minimal required metadata по allocation tables, а не размер debug NPZ.

## Frozen PR #19 adapter export

Artifact: `results/phase6/ple_sensitive_coding/PHASE5_FROZEN_ADAPTERS_BF16.npz`, SHA256 `b09c38a5fd7d44cdd70e71d9175e22ee972ee932c7d51c39d8388888984211a0`. Export содержит exact BF16 bit layout, tensor hashes, semantics и GPU validation specification в `research/phase6/ple_sensitive_coding/GPU_VALIDATION_SPEC.md`.

## Ограничения

1. Нет controlled end-to-end runtime и нет compensated KLD/PPL/top-1 agreement. Вердикт end-to-end остаётся INCONCLUSIVE.
2. Metric — bounded first-injection gated PLE-output error, а не full model quality.
3. Random-row codec fitting sample: 1024 rows/head; это split-independent deterministic sample, не validation selection. Validation union overlap: 1 rows (0.0061% of random sample); overlap измерен и не фильтровался.
4. Projection Gram не учитывает exact nonlinear normalization/gating; functional gain является calibration diagnostic.
5. 0-bit dimensions validated explicitly, но означают reconstruction through shared coefficient mean и могут быть unsafe для rare rows даже при хорошем mean.
6. Transform matrices в BF16 не идеально orthogonal; roundtrip error измерен выше.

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
