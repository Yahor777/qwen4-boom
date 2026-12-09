# Phase 5 — Training-Aware PLE Error Compensation

## Вердикт

**INCONCLUSIVE для end-to-end GO; bounded screen даёт только слабый positive signal для compact input-side low-rank correction и negative signal для dense/projection-side adaptation**.

Лучший scalar1 candidate по validation mean local PLE-output error: `embed_lowrank16_row` (0.398288 против 0.426284 у `none`, снижение mean error на 6.57%). На probe-singleton stratum: 0.396080 против 0.419966 (снижение на 5.69%).

Целевой GO пользователя требует mean domain KLD ≤0.03 и max domain KLD ≤0.05. В этой работе end-to-end KLD не измерен, потому что controlled harness из PR #15 недоступен: отсутствуют IQ3_XXS core GGUF, BF16 PLE GGUF и собранный `llama-perplexity`. Поэтому даже положительный local screen не может быть GO. Это не synthetic-teacher substitution и не полная BF16 model validation.

## Точная архитектура PLE injection

Проверка проводилась по pinned checkpoint `Qwen/Qwen4-35B-A3B` revision `e45bb9529f2e6c3f4c2c91984926a3e1619f296d` и upstream reference `modeling_qwen4_moe.py` SHA256 `58a0fbc68429fdf7e6e91062b885dbc44dd1b2970e46566a70abc39425d70c89` / `configuration_qwen4_moe.py` SHA256 `f069588e38e16cb737efafa4182e3495a21e34f137cfeb8fb591b9aae07aae45`.

1. Token embedding width 2048 повторяется в 4 hyper-connection streams, то есть hidden stream width 8192.
2. Layer 0 — linear-attention GatedDeltaNet + MoE; оба блока используют low-rank gated hyper-connections.
3. PLE находится в начале decoder layer index 1 (`ple_layer_ids=[2]`, one-based), до attention layer 1.
4. На каждый token вычисляются 16 row IDs: 8 bigram heads и 8 trigram heads; каждая row width 128, concatenated embedding width 2048.
5. `key_proj [8192,2048]` создает по одному key на hyper-stream; `value_proj [2048,2048]` создает shared value.
6. `norm_key` и `norm_query` — grouped RMSNorm по блокам 2048 с масштабом `1+weight`; gate — dot product по каждому stream, делённый на sqrt(2048), затем signed square root и sigmoid.
7. Gated value flatten'ится в 8192, нормализуется `norm_conv`, проходит causal depthwise conv kernel=4, dilation=3, SiLU и добавляется к pre-conv gated value.
8. PLE output добавляется к hyper-connection input layer 1. Поскольку более ранних PLE layers нет, входной hyper-stack не зависит от PLE quantization; поэтому bounded local teacher matching архитектурно корректен.

При аудите была найдена и исправлена тонкая ошибка реализации hyper-connections: residual branch должен использовать raw hyper input, а normalized tensor используется только для mixing/injection coefficients. Regression test добавлен.

## Данные, teacher и leakage control

- 7 доменов: English, Russian, Polish, Math, Python, JavaScript, JSON/tool.
- Первая половина каждого text probe — calibration, вторая — validation.
- По 256 tokens на half: 1792 calibration positions и 1792 validation positions; всего 3584 positions в 14 sequences.
- Validation не использовался для обучения, frequency selection, stopping, rank/epoch/lr selection или threshold tuning. Scalar Lloyd centers являются frozen inherited student definitions из Phase 2/4 и не переобучались в Phase 5.
- Teacher activations SHA256 `4e5d3277d899517ee84628c425c62c747c1dd6d2a6b7ac689cbee8d4cc72a9d8`; файл является local cache и не коммитится.
- Естественный overlap validation/calibration rows по union — 8.81%; per-domain: english 8.7%, javascript 4.8%, json_tool 61.9%, math 3.8%, polish 3.5%, python 0.6%, russian 1.7%. JSON повторяем, но natural domains mostly unseen. Поэтому validation действительно проверяет generalization на новых n-gram rows.
- Полный checkpoint не скачивался. Persistent HTTP cache + bounded activation cache: 579,536,230 bytes, ниже ориентира 2 GiB. Дополнительно transient streaming routed expert slices: 1,579,155,456 bytes для 251 unique experts (не сохраняются в persistent cache); это streaming bounded partial forward, не checkpoint download.

## Methods и physical accounting

A. `none` — quantized PLE без compensation.
B. `proj_full_ls` — dense retrained key/value projections by calibration-only ridge least squares.
C. `embed_lowrank16_row` / `embed_lowrank16_out` — rank-16 linear correction, обученная на row reconstruction или на exact local PLE output.
D. `lora4_affine` — rank-4 key/value LoRA + channel affine adaptation, обученная на exact local PLE output.

Важный архитектурный факт: любая линейная input-side correction fold'ится в изменённые key/value projections. Поэтому C и B не являются независимыми runtime mechanisms; отличие — constraint rank и objective. Dense projections заменяют уже существующие core tensors и не добавляют matrix storage к PLE payload. Compact adapters оценивались как явно хранимые BF16 adapters; optional foldable-minimum accounting сохранён в CSV. Dense projection byte accounting не является compressed-core total-model accounting: в IQ3 core эти tensors уже quantized внутри core payload, поэтому BF16 replacement может потребовать недоступного core-format patch/размерного пересмотра. Это не влияет на verdict, потому что dense variant провалил quality screen.

## Aggregate Pareto: validation local PLE-output error

| bits | method | total decimal GB | evaluated compensation bytes | train/replacement params | mean domain rel-L2 | max domain mean rel-L2 | max domain p90 rel-L2 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `embed_lowrank16_out` | 2.880196 | 131136 | 65536 | 0.399214 | 0.421403 | 0.552528 |
| 1 | `embed_lowrank16_row` | 2.880196 | 131136 | 65536 | 0.398288 | 0.423980 | 0.556982 |
| 1 | `lora4_affine` | 2.880237 | 172096 | 86016 | 0.478347 | 0.516128 | 0.691874 |
| 1 | `none` | 2.880065 | 0 | 0 | 0.426284 | 0.443429 | 0.563795 |
| 1 | `proj_full_ls` | 2.880065 | 64 | 20971520 | 0.633853 | 0.791429 | 1.070045 |
| 2 | `embed_lowrank16_out` | 5.440253 | 131136 | 65536 | 0.230565 | 0.244809 | 0.324036 |
| 2 | `embed_lowrank16_row` | 5.440253 | 131136 | 65536 | 0.220119 | 0.235469 | 0.314440 |
| 2 | `lora4_affine` | 5.440294 | 172096 | 86016 | 0.415089 | 0.458470 | 0.768711 |
| 2 | `none` | 5.440122 | 0 | 0 | 0.225580 | 0.236387 | 0.317164 |
| 2 | `proj_full_ls` | 5.440122 | 64 | 20971520 | 0.419801 | 0.518114 | 0.694642 |

Controlled-surrogate reference из PR #15 только для `none`: Scalar1 mean/max domain KLD 0.095/0.186; Scalar2 0.042/0.078. Эти числа нельзя переносить на compensated methods без нового end-to-end run.

## Generalization на unseen/singleton strata, Scalar1

Значения — mean relative L2 local PLE output, меньше лучше. `calibration all` показывает степень fit/memorization; validation strata — generalization.

| method | calibration all | validation all | majority unseen | mostly unseen 75% | any probe singleton | worst observed validation position |
|---|---:|---:|---:|---:|---:|---:|
| `embed_lowrank16_out` | 0.409892 | 0.399214 | 0.397747 | 0.397747 | 0.394205 | 0.875613 |
| `embed_lowrank16_row` | 0.403695 | 0.398288 | 0.402730 | 0.402730 | 0.396080 | 0.638008 |
| `lora4_affine` | 0.425798 | 0.478347 | 0.489699 | 0.489699 | 0.482756 | 1.428086 |
| `none` | 0.440094 | 0.426284 | 0.422263 | 0.422263 | 0.419966 | 0.734477 |
| `proj_full_ls` | 0.030156 | 0.633853 | 0.734215 | 0.734215 | 0.715327 | 2.436909 |

### Paired validation effects против `none`

Delta считается по тем же validation positions (`method - none`): отрицательное значение — улучшение. Это descriptive analysis уже собранных validation measurements, а не tuning signal.

| method | mean delta | median delta | fraction positions improved | p90 delta | worst domain mean delta |
|---|---:|---:|---:|---:|---:|
| `embed_lowrank16_out` | -0.027070 | -0.021782 | 90.1% | -0.000053 | -0.022026 |
| `embed_lowrank16_row` | -0.027996 | -0.015547 | 75.8% | +0.012221 | -0.016951 |
| `lora4_affine` | +0.052063 | +0.031075 | 27.8% | +0.143339 | +0.072699 |
| `proj_full_ls` | +0.207568 | +0.277098 | 17.0% | +0.490137 | +0.348000 |

Интерпретация:
- `embed_lowrank16_row` улучшает 75.8% validation positions и имеет mean delta -0.027996; улучшение видно во всех семи доменах, но абсолютная величина мала. Natural-only mean (без repetitive JSON) 0.400051 против 0.423784 у `none`, поэтому эффект не является JSON artifact.
- `embed_lowrank16_out` улучшает больше позиций (90.1%) и имеет mean delta -0.027070, однако tail unsafe: worst position 0.875613 против 0.734477 у `none`.
- `proj_full_ls` улучшает только 17.0% positions. Его выигрыш сконцентрирован в repetitive JSON/seen rows, тогда как natural domains ухудшаются; это memorization control failure.
- `lora4_affine` ухудшает большинство positions: fraction improved всего 27.8%.
- На Scalar2 `embed_lowrank16_row` даёт только mean delta -0.005461; кроме того, Scalar2 вне target budget.

### One-parameter attenuation controls

Эти controls проверяют, не является ли улучшение low-rank correction просто global shrinkage. fitting выполнен только на calibration; validation используется только для финального сравнения. `embed_scale_rowfit` — optimal input scale для row reconstruction, `embed_scale_outputfit` — input scale по calibration PLE-output MSE, `output_scale_ls` — scalar attenuation уже вычисленного PLE output. Как и остальные stored compensation weights в этом screen, factors округлены и evaluated в BF16 при бюджете 2 bytes.

| control | fitted factor | validation mean | worst domain mean | worst observed position |
|---|---:|---:|---:|---:|
| `embed_scale_rowfit` | 1.000000 | 0.426284 | 0.443429 | 0.734477 |
| `embed_scale_outputfit` | 0.972656 | 0.427797 | 0.444531 | 0.713126 |
| `output_scale_ls` | 0.968750 | 0.427094 | 0.443712 | 0.711173 |

Maximum measured validation-mean reduction среди one-parameter controls равен 0 против 0.0279956 у `embed_lowrank16_row`; baseline `none` в том же CSV равен 0.426284. BF16 row-fit factor rounds to 1.000000, поэтому этот control является near-no-op при deployment precision. Output attenuation может немного уменьшать worst-position tail, но не восстанавливает функционально важные направления. Следовательно, улучшение `embed_lowrank16_row` нельзя объяснить trivial global shrinkage; вместе с тем rank-16 остаётся только weakest positive, а не доказанный end-to-end метод.

## Per-domain validation results, Scalar1, all positions

| domain | method | mean | median | p90 | max |
|---|---|---:|---:|---:|---:|
| english | `none` | 0.427433 | 0.419593 | 0.554437 | 0.610170 |
| russian | `none` | 0.443429 | 0.452101 | 0.558405 | 0.630466 |
| polish | `none` | 0.443197 | 0.453507 | 0.559556 | 0.699727 |
| math | `none` | 0.422802 | 0.428547 | 0.537450 | 0.678369 |
| python | `none` | 0.409015 | 0.414050 | 0.556159 | 0.734477 |
| javascript | `none` | 0.396831 | 0.395424 | 0.498538 | 0.725756 |
| json_tool | `none` | 0.441282 | 0.441794 | 0.563795 | 0.609148 |
| english | `proj_full_ls` | 0.683281 | 0.696553 | 1.027560 | 2.436909 |
| russian | `proj_full_ls` | 0.791429 | 0.842478 | 1.055710 | 1.550384 |
| polish | `proj_full_ls` | 0.768524 | 0.817891 | 1.045706 | 1.552905 |
| math | `proj_full_ls` | 0.703197 | 0.730893 | 1.001292 | 1.242105 |
| python | `proj_full_ls` | 0.687681 | 0.759911 | 1.070045 | 1.491083 |
| javascript | `proj_full_ls` | 0.659921 | 0.643453 | 0.907295 | 1.972645 |
| json_tool | `proj_full_ls` | 0.142935 | 0.028047 | 0.453415 | 1.147328 |
| english | `embed_lowrank16_row` | 0.400187 | 0.407044 | 0.548645 | 0.613318 |
| russian | `embed_lowrank16_row` | 0.423980 | 0.444865 | 0.556982 | 0.609967 |
| polish | `embed_lowrank16_row` | 0.420038 | 0.434468 | 0.549121 | 0.638008 |
| math | `embed_lowrank16_row` | 0.399790 | 0.414781 | 0.535042 | 0.605782 |
| python | `embed_lowrank16_row` | 0.376430 | 0.403031 | 0.555040 | 0.610660 |
| javascript | `embed_lowrank16_row` | 0.379880 | 0.385896 | 0.498283 | 0.588688 |
| json_tool | `embed_lowrank16_row` | 0.387715 | 0.411654 | 0.548105 | 0.589687 |
| english | `embed_lowrank16_out` | 0.402849 | 0.396212 | 0.552028 | 0.733271 |
| russian | `embed_lowrank16_out` | 0.421403 | 0.441102 | 0.551035 | 0.875613 |
| polish | `embed_lowrank16_out` | 0.418068 | 0.431954 | 0.545520 | 0.590152 |
| math | `embed_lowrank16_out` | 0.397157 | 0.410051 | 0.530398 | 0.680057 |
| python | `embed_lowrank16_out` | 0.381161 | 0.394563 | 0.552528 | 0.636443 |
| javascript | `embed_lowrank16_out` | 0.367513 | 0.366281 | 0.490076 | 0.584284 |
| json_tool | `embed_lowrank16_out` | 0.406350 | 0.424304 | 0.539033 | 0.594246 |
| english | `lora4_affine` | 0.479721 | 0.464879 | 0.660147 | 1.253222 |
| russian | `lora4_affine` | 0.516128 | 0.513118 | 0.691874 | 1.328393 |
| polish | `lora4_affine` | 0.513444 | 0.510957 | 0.686413 | 1.378716 |
| math | `lora4_affine` | 0.484292 | 0.481140 | 0.667446 | 1.112191 |
| python | `lora4_affine` | 0.462104 | 0.469845 | 0.662023 | 1.282074 |
| javascript | `lora4_affine` | 0.458696 | 0.440411 | 0.619593 | 1.428086 |
| json_tool | `lora4_affine` | 0.434047 | 0.447870 | 0.556422 | 0.959212 |

## Training audit и stability

Fixed protocol: Adam lr 0.01, 150 full-batch epochs, weight decay 1e-4; dense ridge lambda 1.0. Validation не использовался для selection/stopping. Deployment evaluation использует BF16-rounded stored/replacement weights. Final screen peak RSS on this VM: 2,676,031,488 bytes (analysis/training process, not deployment memory). Полный machine-readable audit: `results/phase5/ple_compensation/TRAINING_AUDIT.json`; structural audit: 10/10 checks passed.

Ключевые calibration final losses:

- `scalar1_embed_lowrank16_out`: final loss `0.22803738713264465`; deployment dtype `BF16`.
- `scalar1_embed_lowrank16_row`: final loss `0.3217132091522217`; deployment dtype `BF16`.
- `scalar1_lora4_affine`: final loss `0.2404450625181198`; deployment dtype `BF16`.
- `scalar1_none`: final loss `None`; deployment dtype `closed-form BF16`.
- `scalar1_proj_full_ls`: final loss `None`; deployment dtype `closed-form BF16`.
- `scalar2_embed_lowrank16_out`: final loss `0.07615295797586441`; deployment dtype `BF16`.
- `scalar2_embed_lowrank16_row`: final loss `0.10598919540643692`; deployment dtype `BF16`.
- `scalar2_lora4_affine`: final loss `0.10307104140520096`; deployment dtype `BF16`.
- `scalar2_none`: final loss `None`; deployment dtype `closed-form BF16`.
- `scalar2_proj_full_ls`: final loss `None`; deployment dtype `closed-form BF16`.

## Downstream sensitivity analysis

Projection Gram `P^T P` для concatenated key/value projections имеет сильно неuniform spectrum:

- top16 projection-direction energy fraction: 0.129778 против random-direction baseline 0.007812;
- top64: 0.190178 против 0.031250;
- top256: 0.364749 против 0.125000.

Alignment quantization error с sensitive directions:

| bits | top16 error fraction / enrichment | top64 error fraction / enrichment | top256 error fraction / enrichment |
|---:|---|---|---|
| 1 | 0.034817 / 4.46x | 0.064830 / 2.07x | 0.158352 / 1.27x |
| 2 | 0.016337 / 2.09x | 0.041792 / 1.34x | 0.135470 / 1.08x |

Это подтверждает, что downstream sensitivity неuniform и что row-only reconstruction является неполным proxy. Однако bounded screen не доказал работоспособность нового sensitivity-aware scalar format: нужен отдельный transform/bit-allocation design и end-to-end evaluation. Bigram heads slightly more projection-sensitive than trigram heads, но различия недостаточны, чтобы без эксперимента объявить head-specific bit allocation выигрышным.

## Сравнение с PR #11/#12/#15

1. PR #11/Phase 3: quality-preserving post-hoc scalar region начинался около scalar4/zstd64 scalar4 (~9.5–10.1 GiB PLE-only); 1/2-bit scalar были существенно хуже.
2. PR #12: exact hot rows + sparse reconstruction — NO-GO для unseen/singleton rows даже при меньшем bytes/row.
3. PR #15: additive neural dictionary и multi-hash — NO-GO; controlled surrogate Scalar1 mean/max KLD 0.095/0.186, Scalar2 0.042/0.078.
4. Phase 5 меняет постановку: не восстанавливает row, а адаптирует функцию projections/PLE output. Это устраняет часть rate-distortion аргумента, потому что downstream model может выучить полезное использование noisy representation, но не создаёт информацию о rare unseen rows.

## Ограничения

1. Нет end-to-end PPL/KLD, top-1 agreement, NLL, loading time или full-model latency.
2. Teacher — real checkpoint weights/rows, но CPU float32 bounded partial forward; не bit-exact BF16 full inference. Метрика является first-injection local functional error и не включает propagation через оставшиеся 39+ decoder layers.
3. 256 tokens/half/domain — bounded statistical screen, не long-context evaluation.
4. IQ3 controlled harness недоступен; кроме того, retrained projections требуют patching core weights, чего PR #15 row-patch harness не делает.
5. Не выполнялись full fine-tuning downstream layers beyond PLE projections/adapters.
6. Structured JSON repetitive; его хорошие результаты не являются general-domain evidence.
7. Fixed Adam protocol имеет visible transient instability в training history. Это intentional fixed-budget screen, а не optimized training recipe; поэтому negative/weak-positive выводы относятся к проверенной bounded формулировке, а не ко всем возможным training-aware methods.

## Команды воспроизведения

```bash
python3 -m pip install -r experiments/phase5/ple_compensation/requirements.txt
python3 experiments/phase5/ple_compensation/extract_functional_teacher.py --seq-len 256 --workers 48
python3 experiments/phase5/ple_compensation/run_compensation_screen.py --activations data/phase5/ple_compensation/teacher_activations_s256_all.npz
python3 experiments/phase5/ple_compensation/run_minimal_scaling_controls.py
python3 experiments/phase5/ple_compensation/make_phase5_report.py
python3 experiments/phase5/ple_compensation/validate_phase5_results.py
python3 experiments/phase5/ple_compensation/write_phase5_decision.py
pytest -q tests/test_phase5_ple_compensation.py
```

## Evidence labels

- **MEASURED(bounded local functional screen):** реальные BF16 PLE rows, реальные checkpoint weights, real seven-domain texts, exact local PLE equations и calibration/validation split.
- **PROJECTED:** physical full-table bytes для 160,003,584 rows.
- **ANALYTICAL:** parameter/folding/storage algebra.
- **SURROGATE/BLOCKED:** любой вывод о full-model KLD/PPL. Controlled IQ3_XXS+BF16-PLE harness из PR #15 отсутствует локально и дополнительно не поддерживает patched retrained projections без новой GGUF surgery.
