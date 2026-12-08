# Phase 2D: route-conditioned QMoE/GPTQ pilot

## Решение

**NO-GO / STOP.** Исправленный route-conditioned simplified GPTQ не проходит заданные пороги ни при group size 128, ни при group size 64. Одновременная замена всех выбранных experts даёт mean routed mixture error около **5.7–5.9%** и max p99 около **40.6–41.5%**. Это хуже stop-критерия `mean > 5% или p99 > 10%`. Физический размер route-conditioned ternary GPTQ составляет **1.747–1.924 bits/parameter**, что также не достигает цели **≤0.92 bits/parameter**.

Полная компрессия, production runtime и Phase 3 не начинались. `main` не изменялся.

## Что именно исправлено

В отличие от предыдущего screen, calibration для corrected route-conditioned варианта построен так:

- `gate/up` calibration inputs содержат только те токены, где expert реально входит в router top-8;
- `down` calibration inputs вычислены как `silu(x @ gate.T) * (x @ up.T)` только для соответствующих active expert входов;
- validation split полностью отделён от calibration split;
- normalized routing probabilities вычислены как softmax router logits, затем renorm по фактически выбранным top-8 (`norm_w=true`);
- joint evaluation одновременно заменяет все три выбранных expert в routed mixture, а не только один expert.

Sanity check: top-1 expert ID, вычисленный из captured activation vector и router weights, совпал с записанным router ID для **100%** из 7,680 позиций в обоих слоях. Это подтверждает alignment activation rows, router IDs и token positions.

## Данные и выбор experts

Использован existing diverse corpus: English, Russian, Python code, math, JSON/tool. Обработано 7,680 полных token positions; последний partial chunk не использовался. Calibration/heldout ranges взяты из предыдущего точного routing analysis.

Порог: минимум 128 calibration и 64 validation active samples на expert. Все выбранные experts проходят gate.

| Layer | Frequency class | Expert | Calibration active | Validation active |
|---|---:|---:|---:|---:|
| 10 | high | 216 | 1107 | 523 |
| 10 | medium | 126 | 293 | 106 |
| 10 | low-in-eligible | 212 | 136 | 165 |
| 39 | high | 175 | 1157 | 409 |
| 39 | medium | 24 | 230 | 99 |
| 39 | low-in-eligible | 3 | 134 | 112 |

«Low» здесь означает самый редкий expert среди тех, кто прошёл strict sample gate. Это не утверждение о глобально самых редких experts модели.

## Методы

1. **Direct ternary RTN** — groupwise max-abs scale, без calibration clipping и без error compensation.
2. **Unconditioned GPTQ control** — тот же simplified GPTQ, но Hessian/calibration построены по всем calibration tokens.
3. **Corrected route-conditioned GPTQ** — Hessian/calibration только по активным для expert tokens; для `down` используются соответствующие expert hidden states.
4. **Signed 2-bit GPTQ control** — route-conditioned simplified GPTQ с уровнями `{-2,-1,0,1}`.

Group sizes 128 и 64 проверены. Clipping проверен выбором scale multiplier из `{0.5, 0.75, 1.0}` на calibration linear error. Для ternary во всех случаях был выбран multiplier 0.5; для 2-bit выбор варьировался между 0.75 и 1.0.

Это **не exact published QMoE**: использован simplified single-pass GPTQ с inverse-Hessian upper-Cholesky compensation. Нет exact QMoE solver, training, full-model compression или fine-tuning.

## Сводные результаты routed mixture

Ошибка — relative L2 routed output error после одновременной замены всех трёх выбранных experts. Значения ниже усреднены по layer 10 и layer 39; `max p99` — худший p99 среди двух layers.

| Group | Method | Mean mixture error | Max p99 | Mean active expert output error | Physical bits/param range |
|---:|---|---:|---:|---:|---:|
| 128 | direct ternary RTN | 10.74% | 73.10% | 119.13% | 1.071–1.299 |
| 128 | unconditioned ternary GPTQ | 5.39% | 39.16% | 58.10% | 1.718–1.778 |
| 128 | corrected route-conditioned ternary GPTQ | **5.79%** | **41.52%** | **64.40%** | **1.747–1.798** |
| 128 | signed 2-bit GPTQ control | 5.31% | 38.16% | 58.31% | 1.963–2.091 |
| 64 | direct ternary RTN | 10.46% | 72.67% | 117.04% | 1.348–1.559 |
| 64 | unconditioned ternary GPTQ | 5.35% | 38.75% | 57.18% | 1.886–1.923 |
| 64 | corrected route-conditioned ternary GPTQ | **5.75%** | **40.58%** | **62.61%** | **1.868–1.924** |
| 64 | signed 2-bit GPTQ control | **5.06%** | **35.25%** | **56.10%** | **2.128–2.250** |

Выводы:

- GPTQ существенно улучшает direct RTN, но абсолютная ошибка остаётся catastrophic для цели.
- Corrected route-conditioned GPTQ в этом pilot **не лучше** unconditioned control; он немного хуже по mean/p99 и active output error.
- Даже signed 2-bit control не проходит quality gates и занимает больше места.
- Уменьшение group size со 128 до 64 немного улучшает 2-bit control, но увеличивает metadata/storage и не меняет решения.

## Ошибки по доменам

Ниже corrected route-conditioned ternary GPTQ, group size 64. Важно: mixture mean по домену включает токены, где выбранные experts вообще не активны; низкий mean для JSON/tool не означает высокое качество active expert outputs.

| Layer | Domain | Mean | p95 | p99 |
|---:|---|---:|---:|---:|
| 10 | English | 9.65% | 31.59% | 40.35% |
| 10 | Russian | 5.20% | 28.78% | 40.23% |
| 10 | Python code | 6.96% | 27.03% | 40.37% |
| 10 | math | 6.43% | 25.86% | 39.09% |
| 10 | JSON/tool | 0.22% | 0.00% | 7.46% |
| 39 | English | 7.84% | 36.44% | 45.03% |
| 39 | Russian | 15.53% | 38.44% | 43.42% |
| 39 | Python code | 1.22% | 11.60% | 20.39% |
| 39 | math | 2.14% | 14.65% | 19.79% |
| 39 | JSON/tool | 0.13% | 0.00% | 3.78% |

## Физический размер и decode overhead

Physical accounting включал:

- packed 2-bit payload;
- fp16 scales для каждой row/group;
- per-block offsets/metadata;
- фактический zlib compressed size независимых 4-row blocks для random access;
- 96 bytes container metadata на matrix.

Целевой порог **≤0.92 bits/parameter** не достигнут ни одним GPTQ вариантом. Лучший observed GPTQ ternary случай — около **1.747 bits/parameter** при group size 128. Direct RTN иногда сжимается лучше из-за большего числа нулей, но его ошибка недопустима.

Для сравнения, raw GGUF baseline без file overhead:

- layer 10: gate/up `IQ2_S` 2.5625 bits/weight, down `IQ3_XXS` 3.0625, среднее по трём matrices **2.729 bits/weight**;
- layer 39: все три `IQ3_S`, **3.4375 bits/weight**.

Baseline является reference в этом эксперименте, поэтому его relative error здесь по построению равен нулю. Это не доказательство качества относительно original BF16 checkpoint.

Decode overhead измерялся только как unoptimized Python zlib decompression всех 4-row blocks: примерно **4.4–6.6 ms на expert** для набора из трёх matrices. Это не включает bit unpacking, scale multiplication и production kernel overhead. Значение нельзя использовать как RX570/Vulkan performance estimate.

## GPU budget

Консервативный учёт GPU-involved wall time:

- diverse activation capture: 84.10 s;
- первый failed launch из-за chunk alignment: 16.55 s;
- короткое debug reproduction: около 16.5 s;
- superseded pre-correction run: 92.56 s;
- final group size 128: 94.22 s;
- final group size 64: 96.26 s;
- итого conservatively около **400 s = 6.7 минут** из лимита 15 минут.

GPU experiments остановлены. Tesla T4 evidence не является RX570/Polaris/Vulkan evidence.

## Ограничения

1. Reference — local mixed IQ2/IQ3 GGUF surrogate, а не original BF16 checkpoint.
2. Activations teacher-forced, не autoregressive generation.
3. Это simplified GPTQ, не exact published QMoE pipeline.
4. zlib 4-row blocks — random-access-capable research container, не production layout.
5. Нет end-to-end perplexity/benchmark evaluation; вывод основан на routed function-space error и physical storage.
6. Per-domain mixture errors зависят от того, как часто выбранные experts активны в каждом домене.

## Итоговая интерпретация

Исправление calibration действительно выполнено и alignment подтверждён. Тем не менее route-conditioning не даёт требуемого качества. Ошибка на порядок выше strong-pass критерия и превышает stop-критерий. Даже если бы качество было промежуточным, physical bits/parameter всё равно примерно в два раза выше target 0.92. Поэтому единственное корректное решение — **остановить текущую post-hoc route-conditioned ternary GPTQ линию** и не переходить к полной компрессии.

## Воспроизведение

- основной скрипт: `experiments/parallel/agent4_route_conditioned_gptq.py`;
- bounded reproduction driver: `experiments/parallel/run_phase2d_route_conditioned.sh`;
- local llama.cpp research hook patch: `results/parallel/phase2d/imatrix_activation_dump.patch`;
- raw measurements: `results/parallel/phase2d/routed_gptq_results_g128.json` и `results/parallel/phase2d/routed_gptq_results_g64.json`;
- machine-readable decision: `results/parallel/phase2d/decision.json`.
