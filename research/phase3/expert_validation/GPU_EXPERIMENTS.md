# GPU-эксперименты по структурному сжатию экспертов Qwen4-35B-A3B

Ветка: `devin/phase3-gpu-expert-validation`
Дата: 2026-12-08
Среда измерений: Devin Cloud, NVIDIA Tesla T4 15 GiB, driver 580.196.07, CUDA build llama.cpp. Эти измерения **не являются** измерениями RX 570/Polaris и не доказывают целевую производительность на AMD/Vulkan.

## 1. Что было проверено перед экспериментами

- GPU была доступна; чужие вычислительные процессы не останавливались.
- Изучены результаты PR #1–#8 и предыдущие отчёты Phase 2/2C/2D/3.
- Провалившиеся варианты QMoE ternary, route-conditioned GPTQ и output-aware g² weighting не повторялись: нового математического механизма, способного устранить их ошибку на порядок, в этой работе не появилось.
- Основная модель остаётся локальным mixed IQ2/IQ3 GGUF core + BF16 PLE shard. Это реальный существующий inference pipeline, но quantized surrogate, а не исходный BF16 checkpoint.

## 2. Важная методологическая поправка

Первоначальная router-mask эмуляция заменяла удалённые строки router на `-1e9` внутри исходного GGUF. В llama.cpp Qwen MoE делает `softmax` до top-k. Поэтому такая маска не является точной эмуляцией архитектуры E128/E160: из-за underflow и численных вырождений top-k в masked-модели может отличаться от top-k настоящей compact-модели даже там, где математически они должны совпадать.

Поэтому основные результаты ниже получены не masked-прогонами, а **физически compacted GGUF artifacts**:

- expert-major byte chunks были реально вырезаны из GGUF;
- `qwen4exp.expert_count` был изменён с 256 на 128 или 160;
- router и expert tensors были физически уменьшены;
- файл был проверен `GGUFReader` и реально загружен llama.cpp;
- MTP tensor layer 40 включён в artifact, но MTP quality отдельно не валидировался, потому что стандартный runtime main pass не исполняет blk40 как полноценную MTP-проверку.

Masked-результаты использовались только как предварительная диагностика и не считаются основным evidence.

## 3. Кандидаты

| кандидат | выбор experts | статус |
|---|---|---|
| baseline | исходный E256 | measured end-to-end |
| E160 PR8 | per-layer output-influence proxy из PR8 / public aggregate imatrix | measured physical GGUF |
| E128 PR8 | то же, но 128 experts/layer | measured physical GGUF |
| E128 local-freq | top-frequency по реальным per-token routing rows diverse corpus | measured physical GGUF, но обнаружена утечка validation в calibration |
| E128 public-freq | top-frequency по public aggregate activation counts | measured physical GGUF, без известной утечки |
| E128/E160 + новая mixed precision | переallocация битов по группам experts | **не измерена честно**: нет original BF16 checkpoint, существующий GGUF уже lossy IQ2/IQ3; повышать precision невозможно |
| layer-specific variable E | разное число experts по слоям | exploratory allocation построена, но текущий GGUF/runtime schema использует общий `expert_count`; physical artifact не supported без изменения архитектуры loader |
| router recalibration / retraining | обучение router после pruning | не выполнено полноценно: нет original BF16/training pipeline; zero-shot pruning уже показывает large domain degradation, а прежние merging/shared basis эксперименты дали NO-GO |

## 4. Данные и leakage audit

End-to-end домены: English WikiText, JavaScript, JSON/tool, math, Polish, Python, Russian. Контекст: 512 tokens; perplexity прогон использовал 4 chunks, KL прогон — 2 chunks, seed фиксирован. Calibration/validation формально разделялись.

Проверка leakage обнаружила важную проблему: local frequency selection использовала diverse corpus, чьи calibration sections для Python/math/JSON/Russian содержат exact 200-символьные фрагменты validation files. Поэтому качество `e128_freq` **нельзя считать чистой held-out validation**, несмотря на раздельные строки routing trace. English, Polish и JavaScript не имели exact hits, но selection глобальная, поэтому весь candidate помечен как leakage-tainted. Файл проверки: `results/phase3/expert_validation/leakage_check.json`.

PR8 output-influence и public-frequency selection основаны на public aggregate imatrix/activation statistics, а не на local validation routing rows; exact overlap с validation не обнаружен, хотя публичный corpus нельзя криптографически доказать полностью независимым.

## 5. End-to-end perplexity

PPL ниже — настоящий teacher-forced end-to-end PPL в llama.cpp, не surrogate expert-error metric. NLL для каждой строки сохранён в `GPU_RESULTS.csv` как `ln(PPL)`.

| config | english | javascript | json/tool | math | polish | python | russian | mean ratio | max ratio | mean KLD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline E256 | 4.465 | 2.154 | 1.069 | 3.552 | 5.251 | 2.282 | 7.287 | 1.000 | 1.000 | 0.000 |
| E160 PR8 | 8.668 | 2.628 | 1.073 | 4.935 | 7.552 | 2.383 | 7.733 | 1.300 | 1.941 | 0.472 |
| E128 PR8 | 12.25 | 3.048 | 1.076 | 6.210 | 16.69 | 2.486 | 12.37 | 1.840 | 3.178 | 0.850 |
| E128 local-freq, leakage-tainted | 8.561 | 3.173 | 1.077 | 4.406 | 6.778 | 2.355 | 7.515 | 1.285 | 1.917 | 0.396 |
| E128 public-freq | 11.06 | 7.438 | 1.112 | 7.477 | 14.37 | 4.316 | 10.53 | 2.164 | 3.453 | 0.988 |

Ключевые выводы:

1. Structural pruning не является quality-preserving даже в лучшем leakage-free measured варианте. E160 PR8 в среднем ухудшает PPL на 30%, а English почти в 1.94 раза.
2. JSON/tool почти не деградирует, а Python деградирует умеренно: эксперты действительно специализированы. Aggregate score скрыл бы catastrophic natural-language degradation.
3. E128 PR8 катастрофичен для Polish/Russian/English.
4. Local-frequency E128 выглядит лучше всех на первый взгляд, но не проходит leakage audit и не может быть принят как validated candidate.
5. Leakage-free public-frequency E128 значительно хуже local-frequency, особенно JavaScript/math/Polish/Python. Это показывает, насколько сильно apparent gain local-frequency мог быть связан с calibration leakage и distribution match.
6. Layer-local expert mixture errors сильно недооценивают end-to-end degradation: ошибки накапливаются между слоями и меняют hidden state trajectory.

## 6. Logits KL divergence

Mean KLD относительно baseline logits, тот же token stream:

| config | english | javascript | json/tool | math | polish | python | russian |
|---|---:|---:|---:|---:|---:|---:|---:|
| E160 PR8 | 0.870 | 0.404 | 0.005 | 0.601 | 0.850 | 0.108 | 0.466 |
| E128 PR8 | 1.298 | 0.611 | 0.008 | 0.859 | 1.841 | 0.218 | 1.117 |
| E128 local-freq, leakage-tainted | 1.035 | 0.659 | 0.007 | 0.252 | 0.499 | 0.109 | 0.210 |
| E128 public-freq | 1.215 | 1.599 | 0.039 | 0.931 | 1.580 | 0.691 | 0.860 |

KLD подтверждает тот же вывод, что и PPL: это не артефакт perplexity normalization. Распределение logits существенно меняется.

## 7. Router agreement и layer-local expert errors

Диагностика на 128 captured English validation rows в layers 10/39, teacher-forced first-step, не end-to-end:

| layer | candidate | top1 agreement | mean top8 intersection | exact set agreement | mean mixture rel err | p99 mixture rel err |
|---:|---|---:|---:|---:|---:|---:|
| 10 | E160 PR8 | 1.000 | 7.63/8 | 0.727 | 0.071 | 0.394 |
| 10 | E128 PR8 | 0.969 | 7.18/8 | 0.477 | 0.183 | 0.687 |
| 39 | E160 PR8 | 0.844 | 6.38/8 | 0.133 | 0.231 | 0.635 |
| 39 | E128 PR8 | 0.664 | 4.85/8 | 0.000 | 0.437 | 0.840 |
| 39 | E128 local-freq | 0.906 | 7.00/8 | 0.375 | 0.173 | 0.856 |
| 39 | E128 public-freq | 0.906 | 6.73/8 | 0.242 | 0.233 | 0.936 |

Это объясняет разницу слоёв: верхние слои гораздо чувствительнее к удалению experts. В то же время layer-local errors не переносятся напрямую на конечное качество: например, local public-frequency выглядит умеренно, а end-to-end сильно деградирует.

## 8. Скорость и память на Tesla T4

`llama-bench`, pp32/tg32, hybrid CUDA/CPU-offload, 4 CPU threads:

| config | core size | pp32 tok/s | tg32 tok/s | mean PPL sec/pass | max RSS | peak VRAM |
|---|---:|---:|---:|---:|---:|---:|
| baseline E256 | 15.538 GB | 44.24 | 12.36 | 9.14 s | 16.54 GB | 3.031 GiB |
| E160 physical | 10.795 GB | 54.99 | 13.56 | 7.22 s | 11.96 GB | 3.008 GiB |
| E128 physical | 9.214 GB | 60.98 | 13.43 | 6.43–6.85 s | 10.44 GB | 2.996 GiB |

Выводы:

- Prompt processing ускоряется, потому что уменьшается memory footprint/cache pressure.
- Generation speed почти не меняется: около 13 tok/s вместо целевых 100+ tok/s. Это не target-hardware measurement, но порядок разрыва очень велик.
- Peak VRAM в этой конфигурации почти не снижается, потому что non-MoE GPU resident часть и CUDA/workspace не исчезают.
- RSS уменьшается, но остаётся около 10–12 GB, что намного выше целевых 2 GiB. Это mmap/runtime measurement в текущем pipeline, не оптимизированный production runtime.

## 9. Реальный serialized size и 10 GB budget

Физические artifacts были действительно построены и загружены:

| item | size |
|---|---:|
| original core file, incl. MTP tensors | 15.537914 GB |
| E128 compact core, incl. compacted MTP selection | **9.213952 GB** |
| E160 compact core, incl. compacted MTP selection | **10.794943 GB** |
| GGUF header/metadata/data-start overhead | 0.011007 GB |
| additional external tables for structural artifact | 0 |
| BF16 PLE shard currently used by runtime | 40.960918 GB |
| projected VQ4D PLE from prior analysis | 2.560057 GB, not fully validated as quality-preserving |

Строгий бюджет:

- E128 core формально меньше 10 GB, но это **не complete standalone model**, потому что PLE не включён.
- E160 core уже больше 10 GB даже без PLE.
- E128 + projected VQ4D PLE: **11.774009 GB**, превышение на **1.774009 GB**.
- Чтобы вместить E128 core + VQ4D PLE в 10 GB, core надо дополнительно уменьшить с 9.213952 до 7.439943 GB, то есть ещё на **19.25%**, не считая неопределённости качества VQ4D PLE.
- С текущим BF16 PLE total runtime составляет около 50.17 GB для E128; это далеко вне бюджета.

## 10. Повторный запуск и воспроизводимость

Для лучшего apparent strict-size candidate `E128 local-freq` выполнен независимый повторный прогон с другим seed. PPL во всех семи доменах совпал до 4 знаков, KL для English/Polish/Russian также совпал; teacher-forced pipeline детерминирован. Это подтверждает воспроизводимость измерения, но **не снимает leakage problem**.

Checkpoint artifacts не сохранены как final checkpoints, потому что ни один candidate не прошёл quality/storage validation. Построение воспроизводимо:

```bash
python3 experiments/phase3/expert_validation/select_public_frequency.py
python3 experiments/phase3/expert_validation/build_pruned_gguf.py \
  --mode e128_publicfreq \
  --out results/phase3/expert_validation/e128_publicfreq_pruned_build.json
python3 experiments/phase3/expert_validation/run_physical_eval.py \
  --mode e128_publicfreq \
  --model /home/ubuntu/data/phase3_expert_validation/pruned_gguf/qwen4-35b-a3b-e128_publicfreq-structural-pruned.gguf
python3 experiments/phase3/expert_validation/build_final_results.py
```

Для PR8 variants используются `--mode e128` и `--mode e160`; для leakage-tainted local-frequency — `--mode e128_freq` после `select_frequency_experts.py`.

## 11. Ограничения

1. Нет original BF16 checkpoint. Поэтому exact новая mixed-precision allocation с высокой precision для важных experts не может быть честно построена или измерена.
2. Structural artifacts сохраняют исходные mixed IQ2/IQ3 tensor types; они не являются новым mixed-precision compression.
3. Router retraining/expert adaptation не выполнялись: это уже обучение, требующее качественного checkpoint, корректного pipeline и отдельного бюджета. Нельзя заявлять, что адаптация невозможна, но нет evidence, что она восстановит missing specialization.
4. Expert merging не повторялся: предыдущие реальные function-space measurements уже показали отсутствие практической redundancy и NO-GO tested forms.
5. Variable layer-wise expert count не поддерживается текущим GGUF/runtime schema без изменения loader architecture; uniform mask не является физической реализацией variable allocation.
6. MTP tensors включены в размер artifact, но MTP quality отдельно не validated.
7. Tesla T4 hybrid measurements нельзя переносить на RX570/Vulkan.
