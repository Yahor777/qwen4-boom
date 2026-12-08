# Agent 4: сводка экспериментов

## Выполненные measurements

1. **Environment/checkpoint audit** — completed. GPU Tesla T4, не RX570. Старых активных model experiments не было. Inventory core GGUF построен без повторного download.
2. **Baseline runtime** — completed. Холодный short run: 33.84 s wall, 15.592 GB observable process read bytes, generation 6.0 tok/s. Warm short/medium: generation 6.8 tok/s, max GPU memory 2.49–2.52 GiB, RSS около 14.85 GiB. Это real T4/CUDA llama.cpp measurements, не target hardware.
3. **Diverse routing trace** — completed. 7,779 tokens corpus; 7,680 rows/layer processed. Domains: English, Russian, Python, math, JSON/tool. Teacher-forced, не autoregressive.
4. **Cross-expert redundancy screen** — completed на real English activations layers 0/10/39.
5. **Agent 3 ASIP candidate validation** — completed Stage A projection-only. NO-GO; Stage B/C не запускались.

## Главные measured findings

### Routing

Routing не uniform: top32/256 experts покрывают примерно 35–72% выборов в зависимости от layer/domain. Layer10 наиболее концентрирован. JSON/tool часто концентрирован; math шире. Но даже лучшие profiles оставляют десятки active experts и не дают small static cache.

### Weight/function redundancy

Flattened expert weight cosine близок к нулю: median 0.00019 в layer0 и 0.00122 в layer39. Function replacement error median 1.40–1.51, то есть типичный другой expert хуже нулевого output. Interchangeable expert functions не обнаружены.

### Shared/low-rank compression

При physical ratio 0.29–0.40 (2.5–3.4× reduction) shared rank128 даёт joint output error 92–101%. Shared rank64 + residual rank8 при ratio 0.238–0.325 всё ещё даёт error 94–98%. Independent low-rank и 2-bit scalar quantization тоже catastrophic. 3-bit scalar даёт меньший error, но часто не уменьшает size относительно уже mixed IQ2/IQ3 GGUF и всё равно недостаточно качественен для 2× direction.

### ASIP activation-aware candidate

P2 mean routed validation error 50.3%/74.0%/59.3% в layers 0/10/39. Random control 88.0%/90.1%/90.9%, то есть activation-aware signal существует, но nonlinear function не сохраняется. P4/P6 хуже. Stage A stop criterion превышен минимум в 10×. Кандидат в tested post-hoc form закрыт.

## Negative/positive controls и caveats

- Reference является dequantized mixed IQ2/IQ3 surrogate, не original BF16.
- Function-space activations English-only. Diverse activations не собраны; это записано как limitation/blocker, но ASIP уже failed на более простом English split.
- Calibration/validation rows disjoint; optimize/evaluate на одном sample не делалось.
- Activation covariance rank sample-limited для P2; это не использовалось как positive evidence.
- `/proc/pid/io` warm read bytes не является full memory traffic.
- Cross-layer/permutation/learned nonlinear redundancy не исследованы.

## GPU budget

Суммарный wall time успешных final monitored GPU workloads: около **9.46 minutes**. Были также короткие failed debug runs, удалённые от budget margin не приближают к 60 minutes GPU compute. На момент finalization session wall clock после budget marker близок к 60 minutes, поэтому GPU experiments остановлены.

Raw artifacts находятся только в `results/parallel/agent4/`; отчёты в `research/parallel/agent4/`.
