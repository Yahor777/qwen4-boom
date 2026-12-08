# Agent 4: cross-expert redundancy screen

## Method

Использованы реальные captured hidden-state inputs из `/home/ubuntu/data/qwen4_activation_dump_2048`:

- layers 0, 10, 39;
- 1024 English teacher-forced tokens per layer;
- first 512 rows calibration, next 512 rows heldout;
- routing IDs и router probabilities из того же runtime trace;
- expert weights dequantized из IQ3/IQ2 mixed GGUF;
- reference: текущий dequantized GGUF surrogate, не original BF16 weights.

Expert function:

```python
g = x @ gate.T
u = x @ up.T
h = silu(g) * u
y = h @ down.T
```

Joint routed output — weighted sum selected top-8 expert outputs. Metric: mean per-token relative L2 error against reference joint output. Это tensor/function-space screen, не end-to-end perplexity.

## Weight similarity

Measured flattened concatenated weight cosine/Pearson correlation для top/mid/low frequency expert samples:

| layer | mean cosine | median cosine | p95 cosine | max cosine |
|---:|---:|---:|---:|---:|
| 0 | 0.000225 | 0.000191 | 0.001214 | 0.001964 |
| 39 | 0.001353 | 0.001218 | 0.003432 | 0.007392 |

Pearson почти совпадает с cosine. Для concatenated vector length около 1.57M такие значения соответствуют practically orthogonal weight vectors. Это не evidence of large cross-expert weight redundancy.

## Function-space pairwise similarity

На heldout inputs median error замены output одного expert output другим:

| layer | median pairwise replacement error |
|---:|---:|
| 0 | 1.514 |
| 10 | 1.400 |
| 39 | 1.406 |

Error 1.0 примерно соответствует replacement нулевым output относительно нормы reference output; значения >1 означают, что типичный другой expert — хуже, чем просто отсутствие expert output. Лучшие найденные pairs всё ещё имели error около 1.03–1.15. Flat output cosine был около нуля. Следовательно, interchangeable expert functions на этих реальных inputs не обнаружены.

## Main compression screen

Physical bytes включают coefficients, shared bases, scales/indices/metadata/alignment estimate. fp16 coefficients использовались для conservative simple accounting; evaluation выполнялась в fp32 после reconstruction. Следовательно, это screening evidence, а не окончательный optimal codec.

| layer | method | storage ratio vs current layer | heldout joint relative error |
|---:|---|---:|---:|
| 0 | shared input/output basis rank128 | 0.401 | 0.977 |
| 0 | independent randomized low-rank q26 | 0.403 | 0.980 |
| 0 | independent uniform 2-bit | 0.800 | 0.842 |
| 0 | independent uniform 3-bit | 1.196 | 0.296 |
| 10 | shared input/output basis rank128 | 0.370 | 1.006 |
| 10 | independent randomized low-rank q26 | 0.372 | 0.989 |
| 10 | independent uniform 2-bit | 0.739 | 0.993 |
| 10 | independent uniform 3-bit | 1.105 | 0.461 |
| 39 | shared input/output basis rank128 | 0.294 | 0.920 |
| 39 | independent randomized low-rank q26 | 0.296 | 0.991 |
| 39 | independent uniform 2-bit | 0.587 | 1.052 |
| 39 | independent uniform 3-bit | 0.877 | 0.578 |

Для layer 39 shared rank128 даёт 3.4× storage reduction, но joint output error 92% — catastrophic. Layer 0/10 ещё хуже или не лучше. Calibration error почти совпадает с heldout, значит это не overfitting split artifact; структура просто не аппроксимирует nonlinear expert functions достаточно точно.

## Shared basis + residual mini-experiment

Продолжение только для layers 0 и 39: shared rank64 plus independent residual rank8 per matrix. Physical ratio и heldout error:

| layer | storage ratio | heldout joint relative error |
|---:|---:|---:|
| 0 | 0.325 | 0.983 |
| 39 | 0.238 | 0.937 |

То есть даже при 3.1–4.2× storage reduction residual rank8 не спасает approximation. Это прямой negative result для cheap shared-basis/shared-dictionary hypothesis в tested form.

## Почему tensor types важны

Несмотря на имя файла IQ3_XXS, expert tensors mixed:

- layer 0: gate/up IQ2_XXS, down IQ3_S;
- layer 10: gate/up IQ2_S, down IQ3_XXS;
- layer 39: все три IQ3_S.

Поэтому uniform 3-bit recoding иногда занимает больше bytes, чем текущий mixed GGUF. Текущий format уже использует heterogeneous per-layer quantization.

## Decision implication

Screening continuation criterion не выполнен:

- 2×+ storage reduction достигается shared/low-rank representations, но heldout function-space error около 92–101%;
- independent quantization с меньшей ошибкой не даёт 2× reduction относительно уже mixed-quantized GGUF;
- weight cosine и function outputs не показывают большой interchangeable redundancy;
- нет candidate для дальнейшего tuning внутри Stage E.

Это не proof, что любые cross-expert методы impossible. Это measured NO-GO для tested cheap post-hoc shared basis/low-rank/residual/dictionary-style directions на current GGUF surrogate.

Raw data: `results/parallel/agent4/cross_expert_redundancy.json`, `results/parallel/agent4/residual_weight_similarity.json`, monitors `cross_expert_run.json` и `residual_run.json`.
