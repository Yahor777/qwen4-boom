# Phase 2C: финальный bandwidth/storage analysis

## Scope и метод

Использован bounded exact routing trace на 512 calibration tokens, 40 MoE layers, top-8 experts per token. Objects — complete routed expert slices `gate+up+down` для `(layer, expert)` в уже существующем IQ3_XXS GGUF. Это не original BF16 object sizes и не measured RX570/PCIe execution.

Проверены:

- no batching и ideal within-batch coalescing для 4/8/16/32 tokens;
- cold windows без cross-window retention;
- cross-window byte-exact LRU с capacity 1/4 GiB;
- repeated second pass, который является cached replay и **не** засчитывается как новая генерация;
- cold first-use lower bound;
- применимость FOO/PFOO и fractional LP.

`compressed_access` — это idealized traffic после удаления duplicate object requests внутри одного batch window. Он не является measured speculative decoding и не включает compute/imperfect batching.

## Ключевые результаты

### Cold unique workload

В 512-token trace distinct routed objects занимают 8.441 GB. Даже если каждый object загружается ровно один раз, first-use traffic составляет **16.486 MB/token**. При 100 MB/s это всего **6.07 tok/s bandwidth-only**, без compute и latency. Это lower bound для cold traffic в данном bounded horizon, но не asymptotic proof для бесконечной генерации, потому что первые загрузки конечного expert set amortize.

### Ideal batching не решает unique-byte demand

| batch tokens | ideal dedup traffic, MB/token | cross-window LRU miss at 1 GiB, MB/token | LRU ceiling at 1 GiB, tok/s |
|---:|---:|---:|---:|
| 1 | 378.40 | 128.32 | 0.78 |
| 4 | 223.42 | 132.24 | 0.76 |
| 8 | 172.58 | 142.67 | 0.70 |
| 16 | 129.76 | 118.62 | 0.84 |
| 32 | 92.92 | 89.56 | 1.12 |

| batch tokens | ideal dedup traffic, MB/token | cross-window LRU miss at 4 GiB, MB/token | LRU ceiling at 4 GiB, tok/s |
|---:|---:|---:|---:|
| 1 | 378.40 | 32.43 | 3.08 |
| 4 | 223.42 | 32.49 | 3.08 |
| 8 | 172.58 | 32.51 | 3.08 |
| 16 | 129.76 | 32.60 | 3.07 |
| 32 | 92.92 | 33.23 | 3.01 |

Важный вывод: ideal batching уменьшает число gross accesses, но почти не уменьшает unique expert bytes, которые всё равно нужно загрузить. Hit rate падает при большем batch, потому что batch содержит более разнообразный working set. Это не measured end-to-end batching; это traffic decomposition.

### Warm/repeated workload

Для repeated identical 512-token stream и cross-window LRU:

- 1 GiB, batch32: second-pass miss **89.39 MB/token**, около **1.12 tok/s**;
- 4 GiB, batch32: second-pass miss **29.88 MB/token**, около **3.35 tok/s**.

Second pass является cached replay, не новой генерацией. Он показывает, что даже repeated workload не становится горячим enough при 1–4 GiB, потому что routed expert working set существенно больше cache.

### Сравнение с cold fractional LP

Phase 2B exact-object fractional LP на 64 tokens показал optimistic bandwidth-only upper bound около 1.67 tok/s при 4 GiB и cold horizon. Phase 2C 512-token LRU даёт около 3 tok/s. Это не противоречие: LP horizon был cold 64 tokens, а 512-token trace amortizes reuse. Числа не являются одной и той же quantity. Оба далеки от 100 tok/s.

## FOO/PFOO applicability

FOO/PFOO из `dasebe/optimalwebcaching` предназначены прежде всего для object miss ratio в variable-size caching. Наша objective — byte-weighted SSD traffic complete expert objects. Прямое использование objective hit count было бы неправильным. FOO требует min-cost flow/interval formulation; полная exact construction для 512-token stream становится слишком большой для cheap Phase 2C budget. Попытка расширенного fractional LP для batch32 превысила разумный memory footprint и была остановлена. Поэтому exact long-horizon optimum здесь **BLOCKED**, а не estimated.

Старый small-scale fractional LP остаётся optimistic cold-horizon evidence, но не final asymptotic optimum.

## Storage/accounting consequences

Даже без quality loss:

- routed expert working set в compressed IQ3_XXS form не помещается в 1–4 GiB cache;
- unique bytes/token остаются порядка десятков MB/token на bounded realistic traces;
- 100+ tok/s требует <1 MB/token total SSD traffic;
- measured/estimated routed traffic выше этого minimum примерно на 1–2 orders of magnitude;
- bandwidth-only уже исключает 100+ tok/s, до учёта compute, latency, PCIe, CPU/RSS и RX570 limitations.

Multi-token batching полезен для compute/request coalescing, но не создаёт новую information reuse там, где experts уникальны.

## Decision

Bandwidth direction: **NO-GO** для 100+ accepted tokens/s при 100 MB/s SSD и compressed expert demand-loading. Это не impossibility proof для совершенно другой model representation или massive activation/routing restructuring, но такая restructuring выходит за scope post-hoc compression Phase 2C.
