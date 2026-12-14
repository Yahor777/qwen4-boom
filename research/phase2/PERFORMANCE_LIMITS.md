# Phase 2: математический size feasibility и performance limits

## Единицы

Здесь явно различаются decimal GB и binary GiB. Целевой лимит “10 GB” трактуется как 10 decimal GB = 9.313 GiB.

## Disk budget после подтверждённого PLE compression

PLE table: 160,003,584 rows по 128 BF16 components.

| representation | bytes/row | total PLE |
|---|---:|---:|
| BF16 | 256 | 38.145 GiB |
| scalar 2-bit + BF16 scale | 34 | 5.067 GiB |
| scalar 1-bit + BF16 scale | 18 | 2.682 GiB |

Даже при удачном 2-bit PLE в бюджете 10 GB остаётся только:

\[
9.313 - 5.067 = 4.247\ \text{GiB}
\]

на весь остальной core, metadata, tokenizer и runtime data. Текущий ISTA IQ3_XXS core занимает 14.461 GiB, из которых routed experts основных 40 layers занимают около 11.277 GiB.

Следовательно, для цели ≤10 GB core должен быть примерно в 3.4 раза меньше текущего уже aggressive GSQ-RCO core. Если рассматривать только routed experts, их нужно сжать с 11.277 GiB примерно до 2–3 GiB, то есть перейти от уже mixed ~1–3-bit allocation к average порядка 1 bit/weight и ниже, одновременно не потеряв quality. Нет полученных evidence, что это возможно для complete capability preservation.

При 1-bit PLE суммарный размер с текущим core всё равно около 17.14 GiB; с 2-bit PLE — около 19.53 GiB. PLE compression необходим, но недостаточен.

## Routed expert traffic per generated token

В основном inference каждый token использует 8 из 256 experts в каждом из 40 layers. При uniform average это эквивалентно:

\[
11.277\ \text{GiB}\times\frac{8}{256}=0.3524\ \text{GiB}=360.9\ \text{MiB}
\]

compressed routed expert bytes per token, если соответствующие expert objects не переиспользуются из cache. Это не BF16 bytes, а bytes уже сжатого IQ3_XXS allocation.

Temporal locality реальна: adjacent same-layer overlap 45.96%, а LRU hit bytes в bounded trace:

- 1 GiB cache: 66.1%;
- 2 GiB cache: 80.5%;
- 4 GiB cache: 91.4%.

Но даже optimistic oracle upper bounds оставляют misses.

## SSD 100 MB/s upper bounds

Используем простую модель `tokens/s = 100 MB/s / miss_bytes_per_token`. Это optimistic bandwidth-only bound без latency, queueing, filesystem overhead, compute и dense weights.

| expert cache/policy | miss MiB/token | bandwidth-only max tokens/s |
|---|---:|---:|
| 1 GiB LRU | 122.4 | 0.82 |
| 1 GiB oracle upper bound | 67.6 | 1.48 |
| 2 GiB LRU | 70.4 | 1.42 |
| 4 GiB LRU | 30.9 | 3.23 |
| 4 GiB oracle upper bound | 19.3 | 5.19 |

Для 100 tokens/s потребовалось бы соответственно 1.9–12.2 GB/s только для routed expert misses. Это в 19–122 раза выше целевого SSD bandwidth 100 MB/s. Oracle не реален, поэтому практический предел ниже.

Вывод: streaming routed experts с SSD при жёстких RAM/VRAM лимитах не может обеспечить 100 tokens/s для этой MoE формы, если expert objects нельзя радикально уменьшить или предсказать заранее почти perfectly.

## RAM bandwidth limit

Даже если бы все routed experts чудом помещались в RAM, чтение 360.9 MiB compressed expert bytes/token при 100 tokens/s требует 36.1 GB/s только на routed experts. Теоретический dual-channel DDR4-3200 peak около 51.2 GB/s; реальная sustainable bandwidth ниже. Сюда ещё добавляются dense attention/shared expert/output head, KV/state, activations, dequantization и память инструкций. Поэтому 100 tokens/s на заданном классе CPU остаётся крайне маловероятным даже без SSD bottleneck.

## Compute limit

Qwen4-35B-A3B имеет порядка 3B–3.8B active parameters/token в зависимости от учёта auxiliary components. Даже грубая оценка 2 FLOPs per parameter даёт 6–7.6 GFLOP/token. Для 100 tokens/s это 600–760 GFLOPS полезного dense-equivalent arithmetic. При целевом бюджете около 1 TFLOPS это требует 60–76% peak utilization только на matmul, без dequantization, routing, sparse gathers, attention, memory stalls и kernel overhead. Для Polaris/Vulkan + 2 CPU cores это неправдоподобно.

## PLE access не является главным bottleneck

PLE compressed rows дают logical 576 bytes/token при 2-bit rows, но physical random-read amplification остаётся page/sector-level. Даже conservative 16 × 4KiB/token — 65,536 bytes/token. При 100 MB/s это более 1500 tokens/s bandwidth-only. Поэтому PLE lookup streaming не объясняет главный performance bottleneck; bottleneck — routed experts и dense compute.

## Speculative decoding

Exact speculative decoding не изменяет target distribution и может увеличить accepted tokens/s, только если draft cheap и acceptance high. Но он не уменьшает storage и не устраняет expert bytes для verifier. При memory/SSD-bound regime speculative decoding может даже увеличить traffic, потому что verifier оценивает несколько positions. Поэтому MTP/speculative decoding нельзя использовать как доказательство выполнимости жёсткого 100 tokens/s target без отдельной accepted-token measurement.

## Итог performance gate

На текущих evidence целевое сочетание:

- complete model quality,
- ≤10 GB storage,
- RAM ≤2 GiB + VRAM ≤3 GiB,
- SSD ≤100 MB/s,
- 100+ accepted tokens/s,
- Ryzen 5600/RX570-class hardware,

не выглядит достижимым. Основной blocker — routed expert working set и arithmetic volume, а не PLE decode speed.
