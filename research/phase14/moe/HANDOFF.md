# PHASE 14 MoE — HANDOFF (Agent2)

## Статус: в работе. Уже доступно

### 1. LAMQ decoder (готов к использованию всеми агентами)

`experiments/phase14/lamq_decode/decode.py` + `/tmp/p14/decode_any.py` (скоро в репо):
- Декодирует rtr2/rtr3/rtr4 expert tensors из `layer_XX_packed.safetensors` любого публичного LAMQ tier в original-basis fp32
- Валидация: cosine 0.951/0.987 gate, 0.956/0.989 down против BF16 upstream (слой 10)
- Воспроизводимо: 25 с/слой на CPU, только numpy; входные файлы — layer_XX_packed.safetensors + luts.safetensors с HF
- Формат задокументирован в docstring модуля (trellis state unpack, fused gu=[gate;up], s_in little-endian bitpack для dn)

### 2. Измеренная функциональная качественная кривая LAMQ 11.8GB (MEASURED, canonical capture)

| слой | expert bytes | val relL2 | test relL2 |
|---|---:|---:|---:|
| 0 | 211 306 496 | 0.189 | 0.183 |
| 10 | 228 083 712 | 0.283 | 0.274 |
| 20 | 261 638 144 | 0.291 | 0.262 |
| 39 | 278 415 360 | 0.214 | 0.152 |

LAMQ allocation (MEASURED из meta): поздние слои получают больше бит (l39: rtr2×128+rtr3×64+rtr4×64 vs l0: почти всё rtr2).
Per-expert mixed precision внутри каждого слоя. Все 256 экспертов сохранены во всех слоях.

Byte-equal контроль (GSQ-RCO production + prune, та же методика): k224@237MB val 0.253, k192@203MB val 0.266, k256@270MB floor 0.247 (слой 10); слой 20 GSQ quant-only 0.174. По ЛОКАЛЬНОЙ метрике GSQ+prune не хуже при равных байтах; решающее сравнение — downstream KLD + per-domain (редкие домены страдают от pruning), см. GPU_TASKS.

### 3. Бюджетная рамка (из LAMQ manifest, PUBLISHER-UNREPRODUCED)

Их 11.8GB tier: backbone 11.85GB (experts gu 2.40bpw / dn 2.59bpw avg) + PLE compressed 6.88GB + embed 1.02GB = 19.75GB total disk.
Даже лучшая существующая система в 2x от цели ≤10GB total. PLE — главный байтовый блокер после backbone.

### 4. MOE_READY_MANIFEST для Phase-13 кандидата

`results/phase14/moe/MOE_READY_MANIFEST.json`: sha256 всех 120 packed тензоров, routing semantics
(drop-then-renormalize top8), byte-exact provenance, builder `experiments/phase13/pack_frontier.py` (~70s streaming).
Стátus: PACKED_BYTES_VERIFIED, selection stride на 36 слоях UNVERIFIED.

## Чего нет

- Downstream KLD сравнение семейств — GPU_TASKS.json приоритет 2
- Captures всех 40 слоёв — GPU_TASKS.json приоритет 1 (CAPTURE_SCHEMA.md)
- rtr encoder на CPU не портирован
