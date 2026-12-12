# DECISION: H7 progressive width против текущего q3_K/direct-I/O layout

## Статус

**FAIL_AS_ORDER_OF_MAGNITUDE_TRAFFIC_REDUCTION / INCONCLUSIVE_FOR_REPACKED_LAYOUT**. Это layout arithmetic + deterministic simulation + small direct-I/O probe на реальном GGUF, не runtime speed/quality proof и не RX570 measurement.

## Гипотеза

H7 k320 теоретически уменьшает expert traffic на 25%, если up rows и down columns можно читать channel-granular. Проверяемая системная гипотеза: текущий fused q3_K GGUF layout может дать эту экономию через direct-I/O row/column skipping без repack.

## Исходные хэши и данные

- Model: `/home/ubuntu/models/release-20261212-a/Qwen4-Boom-q3d6-pleq1-bfimatrix-noNextn-finalcandidate.gguf`
- Model sha256: `803e227f5ac35e9620f2483f6a886228639cf92df237b81da57fa65a46a713b2`
- Layout script sha256: `143506058776fc3adb697cdd4849630f9d3b832492d9a15c4b3ad366d1d2c163`
- Layout JSON sha256: `abc1917c9054005dabc4741ec23af00032571029e47b0ff674a91e91d2242647`
- Direct-I/O alignment patch sha256: `8920788c9f0b0fd873427a74866320ab01be195dc647435d1a08e6cdb06c8053`
- Merged probe JSONL sha256: `d7e3f9ab59a70f2f4ddb5fbbff8cca362784f8b3c31ab62a4c7ecb3a420142de`
- Проверенный tensor layer10: `ffn_gate_up_exps.weight` dims `(2048,1024,256)`, q3_K; `ffn_down_exps.weight` dims `(512,2048,256)`, q3_K.
- q3_K: 256 input values/block, 110 bytes/block. Поэтому gate/up row = 880 B, down row = 220 B. Один expert pair = 1,351,680 B.

## Точный запуск

```bash
python3 runtime/boom_final/tools/analyze_h7_q3k_directio_layout.py \
  /home/ubuntu/models/release-20261212-a/Qwen4-Boom-q3d6-pleq1-bfimatrix-noNextn-finalcandidate.gguf \
  --model-sha256 803e227f5ac35e9620f2483f6a886228639cf92df237b81da57fa65a46a713b2 \
  --output results/boom_final/h7_q3k_directio_layout/h7_q3k_directio_layout.json
```

Measured probe sources лежат рядом: `bench_h7_directio_merged.cpp` и naive-control `bench_h7_directio.cpp`. Patch dry-run против `/tmp/streambase`: PASS.

## Результат simulation

Ratio bytes к full expert pair, меньше 1.0 = экономия:

| k | ideal logical, если down columns бесплатно skippable | current down logical | random scattered direct-I/O 4KiB mean | best-case contiguous direct-I/O 4KiB |
|---:|---:|---:|---:|---:|
| 256 | 0.667 | 0.833 | **0.996** | 0.836 |
| 320 | 0.750 | 0.875 | **1.002** | 0.879 |
| 384 | 0.833 | 0.917 | **1.003** | 0.921 |
| 448 | 0.917 | 0.958 | **1.003** | 0.964 |

При k320 random scattered selection имеет mean ~120 contiguous runs из 320 rows; после 4KiB alignment почти весь gate_up expert всё равно затрагивается. Даже идеально contiguous k320 сохраняет только ~12.1% expert-pair traffic при 4KiB, потому что down columns в текущем q3_K row-block layout не дают contiguous skippable ranges.

## Результат measured direct-I/O probe

На этой Linux VM ext4/virtio disk `logical_block_size=512`, но текущий runtime использовал `st_blksize=4096` как O_DIRECT alignment. Empirical probe показал, что 512/1024/4096-byte direct reads работают, а 256-byte возвращает `EINVAL`; patched runtime теперь probing-open даёт `alignment=512 direct=1` на реальном GGUF.

Для 32 deterministic random-scattered k320 expert selections, merged contiguous intervals:

| metric | bytes за 32 experts | ratio к useful logical | ratio к full expert bytes |
|---|---:|---:|---:|
| useful logical current-layout H7 | 37,847,040 | 1.000 | 0.875 |
| measured merged requests с probed 512 alignment | 39,912,960 | 1.055 | **0.923** |
| expected same reads при старом 4096 alignment | 43,462,656 | 1.148 | **1.005** |

Naive non-merged control подтверждает необходимость interval merging: 512 alignment дал 39,923,200 B, а hypothetical 4096 без merge — 54,902,784 B.

Вывод по primitive: **512-vs-4096 alignment correction снижает physical request bytes этого fine-grained pattern на 8.17%** и является необходимым primitive для любых future subexpert layouts. Но даже после correction scattered k320 сохраняет только ~7.7% expert-pair bytes, а не теоретические 25%.

## Интерпретация

1. **Текущий GGUF layout не реализует теоретический H7 traffic saving.** Down side не даёт экономии, потому что два 256-column q3_K blocks interleaved внутри каждой down row; scattered up rows вызывают alignment/page amplification.
2. **Tier A decode-full-block/mask не решает strict SSD gate:** он может сократить FLOPs, но не bytes read/token.
3. **Tier B требует нового physical layout/conversion**, а не маленького runtime patch: channel/cluster-granular или transposed/repacked representation с отдельно читаемыми units. Для down это должно сохранить или честно переупаковать q3 codes/scales; иначе качество изменится отдельно от H7.
4. Даже perfect H7 k320 — только ~25% от routed expert share; по integrated estimate routed experts составляют ~19.6% total active scan, значит model-wide effect лишь ~4.9%. Текущий layout даёт ещё меньше. H7 не закрывает strict 1 MiB/token gate сам по себе.
5. Direct-I/O alignment нельзя брать из `st_blksize`; минимальная working alignment hardware/filesystem-dependent. На Windows нужно использовать existing storage query и validate на Lexar/NM620, не переносить cloud result как target proof.

## Byte ledger

- Full expert pair: 1,351,680 B.
- k320 current-layout useful logical без down saving: 1,182,720 B (87.5%).
- k320 measured merged physical с 512 alignment: mean-equivalent 1,247,280 B/expert (92.3% full).
- k320 expected merged physical с 4096 alignment: mean-equivalent 1,358,208 B/expert (100.5% full).

## Ограничения

- Random scattered indices — neutral simulation/probe, потому что tokenwise H7 index sets не входят в integrated artifacts. Это не доказывает поведение каждого реального selection, но contiguous control показывает верхнюю границу текущего layout.
- Не выполнялся downstream model inference quality test, PPL/KLD, RX570/Vulkan или реальный target NVMe benchmark.
- Не учитывалось возможное merge reads across neighboring experts для baseline full sequential reads; это не меняет вывод, потому что sub-row H7 reads не могут merge across expert boundaries.
- Вывод относится к q3_K fused tensors в проверенном checkpoint. Другой physical layout может изменить результат.
- Measured direct-I/O probe сделан на Linux ext4/virtio cloud VM только как systems evidence; Lexar NM620/Windows требует отдельной проверки.

## Решение

**Не инвестировать в H7 runtime gather поверх текущего q3_K GGUF как order-of-magnitude traffic optimization.** Держать `llama-direct-io-alignment-probe.patch` как small enabling runtime fix для future fine-grained layouts. Следующий проверяемый шаг — offline repacked-layout feasibility: lossless/quality-separated channel-unit format для up+down с measured read amplification и downstream quality, затем runtime prototype. До такого layout H7 остаётся quality-side local evidence, а не ускорителем.
